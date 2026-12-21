"""Offline unit tests for F4.4 model capability & feature verification probes and Provider Adapters.

Uses httpx.MockTransport only: zero real model calls, zero external network, zero DB writes.
Covers all 3 Provider Adapters (llama_cpp, openai_vision, deepseek_chat), all 9 capabilities/features,
2-turn Tool Calling closed-loop verification, multi-chunk Streaming, Thinking arithmetic + evidence,
VLM adapter cleanup, selective stale invalidation, zero-retry enforcement, and redacted logging.
"""
from __future__ import annotations

import asyncio
from base64 import b64decode
from contextlib import asynccontextmanager
import json
import logging
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from pydantic import SecretStr

from app.schemas.chat import GenerationOptions, Message, ToolDefinition
from app.services import chat_gateway as chat
from app.services.model_registry import Model, ModelError, registry_observations, verify_capability


@asynccontextmanager
async def mock_transport(handler):
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with patch("app.services.provider_transport.model_transport", return_value=None), \
             patch("app.services.model_registry._api_clients", {asyncio.get_running_loop(): client}):
            yield


def make_model(
    provider: str,
    purpose: str,
    adapter: str,
    api_name: str,
    *,
    features: dict[str, str] | None = None,
    generation_parameters: list[str] | None = None,
    input_modalities: list[str] | None = None,
    max_output_tokens: int | None = None,
) -> Model:
    metadata: dict = {}
    if features is not None:
        metadata["features"] = features
    if generation_parameters is not None:
        metadata["generation_parameters"] = generation_parameters
    if input_modalities is not None:
        metadata["input_modalities"] = input_modalities
    if max_output_tokens is not None:
        metadata["max_output_tokens"] = max_output_tokens
    endpoint = {
        "local": "http://127.0.0.1:19292/v1",
        "cloud": "https://api.siliconflow.cn/v1",
        "deepseek": "https://api.deepseek.com",
        "dashscope": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    }[provider]
    return Model(
        provider=provider,
        model=api_name,
        purpose=purpose,
        adapter=adapter,
        endpoint=endpoint,
        token=SecretStr("fixture-only-secret-token-never-log"),
        timeout_seconds=2.0,
        max_retries=3,
        registry_id=uuid4(),
        metadata=metadata,
    )


def ok_chat(message: dict, finish: str = "stop", usage: dict | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={"id": "probe-fixture", "usage": usage, "choices": [{"message": message, "finish_reason": finish}]},
    )


class CapabilityProbeSufficiencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_probe_budget_thinking_disable_and_failure_modes(self):
        wire_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            wire_payloads.append(payload)
            return ok_chat({"content": "OK"}, usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})

        # Plain local/cloud chat without thinking feature must NOT send thinking-disable parameters.
        plain_local = make_model("local", "chat", "llama_cpp", "qwen3.5-4b")
        plain_cloud = make_model("cloud", "chat", "openai_vision", "Qwen/Qwen3-8B")
        # Thinking-capable local/cloud & default-thinking DeepSeek DO disable thinking during plain Chat probe.
        thinking_local = make_model("local", "chat", "llama_cpp", "qwen3.5-9b", features={"reasoning": "declared"})
        thinking_cloud = make_model("cloud", "chat", "openai_vision", "Qwen/Qwen3-32B",
                                    generation_parameters=["max_tokens", "thinking"])
        deepseek_pro = make_model("deepseek", "chat", "deepseek_chat", "deepseek-v4-pro")

        telemetry: dict = {}
        req_id = uuid4()
        async with mock_transport(handler):
            await verify_capability(plain_local, request_id=req_id, telemetry=telemetry)
            await verify_capability(plain_cloud)
            await verify_capability(thinking_local)
            await verify_capability(thinking_cloud)
            await verify_capability(deepseek_pro)

        self.assertEqual(len(wire_payloads), 5)
        for p in wire_payloads:
            self.assertEqual(p["max_tokens"], 128)
        self.assertNotIn("chat_template_kwargs", wire_payloads[0])
        self.assertNotIn("enable_thinking", wire_payloads[1])
        self.assertEqual(wire_payloads[2]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertIs(wire_payloads[3]["enable_thinking"], False)
        self.assertEqual(wire_payloads[4]["thinking"], {"type": "disabled"})
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "chat_v2")
        self.assertEqual(telemetry["usage"]["total_tokens"], 12)

        # Token exhaustion with empty or truncated output must return CHAT_OUTPUT_TRUNCATED.
        async with mock_transport(lambda _r: ok_chat({"content": ""}, finish="length")):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_TRUNCATED"):
                await verify_capability(plain_local)
        async with mock_transport(lambda _r: ok_chat({"content": "OK"}, finish="length")):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_TRUNCATED"):
                await verify_capability(plain_local)

        # Non-OK reply or verbose refusal must fail even on HTTP 200.
        async with mock_transport(lambda _r: ok_chat({"content": "Hello world"})):
            with self.assertRaisesRegex(ModelError, "CHAT_PROBE_ANSWER_MISMATCH"):
                await verify_capability(plain_local)
        async with mock_transport(lambda _r: ok_chat({"content": "OK " + ("verbose " * 15)})):
            with self.assertRaisesRegex(ModelError, "CHAT_PROBE_ANSWER_MISMATCH"):
                await verify_capability(plain_local)

        # Empty content with normal stop must fail with CHAT_OUTPUT_EMPTY.
        async with mock_transport(lambda _r: ok_chat({"content": "   "}, finish="stop")):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_EMPTY"):
                await verify_capability(plain_local)

    async def test_vlm_caption_probe_unified_adapter_no_hardcoded_siliconflow_or_deepseek_allowlist(self):
        wire_payloads: list[dict] = []
        color_map = {(255, 0, 0): "red", (0, 0, 255): "blue", (0, 255, 0): "green", (255, 255, 0): "yellow"}

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            wire_payloads.append(payload)
            encoded = payload["messages"][0]["content"][1]["image_url"]["url"].split(",", 1)[1]
            import pymupdf

            rgb = pymupdf.Pixmap(b64decode(encoded)).pixel(0, 0)
            return ok_chat({"content": color_map[rgb]}, usage={"total_tokens": 18})

        local_vlm = make_model("local", "vlm_caption", "llama_cpp", "qwen3.5-4b", features={"reasoning": "declared"})
        cloud_vlm = make_model("cloud", "vlm_caption", "openai_vision", "Qwen/Qwen3-VL-32B")
        # Non-hardcoded custom DeepSeek multimodal model must be allowed with its exact identity!
        deepseek_custom_vlm = make_model(
            "deepseek", "vlm_caption", "deepseek_chat", "deepseek-custom-vision-v5",
            input_modalities=["text", "image"],
        )

        telemetry: dict = {}
        async with mock_transport(handler):
            await verify_capability(local_vlm)
            await verify_capability(cloud_vlm, telemetry=telemetry)
            await verify_capability(deepseek_custom_vlm)

        self.assertEqual(wire_payloads[0]["chat_template_kwargs"], {"enable_thinking": False})
        # SiliconFlow VLM probe must NOT inject hardcoded reasoning_format / top_k / top_p / seed!
        self.assertNotIn("reasoning_format", wire_payloads[1])
        self.assertNotIn("top_k", wire_payloads[1])
        self.assertNotIn("top_p", wire_payloads[1])
        self.assertNotIn("seed", wire_payloads[1])
        self.assertEqual(wire_payloads[2]["model"], "deepseek-custom-vision-v5")
        self.assertEqual(wire_payloads[2]["thinking"], {"type": "disabled"})
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "vlm_caption_v2")

        # Text-only declared modalities or known text-only deepseek-v4-pro must be rejected locally (0 HTTP calls).
        called = 0

        def never_called(_req):
            nonlocal called
            called += 1
            return ok_chat({"content": "red"})

        async with mock_transport(never_called):
            with self.assertRaisesRegex(ModelError, "MODEL_VISION_UNSUPPORTED"):
                await verify_capability(make_model("cloud", "vlm_caption", "openai_vision", "Qwen/TextOnly",
                                                   input_modalities=["text"]))
            with self.assertRaisesRegex(ModelError, "MODEL_VISION_UNSUPPORTED"):
                await verify_capability(make_model("deepseek", "vlm_caption", "deepseek_chat", "deepseek-v4-pro"))
        self.assertEqual(called, 0)

        # Negative response cases.
        async with mock_transport(lambda _r: ok_chat({"content": "purple"})):
            with self.assertRaisesRegex(ModelError, "VISION_PROBE_COLOR_MISMATCH"):
                await verify_capability(local_vlm)

        async with mock_transport(lambda _r: ok_chat({"content": "re"}, finish="length")):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_TRUNCATED"):
                await verify_capability(local_vlm)

        async with mock_transport(lambda _r: ok_chat({"content": "   "}, finish="stop")):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_EMPTY"):
                await verify_capability(local_vlm)

        async with mock_transport(lambda _r: httpx.Response(200, json={"choices": []})):
            with self.assertRaisesRegex(ModelError, "VISION_RESPONSE_INVALID"):
                await verify_capability(local_vlm)

    async def test_embedding_probe_rejects_zero_vectors_and_invalid_batches(self):
        model = make_model("local", "embedding", "openai_embedding", "qwen3-embedding-0.6b")
        calls = 0

        def ok_handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            body = json.loads(request.content)
            self.assertEqual(body["input"], ["Cardiac rhythm", "Optical lens"])
            self.assertEqual(body["encoding_format"], "float")
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.5, 0.2]}, {"index": 1, "embedding": [-0.1, 0.9]}]},
            )

        telemetry: dict = {}
        async with mock_transport(ok_handler):
            self.assertEqual(await verify_capability(model, telemetry=telemetry), 2)
        self.assertEqual(calls, 1)
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "embedding_v1")

        bad_cases = [
            ("zero_vector", {"data": [{"index": 0, "embedding": [0.0, 0.0]}, {"index": 1, "embedding": [1.0, 0.0]}]},
             "P5_EMBEDDING_VECTOR_ZERO"),
            ("wrong_count", {"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
             "P5_EMBEDDING_BATCH_COUNT_MISMATCH"),
            ("dimension_mismatch", {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 1, "embedding": [1.0]}]},
             "P5_EMBEDDING_BATCH_DIMENSION_MISMATCH"),
            ("empty_vector", {"data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": []}]},
             "P5_EMBEDDING_BATCH_DIMENSION_MISMATCH"),
        ]
        for label, body, expected_error in bad_cases:
            with self.subTest(case=label):
                async with mock_transport(lambda _r, payload=body: httpx.Response(200, json=payload)):
                    with self.assertRaisesRegex(ModelError, expected_error):
                        await verify_capability(model)

    async def test_reranker_probe_enforces_relevance_ordering_and_adapter_params(self):
        wire_payloads: list[dict] = []

        def ok_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            wire_payloads.append(payload)
            return httpx.Response(
                200,
                json={"results": [{"index": 0, "relevance_score": 0.92}, {"index": 1, "relevance_score": 0.08}]},
            )

        local_ranker = make_model("local", "reranker", "llama_cpp_rerank", "qwen3-reranker-0.6b")
        cloud_ranker = make_model("cloud", "reranker", "siliconflow_rerank", "Qwen/Qwen3-Reranker-0.6B")

        telemetry: dict = {}
        async with mock_transport(ok_handler):
            await verify_capability(local_ranker, telemetry=telemetry)
            await verify_capability(cloud_ranker)

        self.assertNotIn("return_documents", wire_payloads[0])
        self.assertIs(wire_payloads[1]["return_documents"], False)
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "reranker_v1")

        inverted = {"results": [{"index": 0, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.9}]}
        async with mock_transport(lambda _r: httpx.Response(200, json=inverted)):
            with self.assertRaisesRegex(ModelError, "RERANK_PROBE_ORDER_INVALID"):
                await verify_capability(local_ranker)

        tied = {"results": [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.5}]}
        async with mock_transport(lambda _r: httpx.Response(200, json=tied)):
            with self.assertRaisesRegex(ModelError, "RERANK_PROBE_ORDER_INVALID"):
                await verify_capability(local_ranker)


class FeatureProbeSufficiencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_reasoning_probe_arithmetic_evidence_answer_and_no_thought_leak(self):
        wire_payloads: list[dict] = []
        secret_thought = "TOP_SECRET_INTERNAL_CHAIN_OF_THOUGHT_9911"

        def reasoning_ok(request: httpx.Request) -> httpx.Response:
            wire_payloads.append(json.loads(request.content))
            return ok_chat(
                {"content": "8", "reasoning_content": secret_thought},
                usage={"completion_tokens_details": {"reasoning_tokens": 14}, "total_tokens": 30},
            )

        local_chat = make_model("local", "chat", "llama_cpp", "qwen3.5-4b", features={"reasoning": "declared"})
        cloud_chat = make_model("cloud", "chat", "openai_vision", "Qwen/Qwen3-8B", features={"reasoning": "declared"})
        ds_chat = make_model("deepseek", "chat", "deepseek_chat", "deepseek-v4-pro", features={"reasoning": "declared"})

        telemetry: dict = {}
        with self.assertLogs("app.model_probe", level=logging.INFO) as captured_logs:
            async with mock_transport(reasoning_ok):
                await chat.verify_feature(local_chat, "reasoning", request_id=uuid4(), telemetry=telemetry)
                await chat.verify_feature(cloud_chat, "reasoning")
                await chat.verify_feature(ds_chat, "reasoning")

        self.assertEqual(wire_payloads[0]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertIs(wire_payloads[1]["enable_thinking"], True)
        self.assertEqual(wire_payloads[2]["thinking"], {"type": "enabled"})
        self.assertEqual(wire_payloads[0]["max_tokens"], 1024)
        self.assertIn("17", wire_payloads[0]["messages"][0]["content"])
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "reasoning_v2_arithmetic")
        # Internal reasoning text & API key must NEVER appear in observations or logs.
        obs_str = str(chat.invocation_observations()[:3])
        logs_str = "\n".join(captured_logs.output)
        self.assertNotIn(secret_thought, obs_str)
        self.assertNotIn(secret_thought, logs_str)
        self.assertNotIn("fixture-only-secret-token-never-log", logs_str)

        # Correct answer WITHOUT observable reasoning evidence must fail!
        async with mock_transport(lambda _r: ok_chat({"content": "8"})):
            with self.assertRaisesRegex(ModelError, "MODEL_REASONING_PROBE_FAILED"):
                await chat.verify_feature(local_chat, "reasoning")

        # Whitespace-only reasoning_content with zero reasoning_tokens must fail!
        async with mock_transport(
            lambda _r: ok_chat(
                {"content": "8", "reasoning_content": "   \n\t "},
                usage={"completion_tokens_details": {"reasoning_tokens": 0}},
            )
        ):
            with self.assertRaisesRegex(ModelError, "MODEL_REASONING_PROBE_FAILED"):
                await chat.verify_feature(local_chat, "reasoning")

        # Reasoning evidence present, but WRONG final answer ("7") must fail with MODEL_REASONING_ANSWER_MISMATCH!
        async with mock_transport(
            lambda _r: ok_chat(
                {"content": "7", "reasoning_content": "computed incorrectly"},
                usage={"completion_tokens_details": {"reasoning_tokens": 9}},
            )
        ):
            with self.assertRaisesRegex(ModelError, "MODEL_REASONING_ANSWER_MISMATCH"):
                await chat.verify_feature(local_chat, "reasoning")

        # Token exhaustion during thinking must fail with CHAT_OUTPUT_TRUNCATED.
        async with mock_transport(
            lambda _r: ok_chat(
                {"content": "8", "reasoning_content": "long thought"},
                finish="length",
                usage={"completion_tokens_details": {"reasoning_tokens": 500}},
            )
        ):
            with self.assertRaisesRegex(ModelError, "CHAT_OUTPUT_TRUNCATED"):
                await chat.verify_feature(local_chat, "reasoning")

    async def test_tool_calling_full_two_turn_closed_loop_all_adapters_and_negative_cases(self):
        for provider, adapter, api_name, content, thinking_key, thinking_value in (
            ("local", "llama_cpp", "qwen3.5-4b", None, "chat_template_kwargs", {"enable_thinking": False}),
            ("cloud", "openai_vision", "Qwen/Qwen3.8-27B", None, "enable_thinking", False),
            ("deepseek", "deepseek_chat", "deepseek-flash", None, "thinking", {"type": "disabled"}),
            ("dashscope", "openai_vision", "qwen4-35b-a3b", "", "enable_thinking", False),
        ):
            with self.subTest(provider=provider):
                model = make_model(provider, "chat", adapter, api_name,
                                   features={"tool_calling": "declared", "reasoning": "verified"})
                requests_seen: list[dict] = []
                issued_nonces: list[str] = []
                expected_call = {}

                def roundtrip_handler(request: httpx.Request) -> httpx.Response:
                    body = json.loads(request.content)
                    requests_seen.append(body)
                    self.assertFalse(body["stream"])
                    self.assertEqual(body["tool_choice"], "auto")
                    self.assertEqual(body[thinking_key], thinking_value)
                    self.assertEqual(body["max_tokens"], 512)
                    if len(requests_seen) == 1:
                        tool = body["tools"][0]
                        self.assertEqual(tool["type"], "function")
                        self.assertEqual(tool["function"]["name"], "lookup_probe_token")
                        probe_key = tool["function"]["parameters"]["properties"]["probe_key"]["const"]
                        expected_call.update(
                            id="call_probe_1", type="function",
                            function={"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": probe_key})},
                        )
                        wire_call = {**expected_call, "index": 0} if provider != "local" else expected_call
                        return ok_chat({"content": content, "tool_calls": [wire_call]}, finish="tool_calls",
                                       usage={"total_tokens": 15})
                    self.assertEqual(len(requests_seen), 2)
                    assistant_msg, tool_msg = body["messages"][-2:]
                    self.assertEqual(assistant_msg, {"role": "assistant", "content": content,
                                                     "tool_calls": [expected_call]})
                    self.assertEqual(tool_msg["role"], "tool")
                    self.assertEqual(tool_msg["tool_call_id"], expected_call["id"])
                    tool_payload = json.loads(tool_msg["content"])
                    self.assertEqual(tool_payload["probe_key"], json.loads(expected_call["function"]["arguments"])["probe_key"])
                    issued_nonces.append(tool_payload["token"])
                    return ok_chat(
                        {"content": f"The verification token is {tool_payload['token']}."},
                        finish="stop",
                        usage={"total_tokens": 12},
                    )

                req_id = uuid4()
                telemetry: dict = {}
                with self.assertLogs("app.model_probe", level=logging.INFO) as logs:
                    async with mock_transport(roundtrip_handler):
                        await chat.verify_feature(model, "tool_calling", request_id=req_id, telemetry=telemetry)

                self.assertEqual(len(requests_seen), 2)
                tool = ToolDefinition.model_validate(requests_seen[0]["tools"][0]["function"])
                business = chat.build_payload(model, [Message(role="user", content="Use the tool.")],
                                              GenerationOptions(), [tool], tool_choice="required")
                self.assertEqual(business["tool_choice"], "required")
                self.assertEqual(telemetry["request_count"], 2)
                self.assertEqual(telemetry["probe_version"], "tool_calling_v2_roundtrip")
                self.assertEqual(telemetry["tool_choice_mode"], "auto")
                self.assertEqual(telemetry["usage"]["total_tokens"], 27)
                # Confirm both turns are linked by shared request_id and trace_id in _INVOCATIONS.
                recent = chat.invocation_observations()[:2]
                self.assertEqual({entry["binding_key"] for entry in recent}, {"turn_1", "turn_2"})
                self.assertEqual({entry["request_id"] for entry in recent}, {req_id})
                self.assertEqual({entry["trace_id"] for entry in recent}, {f"verify:{req_id}"})
                self.assertEqual(len(logs.output), 2)
                self.assertNotIn("fixture-only-secret-token-never-log", "\n".join(logs.output))
                # Ensure nonce was unpredictable & non-empty.
                self.assertTrue(issued_nonces[0].startswith("tok-"))

        # 2. Turn 1 failure cases (must fail after 1 request only, never proceed to Turn 2).
        model = make_model("local", "chat", "llama_cpp", "qwen3.5-4b", features={"tool_calling": "declared"})

        def make_t1_case(resp_factory):
            calls = 0

            def _handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                body = json.loads(request.content)
                probe_key = body["tools"][0]["function"]["parameters"]["properties"]["probe_key"]["const"]
                return resp_factory(probe_key)

            return _handler, lambda: calls

        turn1_negatives = [
            ("ignored_tools_text", lambda _k: ok_chat({"content": "tok-fake"}, finish="stop"), "MODEL_TOOL_PROBE_FAILED"),
            (
                "wrong_finish_reason",
                lambda k: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": k})}}],
                }, finish="stop"),
                "MODEL_TOOL_PROBE_FAILED",
            ),
            (
                "wrong_tool_name",
                lambda k: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "other_tool", "arguments": json.dumps({"probe_key": k})}}],
                }, finish="tool_calls"),
                "PROVIDER_TOOL_CALL_UNKNOWN",
            ),
            (
                "wrong_probe_key_arg",
                lambda _k: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "lookup_probe_token", "arguments": '{"probe_key":"wrong"}'}}],
                }, finish="tool_calls"),
                "PROVIDER_TOOL_ARGUMENTS_INVALID",
            ),
            (
                "extra_property_rejected",
                lambda k: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function",
                                    "function": {"name": "lookup_probe_token",
                                                 "arguments": json.dumps({"probe_key": k, "extra": 1})}}],
                }, finish="tool_calls"),
                "PROVIDER_TOOL_ARGUMENTS_INVALID",
            ),
            (
                "malformed_json_args",
                lambda _k: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "index": 0,
                                    "function": {"name": "lookup_probe_token", "arguments": "{bad-json"}}],
                }, finish="tool_calls"),
                "PROVIDER_TOOL_ARGUMENTS_INVALID",
            ),
            (
                "duplicate_call_id",
                lambda k: ok_chat({
                    "content": None,
                    "tool_calls": [
                        {"id": "dup", "type": "function",
                         "function": {"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": k})}},
                        {"id": "dup", "type": "function",
                         "function": {"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": k})}},
                    ],
                }, finish="tool_calls"),
                "PROVIDER_TOOL_CALL_DUPLICATE",
            ),
            (
                "multiple_tool_calls_rejected",
                lambda k: ok_chat({
                    "content": None,
                    "tool_calls": [
                        {"id": "c1", "type": "function",
                         "function": {"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": k})}},
                        {"id": "c2", "type": "function",
                         "function": {"name": "lookup_probe_token", "arguments": json.dumps({"probe_key": k})}},
                    ],
                }, finish="tool_calls"),
                "MODEL_TOOL_PROBE_FAILED",
            ),
            (
                "turn1_truncated",
                lambda _k: ok_chat({"content": "partial"}, finish="length"),
                "CHAT_OUTPUT_TRUNCATED",
            ),
            (
                "turn1_http_503_zero_retry",
                lambda _k: httpx.Response(503, text="overloaded"),
                "PROVIDER_HTTP_503",
            ),
        ]
        for label, factory, expected_err in turn1_negatives:
            with self.subTest(turn1_case=label):
                handler, count_fn = make_t1_case(factory)
                async with mock_transport(handler):
                    with self.assertRaisesRegex(ModelError, expected_err):
                        await chat.verify_feature(model, "tool_calling")
                self.assertEqual(count_fn(), 1)

        # 3. Turn 2 failure cases (must stop strictly at 2 requests — NEVER a 3rd request or retry!).
        def make_t2_handler(turn2_factory):
            calls = 0

            def _handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                body = json.loads(request.content)
                probe_key = body["tools"][0]["function"]["parameters"]["properties"]["probe_key"]["const"]
                if calls == 1:
                    return ok_chat({
                        "content": None,
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "lookup_probe_token",
                                                     "arguments": json.dumps({"probe_key": probe_key})}}],
                    }, finish="tool_calls")
                return turn2_factory(probe_key, body)

            return _handler, lambda: calls

        turn2_negatives = [
            (
                "wrong_nonce_ignored_tool_result",
                lambda _k, _b: ok_chat({"content": "tok-00000000"}, finish="stop"),
                "MODEL_TOOL_ROUNDTRIP_FAILED",
            ),
            (
                "turn2_infinite_tool_loop_blocked_at_2_requests",
                lambda k, _b: ok_chat({
                    "content": None,
                    "tool_calls": [{"id": "c2", "type": "function",
                                    "function": {"name": "lookup_probe_token",
                                                 "arguments": json.dumps({"probe_key": k})}}],
                }, finish="tool_calls"),
                "MODEL_TOOL_ROUNDTRIP_FAILED",
            ),
            (
                "turn2_truncated",
                lambda _k, _b: ok_chat({"content": "tok-"}, finish="length"),
                "CHAT_OUTPUT_TRUNCATED",
            ),
            (
                "turn2_empty_content",
                lambda _k, _b: ok_chat({"content": "  "}, finish="stop"),
                "CHAT_OUTPUT_EMPTY",
            ),
            (
                "turn2_http_503_zero_retry",
                lambda _k, _b: httpx.Response(503, text="backend error"),
                "PROVIDER_HTTP_503",
            ),
        ]
        for label, factory, expected_err in turn2_negatives:
            with self.subTest(turn2_case=label):
                handler, count_fn = make_t2_handler(factory)
                async with mock_transport(handler):
                    with self.assertRaisesRegex(ModelError, expected_err):
                        await chat.verify_feature(model, "tool_calling")
                self.assertEqual(count_fn(), 2)

    async def test_deepseek_tool_calling_ephemeral_reasoning_replay_without_persistence(self):
        # Even if a DeepSeek model does not allow disabling thinking (no "thinking" in generation_parameters),
        # or if it emits reasoning_content on Turn 1, Turn 2 replays it ephemerally without persisting/logging it.
        ephemeral_thought = "EPHEMERAL_DS_TOOL_THOUGHT_7788"
        ds_model = make_model("deepseek", "chat", "deepseek_chat", "deepseek-v4-pro", features={"tool_calling": "declared"})
        requests_seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            requests_seen.append(body)
            if len(requests_seen) == 1:
                probe_key = body["tools"][0]["function"]["parameters"]["properties"]["probe_key"]["const"]
                return ok_chat(
                    {
                        "content": None,
                        "reasoning_content": ephemeral_thought,
                        "tool_calls": [{
                            "id": "ds_c1", "type": "function",
                            "function": {"name": "lookup_probe_token",
                                         "arguments": json.dumps({"probe_key": probe_key})},
                        }],
                    },
                    finish="tool_calls",
                )
            self.assertEqual(body["messages"][1]["reasoning_content"], ephemeral_thought)
            token = json.loads(body["messages"][2]["content"])["token"]
            return ok_chat({"content": token}, finish="stop")

        with self.assertLogs("app.model_probe", level=logging.INFO) as logs:
            async with mock_transport(handler):
                await chat.verify_feature(ds_model, "tool_calling")
        self.assertEqual(len(requests_seen), 2)
        self.assertNotIn(ephemeral_thought, str(chat.invocation_observations()[:2]))
        self.assertNotIn(ephemeral_thought, "\n".join(logs.output))

    async def test_json_object_probe_positive_and_negative_cases(self):
        model = make_model("local", "chat", "llama_cpp", "qwen3.5-4b", features={"json_object": "declared"})

        def ok_json(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            return ok_chat({"content": '{"value": 7}'})

        telemetry: dict = {}
        async with mock_transport(ok_json):
            await chat.verify_feature(model, "json_object", telemetry=telemetry)
        self.assertEqual(telemetry["request_count"], 1)

        negative_cases = [
            ("plain_text", ok_chat({"content": "The value is 7"}), "CHAT_JSON_OUTPUT_INVALID"),
            ("json_array", ok_chat({"content": "[7]"}), "CHAT_JSON_OUTPUT_INVALID"),
            ("wrong_value", ok_chat({"content": '{"value": 8}'}), "MODEL_JSON_PROBE_FAILED"),
            ("missing_key", ok_chat({"content": '{"other": 7}'}), "MODEL_JSON_PROBE_FAILED"),
            ("truncated_length", ok_chat({"content": '{"value": 7'}, finish="length"), "CHAT_OUTPUT_TRUNCATED"),
        ]
        for label, response, expected_error in negative_cases:
            with self.subTest(case=label):
                async with mock_transport(lambda _r, resp=response: resp):
                    with self.assertRaisesRegex(ModelError, expected_error):
                        await chat.verify_feature(model, "json_object")

    async def test_json_schema_cannot_be_natively_probed(self):
        for provider, adapter, api_name in (
            ("local", "llama_cpp", "qwen3.5-4b"),
            ("cloud", "openai_vision", "Qwen/Qwen3-8B"),
            ("deepseek", "deepseek_chat", "deepseek-v4-pro"),
        ):
            model = make_model(provider, "chat", adapter, api_name, features={"json_schema": "declared"})
            self.assertFalse(chat.feature_probe_supported("chat", adapter, model.metadata, "json_schema"))
            with self.assertRaisesRegex(ModelError, "MODEL_FEATURE_PROBE_UNSUPPORTED"):
                await chat.verify_feature(model, "json_schema")

    async def test_streaming_probe_adapter_stream_options_multi_chunk_and_negatives(self):
        wire_payloads: list[dict] = []

        def sse_multi_chunk(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            wire_payloads.append(body)
            self.assertIs(body["stream"], True)
            # Notice NO usage event is required for streaming to succeed!
            events = (
                'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"gamma delta "}}]}\n\n'
                'data: {"id":"s1","choices":[{"index":0,"delta":{"content":"epsilon"},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"Content-Type": "Text/Event-Stream; charset=utf-8"}, text=events)

        local_m = make_model("local", "chat", "llama_cpp", "qwen3.5-4b", features={"streaming": "declared"})
        cloud_m = make_model("cloud", "chat", "openai_vision", "Qwen/Qwen3-8B", features={"streaming": "declared"})
        ds_m = make_model("deepseek", "chat", "deepseek_chat", "deepseek-v4-pro", features={"streaming": "declared"})

        telemetry: dict = {}
        async with mock_transport(sse_multi_chunk):
            await chat.verify_feature(local_m, "streaming", telemetry=telemetry)
            await chat.verify_feature(cloud_m, "streaming")
            await chat.verify_feature(ds_m, "streaming")

        # llama_cpp omits stream_options; openai_vision & deepseek_chat include it!
        self.assertNotIn("stream_options", wire_payloads[0])
        self.assertEqual(wire_payloads[1]["stream_options"], {"include_usage": True})
        self.assertEqual(wire_payloads[2]["stream_options"], {"include_usage": True})
        self.assertEqual(telemetry["request_count"], 1)
        self.assertEqual(telemetry["probe_version"], "streaming_v2_incremental")
        self.assertEqual(telemetry["incremental_chunks"], 3)
        # Streaming call also increments registry_observations().
        self.assertTrue(any(item["model"] == "qwen3.5-4b" and item["verify_requests"] >= 1
                            for item in registry_observations()))

        negative_cases = [
            (
                "single_chunk_insufficient_incremental_evidence",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text='data: {"choices":[{"index":0,"delta":{"content":"alpha beta gamma delta epsilon"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                ),
                "MODEL_STREAMING_SINGLE_CHUNK_INSUFFICIENT",
            ),
            (
                "plain_json_response_rejected",
                httpx.Response(200, json={"choices": [{"message": {"content": "alpha beta gamma delta epsilon"}, "finish_reason": "stop"}]}),
                "CHAT_STREAM_CONTENT_TYPE_INVALID",
            ),
            (
                "missing_done_sentinel",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=(
                        'data: {"choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                        'data: {"choices":[{"index":0,"delta":{"content":"gamma delta epsilon"},"finish_reason":"stop"}]}\n\n'
                    ),
                ),
                "CHAT_STREAM_INCOMPLETE",
            ),
            (
                "missing_finish_reason",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=(
                        'data: {"choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                        'data: {"choices":[{"index":0,"delta":{"content":"gamma delta epsilon"}}]}\n\n'
                        "data: [DONE]\n\n"
                    ),
                ),
                "CHAT_STREAM_INCOMPLETE",
            ),
            (
                "inline_provider_error",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text='data: {"error":{"message":"stream broken"}}\n\ndata: [DONE]\n\n',
                ),
                "CHAT_STREAM_PROVIDER_ERROR",
            ),
            (
                "missing_expected_words",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=(
                        'data: {"choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                        'data: {"choices":[{"index":0,"delta":{"content":"only two"},"finish_reason":"stop"}]}\n\n'
                        "data: [DONE]\n\n"
                    ),
                ),
                "MODEL_STREAMING_PROBE_FAILED",
            ),
            (
                "truncated_stream",
                httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    text=(
                        'data: {"choices":[{"index":0,"delta":{"content":"alpha beta "}}]}\n\n'
                        'data: {"choices":[{"index":0,"delta":{"content":"gamma"},"finish_reason":"length"}]}\n\n'
                        "data: [DONE]\n\n"
                    ),
                ),
                "CHAT_OUTPUT_TRUNCATED",
            ),
            (
                "http_503_no_retry",
                httpx.Response(503, text="service unavailable"),
                "PROVIDER_HTTP_503",
            ),
        ]
        for label, response, expected_error in negative_cases:
            with self.subTest(case=label):
                calls = 0

                def counted(_req, resp=response):
                    nonlocal calls
                    calls += 1
                    return resp

                async with mock_transport(counted):
                    with self.assertRaisesRegex(ModelError, expected_error):
                        await chat.verify_feature(local_m, "streaming")
                self.assertEqual(calls, 1)

    def test_selective_probe_version_stale_invalidation_only_affects_upgraded_features(self):
        # Legacy model verified before F4.4 (no feature_verification entries yet, legacy_current=True):
        # tool_calling, reasoning, streaming must become declared (stale) because probe_version bumped,
        # while json_object stays verified.
        legacy_model = make_model(
            "local", "chat", "llama_cpp", "qwen3.5-4b",
            features={
                "tool_calling": "verified",
                "reasoning": "verified",
                "streaming": "verified",
                "json_object": "verified",
            },
        )
        states = chat.feature_states(legacy_model, legacy_current=True)
        self.assertEqual(states["tool_calling"], "declared")
        self.assertEqual(states["reasoning"], "declared")
        self.assertEqual(states["streaming"], "declared")
        self.assertEqual(states["json_object"], "verified")

        # Adding 'reasoning' declaration must NOT change json_object's verification digest.
        base_m = make_model("local", "chat", "llama_cpp", "qwen3.5-4b", features={"json_object": "verified"})
        with_reasoning = make_model(
            "local", "chat", "llama_cpp", "qwen3.5-4b",
            features={"json_object": "verified", "reasoning": "declared"},
        )
        self.assertEqual(
            chat.feature_verification_digest(base_m, "json_object"),
            chat.feature_verification_digest(with_reasoning, "json_object"),
        )

        # Non-thinking DeepSeek model without "thinking" in generation_parameters does not error on temperature.
        non_thinking_ds = make_model(
            "deepseek", "chat", "deepseek_chat", "deepseek-plain",
            features={"reasoning": "unsupported"},
            generation_parameters=["max_tokens", "temperature"],
        )
        payload = chat.build_payload(
            non_thinking_ds, [Message(role="user", content="hi")], GenerationOptions(temperature=0.2)
        )
        self.assertEqual(payload["temperature"], 0.2)
        self.assertNotIn("thinking", payload)


if __name__ == "__main__":
    unittest.main()
