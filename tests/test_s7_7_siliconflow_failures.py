"""S7.7 provider failure matrix. All wire responses use MockTransport."""
import httpx
import pytest

from app.services.embedding_real_contract import MODEL
TEST_DIMENSION = 1024
from app.services.siliconflow_embedding import (
    EmbeddingProviderError,
    embed_once,
)


def success():
    return {
        "model": MODEL,
        "data": [
            {
                "index": 0,
                "embedding": [0.25] * TEST_DIMENSION,
            }
        ],
        "usage": {"prompt_tokens": 2, "total_tokens": 2},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "code"),
    [
        (httpx.Response(429, json={"error": "ignored"}), "rate_limited"),
        (
            httpx.Response(500, json={"error": "ignored"}),
            "provider_internal_error",
        ),
    ],
)
async def test_429_and_500_are_terminal_single_requests(reply, code):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return reply

    with pytest.raises(EmbeddingProviderError) as caught:
        await embed_once(
            ["one"],
            api_key="synthetic-secret",
            dimension=TEST_DIMENSION,
            transport=httpx.MockTransport(handler),
        )
    assert caught.value.code == code
    assert caught.value.status == reply.status_code
    assert calls == 1


@pytest.mark.asyncio
async def test_read_timeout_is_terminal_single_request():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    with pytest.raises(EmbeddingProviderError) as caught:
        await embed_once(
            ["one"],
            api_key="synthetic-secret",
            dimension=TEST_DIMENSION,
            transport=httpx.MockTransport(handler),
        )
    assert caught.value.code == "timeout"
    assert caught.value.request_attempted is True
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "code"),
    [
        (
            {
                "model": MODEL,
                "data": [{"index": 0, "embedding": [0.1] * 768}],
            },
            "invalid_vector",
        ),
        (
            {
                "model": MODEL,
                "data": [
                    {"index": 0, "embedding": [0.1] * TEST_DIMENSION},
                    {"index": 1, "embedding": [0.2] * TEST_DIMENSION},
                ],
            },
            "vector_count_mismatch",
        ),
    ],
)
async def test_dimension_and_count_mismatch_are_terminal(body, code):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=body)

    with pytest.raises(EmbeddingProviderError) as caught:
        await embed_once(
            ["one"],
            api_key="synthetic-secret",
            dimension=TEST_DIMENSION,
            transport=httpx.MockTransport(handler),
        )
    assert caught.value.code == code
    assert calls == 1
