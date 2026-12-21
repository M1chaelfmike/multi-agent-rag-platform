"""Directed S7.3-C tests for the real Tokenizer and Token Window strategy."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import socket
from uuid import uuid4

import pytest
from tokenizers import Tokenizer

from app.services.chunking.build_identity import (
    BuildIdentity,
    build_request_signature,
)
from app.services.chunking import (
    CdpNativeStrategy,
    ChunkingStrategyRegistry,
    EncodedToken,
    MarkdownInput,
    OfflineTokenizerResourceError,
    QWEN3_EMBEDDING_0_6B,
    RecursiveTextStrategy,
    StrategyConfigError,
    StrategyUnavailableError,
    TOKEN_WINDOW_IMPLEMENTATION_REV,
    TokenWindowStrategy,
    load_offline_tokenizer,
    sha256_bytes,
)
from app.services.chunking.tokenizer import DEFAULT_TOKENIZER_ASSET_ROOT


def _config(token_size: int = 8, token_overlap: int = 0) -> dict[str, object]:
    token = QWEN3_EMBEDDING_0_6B
    return {
        "tokenizer_id": token.tokenizer_id,
        "tokenizer_revision": token.tokenizer_rev,
        "token_size": token_size,
        "token_overlap": token_overlap,
    }


@pytest.fixture(scope="module")
def real_adapter():
    return load_offline_tokenizer()


@pytest.fixture(scope="module")
def real_strategy(real_adapter):
    return TokenWindowStrategy(adapter=real_adapter)


class TestT1OfflineLoading:
    def test_packaged_resource_loads_and_encodes_with_network_socket_blocked(
        self, monkeypatch
    ) -> None:
        def deny_network(*args, **kwargs):
            raise AssertionError("network access is forbidden")

        monkeypatch.setattr(socket, "socket", deny_network)
        adapter = load_offline_tokenizer()
        tokens = adapter.encode("离线中文 😀")
        assert tokens
        assert all(isinstance(token.token_id, int) for token in tokens)

    def test_explicit_and_environment_asset_roots_load_same_verified_file(
        self, tmp_path, monkeypatch
    ) -> None:
        token = QWEN3_EMBEDDING_0_6B
        source = DEFAULT_TOKENIZER_ASSET_ROOT / token.asset_subdir / token.asset_filename
        target = tmp_path / token.asset_subdir / token.asset_filename
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)

        explicit = load_offline_tokenizer(asset_root=tmp_path)
        monkeypatch.setenv("CDP_TOKENIZER_ASSET_DIR", str(tmp_path))
        from_environment = load_offline_tokenizer()
        assert explicit.identity == from_environment.identity

    def test_missing_resource_is_rejected(self, tmp_path) -> None:
        with pytest.raises(OfflineTokenizerResourceError, match="missing"):
            load_offline_tokenizer(asset_root=tmp_path)

    def test_sha256_mismatch_is_rejected(self, tmp_path) -> None:
        token = QWEN3_EMBEDDING_0_6B
        target = tmp_path / token.asset_subdir / token.asset_filename
        target.parent.mkdir(parents=True)
        target.write_bytes(b"not the verified tokenizer")
        with pytest.raises(OfflineTokenizerResourceError, match="SHA-256 mismatch"):
            load_offline_tokenizer(asset_root=tmp_path)


class TestT2TokenAccuracy:
    def test_real_ids_and_counts_match_the_offline_tokenizer_backend(
        self, real_adapter
    ) -> None:
        text = "甲😀e\u0301，全角标点。\n\t😀"
        path = (
            DEFAULT_TOKENIZER_ASSET_ROOT
            / QWEN3_EMBEDDING_0_6B.asset_subdir
            / QWEN3_EMBEDDING_0_6B.asset_filename
        )
        encoding = Tokenizer.from_file(str(path)).encode(
            text, add_special_tokens=False
        )
        tokens = real_adapter.encode(text)
        assert [token.token_id for token in tokens] == encoding.ids
        assert len(tokens) == len(encoding.ids)

    def test_identity_has_all_six_fields(self, real_adapter) -> None:
        identity = real_adapter.identity.metadata()
        token = QWEN3_EMBEDDING_0_6B
        assert identity == {
            "tokenizer_id": token.tokenizer_id,
            "model_id": token.model_id,
            "tokenizer_revision": token.tokenizer_rev,
            "tokenizer_asset_sha256": token.asset_sha256,
            "tokenizer_library": token.library,
            "tokenizer_library_version": token.library_version,
        }

    def test_original_unicode_offsets_do_not_split_an_nfc_cluster(
        self, real_adapter
    ) -> None:
        text = "甲😀 e\u0301，中🙂"
        combining_start = text.index("e\u0301")
        tokens = real_adapter.encode(text)
        previous_start = 0
        previous_end = 0
        for token in tokens:
            assert previous_start <= token.start < token.end <= len(text)
            assert previous_end <= token.end
            assert text[token.start : token.end].encode("utf-8")
            assert token.start != combining_start + 1
            assert token.end != combining_start + 1
            previous_start = token.start
            previous_end = token.end
        assert tokens[0].start == 0
        assert tokens[-1].end == len(text)


class TestT3WindowBehavior:
    @pytest.mark.parametrize(("size", "overlap"), [(6, 0), (6, 2), (10, 9)])
    def test_window_starts_counts_and_token_overlap(
        self, real_strategy, real_adapter, size, overlap
    ) -> None:
        markdown = "Token window keeps 😀 中 English.\n" * 4
        token_count = len(real_adapter.encode(markdown))
        chunks = real_strategy.chunk(markdown, _config(size, overlap))
        starts = []
        start = 0
        while True:
            end = min(start + size, token_count)
            starts.append((start, end))
            if end == token_count:
                break
            start += size - overlap

        assert [
            (chunk.metadata["token_start"], chunk.metadata["token_end"])
            for chunk in chunks
        ] == starts
        for chunk in chunks:
            assert chunk.metadata["token_count"] == chunk.metadata["token_end"] - chunk.metadata["token_start"]
            assert chunk.metadata["token_size"] == size
            assert chunk.metadata["token_overlap"] == overlap
        if overlap == 0:
            assert "".join(chunk.text for chunk in chunks) == markdown
        else:
            for left, right in zip(chunks, chunks[1:]):
                overlap_start = right.span["start"]
                overlap_end = left.span["end"]
                shared = markdown[overlap_start:overlap_end]
                assert shared
                assert left.text.endswith(shared)
                assert right.text.startswith(shared)

    def test_empty_and_short_inputs_are_defined(self, real_strategy, real_adapter) -> None:
        assert real_strategy.chunk("", _config()) == ()

        markdown = "  😀短文本，保留空白。\n"
        token_count = len(real_adapter.encode(markdown))
        chunks = real_strategy.chunk(
            markdown, _config(token_size=token_count + 5, token_overlap=0)
        )
        assert len(chunks) == 1
        assert chunks[0].text == markdown
        assert chunks[0].span["start"] == 0
        assert chunks[0].span["end"] == len(markdown)
        assert chunks[0].metadata["token_start"] == 0
        assert chunks[0].metadata["token_end"] == token_count


class TestT4SourceMapping:
    def test_chunks_are_exact_source_slices_with_sha_and_markdown_lines(
        self, real_strategy
    ) -> None:
        markdown = (
            " \t# 标题😀\r\n\r\n"
            "| 列 | 值 |\n| --- | --- |\n| 全角，。 | `代码` |\n\n"
            "```python\nprint('é e\u0301')\n```\n  "
        )
        chunks = real_strategy.chunk(markdown, _config(7, 0))
        for chunk in chunks:
            start, end = chunk.span["start"], chunk.span["end"]
            assert isinstance(start, int) and isinstance(end, int)
            assert chunk.text == markdown[start:end]
            assert chunk.sha == sha256_bytes(chunk.text)
            assert chunk.span["start_line"] == _line_number(markdown, start)
            assert chunk.span["end_line"] == _line_number(markdown, end - 1)
            assert chunk.metadata["tokenizer_id"] == QWEN3_EMBEDDING_0_6B.tokenizer_id
            assert (
                chunk.metadata["tokenizer_revision"]
                == QWEN3_EMBEDDING_0_6B.tokenizer_rev
            )
        assert chunks[0].span["start"] == 0
        assert chunks[-1].span["end"] == len(markdown)
        covered = [False] * len(markdown)
        for left, right in zip(chunks, chunks[1:]):
            assert left.span["end"] <= right.span["end"]
            assert right.span["start"] <= left.span["end"]
        for chunk in chunks:
            covered[chunk.span["start"] : chunk.span["end"]] = [True] * (
                chunk.span["end"] - chunk.span["start"]
            )
        assert all(covered)

    def test_unencoded_non_whitespace_gaps_are_owned_deterministically(
        self, real_adapter
    ) -> None:
        class TestOnlyGapTokenizer:
            identity = real_adapter.identity

            def encode(self, text: str):
                return (
                    EncodedToken(1, text.index("A"), text.index("A") + 1),
                    EncodedToken(2, text.index("B"), text.index("B") + 1),
                )

        markdown = "  A \tB  "
        strategy = TokenWindowStrategy(adapter=TestOnlyGapTokenizer())
        chunks = strategy.chunk(markdown, _config(token_size=1, token_overlap=0))
        assert [chunk.text for chunk in chunks] == ["  A \t", "B  "]
        assert "".join(chunk.text for chunk in chunks) == markdown
        assert all(chunk.text == markdown[chunk.span["start"] : chunk.span["end"]] for chunk in chunks)


class TestT5Registry:
    def test_default_registry_enables_verified_tokenizer_and_preserves_other_strategies(
        self,
    ) -> None:
        registry = ChunkingStrategyRegistry(
            (CdpNativeStrategy(), RecursiveTextStrategy(), TokenWindowStrategy())
        )
        infos = {item.strategy_id: item for item in registry.list_strategies()}
        assert infos["token_window"].available is True
        assert infos["token_window"].unavailable_reason is None
        markdown = "# 标题\n\n正文 😀\n"
        assert registry.chunk("cdp_native", markdown) == CdpNativeStrategy().chunk(
            markdown
        )
        assert registry.chunk("recursive", markdown) == RecursiveTextStrategy().chunk(
            markdown
        )
        assert registry.chunk("token_window", markdown, _config(4, 1))

    @pytest.mark.parametrize("damage", ["missing", "sha"])
    def test_registry_marks_token_window_unavailable_without_verified_resource(
        self, tmp_path, damage
    ) -> None:
        if damage == "sha":
            token = QWEN3_EMBEDDING_0_6B
            target = tmp_path / token.asset_subdir / token.asset_filename
            target.parent.mkdir(parents=True)
            target.write_bytes(b"changed")
        strategy = TokenWindowStrategy(asset_root=str(tmp_path))
        registry = ChunkingStrategyRegistry(
            (CdpNativeStrategy(), RecursiveTextStrategy(), strategy)
        )
        info = registry.info("token_window")
        assert info.available is False
        assert info.unavailable_reason
        with pytest.raises(StrategyUnavailableError):
            registry.chunk("token_window", "text", _config())

    @pytest.mark.parametrize(
        "override",
        [
            {"tokenizer_id": ""},
            {"tokenizer_id": "other/tokenizer"},
            {"tokenizer_revision": "0" * 40},
            {"token_size": True},
            {"token_size": 0},
            {"token_overlap": -1},
            {"token_size": 6, "token_overlap": 6},
        ],
    )
    def test_invalid_configuration_is_rejected(self, real_strategy, override) -> None:
        config = _config()
        config.update(override)
        with pytest.raises(StrategyConfigError):
            real_strategy.normalize_config(config)

    def test_tokenizer_choice_is_required(self, real_strategy) -> None:
        with pytest.raises(StrategyConfigError, match="tokenizer_id"):
            real_strategy.normalize_config({"token_size": 8, "token_overlap": 0})


class TestT6BuildIdentity:
    def test_tokenizer_identity_and_strategy_revision_change_build_identity(
        self, real_strategy
    ) -> None:
        markdown = "身份测试 😀"
        source = MarkdownInput(uuid4(), uuid4(), markdown, sha256_bytes(markdown))
        base_params = real_strategy.normalize_config(_config(8, 2))
        base = BuildIdentity(
            source, "token_window", real_strategy.strategy_rev, base_params,
            real_strategy.implementation_rev,
        )
        revision = real_strategy.strategy_rev
        token = QWEN3_EMBEDDING_0_6B
        assert TOKEN_WINDOW_IMPLEMENTATION_REV in revision
        assert token.tokenizer_rev in revision
        assert token.asset_sha256 in revision
        assert f"{token.library}-{token.library_version}" in revision

        variants = [
            {**base_params, "tokenizer_id": "other/tokenizer"},
            {**base_params, "tokenizer_revision": "0" * 40},
            {**base_params, "token_size": 9},
            {**base_params, "token_overlap": 1},
        ]
        for params in variants:
            candidate = BuildIdentity(
                source, "token_window", real_strategy.strategy_rev, params,
                real_strategy.implementation_rev,
            )
            assert candidate.params_hash != base.params_hash
            assert candidate.spec != base.spec

        changed_implementation = BuildIdentity(
            source,
            "token_window",
            real_strategy.strategy_rev,
            base_params,
            f"{real_strategy.implementation_rev}+next",
        )
        assert changed_implementation.spec != base.spec

    def test_force_rebuild_remains_part_of_request_identity(
        self, real_strategy
    ) -> None:
        doc_id, markdown_id = uuid4(), uuid4()
        params = real_strategy.normalize_config(_config())
        normal = build_request_signature(
            doc_id,
            markdown_id,
            "token_window",
            real_strategy.strategy_rev,
            params,
            False,
        )
        repeated = build_request_signature(
            doc_id,
            markdown_id,
            "token_window",
            real_strategy.strategy_rev,
            params,
            False,
        )
        forced = build_request_signature(
            doc_id,
            markdown_id,
            "token_window",
            real_strategy.strategy_rev,
            params,
            True,
        )
        assert normal == repeated
        assert forced != normal


def _line_number(markdown: str, position: int) -> int:
    prefix = markdown[:position]
    breaks = prefix.count("\r\n") + prefix.count("\n") - prefix.count("\r\n")
    breaks += prefix.count("\r") - prefix.count("\r\n")
    if prefix.endswith("\r") and markdown[position : position + 1] == "\n":
        breaks -= 1
    return breaks + 1
