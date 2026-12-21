"""Pure unit tests for S7.3-A chunking core; no database or tokenizer downloads."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import unittest
from uuid import uuid4

from app.services.chunk_processor import CHUNKER_VERSION, ChunkConfig, chunk_markdown
from app.services.chunking import (
    CdpNativeStrategy,
    ChunkingStrategyRegistry,
    EncodedToken,
    MarkdownInput,
    MarkdownInputAdapter,
    QWEN3_EMBEDDING_0_6B,
    RecursiveTextStrategy,
    StrategyConfigError,
    StrategyUnavailableError,
    TokenizerAdapter,
    TokenizerIdentity,
    build_default_registry,
    sha256_bytes,
)


class NativeStrategyTests(unittest.TestCase):
    def test_adapter_preserves_existing_native_chunks(self) -> None:
        markdown = (
            "# Study\n\nA short paragraph.\n\n"
            "| Name | Value |\n| --- | --- |\n| A | 1 |\n\n"
            "```python\nprint('kept')\n```\n\n"
            "# Conclusions\n\nUnicode 文本与 😀。"
        )
        config = {
            "max_chars": 500,
            "min_chars": 50,
            "version": CHUNKER_VERSION,
        }
        expected = chunk_markdown(
            markdown,
            ChunkConfig(
                max_chars=500,
                min_chars=50,
                version=CHUNKER_VERSION,
            ),
        )
        actual = CdpNativeStrategy().chunk(markdown, config)

        self.assertEqual([item.text for item in actual], [item.text for item in expected])
        self.assertEqual(
            [tuple(item.metadata["heading_path"]) for item in actual],
            [item.heading_path for item in expected],
        )
        self.assertEqual(
            [tuple(item.metadata["block_kinds"]) for item in actual],
            [item.block_kinds for item in expected],
        )
        self.assertEqual([item.seq for item in actual], list(range(len(actual))))
        for item in actual:
            self.assertEqual(item.sha, hashlib.sha256(item.text.encode("utf-8")).digest())
            self.assertEqual(item.metadata["text_mode"], "native_normalized")
            self.assertEqual(item.span["unit"], "unicode_codepoint")
            self.assertGreaterEqual(item.span["start"], 0)
            self.assertLessEqual(item.span["end"], len(markdown))
            line_starts = [0]
            line_starts.extend(
                position + 1
                for position, char in enumerate(markdown)
                if char == "\n"
            )
            self.assertEqual(
                item.span["start"],
                line_starts[item.span["start_line"] - 1],
            )
            if item.span["end_line"] < len(line_starts):
                expected_end = line_starts[item.span["end_line"]] - 1
                if expected_end > item.span["start"] and markdown[expected_end - 1] == "\r":
                    expected_end -= 1
            else:
                expected_end = len(markdown)
            self.assertEqual(item.span["end"], expected_end)

    def test_native_config_validation_is_explicit(self) -> None:
        strategy = CdpNativeStrategy()
        self.assertEqual(
            strategy.normalize_config({}),
            {
                "max_chars": 1600,
                "min_chars": 300,
                "version": CHUNKER_VERSION,
            },
        )
        with self.assertRaisesRegex(StrategyConfigError, "Unsupported"):
            strategy.normalize_config({"unknown": 1})
        with self.assertRaisesRegex(StrategyConfigError, "integer"):
            strategy.normalize_config({"max_chars": "1600"})


class RecursiveStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.strategy = RecursiveTextStrategy()

    def assert_ordered_and_traceable(
        self, markdown: str, chunks: tuple
    ) -> None:
        self.assertEqual([chunk.seq for chunk in chunks], list(range(len(chunks))))
        for chunk in chunks:
            self.assertEqual(
                chunk.text,
                markdown[chunk.span["start"] : chunk.span["end"]],
            )
            self.assertEqual(chunk.sha, sha256_bytes(chunk.text))
            self.assertEqual(chunk.metadata["strategy_id"], "recursive")
            self.assertEqual(chunk.metadata["text_mode"], "source_exact")
            self.assertEqual(chunk.span["unit"], "unicode_codepoint")
            if chunk.seq:
                self.assertGreater(
                    chunk.span["start"],
                    chunks[chunk.seq - 1].span["start"],
                )

    def test_markdown_headings_are_preferred_and_paths_are_preserved(self) -> None:
        markdown = (
            "# Main\n\n"
            + ("alpha " * 8)
            + "\n\n## Child\n\n"
            + ("beta " * 8)
            + "\n\n# Other\n\n"
            + ("gamma " * 8)
        )
        chunks = self.strategy.chunk(markdown, {"chunk_size": 48, "overlap": 0})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertEqual("".join(chunk.text for chunk in chunks), markdown)
        self.assertTrue(any(item.metadata["boundary"] == "heading" for item in chunks))
        self.assertIn(["Main"], [item.metadata["heading_path"] for item in chunks])
        self.assertIn(
            ["Main", "Child"],
            [item.metadata["heading_path"] for item in chunks],
        )

    def test_paragraph_boundary_is_used_before_character_fallback(self) -> None:
        markdown = ("甲" * 29) + "\n\n" + ("乙" * 29)
        chunks = self.strategy.chunk(markdown, {"chunk_size": 40, "overlap": 0})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertEqual("".join(chunk.text for chunk in chunks), markdown)
        self.assertEqual(chunks[0].span["end"], 31)
        self.assertEqual(chunks[0].metadata["boundary"], "paragraph")

    def test_recursive_boundary_fallbacks_are_line_space_and_character(self) -> None:
        line_source = "alpha\nbeta\ngamma"
        line_chunks = self.strategy.chunk(
            line_source, {"chunk_size": 8, "overlap": 0}
        )
        self.assertEqual("".join(chunk.text for chunk in line_chunks), line_source)
        self.assertEqual(line_chunks[0].metadata["boundary"], "line")

        space_source = "alpha beta gamma"
        space_chunks = self.strategy.chunk(
            space_source, {"chunk_size": 8, "overlap": 0}
        )
        self.assertEqual("".join(chunk.text for chunk in space_chunks), space_source)
        self.assertEqual(space_chunks[0].metadata["boundary"], "space")

        character_source = "abcdefghijklmnop"
        character_chunks = self.strategy.chunk(
            character_source, {"chunk_size": 5, "overlap": 0}
        )
        self.assertEqual(
            "".join(chunk.text for chunk in character_chunks),
            character_source,
        )
        self.assertEqual(
            character_chunks[0].metadata["boundary"],
            "character",
        )

    def test_code_and_tables_are_kept_whole_when_they_fit(self) -> None:
        code = "```python\n# not a heading\nprint('kept as one block')\n```"
        table = "| key | value |\n| --- | --- |\n| one | 一二 |\n| two | 😀 |"
        markdown = "Preface\n\n" + code + "\n\nBetween\n\n" + table + "\n\nEnd"
        chunks = self.strategy.chunk(markdown, {"chunk_size": 90, "overlap": 0})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertEqual("".join(chunk.text for chunk in chunks), markdown)
        self.assertTrue(any(code in chunk.text for chunk in chunks))
        self.assertTrue(any(table in chunk.text for chunk in chunks))
        self.assertTrue(
            any("code_block" in chunk.metadata["block_kinds"] for chunk in chunks)
        )
        self.assertTrue(any("table" in chunk.metadata["block_kinds"] for chunk in chunks))
        self.assertFalse(
            any(
                chunk.metadata["heading_path"] == ["not a heading"]
                for chunk in chunks
            )
        )

    def test_setext_headings_and_one_column_tables_are_recognized(self) -> None:
        markdown = (
            "Readable Title\n==============\n\nParagraph.\n\n"
            "Section\n-------\n\n| value |\n| --- |\n| 一 |\n"
        )
        chunks = self.strategy.chunk(markdown, {"chunk_size": 45, "overlap": 0})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertEqual("".join(chunk.text for chunk in chunks), markdown)
        self.assertIn(["Readable Title"], [
            chunk.metadata["heading_path"] for chunk in chunks
        ])
        self.assertIn(["Readable Title", "Section"], [
            chunk.metadata["heading_path"] for chunk in chunks
        ])
        self.assertTrue(any("table" in chunk.metadata["block_kinds"] for chunk in chunks))

    def test_oversized_code_and_table_split_without_text_loss(self) -> None:
        code = "```text\n" + "\n".join(f"code line {index} value" for index in range(12)) + "\n```"
        table = (
            "| key | value |\n| --- | --- |\n"
            + "\n".join(f"| row {index} | value {index} |" for index in range(12))
        )
        markdown = code + "\n\n中间段落\n\n" + table
        chunks = self.strategy.chunk(markdown, {"chunk_size": 18, "overlap": 0})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertEqual("".join(chunk.text for chunk in chunks), markdown)
        self.assertTrue(all(len(chunk.text) <= 18 for chunk in chunks))
        self.assertTrue(any("code_block" in chunk.metadata["block_kinds"] for chunk in chunks))
        self.assertTrue(any("table" in chunk.metadata["block_kinds"] for chunk in chunks))

    def test_unicode_long_text_overlap_and_character_offsets(self) -> None:
        markdown = "汉字😀 alpha βeta " * 18
        chunks = self.strategy.chunk(markdown, {"chunk_size": 19, "overlap": 5})

        self.assert_ordered_and_traceable(markdown, chunks)
        self.assertTrue(all(len(chunk.text) <= 19 for chunk in chunks))
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous.span["end"] - current.span["start"], 5)
            self.assertEqual(
                markdown[current.span["start"] : previous.span["end"]],
                previous.text[-5:],
            )
        self.assertEqual(chunks[0].span["start"], 0)
        self.assertEqual(chunks[-1].span["end"], len(markdown))

    def test_empty_and_whitespace_sources_have_no_silent_loss(self) -> None:
        self.assertEqual(self.strategy.chunk("", {"chunk_size": 4}), ())
        whitespace = " \n\t\r\n "
        chunks = self.strategy.chunk(whitespace, {"chunk_size": 2, "overlap": 0})
        self.assertEqual("".join(chunk.text for chunk in chunks), whitespace)
        self.assert_ordered_and_traceable(whitespace, chunks)

    def test_recursive_config_is_strict(self) -> None:
        with self.assertRaisesRegex(StrategyConfigError, "Unsupported"):
            self.strategy.normalize_config({"width": 10})
        with self.assertRaisesRegex(StrategyConfigError, "less than chunk_size"):
            self.strategy.normalize_config({"chunk_size": 10, "overlap": 10})
        with self.assertRaisesRegex(StrategyConfigError, "output"):
            self.strategy.normalize_config({"output": "json"})


class RegistryAndContractsTests(unittest.TestCase):
    def test_default_registry_lists_three_strategies_and_enables_token_window(self) -> None:
        registry = build_default_registry()
        infos = {info.strategy_id: info for info in registry.list_strategies()}
        self.assertEqual(
            set(infos),
            {"cdp_native", "recursive", "token_window"},
        )
        self.assertTrue(infos["cdp_native"].available)
        self.assertTrue(infos["recursive"].available)
        self.assertTrue(infos["token_window"].available)
        self.assertIsNone(infos["token_window"].unavailable_reason)
        token = QWEN3_EMBEDDING_0_6B
        params = {
            "tokenizer_id": token.tokenizer_id,
            "tokenizer_revision": token.tokenizer_rev,
            "token_size": 10,
        }
        self.assertTrue(registry.chunk("token_window", "text", params))
        with self.assertRaisesRegex(StrategyConfigError, "less than token_size"):
            registry.get("token_window").normalize_config(
                {**params, "token_overlap": 10}
            )

    def test_registry_rejects_duplicate_and_unknown_ids(self) -> None:
        registry = ChunkingStrategyRegistry((CdpNativeStrategy(),))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register(CdpNativeStrategy())
        with self.assertRaisesRegex(RuntimeError, "Unknown"):
            registry.get("missing")

    def test_chunk_output_is_frozen_and_checks_content_integrity(self) -> None:
        markdown = "A paragraph to split into small source slices."
        chunk = RecursiveTextStrategy().chunk(markdown, {"chunk_size": 12})[0]
        with self.assertRaises(FrozenInstanceError):
            chunk.seq = 99
        self.assertEqual(chunk.sha, sha256_bytes(chunk.text))
        with self.assertRaises(RuntimeError):
            ChunkingStrategyRegistry().get("missing")

    def test_tokenizer_and_markdown_adapter_protocols_are_structural(self) -> None:
        class TestOnlyFakeTokenizer:
            """Test boundary only: this is not a production tokenizer."""

            identity = TokenizerIdentity("test-only-fake", "1")

            def encode(self, text: str) -> tuple[EncodedToken, ...]:
                return tuple(
                    EncodedToken(token_id=index, start=index, end=index + 1)
                    for index, _ in enumerate(text)
                )

        class TestOnlyMarkdownAdapter:
            def __init__(self, value: MarkdownInput) -> None:
                self.value = value

            def load_markdown(self, *, doc_id, markdown_id) -> MarkdownInput:
                if (doc_id, markdown_id) != (
                    self.value.doc_id,
                    self.value.markdown_id,
                ):
                    raise LookupError("explicit IDs do not identify this input")
                return self.value

        tokenizer = TestOnlyFakeTokenizer()
        self.assertIsInstance(tokenizer, TokenizerAdapter)
        self.assertEqual(tokenizer.encode("甲😀b")[1], EncodedToken(1, 1, 2))

        doc_id, markdown_id = uuid4(), uuid4()
        verified = MarkdownInput(
            doc_id=doc_id,
            markdown_id=markdown_id,
            markdown="# 标题\n\n正文",
            sha=sha256_bytes("# 标题\n\n正文"),
        )
        adapter = TestOnlyMarkdownAdapter(verified)
        self.assertIsInstance(adapter, MarkdownInputAdapter)
        self.assertEqual(
            adapter.load_markdown(doc_id=doc_id, markdown_id=markdown_id),
            verified,
        )
        with self.assertRaises(ValueError):
            MarkdownInput(
                doc_id=doc_id,
                markdown_id=markdown_id,
                markdown="tampered",
                sha=verified.sha,
            )


if __name__ == "__main__":
    unittest.main()
