"""Offline Token Window chunking over a verified real Tokenizer."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass

from app.services.chunking.contracts import (
    IMPLEMENTATION_REV,
    METADATA_SCHEMA_REV,
    SPAN_UNIT,
    ChunkOutput,
    StrategyConfigError,
    TokenizerUnavailableError,
    sha256_bytes,
)
from app.services.chunking.tokenizer import (
    EncodedToken,
    HuggingFaceOfflineTokenizerAdapter,
    OfflineTokenizerResourceError,
    QWEN3_EMBEDDING_0_6B,
    TokenizerAdapter,
    TokenizerAlignmentError,
    load_offline_tokenizer,
)


LEGACY_TOKEN_REV = "s7.3c.1"
TOKEN_WINDOW_IMPLEMENTATION_REV = IMPLEMENTATION_REV


def _strategy_revision() -> str:
    spec = QWEN3_EMBEDDING_0_6B
    return (
        f"{TOKEN_WINDOW_IMPLEMENTATION_REV}+{spec.tokenizer_rev}"
        f"+{spec.asset_sha256}+{spec.library}-{spec.library_version}"
    )


@dataclass(frozen=True, slots=True)
class _SourceGroup:
    first_token: int
    last_token: int
    raw_start: int
    raw_end: int
    mapped_start: int
    mapped_end: int


class TokenWindowStrategy:
    """Create overlapping token windows whose text is sliced from the source."""

    strategy_id = "token_window"
    strategy_rev = _strategy_revision()
    implementation_rev = TOKEN_WINDOW_IMPLEMENTATION_REV
    display_name = "Token Window Splitter"
    description = "Splits normalized Markdown with a verified offline real Tokenizer."
    config_fields = {
        "tokenizer_id": {
            "type": "string",
            "required": True,
            "enum": [QWEN3_EMBEDDING_0_6B.tokenizer_id],
        },
        "tokenizer_revision": {
            "type": "string",
            "required": True,
            "enum": [QWEN3_EMBEDDING_0_6B.tokenizer_rev],
        },
        "token_size": {
            "type": "integer",
            "default": 400,
            "minimum": 1,
            "unit": "token",
        },
        "token_overlap": {
            "type": "integer",
            "default": 0,
            "minimum": 0,
            "constraint": "less than token_size",
            "unit": "token",
        },
    }

    def __init__(
        self,
        *,
        adapter: TokenizerAdapter | None = None,
        asset_root: str | None = None,
    ) -> None:
        self._adapter = adapter
        self.available = adapter is not None
        self.unavailable_reason: str | None = None
        if adapter is None:
            try:
                loaded = load_offline_tokenizer(asset_root=asset_root)
            except (OfflineTokenizerResourceError, OSError) as exc:
                self.unavailable_reason = str(exc)
            else:
                self._adapter = loaded
                self.available = True
        if self.available:
            try:
                identity = self._adapter.identity.metadata()
            except (AttributeError, TypeError, ValueError) as exc:
                self._adapter = None
                self.available = False
                self.unavailable_reason = f"Offline Tokenizer identity is invalid: {exc}"
            else:
                self._check_identity(identity)
        else:
            self.unavailable_reason = self.unavailable_reason or (
                "No verified offline real Tokenizer adapter is configured"
            )

    def normalize_config(
        self, config: Mapping[str, object] | None = None
    ) -> dict[str, object]:
        if config is not None and not isinstance(config, Mapping):
            raise StrategyConfigError("config must be a mapping")
        raw = dict(config or {})
        unknown = sorted(set(raw) - set(self.config_fields))
        if unknown:
            raise StrategyConfigError(
                f"Unsupported token_window config keys: {', '.join(unknown)}"
            )
        tokenizer_id = raw.get("tokenizer_id")
        tokenizer_revision = raw.get("tokenizer_revision")
        if not isinstance(tokenizer_id, str) or not tokenizer_id.strip():
            raise StrategyConfigError("tokenizer_id must be a non-empty string")
        if not isinstance(tokenizer_revision, str) or not tokenizer_revision.strip():
            raise StrategyConfigError(
                "tokenizer_revision must be a non-empty string"
            )
        expected = QWEN3_EMBEDDING_0_6B
        if tokenizer_id != expected.tokenizer_id:
            raise StrategyConfigError(
                f"Unsupported tokenizer_id for offline resource: {tokenizer_id}"
            )
        if tokenizer_revision != expected.tokenizer_rev:
            raise StrategyConfigError(
                f"Unsupported tokenizer_revision for {tokenizer_id}: "
                f"{tokenizer_revision}"
            )
        if self.available:
            self._check_identity(self._adapter.identity.metadata())

        token_size = raw.get("token_size", 400)
        token_overlap = raw.get("token_overlap", 0)
        for name, value in (
            ("token_size", token_size),
            ("token_overlap", token_overlap),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise StrategyConfigError(f"{name} must be an integer")
        if token_size < 1:
            raise StrategyConfigError("token_size must be at least 1")
        if token_overlap < 0 or token_overlap >= token_size:
            raise StrategyConfigError(
                "token_overlap must be >=0 and less than token_size"
            )
        return {
            "tokenizer_id": tokenizer_id,
            "tokenizer_revision": tokenizer_revision,
            "token_size": token_size,
            "token_overlap": token_overlap,
        }

    def chunk(
        self, markdown: str, config: Mapping[str, object] | None = None
    ) -> tuple[ChunkOutput, ...]:
        if not isinstance(markdown, str):
            raise TypeError("markdown must be str")
        normalized = self.normalize_config(config)
        if not self.available or self._adapter is None:
            raise TokenizerUnavailableError(
                self.unavailable_reason or "Offline Tokenizer is unavailable"
            )
        if not markdown:
            return ()

        tokens = tuple(self._adapter.encode(markdown))
        self._validate_tokens(markdown, tokens)
        token_size = int(normalized["token_size"])
        token_overlap = int(normalized["token_overlap"])
        if self.implementation_rev != LEGACY_TOKEN_REV and tokens:
            return self._windows(markdown, tokens, normalized)
        if not tokens:
            return (
                self._chunk(
                    markdown=markdown,
                    seq=0,
                    start=0,
                    end=len(markdown),
                    token_start=0,
                    token_end=0,
                    token_size=token_size,
                    token_overlap=token_overlap,
                    normalized=normalized,
                ),
            )

        groups = _source_groups(markdown, tokens)
        group_starts = tuple(group.first_token for group in groups)
        group_ends = tuple(group.last_token for group in groups)
        windows: list[ChunkOutput] = []
        step = token_size - token_overlap
        token_start = 0
        token_count = len(tokens)
        while True:
            token_end = min(token_start + token_size, token_count)
            first_group = bisect_left(group_ends, token_start)
            last_group = bisect_right(group_starts, token_end - 1) - 1
            if first_group > last_group:
                raise TokenizerAlignmentError("Token window has no source group")
            start = groups[first_group].mapped_start
            end = groups[last_group].mapped_end
            windows.append(
                self._chunk(
                    markdown=markdown,
                    seq=len(windows),
                    start=start,
                    end=end,
                    token_start=token_start,
                    token_end=token_end,
                    token_size=token_size,
                    token_overlap=token_overlap,
                    normalized=normalized,
                )
            )
            if token_end == token_count:
                break
            token_start += step
        return tuple(windows)

    def _windows(self, markdown, tokens, normalized):
        from .recursive import _analyze_source
        from .structures import Structures
        from .linked import LinkedStructures
        from dataclasses import replace

        size = normalized["token_size"]
        overlap = normalized["token_overlap"]
        linked = self.implementation_rev == IMPLEMENTATION_REV
        structures = (LinkedStructures if linked else Structures)(markdown, _analyze_source(markdown))
        windows = []
        groups = _source_groups(markdown, tokens)
        starts = [g.mapped_start for g in groups]
        ends = [g.last_token for g in groups]
        start = 0
        while start < len(markdown):
            if linked and windows:
                start = structures.resume(start, windows[-1].span["end"])
                if start >= len(markdown):
                    break
            first = bisect_right(starts, start) - 1
            token_start = groups[first].first_token
            last = bisect_left(ends, token_start + size - 1)
            last = min(last, len(groups)-1)
            if ends[last] >= token_start + size and last > first:
                last -= 1
            limit = groups[last].mapped_end
            end = structures.cut(start, limit, limit)
            # A structural cut can fall inside a BPE token (e.g. '</tr><tr>').
            # Count the actual slice independently, never infer its cost from
            # the parent token indices alone.
            actual = None
            if isinstance(self._adapter, HuggingFaceOfflineTokenizerAdapter):
                while True:
                    local = self._adapter.encode(markdown[start:end])
                    actual = len(local)
                    if actual <= size:
                        break
                    safe = [g.mapped_end for g in _source_groups(markdown[start:end], local)
                            if g.last_token < size]
                    if not safe:
                        raise TokenizerAlignmentError("A Unicode cluster exceeds token_size")
                    limit = start + safe[-1]
                    end = structures.cut(start, limit, limit)
            if windows and end <= windows[-1].span["end"]:
                start = windows[-1].span["end"]
                continue
            token_end = groups[bisect_right(starts, end-1)-1].last_token + 1
            item = self._chunk(markdown=markdown, seq=len(windows), start=start, end=end,
                               token_start=token_start, token_end=token_end, token_size=size,
                               token_overlap=overlap, normalized=normalized)
            reason = "token_window" if end == limit else "protected_block"
            meta = {**item.metadata, **structures.metadata(start, end, reason)}
            if actual is not None:
                meta["token_count"] = actual
            windows.append(replace(item, metadata=meta))
            if not overlap or end == len(markdown):
                start = end
            else:
                pos = bisect_left(ends, token_end-overlap)
                candidate = structures.overlap_start(starts[pos], end)
                start = candidate if start < candidate <= end else end
        return tuple(windows)

    def _check_identity(self, identity: Mapping[str, str]) -> None:
        expected = QWEN3_EMBEDDING_0_6B
        if (
            identity.get("tokenizer_id") != expected.tokenizer_id
            or identity.get("model_id") != expected.model_id
            or identity.get("tokenizer_revision") != expected.tokenizer_rev
            or identity.get("tokenizer_asset_sha256") != expected.asset_sha256
            or identity.get("tokenizer_library") != expected.library
            or identity.get("tokenizer_library_version") != expected.library_version
        ):
            self._adapter = None
            self.available = False
            self.unavailable_reason = "Offline Tokenizer identity does not match verified asset"

    @staticmethod
    def _validate_tokens(
        markdown: str,
        tokens: tuple[EncodedToken, ...],
    ) -> None:
        previous_end = 0
        previous_start = 0
        for token in tokens:
            if (
                not isinstance(token, EncodedToken)
                or token.start < previous_start
                or token.end < previous_end
                or token.start >= token.end
                or token.end > len(markdown)
            ):
                raise TokenizerAlignmentError(
                    "Tokenizer returned invalid or non-monotonic original offsets"
                )
            previous_start = token.start
            previous_end = token.end

    def _chunk(
        self,
        *,
        markdown: str,
        seq: int,
        start: int,
        end: int,
        token_start: int,
        token_end: int,
        token_size: int,
        token_overlap: int,
        normalized: Mapping[str, object],
    ) -> ChunkOutput:
        text = markdown[start:end]
        if not text:
            raise TokenizerAlignmentError("Token window produced an empty source slice")
        identity = self._adapter.identity.metadata()
        return ChunkOutput(
            text=text,
            seq=seq,
            sha=sha256_bytes(text),
            span={
                "start": start,
                "end": end,
                "start_line": _line_number(markdown, start),
                "end_line": _line_number(markdown, end - 1),
                "unit": SPAN_UNIT,
            },
            metadata={
                "metadata_schema_rev": METADATA_SCHEMA_REV,
                "strategy_id": self.strategy_id,
                "strategy_rev": self.strategy_rev,
                "implementation_rev": self.implementation_rev,
                **identity,
                "token_start": token_start,
                "token_end": token_end,
                "token_count": token_end - token_start,
                "token_size": token_size,
                "token_overlap": token_overlap,
            },
        )


def _source_groups(
    markdown: str,
    tokens: tuple[EncodedToken, ...],
) -> tuple[_SourceGroup, ...]:
    """Partition source text across Token clusters, keeping gaps deterministic."""

    raw_groups: list[tuple[int, int, int, int]] = []
    first = 0
    start = tokens[0].start
    end = tokens[0].end
    for index, token in enumerate(tokens[1:], start=1):
        if token.start < end:
            end = max(end, token.end)
        else:
            raw_groups.append((first, index - 1, start, end))
            first, start, end = index, token.start, token.end
    raw_groups.append((first, len(tokens) - 1, start, end))

    groups: list[_SourceGroup] = []
    for index, (first_token, last_token, raw_start, raw_end) in enumerate(raw_groups):
        # Gaps belong to the preceding Token cluster. The first cluster owns
        # leading text and the final cluster owns trailing text.
        mapped_start = 0 if index == 0 else raw_start
        mapped_end = (
            len(markdown)
            if index == len(raw_groups) - 1
            else raw_groups[index + 1][2]
        )
        if not (0 <= mapped_start <= mapped_end <= len(markdown)):
            raise TokenizerAlignmentError("Token source groups cannot cover Markdown")
        groups.append(
            _SourceGroup(
                first_token=first_token,
                last_token=last_token,
                raw_start=raw_start,
                raw_end=raw_end,
                mapped_start=mapped_start,
                mapped_end=mapped_end,
            )
        )
    return tuple(groups)


def _line_number(markdown: str, position: int) -> int:
    if position < 0 or position >= len(markdown):
        raise ValueError("position must address a character in markdown")
    line = 1
    index = 0
    while index < position:
        if markdown[index] == "\r":
            if index + 1 < len(markdown) and markdown[index + 1] == "\n":
                if index + 1 < position:
                    line += 1
                    index += 2
                    continue
                break
            line += 1
            index += 1
            continue
        if markdown[index] == "\n":
            line += 1
        index += 1
    return line
