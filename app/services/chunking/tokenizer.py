"""Offline, pinned Tokenizer adapter boundary for Token Window chunking."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
from typing import Any, Protocol, runtime_checkable
import unicodedata

from app.services.chunking.contracts import TokenizerUnavailableError


TOKENIZER_ASSET_ENV = "CDP_TOKENIZER_ASSET_DIR"
DEFAULT_TOKENIZER_ASSET_ROOT = Path(__file__).resolve().parent / "assets"


class OfflineTokenizerResourceError(TokenizerUnavailableError):
    """Raised when the verified offline Tokenizer resource cannot be loaded."""


class TokenizerAlignmentError(RuntimeError):
    """Raised when Token IDs cannot be mapped to exact original text ranges."""


@dataclass(frozen=True, slots=True)
class OfflineTokenizerSpec:
    """Trusted anchor for one public, pure Tokenizer resource."""

    tokenizer_id: str
    model_id: str
    tokenizer_rev: str
    asset_subdir: str
    asset_filename: str
    asset_sha256: str
    library: str
    library_version: str
    source_url: str
    license: str


QWEN3_EMBEDDING_0_6B = OfflineTokenizerSpec(
    tokenizer_id="Qwen/Qwen3-Embedding-0.6B",
    model_id="Qwen/Qwen3-Embedding-0.6B",
    tokenizer_rev="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    asset_subdir="qwen3-embedding-0.6b",
    asset_filename="tokenizer.json",
    asset_sha256="def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
    library="tokenizers",
    library_version="0.23.3",
    source_url=(
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/"
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/tokenizer.json"
    ),
    license="Apache-2.0",
)


OFFLINE_TOKENIZERS = {
    QWEN3_EMBEDDING_0_6B.tokenizer_id: QWEN3_EMBEDDING_0_6B,
}


@dataclass(frozen=True, slots=True)
class TokenizerIdentity:
    """Tokenizer identity; the first two fields retain the S7.3-A API."""

    tokenizer_id: str
    tokenizer_rev: str
    model_id: str = ""
    tokenizer_asset_sha256: str = ""
    tokenizer_library: str = ""
    tokenizer_library_version: str = ""

    def __post_init__(self) -> None:
        for name in ("tokenizer_id", "tokenizer_rev"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must not be empty")
        for name in ("model_id", "tokenizer_library", "tokenizer_library_version"):
            value = getattr(self, name)
            if value and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must not be empty when provided")
        digest = self.tokenizer_asset_sha256
        if digest and not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("tokenizer_asset_sha256 must be a lowercase SHA-256 hex digest")

    @property
    def tokenizer_revision(self) -> str:
        """Public expansion of the retained ``tokenizer_rev`` field."""

        return self.tokenizer_rev

    def metadata(self) -> dict[str, str]:
        """Return the complete six-field identity used by real adapters."""

        values = {
            "tokenizer_id": self.tokenizer_id,
            "model_id": self.model_id,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_asset_sha256": self.tokenizer_asset_sha256,
            "tokenizer_library": self.tokenizer_library,
            "tokenizer_library_version": self.tokenizer_library_version,
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ValueError(f"Tokenizer identity is incomplete: {', '.join(missing)}")
        return values


@dataclass(frozen=True, slots=True)
class EncodedToken:
    """One text-bearing token and its exact Unicode code-point offsets."""

    token_id: int
    start: int
    end: int

    def __post_init__(self) -> None:
        if isinstance(self.token_id, bool) or not isinstance(self.token_id, int):
            raise TypeError("token_id must be an integer")
        for name in ("start", "end"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.start >= self.end:
            raise ValueError("a text-bearing token must have start < end")


@runtime_checkable
class TokenizerAdapter(Protocol):
    """Unified adapter required before token_window can become available.

    Implementations must wrap an offline real tokenizer and report token
    boundaries in Unicode code points. They must not estimate tokens from
    characters or download resources while encoding.
    """

    identity: TokenizerIdentity

    def encode(self, text: str) -> Sequence[EncodedToken]:
        ...


def resolve_tokenizer_asset_root(
    asset_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve an explicit path first, then the environment, then packaged assets."""

    if asset_root is not None:
        return Path(asset_root).expanduser()
    configured = os.environ.get(TOKENIZER_ASSET_ENV)
    if configured and configured.strip():
        return Path(configured).expanduser()
    return DEFAULT_TOKENIZER_ASSET_ROOT


def _asset_path(spec: OfflineTokenizerSpec, asset_root: Path) -> Path:
    return asset_root / spec.asset_subdir / spec.asset_filename


def _verified_resource_bytes(spec: OfflineTokenizerSpec, asset_root: Path) -> bytes:
    path = _asset_path(spec, asset_root)
    if not path.is_file():
        raise OfflineTokenizerResourceError(
            f"Offline Tokenizer resource is missing for {spec.tokenizer_id}"
        )
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise OfflineTokenizerResourceError(
            f"Offline Tokenizer resource cannot be read for {spec.tokenizer_id}"
        ) from exc
    actual = sha256(payload).hexdigest()
    if actual != spec.asset_sha256:
        raise OfflineTokenizerResourceError(
            f"Offline Tokenizer SHA-256 mismatch for {spec.tokenizer_id}"
        )
    return payload


def _verified_library_version(spec: OfflineTokenizerSpec) -> str:
    try:
        installed = version(spec.library)
    except PackageNotFoundError as exc:
        raise OfflineTokenizerResourceError(
            f"Required Tokenizer library is not installed: {spec.library}"
        ) from exc
    if installed != spec.library_version:
        raise OfflineTokenizerResourceError(
            f"Tokenizer library version mismatch: expected {spec.library_version}, "
            f"found {installed}"
        )
    return installed


class HuggingFaceOfflineTokenizerAdapter:
    """Pinned ``tokenizers`` adapter with verified original-source alignment."""

    def __init__(
        self,
        spec: OfflineTokenizerSpec,
        backend: Any,
        library_version: str,
    ) -> None:
        self.identity = TokenizerIdentity(
            tokenizer_id=spec.tokenizer_id,
            tokenizer_rev=spec.tokenizer_rev,
            model_id=spec.model_id,
            tokenizer_asset_sha256=spec.asset_sha256,
            tokenizer_library=spec.library,
            tokenizer_library_version=library_version,
        )
        self.identity.metadata()
        self._backend = backend

    def encode(self, text: str) -> tuple[EncodedToken, ...]:
        if not isinstance(text, str):
            raise TypeError("text must be str")
        if not text:
            return ()

        normalized_text, owners = _normalize_with_source_owners(text)
        original = self._backend.encode(text, add_special_tokens=False)
        normalized = (
            original
            if normalized_text == text
            else self._backend.encode(normalized_text, add_special_tokens=False)
        )
        if original.ids != normalized.ids:
            raise TokenizerAlignmentError(
                "Tokenizer IDs changed while checking NFC source alignment"
            )
        if (
            len(normalized.ids) != len(normalized.tokens)
            or len(normalized.ids) != len(normalized.offsets)
        ):
            raise TokenizerAlignmentError("Tokenizer returned inconsistent encoding data")
        return _stable_source_spans(
            _byte_level_source_spans(
                normalized.ids,
                normalized.tokens,
                normalized_text,
                owners,
            )
        )


def _normalize_with_source_owners(
    text: str,
) -> tuple[str, list[tuple[int, int]] | None]:
    """NFC-normalize text and map every output character to original characters."""

    if unicodedata.normalize("NFC", text) == text:
        return text, None

    normalized_parts: list[str] = []
    owners: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(text) + 1):
        if index < len(text) and not _normalization_boundary(text[index - 1], text[index]):
            continue
        segment = text[start:index]
        normalized_segment, segment_owners = _segment_owners(segment, start)
        normalized_parts.append(normalized_segment)
        owners.extend(segment_owners)
        start = index

    normalized_text = "".join(normalized_parts)
    if normalized_text != unicodedata.normalize("NFC", text):
        normalized_text, owners = _incremental_owners(text)
    if len(owners) != len(normalized_text) or any(
        start >= end for start, end in owners
    ):
        raise TokenizerAlignmentError("NFC source ownership is incomplete")
    return normalized_text, owners


def _normalization_boundary(previous: str, current: str) -> bool:
    if unicodedata.combining(current) != 0:
        return False
    return not _hangul_joins(previous, current)


def _hangul_joins(previous: str, current: str) -> bool:
    left, right = ord(previous), ord(current)
    if 0x1100 <= left <= 0x1112 and 0x1161 <= right <= 0x1175:
        return True
    if (
        (0x1161 <= left <= 0x1175)
        or (0xAC00 <= left <= 0xD7A3 and (left - 0xAC00) % 28 == 0)
    ) and 0x11A8 <= right <= 0x11C2:
        return True
    return False


def _segment_owners(
    segment: str,
    source_start: int,
) -> tuple[str, list[tuple[int, int]]]:
    if len(segment) == 1:
        return segment, [(source_start, source_start + 1)]
    return _incremental_owners(segment, source_start)


def _incremental_owners(
    value: str,
    source_start: int = 0,
) -> tuple[str, list[tuple[int, int]]]:
    previous = ""
    owners: list[tuple[int, int]] = []
    for relative, _ in enumerate(value, start=1):
        normalized = unicodedata.normalize("NFC", value[:relative])
        common = 0
        limit = min(len(previous), len(normalized))
        while common < limit and previous[common] == normalized[common]:
            common += 1
        affected = owners[common:]
        owners = owners[:common]
        source_end = source_start + relative
        if affected:
            mapped_start = min(owner[0] for owner in affected)
            mapped_end = max(max(owner[1] for owner in affected), source_end)
        else:
            mapped_start, mapped_end = source_end - 1, source_end
        owners.extend(
            [(mapped_start, mapped_end)] * (len(normalized) - common)
        )
        previous = normalized
    return previous, owners


def _byte_level_byte_map() -> dict[str, int]:
    """Reverse the standard ByteLevel alphabet used by the pinned Tokenizer."""

    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points = byte_values.copy()
    next_code_point = 256
    for byte_value in range(256):
        if byte_value not in byte_values:
            byte_values.append(byte_value)
            code_points.append(next_code_point)
            next_code_point += 1
    return {chr(code_point): byte_value for byte_value, code_point in zip(byte_values, code_points, strict=True)}


_BYTE_LEVEL_BYTES = _byte_level_byte_map()


def _token_bytes(token: str) -> bytes:
    if not isinstance(token, str) or not token:
        raise TokenizerAlignmentError("Tokenizer returned an empty Token")
    try:
        return bytes(_BYTE_LEVEL_BYTES[character] for character in token)
    except KeyError as exc:
        raise TokenizerAlignmentError(
            "Tokenizer Token is outside the verified ByteLevel alphabet"
        ) from exc


def _byte_level_source_spans(
    token_ids: list[int],
    token_parts: list[str],
    normalized_text: str,
    owners: list[tuple[int, int]] | None,
) -> list[tuple[int, int, int]]:
    """Map ByteLevel token bytes to complete original Unicode character ranges."""

    token_payloads: list[bytes] = []
    for token_id, token in zip(token_ids, token_parts, strict=True):
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise TokenizerAlignmentError("Tokenizer returned an invalid token ID")
        token_payloads.append(_token_bytes(token))

    encoded_bytes = b"".join(token_payloads)
    expected_bytes = normalized_text.encode("utf-8")
    if encoded_bytes != expected_bytes:
        raise TokenizerAlignmentError(
            "ByteLevel Token bytes do not reproduce the normalized source text"
        )
    if owners is not None and len(owners) != len(normalized_text):
        raise TokenizerAlignmentError("NFC source ownership length mismatch")

    character_byte_offsets = [0]
    for character in normalized_text:
        character_byte_offsets.append(
            character_byte_offsets[-1] + len(character.encode("utf-8"))
        )

    raw: list[tuple[int, int, int]] = []
    byte_start = 0
    scan = 0
    character_count = len(normalized_text)
    for token_id, payload in zip(token_ids, token_payloads, strict=True):
        byte_end = byte_start + len(payload)
        while (
            scan < character_count
            and character_byte_offsets[scan + 1] <= byte_start
        ):
            scan += 1
        first_character = scan
        last_character = first_character
        while (
            last_character < character_count
            and character_byte_offsets[last_character] < byte_end
        ):
            last_character += 1
        if first_character >= last_character:
            raise TokenizerAlignmentError(
                "Token bytes do not address a complete Unicode character"
            )

        if owners is None:
            source_start, source_end = first_character, last_character
        else:
            affected = owners[first_character:last_character]
            source_start = min(owner[0] for owner in affected)
            source_end = max(owner[1] for owner in affected)
        raw.append((token_id, source_start, source_end))
        byte_start = byte_end

    if byte_start != len(expected_bytes):
        raise TokenizerAlignmentError("ByteLevel Token bytes did not cover all source text")
    return raw


def _stable_source_spans(
    raw: list[tuple[int, int, int]],
) -> tuple[EncodedToken, ...]:
    """Repair NFC reordering/overlap without splitting a source cluster.

    The pinned library reports offsets against the original string, not its
    normalized buffer. Normalization can still make adjacent Token ranges
    overlap or arrive out of source order. Connected ranges therefore receive
    their union; every Token remains present and every boundary is a valid
    original Unicode code-point boundary.
    """

    if not raw:
        return ()
    groups: list[list[tuple[int, int, int]]] = []
    group: list[tuple[int, int, int]] = []
    cluster_start = cluster_end = 0
    for item in raw:
        _, start, end = item
        if not group:
            group = [item]
            cluster_start, cluster_end = start, end
            continue
        if start < cluster_end:
            group.append(item)
            cluster_start = min(cluster_start, start)
            cluster_end = max(cluster_end, end)
            continue
        groups.append(group)
        group = [item]
        cluster_start, cluster_end = start, end
    if group:
        groups.append(group)

    result: list[EncodedToken] = []
    previous_end = 0
    for group in groups:
        start = min(item[1] for item in group)
        end = max(item[2] for item in group)
        if start < previous_end or start >= end:
            raise TokenizerAlignmentError("Tokenizer source spans are not monotonic")
        result.extend(EncodedToken(item[0], start, end) for item in group)
        previous_end = end

    return tuple(result)


def load_offline_tokenizer(
    spec: OfflineTokenizerSpec = QWEN3_EMBEDDING_0_6B,
    *,
    asset_root: str | os.PathLike[str] | None = None,
) -> HuggingFaceOfflineTokenizerAdapter:
    """Load a verified local Tokenizer without contacting any remote service."""

    if spec.tokenizer_id not in OFFLINE_TOKENIZERS:
        raise OfflineTokenizerResourceError(
            f"Unsupported offline Tokenizer: {spec.tokenizer_id}"
        )
    expected = OFFLINE_TOKENIZERS[spec.tokenizer_id]
    if spec != expected:
        raise OfflineTokenizerResourceError("Offline Tokenizer specification is not trusted")

    payload = _verified_resource_bytes(spec, resolve_tokenizer_asset_root(asset_root))
    installed = _verified_library_version(spec)
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise OfflineTokenizerResourceError(
            f"Required Tokenizer library is unavailable: {spec.library}"
        ) from exc
    try:
        backend = Tokenizer.from_str(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise OfflineTokenizerResourceError(
            f"Offline Tokenizer resource is invalid for {spec.tokenizer_id}"
        ) from exc
    return HuggingFaceOfflineTokenizerAdapter(spec, backend, installed)
