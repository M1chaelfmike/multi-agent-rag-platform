"""Dependency-free Chunk build identity shared by build and validation paths."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

from app.services.chunking.contracts import METADATA_SCHEMA_REV
from app.services.chunking.markdown_input import MarkdownInput


def computation_digest(value: object) -> bytes:
    return sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).digest()


def build_request_signature(
    doc_id,
    markdown_id,
    strategy_id,
    strategy_rev,
    params,
    force,
) -> bytes:
    """Include strategy implementation/resource identity in request idempotency."""

    return computation_digest(
        [
            "chunk-build/1",
            str(doc_id),
            str(markdown_id),
            strategy_id,
            strategy_rev,
            params,
            force,
        ]
    )


@dataclass(frozen=True)
class BuildIdentity:
    source: MarkdownInput
    strategy_id: str
    strategy_rev: str
    params: dict[str, object]
    implementation_rev: str

    @property
    def params_hash(self) -> bytes:
        return computation_digest(self.params)

    @property
    def spec(self) -> dict[str, object]:
        return dict(
            kind="build",
            slot="root",
            implementation=self.implementation_rev,
            schema=f"chunk/{METADATA_SCHEMA_REV}",
            validation_rev=1,
            model=dict(
                strategy_id=self.strategy_id,
                strategy_rev=self.strategy_rev,
            ),
            options=self.params,
            source=dict(doc_id=str(self.source.doc_id)),
            parents=[
                ["markdown", str(self.source.markdown_id), self.source.sha.hex()]
            ],
        )
