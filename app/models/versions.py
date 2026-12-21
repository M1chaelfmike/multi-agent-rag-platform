"""Version entities. The migrations manage composite keys and constraints."""
from typing import Any
from uuid import UUID

from sqlalchemy import BigInteger, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.business import Base


class Caption(Base):
    __tablename__ = "v5_captions"
    artifact_id: Mapped[UUID] = mapped_column(primary_key=True)
    doc_id: Mapped[UUID]
    image_id: Mapped[UUID]
    prompt_digest: Mapped[bytes]


class MarkdownVersion(Base):
    __tablename__ = "v5_markdown_versions"
    artifact_id: Mapped[UUID] = mapped_column(primary_key=True)
    doc_id: Mapped[UUID]
    parse_id: Mapped[UUID]
    caption_set_id: Mapped[UUID]


class ChunkBuild(Base):
    __tablename__ = "v5_chunk_builds"
    build_id: Mapped[UUID] = mapped_column(primary_key=True)
    doc_id: Mapped[UUID]
    markdown_id: Mapped[UUID]
    strategy_rev: Mapped[str] = mapped_column(Text)
    params_hash: Mapped[bytes]
    count: Mapped[int] = mapped_column(BigInteger)


class Chunk(Base):
    __tablename__ = "v5_chunks"
    chunk_id: Mapped[UUID] = mapped_column(primary_key=True)
    build_id: Mapped[UUID]
    seq: Mapped[int] = mapped_column(BigInteger)
    sha: Mapped[bytes]
    text: Mapped[str] = mapped_column(Text)
    span: Mapped[dict[str, Any]] = mapped_column(JSONB)
    metadata_rev: Mapped[int] = mapped_column(BigInteger)
    metadata_json: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB)


class Embedding(Base):
    __tablename__ = "v5_embeddings"
    embedding_id: Mapped[UUID] = mapped_column(primary_key=True)
    doc_id: Mapped[UUID]
    build_id: Mapped[UUID]
    model_rev: Mapped[str] = mapped_column(Text)
    dim: Mapped[int] = mapped_column(BigInteger)
    manifest_sha: Mapped[bytes]


class IndexVersion(Base):
    __tablename__ = "v5_index_versions"
    index_id: Mapped[UUID] = mapped_column(primary_key=True)
    kb_id: Mapped[UUID]
    doc_id: Mapped[UUID]
    build_id: Mapped[UUID]
    embedding_id: Mapped[UUID]
    generation: Mapped[int] = mapped_column(BigInteger)
    binding_rev: Mapped[int] = mapped_column(BigInteger)
    space_generation: Mapped[int] = mapped_column(BigInteger)
    scope: Mapped[str] = mapped_column(Text)
    fp: Mapped[bytes]
    metadata_rev: Mapped[int] = mapped_column(BigInteger)
    dense_id: Mapped[UUID]
    lexical_ref: Mapped[UUID | None]
    state: Mapped[str] = mapped_column(Text)
