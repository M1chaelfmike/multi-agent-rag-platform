"""Verify the sealed manifest against ordered, persisted Chunk rows."""

from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
import re

from app.repositories import versions
from app.services.asset_storage import Unavailable
from app.services.chunking.build_identity import BuildIdentity
from app.services.chunking.contracts import ChunkOutput, METADATA_SCHEMA_REV, EVIDENCE_REVS
from app.services.chunking.markdown_input import MarkdownInput
from app.services.parse_bundle import digest, fingerprints


class InvalidBuild(Unavailable):
    pass


def complete(build):
    return (build.artifact_state == "verified" and build.step == "chunk"
            and build.run_state == build.stage_state == "succeeded")


class ChunkManifest:
    def __init__(self, identity):
        self.identity = identity
        self.exact = identity.strategy_id in ("recursive", "token_window")
        source = identity.source.markdown
        if self.exact:
            self.line_starts = [line.start() for line in re.finditer(r".*(?:\r\n|\n|\r|$)", source)
                                if line.start() < len(source)]
        else:
            self.line_starts = [0, *(newline.end() for newline in re.finditer(r"\n", source))]
        self.count = 0
        self.hash = sha256()

    def append(self, chunk):
        identity = self.identity
        metadata, span = chunk.metadata, chunk.span
        source = identity.source.markdown
        start, end = span["start"], span["end"]
        if (chunk.seq != self.count or end > len(source) or span["end_line"] > len(self.line_starts)
                or metadata.get("strategy_id") != identity.strategy_id
                or metadata.get("strategy_rev") != identity.strategy_rev
                or metadata.get("implementation_rev") != identity.implementation_rev
                or type(metadata.get("metadata_schema_rev")) is not int):
            raise InvalidBuild
        if identity.strategy_id in ("cdp_native", "recursive"):
            if ((metadata.get("text_mode") != ("source_exact" if self.exact else "native_normalized"))
                    or type(metadata.get("is_oversized")) is not bool):
                raise InvalidBuild
        start_line, end_line = span["start_line"], span["end_line"]
        if self.exact or identity.implementation_rev in ("s7.58k.1", "s7.58k.2", *EVIDENCE_REVS):
            if (chunk.text != source[start:end] or start_line != bisect_right(self.line_starts, start)
                    or end_line != bisect_right(self.line_starts, end - 1)):
                raise InvalidBuild
        else:
            # Native spans cover their original lines. Native text can normalize those lines.
            line_end = len(source)
            if end_line < len(self.line_starts):
                line_end = self.line_starts[end_line] - 1
                if line_end > start and source[line_end - 1] == "\r":
                    line_end -= 1
            if start != self.line_starts[start_line - 1] or end != line_end:
                raise InvalidBuild
        if identity.strategy_id in ("cdp_native", "recursive"):
            for field in ("heading_path", "block_kinds"):
                value = metadata.get(field)
                if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                    raise InvalidBuild
        self.hash.update(digest([chunk.seq, chunk.sha.hex(), span, metadata]))
        self.count += 1

    def payload(self):
        return json.dumps(dict(identity=digest(self.identity.spec).hex(), count=self.count,
                               chunks_sha256=self.hash.hexdigest()), sort_keys=True).encode()


def output_manifest(identity, chunks):
    manifest = ChunkManifest(identity)
    for chunk in chunks:
        # Recheck mutable dictionaries at the output boundary.
        manifest.append(ChunkOutput(chunk.text, chunk.seq, chunk.sha, chunk.span, chunk.metadata))
    return manifest.payload()


class BuildValidator:
    def __init__(self, repository, bundles):
        self.repository = repository
        self.bundles = bundles

    async def validate(self, build, identity):
        return await self._validate(build, identity)

    async def validate_snapshot(self, build, source):
        snapshot = build.snapshot if build else None
        spec = snapshot.get("compute") if isinstance(snapshot, dict) else None
        model = spec.get("model") if isinstance(spec, dict) else None
        params = spec.get("options") if isinstance(spec, dict) else None
        implementation = spec.get("implementation") if isinstance(spec, dict) else None
        if (not isinstance(model, dict) or not isinstance(params, dict)
                or not isinstance(implementation, str) or not implementation
                or not isinstance(model.get("strategy_id"), str) or not model["strategy_id"]
                or not isinstance(model.get("strategy_rev"), str) or not model["strategy_rev"]):
            raise InvalidBuild
        try:
            identity = BuildIdentity(
                source, model["strategy_id"], model["strategy_rev"], dict(params), implementation
            )
            if identity.spec != spec:
                raise InvalidBuild
        except (TypeError, ValueError) as exc:
            raise InvalidBuild from exc
        return await self._validate(build, identity)

    async def _validate(self, build, identity):
        source, spec = identity.source, identity.spec
        if (not build or not complete(build) or build.doc_id != source.doc_id
                or build.markdown_id != source.markdown_id or build.strategy_rev != identity.strategy_rev
                or build.params_hash != identity.params_hash or not isinstance(build.snapshot, dict)
                or build.snapshot.get("compute") != spec
                or fingerprints(spec) != dict(i=build.input_fp, c=build.config_fp, m=build.model_fp,
                                               impl=build.implementation_rev, schema=build.schema_rev)):
            raise InvalidBuild
        artifact = await versions.load(self.repository.db, self.bundles, source.doc_id, build.actor_id,
                                       build.build_id, "build", expected=spec)
        if build.count != await self.repository.count(source.doc_id, build.build_id):
            raise InvalidBuild
        manifest = ChunkManifest(identity)
        after = -1
        while True:
            items, more = await self.repository.page(source.doc_id, build.build_id, after=after)
            for item in items:
                if item.build_id != build.build_id or item.metadata_rev != METADATA_SCHEMA_REV:
                    raise InvalidBuild
                try:
                    manifest.append(ChunkOutput(item.text, item.seq, item.sha, item.span, item.metadata_json))
                except (TypeError, ValueError) as exc:
                    raise InvalidBuild from exc
                after = item.seq
            if not more:
                break
        if manifest.count != build.count or manifest.payload() != artifact.data:
            raise InvalidBuild
        return artifact
