"""Version roots, immutable AVs, their physical proofs and ordered parent edges."""
import asyncio
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import PurePosixPath
import re
from uuid import UUID, uuid4
from zipfile import ZipFile

from sqlalchemy import insert, text

from app.models.versions import Caption, MarkdownVersion
from app.repositories.assets import Hidden
from app.services.asset_storage import Proof, Unavailable, stamp
from app.services.parse_bundle import LIMIT, digest, fingerprints, manifest
from app.services.processing import row, write
from app.services.version_vision import description


@dataclass(frozen=True)
class Node:
    id: UUID
    spec: dict
    data: bytes
    obj: object
    proof: Proof
    fresh: bool = False

    @property
    def slot(self):
        return self.spec["kind"] + "/" + self.spec["slot"]

    def edge(self, role):
        return [role, str(self.id), self.obj.checksum.hex()]


def compute(kind, parents, *, slot="root", vision=None):
    return dict(kind=kind, slot=slot, implementation="version/1", schema=kind + "/1",
                source=None, parents=parents, **(vision or dict(options={}, model={})))


def read(bundles, obj):
    backend = getattr(obj, "backend", "local")
    if backend == "minio":
        return bundles.read_remote(obj)
    if backend != "local":
        raise Unavailable
    path = bundles.path(obj.object_key)
    proof = Proof(path, stamp(path), obj.checksum, obj.size)
    if not 0 < obj.size <= LIMIT or proof.identity[2] != obj.size or path.stat().st_mode & 0o222:
        raise Unavailable
    raw = path.read_bytes()
    if sha256(raw).digest() != obj.checksum:
        raise Unavailable
    proof.check()
    return raw, proof


def unpack(root):
    with ZipFile(io.BytesIO(root.data)) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".md"))
        source = archive.read(name).decode("utf8")
        refs = re.findall(r"!\[[^\]]*\]\(([^)]*)\)", source)
        order, images = [], {}
        for ref in refs:
            member = str(PurePosixPath(name).parent / ref)
            slot = digest([str(root.id), member]).hex()
            order.append(slot)
            if slot not in images:
                images[slot] = archive.read(member)
        if len(order) > 4096:
            raise Unavailable
        return source, order, images


def compose(source, notes):
    # Never interpret a model string as Markdown, a URL, or a replacement template.
    iterator = iter(notes)
    def replace(match):
        note = description(next(iterator))
        escaped = re.sub(r"([!-/:-@\[-\x60{-~])", r"\\\1", note)
        return match[0] + " （" + escaped + "）"
    result = re.sub(r"!\[[^\]]*\]\(([^)]*)\)", replace, source)
    if next(iterator, None) is not None:
        raise Unavailable
    return result.encode()


def set_bytes(order, captions):
    return json.dumps([[slot, str(captions[slot].id)] for slot in order], separators=(",", ":")).encode()


async def version(db, doc_id, version_id, actor=None):
    value = await row(db, """SELECT v.*,r.actor_id,r.snapshot FROM v5_versions v JOIN v5_runs r USING(run_id)
        WHERE v.version_id=:v AND v.doc_id=:d AND v.state<>'retired' AND r.run_state='succeeded'
        FOR SHARE OF v""", v=version_id, d=doc_id)
    if not value or actor is not None and value.actor_id != actor:
        raise Hidden
    return value


async def live(db, doc_id, actor, aid, *, version_id=None, run_id=None):
    # AVs and edges are insert-only. Lock the mutable storage generation and its protection.
    av = await row(db, """SELECT v.*,o.object_key,o.checksum,o.object_version,a.namespace,r.snapshot AS producer,
        c.image_id,c.prompt_digest,m.parse_id,m.caption_set_id
        FROM v5_artifacts v JOIN v5_stages s ON s.stage_id=v.producer_id
        JOIN v5_runs r ON r.run_id=s.run_id JOIN v5_attempts a ON a.attempt_id=s.winner_id
        JOIN stored_objects o USING(object_id,generation)
        JOIN pins p ON p.artifact_id=v.artifact_id AND p.object_id=o.object_id AND p.generation=o.generation
        JOIN v5_stage_artifacts e ON e.stage_id=s.stage_id AND e.artifact_id=v.artifact_id
        LEFT JOIN v5_captions c ON c.artifact_id=v.artifact_id
        LEFT JOIN v5_markdown_versions m ON m.artifact_id=v.artifact_id
        WHERE v.doc_id=:d AND v.artifact_id=:id AND r.actor_id=:u AND v.state='verified'
        AND s.state='succeeded' AND r.run_state='succeeded' AND a.state='succeeded'
        AND e.direction='output' AND e.slot=CASE WHEN v.kind='parse' THEN 'root' ELSE v.kind||'/'||v.slot END
        AND o.state='live'
        AND (o.backend='local' OR (o.backend='minio' AND v.kind='embedding'))
        AND o.size=v.size AND o.checksum=v.sha
        AND o.attempt_id=a.attempt_id AND p.purpose='output' AND p.released_at IS NULL AND p.expires_at IS NULL
        AND NOT EXISTS (SELECT FROM cleanups x WHERE x.object_id=o.object_id AND x.phase IN ('grace','deleting','retry'))
        FOR SHARE OF o,p""",
        d=doc_id, id=aid, u=actor)
    if (not av or av.object_version != str(av.generation)
            or av.object_key != f"{av.namespace}/{av.object_id.hex}.{av.generation}.zip"):
        raise Unavailable
    for col, key, purpose in (("version_id", version_id, "publication"), ("run_id", run_id, "input")):
        if key and not await row(db, f"""SELECT pin_id FROM pins WHERE {col}=:id AND object_id=:o
                AND generation=:g AND purpose=:p AND released_at IS NULL AND expires_at IS NULL FOR SHARE""",
                id=key, o=av.object_id, g=av.generation, p=purpose):
            raise Unavailable
    return av


async def load(db, bundles, doc, actor, aid, kind, *, expected=None, version_id=None):
    av = await live(db, doc, actor, aid, version_id=version_id)
    spec = av.snapshot["compute"]
    if (av.kind != kind or spec["kind"] != kind or spec["slot"] != av.slot
            or expected is not None and spec != expected or fingerprints(spec) != dict(
                i=av.input_fp, c=av.config_fp, m=av.model_fp, impl=av.implementation_rev, schema=av.schema_rev)):
        raise Unavailable
    edges = (await db.execute(text("""SELECT i.ordinal,i.role,i.parent_id,v.sha FROM v5_artifact_inputs i
        JOIN v5_artifacts v ON v.artifact_id=i.parent_id WHERE child_id=:id ORDER BY ordinal"""), {"id": aid})).all()
    if (any(i != e.ordinal for i, e in enumerate(edges))
            or [[e.role, str(e.parent_id), e.sha.hex()] for e in edges] != spec["parents"]):
        raise Unavailable
    data, proof = await asyncio.to_thread(read, bundles, av)
    if kind == "parse":
        if (av.producer["compute"] != spec or edges or not spec["model"].get("weights")
                or await asyncio.to_thread(manifest, data) != av.snapshot["manifest"]):
            raise Unavailable
    elif kind == "caption":
        vision = av.producer["vision"]
        if (not vision["model"].get("revision") or len(edges) != 1 or av.image_id != edges[0].parent_id
                or av.prompt_digest != bytes.fromhex(vision["options"]["prompt_sha"])
                or spec != compute(kind, spec["parents"], slot=av.slot, vision=vision)):
            raise Unavailable
        description(data.decode())
    elif kind == "markdown":
        if (len(edges) not in (2, 3) or av.parse_id != edges[0].parent_id
                or av.caption_set_id != edges[1].parent_id):
            raise Unavailable
    return Node(aid, spec, data, av, proof)


async def compatible(db, bundles, doc, actor, spec):
    ids = await db.scalars(text("""SELECT v.artifact_id FROM v5_artifacts v
        JOIN v5_stages s ON s.stage_id=v.producer_id JOIN v5_runs r USING(run_id)
        WHERE v.reuse_scope_type='document' AND v.reuse_scope_key=:d AND r.actor_id=:u
        AND v.kind=:kind AND v.slot=:slot AND v.input_fp=:i AND v.config_fp=:c AND v.model_fp=:m
        AND v.implementation_rev=:impl AND v.schema_rev=:schema AND v.state='verified'
        ORDER BY v.verified_at DESC,v.artifact_id"""),
        dict(d=doc, u=actor, kind=spec["kind"], slot=spec["slot"], **fingerprints(spec)))
    for aid in ids:
        try:
            return await load(db, bundles, doc, actor, aid, spec["kind"], expected=spec)
        except (ValueError, KeyError, TypeError, Unavailable, OSError):
            continue


@dataclass
class Graph:
    root: Node
    source: str
    order: list
    data: dict
    images: dict
    captions: dict
    group: Node | None = None
    manuscript: Node | None = None

    def nodes(self):
        return [self.root, *self.images.values(), *self.captions.values(),
                *([self.group, self.manuscript] if self.group else [])]


async def graph(db, bundles, v):
    try:
        return await _verified_graph(db, bundles, v)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise Unavailable from None


async def _verified_graph(db, bundles, v):
    async def get(aid, kind, expected=None):
        return await load(db, bundles, v.doc_id, v.actor_id, aid, kind, expected=expected, version_id=v.version_id)
    root = await get(v.parse_id, "parse")
    result = Graph(root, *await asyncio.to_thread(unpack, root), {}, {})
    if not v.markdown_id:
        return result
    md = result.manuscript = await get(v.markdown_id, "markdown")
    group = result.group = await get(md.obj.caption_set_id, "set")
    for role, key, _ in group.spec["parents"]:
        if role == "parse" and not result.order:
            continue
        cid = UUID(key)
        if any(c.id == cid for c in result.captions.values()):
            continue
        caption = await get(cid, "caption")
        slot = caption.spec["slot"]
        image = await get(caption.obj.image_id, "image", compute("image", [root.edge("parse")], slot=slot))
        if (slot in result.images or result.data.get(slot) != image.data
                or caption.spec["parents"] != [image.edge("image")]):
            raise Unavailable
        result.images[slot], result.captions[slot] = image, caption
    if result.images.keys() != result.data.keys():
        raise Unavailable
    notes = [result.captions[k] for k in result.order]
    parents = [root.edge("parse"), group.edge("set")]
    prior = v.snapshot.get("parent_markdown")
    if prior:
        base = await version(db, v.doc_id, UUID(v.snapshot["input_version"]), v.actor_id)
        if base.markdown_id != UUID(prior) or base.parse_id != v.parse_id or base.publish_generation >= v.publish_generation:
            raise Unavailable
        if len(md.spec["parents"]) != 3 or md.spec["parents"][2][:2] != ["parent", prior]:
            raise Unavailable
        parents.append(md.spec["parents"][2])
    if (group.spec != compute("set", [n.edge("caption") for n in notes] or [root.edge("parse")])
            or group.data != set_bytes(result.order, result.captions)
            or md.spec != compute("markdown", parents)
            or md.data != compose(result.source, [n.data.decode() for n in notes])):
        raise Unavailable
    return result


async def register(db, claim, doc, node):
    spec, obj = node.spec, node.obj
    current = await row(db, "SELECT * FROM stored_objects WHERE object_id=:o FOR UPDATE", o=obj.object_id)
    allowed_backend = obj.backend == "local" or (
        spec.get("kind") == "embedding" and obj.backend == "minio"
    )
    if (current != obj or obj.state != "staged" or obj.attempt_id != claim.attempt or not allowed_backend
            or obj.object_version != str(obj.generation)
            or obj.object_key != f"{claim.namespace}/{obj.object_id.hex}.{obj.generation}.zip"):
        raise Unavailable
    await write(db, "UPDATE stored_objects SET state='live',rev=rev+1 WHERE object_id=:o", o=obj.object_id)
    await write(db, """INSERT INTO v5_artifacts(artifact_id,doc_id,producer_id,kind,slot,reuse_scope_type,
        reuse_scope_key,input_fp,config_fp,model_fp,implementation_rev,schema_rev,snapshot,sha,size,
        object_id,generation,state,verified_at)
        VALUES(:id,:d,:s,:k,:slot,'document',:d,:i,:c,:m,:impl,:schema,cast(:snap AS jsonb),
        :sha,:size,:o,:g,'verified',clock_timestamp())""",
        id=node.id, d=doc, s=claim.stage, k=spec["kind"], slot=spec["slot"],
        snap=json.dumps(dict(compute=spec)), sha=obj.checksum, size=obj.size,
        o=obj.object_id, g=obj.generation, **fingerprints(spec))
    for i, (role, parent, _) in enumerate(spec["parents"]):
        await write(db, """INSERT INTO v5_artifact_inputs(doc_id,child_id,ordinal,parent_id,role)
            VALUES(:d,:id,:i,:p,:r)""", d=doc, id=node.id, i=i, p=UUID(parent), r=role)
    if spec["kind"] == "caption":
        await db.execute(insert(Caption).values(artifact_id=node.id, doc_id=doc,
            image_id=UUID(spec["parents"][0][1]), prompt_digest=bytes.fromhex(spec["options"]["prompt_sha"])))
    if spec["kind"] == "markdown":
        await db.execute(insert(MarkdownVersion).values(artifact_id=node.id, doc_id=doc,
            parse_id=UUID(spec["parents"][0][1]), caption_set_id=UUID(spec["parents"][1][1])))
    await write(db, """INSERT INTO pins(pin_id,artifact_id,object_id,generation,purpose)
        VALUES(:p,:id,:o,:g,'output')""", p=uuid4(), id=node.id, o=obj.object_id, g=obj.generation)
