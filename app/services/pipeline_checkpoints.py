"""Persist stage completion and verify local outputs before resuming a prefix."""
import asyncio
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


STAGES = ("mineru", "extract_and_recover", "minio", "markdown_assets",
          "vlm_captions", "table_descriptions", "finalize", "quality_check")


def _digest(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("Unsafe checkpoint output")
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for item in files:
            if item.is_symlink() or not item.resolve().is_relative_to(root.resolve()):
                raise ValueError("Unsafe checkpoint output")
            if item.is_dir():
                continue
            digest.update(str(item.relative_to(root)).encode("utf-8"))
            digest.update(b"\0")
            file_digest = hashlib.sha256()
            with item.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    file_digest.update(block)
            digest.update(file_digest.digest())
    return digest.hexdigest()


class PipelineCheckpoints:
    def __init__(self, path: Path, state: dict, root: Path):
        self.path, self.state, self.root = path, state, root
        self.invalidated = False
        self.upstream = ""
        try:
            previous = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            previous = {}
        if (not isinstance(previous, dict) or previous.get("checkpoint_version") != 1
                or any(previous.get(key) != state[key] for key in ("batch_id", "document_id"))
                or not isinstance(previous.get("stages"), dict)):
            previous = {}
        self.legacy = not previous
        self.reuse_existing = self.legacy
        self.state["checkpoint_version"] = 1
        self.state["stages"] = previous.get("stages", {})

    def save(self) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    async def start(self, name: str, *, inputs: dict | None = None) -> bool:
        signature = hashlib.sha256(json.dumps(
            {"upstream": self.upstream, "inputs": inputs or {}},
            sort_keys=True, ensure_ascii=True,
        ).encode()).hexdigest()
        stages = self.state["stages"]
        previous = stages.get(name, {})
        if not isinstance(previous, dict):
            previous = {}
        self.state["current_stage"] = name
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.reuse_existing = self.legacy or (
            not self.invalidated and previous.get("input_sha256") == signature
            and previous.get("status") in {"failed", "running"})
        reusable = (not self.invalidated and previous.get("status") == "completed"
                    and previous.get("input_sha256") == signature
                    and isinstance(previous.get("outputs"), list) and previous["outputs"])
        if reusable:
            try:
                output_digest = await asyncio.to_thread(
                    _digest, [Path(value) for value in previous["outputs"]], self.root)
                reusable = output_digest == previous.get("output_sha256")
            except (OSError, ValueError, TypeError):
                reusable = False
        if reusable:
            self.upstream = output_digest
            self.save()
            print(f"[Resume] Verified completed stage: {name}")
            return False
        self.invalidated = True
        # Old downstream checkpoints cannot claim completion after an input changed.
        for later in STAGES[STAGES.index(name) + 1:]:
            if isinstance(stages.get(later), dict):
                stages[later]["status"] = "pending"
        stages[name] = {"status": "running", "input_sha256": signature,
                        "attempt": previous.get("attempt", 0) + 1,
                        "started_at": self.state["updated_at"]}
        self.save()
        print(f"\n[Pipeline] Stage: {name}")
        return True

    async def complete(self, name: str, outputs: list[Path]) -> None:
        output_digest = await asyncio.to_thread(_digest, outputs, self.root)
        self.state["stages"][name].update({
            "status": "completed", "outputs": [str(path) for path in outputs],
            "output_sha256": output_digest,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        })
        self.upstream = output_digest
        self.save()

    def failed(self, error: str) -> None:
        name = self.state.get("current_stage")
        if name in self.state["stages"]:
            self.state["stages"][name].update({"status": "failed", "error": error,
                                                "failed_at": datetime.now(timezone.utc).isoformat()})


async def input_digest(path: Path, root: Path) -> str:
    return await asyncio.to_thread(_digest, [path], root)
