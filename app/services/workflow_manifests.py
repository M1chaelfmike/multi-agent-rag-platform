"""Code-owned descriptors for graph versions and their configurable model slots."""
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.chat import Contract, Key
from app.schemas.model_dispatch import ModelFeature
from app.services.model_availability import DirectoryError

Capability = Literal["chat", "vlm_caption"]
LEGACY_GRAPH_VERSION = "legacy"
DEFAULT_PROFILE = "default"
PRIMARY_BINDING = "primary"


class ModelSlot(Contract):
    binding_key: Key = PRIMARY_BINDING
    capability: Capability
    required_features: tuple[ModelFeature, ...] = ()


class WorkflowNode(Contract):
    node_key: Key
    description: str = Field(default="", max_length=2000)
    model_slots: tuple[ModelSlot, ...] = ()

    @model_validator(mode="after")
    def unique_slots(self):
        if len({slot.binding_key for slot in self.model_slots}) != len(self.model_slots):
            raise ValueError("Duplicate model slot")
        return self


class WorkflowManifest(Contract):
    graph_key: Key
    graph_version: Key
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    kind: Literal["registered", "test", "legacy"] = "registered"
    nodes: tuple[WorkflowNode, ...] = ()

    @model_validator(mode="after")
    def unique_nodes(self):
        if len({node.node_key for node in self.nodes}) != len(self.nodes):
            raise ValueError("Duplicate workflow node")
        return self

    def slot(self, node_key, binding_key):
        for node in self.nodes:
            if node.node_key == node_key:
                for slot in node.model_slots:
                    if slot.binding_key == binding_key:
                        return slot
        raise DirectoryError("WORKFLOW_MODEL_SLOT_NOT_DECLARED", 422)


_manifests: dict[tuple[str, str], WorkflowManifest] = {}


def register_workflow(manifest: WorkflowManifest) -> None:
    key = (manifest.graph_key, manifest.graph_version)
    if manifest.kind == "legacy" or manifest.graph_version == LEGACY_GRAPH_VERSION or key in _manifests:
        raise ValueError("Workflow graph version is reserved or already registered")
    _manifests[key] = manifest


def list_workflows():
    return [_manifests[key] for key in sorted(_manifests)]


def get_workflow(graph_key, graph_version):
    if (graph_key, graph_version) not in _manifests:
        raise DirectoryError("WORKFLOW_VERSION_NOT_REGISTERED", 404)
    return _manifests[graph_key, graph_version]
