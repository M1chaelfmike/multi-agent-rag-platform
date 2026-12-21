"""Descriptors for isolated acceptance only."""
from app.services.workflow_manifests import ModelSlot, WorkflowManifest, WorkflowNode, register_workflow


def descriptors(first="fixture-a", second="fixture-b"):
    return (
        WorkflowManifest(graph_key=first, graph_version="v1", title="Fixture Workflow A", kind="test", nodes=(
            WorkflowNode(node_key="query-rewrite", description="Test node with two model roles.", model_slots=(
                ModelSlot(capability="chat"), ModelSlot(binding_key="review", capability="chat"),
            )),
            WorkflowNode(node_key="tool", description="Test node without a model."),
        )),
        WorkflowManifest(graph_key=second, graph_version="v1", title="Fixture Workflow B", kind="test", nodes=(
            WorkflowNode(node_key="query-rewrite", description="Same node key, independent binding.", model_slots=(
                ModelSlot(capability="chat"),
            )),
        )),
    )


def register_fixtures():
    for manifest in descriptors():
        register_workflow(manifest)
