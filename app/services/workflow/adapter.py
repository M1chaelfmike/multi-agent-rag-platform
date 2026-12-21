"""The sole bridge between the fixed graph and C2's per-node services."""
from .interfaces import Halt, Request, Step
from .nodes import answers, context, retrieval


class ServiceAdapter:
    async def execute(self, key, request: Request, runtime) -> Step:
        prior = request.previous
        async with runtime.node_context(request) as ctx:
            if key == "rewrite":
                return await answers.rewrite(ctx)
            if key == "retrieval":
                return await retrieval.retrieve(ctx, prior["rewrite"])
            if key == "rerank":
                return await retrieval.rerank(ctx, prior["retrieval"])
            if key == "context":
                return await context.prepare(ctx, prior["rerank"])
            if key == "evaluation":
                return await answers.evaluation(ctx, request, prior["context"])
            if key == "generation":
                return await answers.generate(ctx, request, prior["context"], prior["evaluation"])
            if key == "verification":
                return await answers.verification(ctx, request, prior["context"], prior["evaluation"])
        raise Halt("UNKNOWN_RAG_STEP")

    async def check_delivery(self, request, runtime):
        async with runtime.node_context(request) as ctx:
            await retrieval.recheck(ctx, request.previous["retrieval"])
