"""One host owns a live Run. Shallow-copied branches share this reservation state."""
from dataclasses import dataclass, field

from .policies._model import OutputError
from .policies.evaluation import Assessment
from .policies.intent import Intent
from .policies.rewrite import RewriteOutput
from .policies.verification import SemanticCheck

RECOVERABLE = frozenset({
    "JSON_SYNTAX_INVALID", "JSON_ROOT_NOT_OBJECT", "OUTPUT_FIELD_MISSING",
    "OUTPUT_TYPE_INVALID", "OUTPUT_ENUM_INVALID", "OUTPUT_EXTRA_FIELD",
})


def validate_output(key, raw):
    """Run the same strict parsers before the caller can commit a plan or execute an action."""
    if key == "orchestrator":
        from .agents.decisions import Call, Proposal
        decision = Proposal.parse(raw).value
        if isinstance(decision, Call):
            decision.validated_intent()
    elif key in ("research", "analysis"):
        from .agents.specialists import Decision
        Decision.parse(raw)
    else:
        {"intent": Intent, "rewrite": RewriteOutput, "evaluation": Assessment,
         "verification": SemanticCheck}[key].parse(raw)


@dataclass
class OutputRecovery:
    remaining: int = 2
    draft_started: bool = False
    rejected: dict = field(default_factory=dict)

    def reserve(self, execution, logical_id, attempt, exc, budget=None):
        # No await between testing the shared allowance and charging the step.
        diagnostic = exc.diagnostic
        code = diagnostic["code"]
        path = diagnostic.get("path", "$")
        stage = diagnostic["stage"]
        self.rejected.setdefault(execution, []).append(dict(
            logical_id=str(logical_id), attempt=attempt, code=code, stage=stage, path=path))
        if (attempt != 1 or not self.remaining or self.draft_started or code not in RECOVERABLE
                or stage not in ("gateway", "schema") or path == "tool" and code == "OUTPUT_ENUM_INVALID"
                or not isinstance(exc, OutputError) and not (exc.completed and exc.recoverable)):
            return False
        if budget is not None:
            if not budget.steps:
                return False
            budget.spend()
        self.remaining -= 1
        return True

    def outputs(self, execution, data=None):
        failures = self.rejected.get(execution)
        return dict(data or {}, rejected_outputs=failures) if failures else data
