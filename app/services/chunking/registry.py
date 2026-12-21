"""Lightweight static registry for the three S7.3 chunking strategies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import re

from app.services.chunking.contracts import (
    ChunkOutput,
    ChunkingStrategy,
    StrategyNotFoundError,
    StrategyUnavailableError,
    StrategyConfigError,
    LEGACY_IMPLEMENTATION_REV,
    STRUCTURE_REV,
    QUALITY_REV, SECTION_REV, TABLE_REV, FIGURE_REV, BUDGET_REV, REPAIR_REV, COMPACT_REV,
)


_STRATEGY_ID = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


@dataclass(frozen=True, slots=True)
class StrategyInfo:
    strategy_id: str
    strategy_rev: str
    implementation_rev: str
    display_name: str
    description: str
    available: bool
    unavailable_reason: str | None
    config_fields: Mapping[str, Mapping[str, object]]


class ChunkingStrategyRegistry:
    """Explicit in-memory registry; no plugins, entry points, or dynamic loading."""

    def __init__(self, strategies: Iterable[ChunkingStrategy] = ()) -> None:
        self._strategies: dict[str, ChunkingStrategy] = {}
        for strategy in strategies:
            self.register(strategy)

    def register(self, strategy: ChunkingStrategy) -> None:
        if not isinstance(strategy, ChunkingStrategy):
            raise TypeError("strategy does not implement ChunkingStrategy")
        if not _STRATEGY_ID.fullmatch(strategy.strategy_id):
            raise ValueError("strategy_id must be a lowercase snake_case identifier")
        if not isinstance(strategy.implementation_rev, str) or not strategy.implementation_rev:
            raise ValueError("implementation_rev must be a non-empty string")
        if strategy.strategy_id in self._strategies:
            raise ValueError(f"Strategy already registered: {strategy.strategy_id}")
        self._strategies[strategy.strategy_id] = strategy

    def get(self, strategy_id: str, implementation_rev: str | None = None) -> ChunkingStrategy:
        try:
            strategy = self._strategies[strategy_id]
        except KeyError as exc:
            raise StrategyNotFoundError(f"Unknown chunking strategy: {strategy_id}") from exc
        if implementation_rev is None or implementation_rev == strategy.implementation_rev:
            return strategy
        if implementation_rev == QUALITY_REV and strategy_id == "cdp_native":
            from .quality import QualityNative
            return QualityNative()
        if implementation_rev == SECTION_REV and strategy_id == "cdp_native":
            from .sections import SectionNative
            return SectionNative()
        if implementation_rev == TABLE_REV and strategy_id == "cdp_native":
            from .tables import TableNative
            return TableNative()
        if implementation_rev == FIGURE_REV and strategy_id == "cdp_native":
            from .figures import FigureNative
            return FigureNative()
        if implementation_rev == COMPACT_REV and strategy_id == "cdp_native":
            from .compact_native import CompactNative
            return CompactNative()
        if implementation_rev == REPAIR_REV and strategy_id == "cdp_native":
            from .structural_repair import RepairedNative
            return RepairedNative()
        if implementation_rev == BUDGET_REV and strategy_id == "cdp_native":
            from .budget_native import BudgetNative
            return BudgetNative()
        # Only persisted accepted snapshots select a historical engine. Never
        # change the shared registry instance while another job is running.
        from copy import copy
        from .token_window import LEGACY_TOKEN_REV
        token = strategy_id == "token_window"
        if implementation_rev not in (STRUCTURE_REV, LEGACY_TOKEN_REV if token else LEGACY_IMPLEMENTATION_REV):
            raise StrategyConfigError("CHUNK_SNAPSHOT_MISMATCH")
        legacy = copy(strategy)
        legacy.implementation_rev = implementation_rev
        if token:
            legacy.strategy_rev = implementation_rev + "+" + strategy.strategy_rev.split("+", 1)[1]
        return legacy

    def business_info(self) -> StrategyInfo:
        """One public policy. Keep unversioned low-level lookups for pre-policy replay."""
        from app.services.retrieval_text import tokenizer
        from .contracts import TokenizerUnavailableError

        info = self.info("cdp_native", COMPACT_REV)
        # E4 is an admission default, not a change to the F1.2 engine's implicit options.
        defaults = dict(min_tokens=120, target_tokens=768, max_tokens=1536, overlap_tokens=32)
        specs = {k: dict(v, default=defaults[k]) if k in defaults else dict(v)
                 for k, v in info.config_fields.items()}
        try:
            tokenizer()
        except (TokenizerUnavailableError, OSError):
            info = replace(info, available=False, unavailable_reason="Offline tokenizer unavailable")
        return replace(info, display_name="CDP Native V2",
                       description="结构化切分。仅强制 Token 窗口使用 overlap_tokens，自然边界不重叠。",
                       config_fields=specs)

    def list_strategies(self) -> tuple[StrategyInfo, ...]:
        return tuple(self._info(strategy) for strategy in self._strategies.values())

    def info(self, strategy_id: str, implementation_rev: str | None = None) -> StrategyInfo:
        return self._info(self.get(strategy_id, implementation_rev))

    def chunk(
        self,
        strategy_id: str,
        markdown: str,
        config: Mapping[str, object] | None = None,
    ) -> tuple[ChunkOutput, ...]:
        strategy = self.get(strategy_id)
        if not strategy.available:
            raise StrategyUnavailableError(
                strategy.unavailable_reason
                or f"Chunking strategy is unavailable: {strategy.strategy_id}"
            )
        return strategy.chunk(markdown, config)

    @staticmethod
    def _info(strategy: ChunkingStrategy) -> StrategyInfo:
        return StrategyInfo(
            strategy_id=strategy.strategy_id,
            strategy_rev=strategy.strategy_rev,
            implementation_rev=strategy.implementation_rev,
            display_name=strategy.display_name,
            description=strategy.description,
            available=strategy.available,
            unavailable_reason=strategy.unavailable_reason,
            config_fields={
                key: dict(value) for key, value in strategy.config_fields.items()
            },
        )


def build_default_registry() -> ChunkingStrategyRegistry:
    from app.services.chunking.native import CdpNativeStrategy
    from app.services.chunking.recursive import RecursiveTextStrategy
    from app.services.chunking.token_window import TokenWindowStrategy

    return ChunkingStrategyRegistry(
        (CdpNativeStrategy(), RecursiveTextStrategy(), TokenWindowStrategy())
    )
