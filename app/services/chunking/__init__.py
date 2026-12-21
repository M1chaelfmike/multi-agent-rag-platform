"""S7.3-A chunking core: strategies, shared contracts, and input interfaces."""

from app.services.chunking.contracts import (
    IMPLEMENTATION_REV,
    METADATA_SCHEMA_REV,
    ChunkOutput,
    ChunkingStrategy,
    ChunkingStrategyError,
    StrategyConfigError,
    StrategyNotFoundError,
    StrategyUnavailableError,
    TokenizerUnavailableError,
    sha256_bytes,
)
from app.services.chunking.markdown_input import MarkdownInput, MarkdownInputAdapter
from app.services.chunking.native import CdpNativeStrategy
from app.services.chunking.recursive import RecursiveTextStrategy
from app.services.chunking.registry import (
    ChunkingStrategyRegistry,
    StrategyInfo,
    build_default_registry,
)
from app.services.chunking.token_window import (
    TOKEN_WINDOW_IMPLEMENTATION_REV,
    TokenWindowStrategy,
)
from app.services.chunking.tokenizer import (
    EncodedToken,
    HuggingFaceOfflineTokenizerAdapter,
    OfflineTokenizerResourceError,
    OfflineTokenizerSpec,
    QWEN3_EMBEDDING_0_6B,
    TokenizerAdapter,
    TokenizerAlignmentError,
    TokenizerIdentity,
    load_offline_tokenizer,
)

__all__ = [
    "CdpNativeStrategy",
    "ChunkOutput",
    "ChunkingStrategy",
    "ChunkingStrategyError",
    "ChunkingStrategyRegistry",
    "EncodedToken",
    "HuggingFaceOfflineTokenizerAdapter",
    "IMPLEMENTATION_REV",
    "METADATA_SCHEMA_REV",
    "MarkdownInput",
    "MarkdownInputAdapter",
    "RecursiveTextStrategy",
    "OfflineTokenizerResourceError",
    "OfflineTokenizerSpec",
    "QWEN3_EMBEDDING_0_6B",
    "StrategyConfigError",
    "StrategyInfo",
    "StrategyNotFoundError",
    "StrategyUnavailableError",
    "TokenWindowStrategy",
    "TOKEN_WINDOW_IMPLEMENTATION_REV",
    "TokenizerAdapter",
    "TokenizerAlignmentError",
    "TokenizerIdentity",
    "TokenizerUnavailableError",
    "build_default_registry",
    "load_offline_tokenizer",
    "sha256_bytes",
]
