"""
config.py — Central configuration for the Semantic Search / Q&A System
"""

from pathlib import Path
from dataclasses import dataclass, field

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "sample_data"
CHROMA_DIR = BASE_DIR / "chroma_db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)


@dataclass
class EmbeddingConfig:
    model_name: str  = "all-MiniLM-L6-v2"
    batch_size: int  = 64
    device:     str  = "cpu"
    normalize_embeddings: bool = True


@dataclass
class VectorStoreConfig:
    collection_name: str = "semantic_search_docs"
    persist_dir:     str = str(CHROMA_DIR)
    distance_metric: str = "cosine"


@dataclass
class ChunkingConfig:
    chunk_size:    int = 300
    chunk_overlap: int = 50
    min_chunk_len: int = 30


@dataclass
class RetrievalConfig:
    top_k:        int   = 10
    final_top_k:  int   = 5
    hybrid_alpha: float = 0.7
    use_reranker: bool  = True


@dataclass
class RerankerConfig:
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device:     str = "cpu"


@dataclass
class OllamaConfig:
    base_url: str  = "http://localhost:11434"
    model:    str  = "llama3"
    enabled:  bool = False


@dataclass
class EvalConfig:
    k_values: list = field(default_factory=lambda: [1, 3, 5, 10])


@dataclass
class AppConfig:
    embedding:    EmbeddingConfig   = field(default_factory=EmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    chunking:     ChunkingConfig    = field(default_factory=ChunkingConfig)
    retrieval:    RetrievalConfig   = field(default_factory=RetrievalConfig)
    reranker:     RerankerConfig    = field(default_factory=RerankerConfig)
    ollama:       OllamaConfig      = field(default_factory=OllamaConfig)
    evaluation:   EvalConfig        = field(default_factory=EvalConfig)


CONFIG = AppConfig()