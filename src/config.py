from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Configurações da aplicação carregadas a partir de variáveis de ambiente."""

    qdrant_url: str
    ollama_url: str
    embedding_model: str
    collection_name: str
    data_dir: Path
    chunk_size: int
    chunk_overlap: int
    embed_batch_size: int
    ignore_dirs: tuple[str, ...] = ()
    llm_model: str='qwen3.5:2b'

    @classmethod
    def from_env(cls) -> Settings:
        """Constrói uma instância de Settings usando variáveis de ambiente e defaults."""
        return cls(
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "bge-m3"),
            collection_name=os.getenv("QDRANT_COLLECTION", "mba_notes"),
            data_dir=Path(os.getenv("DATA_DIR", "/app/data/raw")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", "16")),
            ignore_dirs=tuple(
                item.strip() for item in os.getenv("IGNORE_DIRS", "").split(",") if item.strip()
            ),
            llm_model=os.getenv("LLM_MODEL", "qwen3.5:2b")
        )
