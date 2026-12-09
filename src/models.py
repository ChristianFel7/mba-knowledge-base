from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class DocumentSection:
    """Seção extraída de um arquivo (página de PDF ou bloco de transcrição)."""

    text: str
    page: int | None = None
    timestamp: str | None = None


@dataclass(frozen=True)
class TextChunk:
    """Fragmento indexável com metadados de origem e integridade."""

    chunk_id: str
    text: str
    source_path: str
    filename: str
    discipline: str
    source_type: str
    page: int | None
    timestamp: str | None
    chunk_index: int
    file_hash: str
    ingested_at: str

    def to_payload(self) -> dict[str, object]:
        """Converte o chunk para o payload armazenado no banco vetorial."""
        return asdict(self)


@dataclass(frozen=True)
class SearchResult:
    """Resultado de busca semântica retornado pelo banco vetorial."""

    score: float
    text: str
    source_path: str
    filename: str
    discipline: str
    source_type: str
    page: int | None
    timestamp: str | None
    chunk_index: int

    def to_dict(self) -> dict[str, object]:
        """Serializa o resultado para resposta JSON/CLI."""
        return asdict(self)


@dataclass
class IngestReport:
    """Resumo de execução de uma rodada de ingestão."""

    processed_files: int = 0
    skipped_files: int = 0
    deleted_files: int = 0
    total_chunks_upserted: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        """Serializa o relatório para resposta JSON."""
        return asdict(self)
