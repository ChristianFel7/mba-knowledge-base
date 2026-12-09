from __future__ import annotations

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.chunker import build_chunks
from src.config import Settings
from src.models import IngestReport, SearchResult
from src.parsers import infer_discipline, infer_source_type, is_supported_file, parse_document
from src.providers.embeddings import EmbeddingProvider, OllamaEmbeddingProvider
from src.providers.vectorstore import QdrantVectorStore, VectorStoreProvider


def compute_file_hash(file_path: Path) -> str:
    """Calcula SHA-256 do arquivo em streaming para detecção de alterações."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _relative_source_path(file_path: Path, data_dir: Path) -> str:
    return file_path.resolve().relative_to(data_dir.resolve()).as_posix()


class KnowledgeBasePipeline:
    """Orquestra ingestão incremental (SHA-256), busca semântica e diagnóstico."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        vectorstore: VectorStoreProvider,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vectorstore = vectorstore

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> KnowledgeBasePipeline:
        cfg = settings or Settings.from_env()
        embedder = OllamaEmbeddingProvider(
            base_url=cfg.ollama_url,
            model=cfg.embedding_model,
            batch_size=cfg.embed_batch_size,
        )
        vectorstore = QdrantVectorStore(
            url=cfg.qdrant_url,
            collection_name=cfg.collection_name,
        )
        return cls(settings=cfg, embedder=embedder, vectorstore=vectorstore)

    def _discover_files(self) -> list[Path]:
        if not self.settings.data_dir.exists():
            return []
        ignored = {name.lower() for name in self.settings.ignore_dirs}
        root = self.settings.data_dir.resolve()
        files: list[Path] = []
        for path in self.settings.data_dir.rglob("*"):
            if not is_supported_file(path):
                continue
            rel_dirs = {part.lower() for part in path.resolve().relative_to(root).parts[:-1]}
            if rel_dirs & ignored:
                continue
            files.append(path)
        return sorted(files, key=lambda p: p.as_posix())

    def ingest(self, force: bool = False, prune: bool = False) -> IngestReport:
        """Indexa novos arquivos ou arquivos modificados e opcionalmente remove órfãos."""
        report = IngestReport()
        files = self._discover_files()
        indexed = self.vectorstore.get_indexed_files()
        seen_sources: set[str] = set()

        for idx, file_path in enumerate(files, start=1):
            source_path = _relative_source_path(file_path, self.settings.data_dir)
            seen_sources.add(source_path)

            try:
                file_hash = compute_file_hash(file_path)
                existing = indexed.get(source_path)
                if not force and existing and existing.get("file_hash") == file_hash:
                    report.skipped_files += 1
                    continue

                sections = parse_document(file_path)
                if not sections:
                    if existing:
                        self.vectorstore.delete_by_source(source_path)
                    report.skipped_files += 1
                    continue

                chunks = build_chunks(
                    sections,
                    source_path=source_path,
                    filename=file_path.name,
                    discipline=infer_discipline(file_path, self.settings.data_dir),
                    source_type=infer_source_type(file_path),
                    file_hash=file_hash,
                    ingested_at=datetime.now(timezone.utc).isoformat(),
                    chunk_size=self.settings.chunk_size,
                    chunk_overlap=self.settings.chunk_overlap,
                )
                if not chunks:
                    report.skipped_files += 1
                    continue

                print(
                    f"[{idx}/{len(files)}] Indexando {source_path} ({len(chunks)} chunks)...",
                    file=sys.stderr,
                    flush=True,
                )
                vectors = self.embedder.embed([chunk.text for chunk in chunks])
                self.vectorstore.ensure_collection(vector_size=len(vectors[0]))

                if existing:
                    self.vectorstore.delete_by_source(source_path)

                self.vectorstore.upsert_chunks(chunks, vectors)
                report.processed_files += 1
                report.total_chunks_upserted += len(chunks)
            except Exception as exc:
                report.errors.append(f"{source_path}: {exc}")

        if prune:
            for orphan_source in sorted(set(indexed.keys()) - seen_sources):
                try:
                    self.vectorstore.delete_by_source(orphan_source)
                    report.deleted_files += 1
                except Exception as exc:
                    report.errors.append(f"prune {orphan_source}: {exc}")

        return report

    def search(
        self,
        query: str,
        top_k: int = 5,
        discipline: str | None = None,
        source_type: str | None = None,
    ) -> list[SearchResult]:
        """Executa busca semântica sobre os chunks indexados."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        query_vector = self.embedder.embed_query(cleaned_query)
        return self.vectorstore.search(
            query_vector=query_vector,
            top_k=max(1, top_k),
            discipline=discipline or None,
            source_type=source_type or None,
        )

    def list_disciplines(self) -> list[str]:
        """Retorna a lista ordenada de disciplinas indexadas."""
        return self.vectorstore.list_disciplines()

    def status(self) -> dict[str, object]:
        """Retorna estado dos provedores, disciplinas e documentos indexados."""
        qdrant_stats = self.vectorstore.stats()
        embedder_health = self.embedder.health()
        indexed = self.vectorstore.get_indexed_files() if qdrant_stats.get("ok") else {}

        disciplines = sorted(
            {str(meta.get("discipline", "geral")) for meta in indexed.values()}
        )
        local_files = self._discover_files()

        return {
            "qdrant": qdrant_stats,
            "embedder": embedder_health,
            "data_dir": str(self.settings.data_dir),
            "local_files_count": len(local_files),
            "indexed_files_count": len(indexed),
            "indexed_chunks_count": qdrant_stats.get("points_count", 0),
            "disciplines": disciplines,
            "indexed_files": indexed,
        }
