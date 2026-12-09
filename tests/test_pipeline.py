from __future__ import annotations

from pathlib import Path

from src.config import Settings
from src.models import SearchResult, TextChunk
from src.pipeline import KnowledgeBasePipeline
from src.providers.embeddings import EmbeddingProvider
from src.providers.vectorstore import VectorStoreProvider


class FakeEmbedder(EmbeddingProvider):
    """Gera vetores determinísticos simples baseados em palavras-chave para testes."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float("wacc" in lower or "capital" in lower),
                    float("porter" in lower or "estrategia" in lower),
                    float(len(lower) % 10) / 10.0 + 0.1,
                ]
            )
        return vectors

    def health(self) -> dict[str, object]:
        return {"ok": True, "provider": "fake", "model": "fake-embed", "model_available": True}


class InMemoryVectorStore(VectorStoreProvider):
    def __init__(self) -> None:
        self.vector_size: int | None = None
        self.items: dict[str, tuple[TextChunk, list[float]]] = {}

    def ensure_collection(self, vector_size: int) -> None:
        self.vector_size = vector_size

    def upsert_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> None:
        for chunk, vector in zip(chunks, vectors):
            self.items[chunk.chunk_id] = (chunk, vector)

    def delete_by_source(self, source_path: str) -> None:
        to_delete = [cid for cid, (chunk, _) in self.items.items() if chunk.source_path == source_path]
        for cid in to_delete:
            del self.items[cid]

    def get_indexed_files(self) -> dict[str, dict[str, object]]:
        indexed: dict[str, dict[str, object]] = {}
        for chunk, _ in self.items.values():
            if chunk.source_path not in indexed:
                indexed[chunk.source_path] = {
                    "file_hash": chunk.file_hash,
                    "discipline": chunk.discipline,
                    "source_type": chunk.source_type,
                    "filename": chunk.filename,
                    "chunks": 0,
                }
            indexed[chunk.source_path]["chunks"] = int(indexed[chunk.source_path]["chunks"]) + 1
        return indexed

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        discipline: str | None = None,
        source_type: str | None = None,
    ) -> list[SearchResult]:
        scored: list[SearchResult] = []
        for chunk, vector in self.items.values():
            if discipline and chunk.discipline != discipline:
                continue
            if source_type and chunk.source_type != source_type:
                continue
            dot = sum(a * b for a, b in zip(query_vector, vector))
            scored.append(
                SearchResult(
                    score=dot,
                    text=chunk.text,
                    source_path=chunk.source_path,
                    filename=chunk.filename,
                    discipline=chunk.discipline,
                    source_type=chunk.source_type,
                    page=chunk.page,
                    timestamp=chunk.timestamp,
                    chunk_index=chunk.chunk_index,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, object]:
        return {
            "ok": True,
            "provider": "memory",
            "collection": "test",
            "collection_exists": self.vector_size is not None,
            "points_count": len(self.items),
        }


def _make_pipeline(data_dir: Path) -> KnowledgeBasePipeline:
    settings = Settings(
        qdrant_url="http://unused",
        ollama_url="http://unused",
        embedding_model="fake-embed",
        collection_name="test",
        data_dir=data_dir,
        chunk_size=300,
        chunk_overlap=50,
        embed_batch_size=8,
    )
    return KnowledgeBasePipeline(settings, FakeEmbedder(), InMemoryVectorStore())


def test_ingest_incremental_update_and_prune(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    (data_dir / "financas").mkdir(parents=True)
    (data_dir / "estrategia").mkdir(parents=True)

    f_fin = data_dir / "financas" / "aula01.txt"
    f_est = data_dir / "estrategia" / "aula02.md"
    f_fin.write_text("Custo de capital WACC no valuation.", encoding="utf-8")
    f_est.write_text("Cinco forcas de Porter em estrategia.", encoding="utf-8")

    pipeline = _make_pipeline(data_dir)

    # 1. Primeira ingestão
    first = pipeline.ingest()
    assert first.processed_files == 2
    assert first.skipped_files == 0
    assert first.errors == []

    # 2. Segunda ingestão sem alterações deve pular ambos
    second = pipeline.ingest()
    assert second.processed_files == 0
    assert second.skipped_files == 2

    # 3. Edição de um arquivo reprocessa apenas ele
    f_fin.write_text("Custo de capital WACC e CAPM atualizados.", encoding="utf-8")
    third = pipeline.ingest()
    assert third.processed_files == 1
    assert third.skipped_files == 1

    # 4. Remoção com prune=True limpa o arquivo órfão
    f_est.unlink()
    fourth = pipeline.ingest(prune=True)
    assert fourth.deleted_files == 1
    assert list(pipeline.status()["indexed_files"].keys()) == ["financas/aula01.txt"]


def test_search_with_discipline_filter(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    (data_dir / "financas").mkdir(parents=True)
    (data_dir / "estrategia").mkdir(parents=True)

    (data_dir / "financas" / "aula01.txt").write_text("Calculo do WACC e capital.", encoding="utf-8")
    (data_dir / "estrategia" / "aula02.txt").write_text("Analise de Porter.", encoding="utf-8")

    pipeline = _make_pipeline(data_dir)
    pipeline.ingest()

    results = pipeline.search("WACC", discipline="financas")
    assert len(results) == 1
    assert results[0].discipline == "financas"
    assert "WACC" in results[0].text
