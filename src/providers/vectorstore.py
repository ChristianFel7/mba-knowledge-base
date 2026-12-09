from __future__ import annotations

from abc import ABC, abstractmethod

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from src.models import SearchResult, TextChunk


class VectorStoreProvider(ABC):
    """Contrato comum para bancos vetoriais (Qdrant local ou OpenSearch/S3 Vectors na AWS)."""

    @abstractmethod
    def ensure_collection(self, vector_size: int) -> None:
        """Garante que a coleção/índice exista com a dimensão informada."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> None:
        """Insere ou atualiza chunks e seus vetores."""

    @abstractmethod
    def delete_by_source(self, source_path: str) -> None:
        """Remove todos os chunks pertencentes a um source_path."""

    @abstractmethod
    def get_indexed_files(self) -> dict[str, dict[str, object]]:
        """Retorna mapa {source_path: {file_hash, discipline, source_type, filename, chunks}}."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        discipline: str | None = None,
        source_type: str | None = None,
    ) -> list[SearchResult]:
        """Executa busca por similaridade com filtros opcionais de metadados."""

    @abstractmethod
    def stats(self) -> dict[str, object]:
        """Retorna status e contadores básicos da coleção."""

    def list_disciplines(self) -> list[str]:
        """Lista as disciplinas únicas indexadas."""
        indexed = self.get_indexed_files()
        return sorted({str(meta.get("discipline", "geral")) for meta in indexed.values()})


class QdrantVectorStore(VectorStoreProvider):
    """Implementação local do VectorStoreProvider usando Qdrant."""

    def __init__(self, url: str, collection_name: str = "mba_notes") -> None:
        self.url = url
        self.collection_name = collection_name
        self.client = QdrantClient(url=url, timeout=30.0)

    def _collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection_name))

    def ensure_collection(self, vector_size: int) -> None:
        if self._collection_exists():
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        for field in ("source_path", "discipline", "source_type"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        vectors: list[list[float]],
        batch_size: int = 128,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Quantidade de chunks e vetores deve ser idêntica.")
        if not chunks:
            return

        points = [
            PointStruct(id=chunk.chunk_id, vector=vector, payload=chunk.to_payload())
            for chunk, vector in zip(chunks, vectors)
        ]
        for start in range(0, len(points), max(1, batch_size)):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + max(1, batch_size)],
                wait=True,
            )

    def delete_by_source(self, source_path: str) -> None:
        if not self._collection_exists():
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="source_path", match=MatchValue(value=source_path))]
                )
            ),
            wait=True,
        )

    def get_indexed_files(self) -> dict[str, dict[str, object]]:
        if not self._collection_exists():
            return {}

        indexed: dict[str, dict[str, object]] = {}
        offset = None

        while True:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                source_path = str(payload.get("source_path", ""))
                if not source_path:
                    continue
                if source_path not in indexed:
                    indexed[source_path] = {
                        "file_hash": payload.get("file_hash", ""),
                        "discipline": payload.get("discipline", "geral"),
                        "source_type": payload.get("source_type", ""),
                        "filename": payload.get("filename", ""),
                        "chunks": 0,
                    }
                indexed[source_path]["chunks"] = int(indexed[source_path]["chunks"]) + 1

            if next_offset is None:
                break
            offset = next_offset

        return indexed

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        discipline: str | None = None,
        source_type: str | None = None,
    ) -> list[SearchResult]:
        if not self._collection_exists():
            return []

        conditions: list[FieldCondition] = []
        if discipline:
            conditions.append(FieldCondition(key="discipline", match=MatchValue(value=discipline)))
        if source_type:
            conditions.append(FieldCondition(key="source_type", match=MatchValue(value=source_type)))

        query_filter = Filter(must=conditions) if conditions else None
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[SearchResult] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                SearchResult(
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    source_path=str(payload.get("source_path", "")),
                    filename=str(payload.get("filename", "")),
                    discipline=str(payload.get("discipline", "geral")),
                    source_type=str(payload.get("source_type", "")),
                    page=payload.get("page"),
                    timestamp=payload.get("timestamp"),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return results

    def stats(self) -> dict[str, object]:
        try:
            exists = self._collection_exists()
            if not exists:
                return {
                    "ok": True,
                    "provider": "qdrant",
                    "collection": self.collection_name,
                    "collection_exists": False,
                    "points_count": 0,
                }
            info = self.client.get_collection(self.collection_name)
            return {
                "ok": True,
                "provider": "qdrant",
                "collection": self.collection_name,
                "collection_exists": True,
                "points_count": int(info.points_count or 0),
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "qdrant",
                "collection": self.collection_name,
                "collection_exists": False,
                "points_count": 0,
                "error": str(exc),
            }

    def list_disciplines(self) -> list[str]:
        if not self._collection_exists():
            return []
        try:
            res = self.client.facet(
                collection_name=self.collection_name,
                key="discipline",
                exact=False,
            )
            return sorted(str(hit.value) for hit in res.hits if hit.value)
        except Exception:
            return super().list_disciplines()
