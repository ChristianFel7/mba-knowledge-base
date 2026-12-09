from __future__ import annotations

import math
from abc import ABC, abstractmethod

import httpx


class EmbeddingProvider(ABC):
    """Contrato comum para provedores de embeddings (Local Ollama ou AWS Bedrock)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Gera vetores de embedding para uma lista de textos."""

    def embed_query(self, text: str) -> list[float]:
        """Gera vetor de embedding para uma consulta individual."""
        vectors = self.embed([text])
        if not vectors:
            raise RuntimeError("Provedor de embeddings retornou lista vazia para a consulta.")
        return vectors[0]

    @abstractmethod
    def health(self) -> dict[str, object]:
        """Verifica disponibilidade do serviço e do modelo configurado."""


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Provedor local de embeddings usando Ollama (/api/embed)."""

    def __init__(
        self,
        base_url: str,
        model: str = "bge-m3",
        batch_size: int = 16,
        timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.batch_size = max(1, batch_size)
        self._client = httpx.Client(timeout=timeout)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            data = response.json()
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Resposta inesperada do Ollama /api/embed: esperado {len(batch)} vetores."
                )
            for idx, vec in enumerate(embeddings):
                if not isinstance(vec, list) or not all(
                    isinstance(val, (int, float)) and math.isfinite(val) for val in vec
                ):
                    raise RuntimeError(
                        f"Ollama retornou valores inválidos (NaN/Inf) no embedding {start + idx}."
                    )
                norm = math.sqrt(sum(val * val for val in vec))
                if norm <= 1e-9:
                    raise RuntimeError(
                        f"Ollama retornou vetor nulo (norma {norm}) no embedding {start + idx}."
                    )
            all_embeddings.extend(embeddings)
        return all_embeddings

    def health(self) -> dict[str, object]:
        try:
            response = self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            models = [item.get("name", "") for item in response.json().get("models", [])]
            model_available = any(
                name == self.model or name.startswith(f"{self.model}:") for name in models
            )
            return {
                "ok": True,
                "provider": "ollama",
                "model": self.model,
                "model_available": model_available,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "ollama",
                "model": self.model,
                "model_available": False,
                "error": str(exc),
            }


# Referência para a fase AWS (mantendo a mesma interface EmbeddingProvider):
#
# class BedrockEmbeddingProvider(EmbeddingProvider):
#     """Provedor equivalente na AWS usando Amazon Bedrock Runtime.
#
#     Modelos recomendados para conteúdo em PT-BR:
#     - cohere.embed-multilingual-v3 (1024 dimensões)
#     - amazon.titan-embed-text-v2:0 (256/512/1024 dimensões)
#     """
#
#     def __init__(self, region_name: str, model_id: str = "cohere.embed-multilingual-v3") -> None:
#         import boto3
#         self.client = boto3.client("bedrock-runtime", region_name=region_name)
#         self.model_id = model_id
#
#     def embed(self, texts: list[str]) -> list[list[float]]:
#         # Chamaria invoke_model em lotes respeitando o contrato do modelo escolhido
#         raise NotImplementedError
#
#     def health(self) -> dict[str, object]:
#         return {"ok": True, "provider": "bedrock", "model": self.model_id}
