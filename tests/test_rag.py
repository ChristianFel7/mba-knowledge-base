from __future__ import annotations

from src.models import SearchResult
from src.rag import RAGService


class FakePipeline:
    """Pipeline simulado para testar roteamento, fallback e montagem de resposta."""

    def __init__(self, disciplines: list[str], results_by_discipline: dict[str | None, list[SearchResult]]) -> None:
        self._disciplines = disciplines
        self._results_by_discipline = results_by_discipline
        self.search_calls: list[dict[str, object]] = []

    def list_disciplines(self) -> list[str]:
        return list(self._disciplines)

    def search(
        self,
        query: str,
        top_k: int = 5,
        discipline: str | None = None,
        source_type: str | None = None,
    ) -> list[SearchResult]:
        self.search_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "discipline": discipline,
                "source_type": source_type,
            }
        )
        return self._results_by_discipline.get(discipline, [])[:top_k]


class FakeChatProvider:
    """Chat provider simulado para testar chamadas JSON do router e geração RAG."""

    def __init__(self, json_response: dict[str, object], answer_text: str = "Resposta simulada [1].") -> None:
        self.model = "fake-qwen"
        self.json_response = json_response
        self.answer_text = answer_text
        self.json_calls = 0
        self.generate_calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        self.json_calls += 1
        return self.json_response

    def generate(self, system_prompt: str, user_prompt: str, think: bool = False) -> tuple[str, str | None]:
        self.generate_calls += 1
        return self.answer_text, None


def _sample_result(discipline: str, text: str) -> SearchResult:
    return SearchResult(
        score=0.81,
        text=text,
        source_path=f"{discipline}/slides.pdf",
        filename="slides.pdf",
        discipline=discipline,
        source_type="pdf",
        page=24,
        timestamp=None,
        chunk_index=0,
    )


def test_auto_route_normalizes_discipline_and_expands_query() -> None:
    pipeline = FakePipeline(
        disciplines=["Fundamentos de Estatistica", "Social Network Analysis"],
        results_by_discipline={
            "Social Network Analysis": [
                _sample_result("Social Network Analysis", "Centralidade mede importância de um nó na rede.")
            ]
        },
    )
    chat = FakeChatProvider(
        json_response={
            "discipline": "social network analysis",
            "search_query": "centralidade grafo rede nó",
        }
    )
    rag = RAGService(pipeline=pipeline, chat_provider=chat)  # type: ignore[arg-type]

    result = rag.ask("o que e centralidade em grafo?")
    assert chat.json_calls == 1
    assert result.routed_discipline == "Social Network Analysis"
    assert result.search_query == "centralidade grafo rede nó"
    assert pipeline.search_calls[0]["discipline"] == "Social Network Analysis"
    assert pipeline.search_calls[0]["query"] == "centralidade grafo rede nó"
    assert len(result.sources) == 1


def test_explicit_discipline_skips_router() -> None:
    pipeline = FakePipeline(
        disciplines=["Fundamentos de Estatistica", "Social Network Analysis"],
        results_by_discipline={
            "Fundamentos de Estatistica": [_sample_result("Fundamentos de Estatistica", "Mediana e média.")]
        },
    )
    chat = FakeChatProvider(json_response={"discipline": "Social Network Analysis", "search_query": "outro"})
    rag = RAGService(pipeline=pipeline, chat_provider=chat)  # type: ignore[arg-type]

    result = rag.ask("o que e mediana?", discipline="Fundamentos de Estatistica")
    assert chat.json_calls == 0
    assert result.routed_discipline == "Fundamentos de Estatistica"
    assert result.search_query == "o que e mediana?"


def test_invalid_router_output_falls_back_to_global_search() -> None:
    pipeline = FakePipeline(
        disciplines=["Fundamentos de Estatistica", "Social Network Analysis"],
        results_by_discipline={
            None: [_sample_result("Fundamentos de Estatistica", "Conteúdo geral.")]
        },
    )
    chat = FakeChatProvider(json_response={"discipline": "Disciplina Inexistente"})
    rag = RAGService(pipeline=pipeline, chat_provider=chat)  # type: ignore[arg-type]

    result = rag.ask("pergunta qualquer")
    assert result.routed_discipline is None
    assert result.search_query == "pergunta qualquer"
    assert pipeline.search_calls == [
        {"query": "pergunta qualquer", "top_k": 6, "discipline": None, "source_type": None}
    ]
    assert len(result.sources) == 1


def test_empty_filtered_search_falls_back_to_global_search() -> None:
    pipeline = FakePipeline(
        disciplines=["Fundamentos de Estatistica", "Social Network Analysis"],
        results_by_discipline={
            "Social Network Analysis": [],
            None: [_sample_result("Fundamentos de Estatistica", "Resultado global encontrado.")],
        },
    )
    chat = FakeChatProvider(
        json_response={"discipline": "Social Network Analysis", "search_query": "consulta expandida"}
    )
    rag = RAGService(pipeline=pipeline, chat_provider=chat)  # type: ignore[arg-type]

    result = rag.ask("pergunta mista")
    assert len(pipeline.search_calls) == 2
    assert pipeline.search_calls[0]["discipline"] == "Social Network Analysis"
    assert pipeline.search_calls[1] == {
        "query": "pergunta mista",
        "top_k": 6,
        "discipline": None,
        "source_type": None,
    }
    assert result.routed_discipline is None
    assert result.search_query == "pergunta mista"
    assert len(result.sources) == 1
