from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

from src.config import Settings
from src.models import SearchResult
from src.pipeline import KnowledgeBasePipeline

SYSTEM_PROMPT = """Você é um assistente de estudos para um aluno de MBA.
Responda em português de forma clara, objetiva e didática usando APENAS os trechos fornecidos no CONTEXTO.
Regras obrigatórias:
1. Cite as fontes no texto usando os números entre colchetes, por exemplo [1], [2].
2. Se o contexto não contiver informação suficiente para responder, diga explicitamente o que faltou — nunca invente dados ou fórmulas.
3. Quando útil, organize a resposta em tópicos curtos."""

ROUTER_SYSTEM_PROMPT = """Você é um roteador de busca para uma base de conhecimento de MBA.
Sua tarefa é escolher a disciplina mais provável da pergunta e expandir a consulta para busca vetorial.

Responda APENAS com um objeto JSON válido neste formato exato:
{"discipline": "<nome exato da lista ou null>", "search_query": "<consulta otimizada>"}

Regras obrigatórias:
1. Em "discipline", use EXATAMENTE um dos nomes da lista fornecida, ou null se a pergunta cruzar várias disciplinas ou for ambígua.
2. NUNCA escolha "Institucional" para perguntas técnicas ou acadêmicas; use "Institucional" apenas para dúvidas sobre contrato, regimento, manual, caderno do aluno, ementa ou regras administrativas do curso.
3. Em "search_query", reescreva a pergunta de forma concisa (máximo 12 palavras) mantendo o sentido original e adicionando 2 a 4 sinônimos ou termos técnicos equivalentes usados em aula (por exemplo, para "grafo", inclua "rede nó"; para "desvio padrão", inclua "variância dispersão")."""


@dataclass(frozen=True)
class RouteDecision:
    """Decisão de roteamento e expansão de consulta antes da busca vetorial."""

    discipline: str | None
    search_query: str
    auto_routed: bool


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    model: str
    sources: list[SearchResult]
    thinking: str | None = None
    routed_discipline: str | None = None
    search_query: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "answer": self.answer,
            "model": self.model,
            "thinking": self.thinking,
            "routed_discipline": self.routed_discipline,
            "search_query": self.search_query,
            "sources": [src.to_dict() for src in self.sources],
        }


def format_location(item: SearchResult) -> str:
    if item.page is not None:
        return f"pág. {item.page}"
    if item.timestamp:
        return f"t={item.timestamp}"
    return f"chunk {item.chunk_index}"


def format_context(results: list[SearchResult]) -> str:
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        header = f"[{idx}] {item.discipline} | {item.filename} ({format_location(item)})"
        blocks.append(f"{header}\n{item.text}")
    return "\n\n---\n\n".join(blocks)


class OllamaChatProvider:
    """Cliente HTTP simples para geração de respostas e roteamento via Ollama (/api/chat)."""

    def __init__(self, base_url: str, model: str = "qwen3.5:2b", timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.Client(timeout=timeout)

    def generate(self, system_prompt: str, user_prompt: str, think: bool = False) -> tuple[str, str | None]:
        options = {
            "temperature": 0.6 if think else 0.2,
            "num_ctx": 8192,
            "num_predict": 4096 if think else 1024,
        }
        response = self._client.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "think": think,
                "options": options,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        response.raise_for_status()
        data = response.json()
        message = data.get("message", {})
        content = str(message.get("content", "")).strip()
        thinking = message.get("thinking")
        if not content and data.get("done_reason") == "length":
            content = "[Aviso: o modelo atingiu o limite de tokens durante o raciocínio (--think) antes de gerar a resposta final.]"
        return content, thinking

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, object]:
        """Executa uma chamada curta em modo JSON estruturado para roteamento."""
        try:
            response = self._client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "think": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.0,
                        "num_ctx": 4096,
                        "num_predict": 128,
                    },
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            response.raise_for_status()
            content = str(response.json().get("message", {}).get("content", "")).strip()
            parsed = json.loads(content)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


class RAGService:
    """Orquestra Route -> Retrieve (Qdrant) -> Augment (Contexto) -> Generate (Ollama LLM)."""

    def __init__(self, pipeline: KnowledgeBasePipeline, chat_provider: OllamaChatProvider) -> None:
        self.pipeline = pipeline
        self.chat_provider = chat_provider

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGService:
        cfg = settings or Settings.from_env()
        pipeline = KnowledgeBasePipeline.from_settings(cfg)
        chat_provider = OllamaChatProvider(base_url=cfg.ollama_url, model=cfg.llm_model)
        return cls(pipeline=pipeline, chat_provider=chat_provider)

    def route_query(
        self,
        question: str,
        explicit_discipline: str | None = None,
    ) -> RouteDecision:
        """Infere disciplina e expande termos da consulta quando nenhum filtro explícito foi passado."""
        if explicit_discipline:
            return RouteDecision(
                discipline=explicit_discipline,
                search_query=question,
                auto_routed=False,
            )

        disciplines = self.pipeline.list_disciplines()
        if len(disciplines) < 2:
            return RouteDecision(discipline=None, search_query=question, auto_routed=False)

        disciplines_list = "\n".join(f"- {name}" for name in disciplines)
        user_prompt = (
            f"Disciplinas disponíveis:\n{disciplines_list}\n\n"
            f"Pergunta do aluno: {question}"
        )
        data = self.chat_provider.generate_json(ROUTER_SYSTEM_PROMPT, user_prompt)

        raw_discipline = data.get("discipline")
        matched_discipline: str | None = None
        if isinstance(raw_discipline, str) and raw_discipline.strip():
            lookup = {name.casefold(): name for name in disciplines}
            matched_discipline = lookup.get(raw_discipline.strip().casefold())

        raw_query = data.get("search_query")
        cleaned_query = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else question

        return RouteDecision(
            discipline=matched_discipline,
            search_query=cleaned_query,
            auto_routed=True,
        )

    def ask(
        self,
        question: str,
        top_k: int = 6,
        discipline: str | None = None,
        source_type: str | None = None,
        think: bool = False,
        auto_route: bool = True,
    ) -> RAGAnswer:
        if auto_route:
            route = self.route_query(question, explicit_discipline=discipline)
        else:
            route = RouteDecision(discipline=discipline, search_query=question, auto_routed=False)

        effective_discipline = route.discipline
        effective_query = route.search_query
        sources = self.pipeline.search(
            query=effective_query,
            top_k=top_k,
            discipline=effective_discipline,
            source_type=source_type,
        )

        # Fallback automático para busca global se o filtro inferido não retornar trechos
        if not sources and route.auto_routed and effective_discipline is not None:
            effective_discipline = None
            effective_query = question
            sources = self.pipeline.search(
                query=effective_query,
                top_k=top_k,
                discipline=None,
                source_type=source_type,
            )

        if not sources:
            return RAGAnswer(
                question=question,
                answer="Não encontrei trechos relevantes na base de conhecimento para essa pergunta.",
                model=self.chat_provider.model,
                sources=[],
                routed_discipline=effective_discipline,
                search_query=effective_query,
            )

        context = format_context(sources)
        user_prompt = f"CONTEXTO:\n{context}\n\nPERGUNTA DO ALUNO:\n{question}"
        answer, thinking = self.chat_provider.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            think=think,
        )
        return RAGAnswer(
            question=question,
            answer=answer,
            model=self.chat_provider.model,
            sources=sources,
            thinking=thinking,
            routed_discipline=effective_discipline,
            search_query=effective_query,
        )
