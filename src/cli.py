from __future__ import annotations

import argparse
import json
import sys

from src.pipeline import KnowledgeBasePipeline
from src.rag import RAGService, format_location


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mba-kb",
        description="CLI da Base de Conhecimento do MBA (ingestão e busca semântica).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = subparsers.add_parser("ingest", help="Indexa PDFs e transcrições de data/raw.")
    ingest_cmd.add_argument(
        "--force",
        action="store_true",
        help="Reprocessa todos os arquivos mesmo sem alteração de hash.",
    )
    ingest_cmd.add_argument(
        "--prune",
        action="store_true",
        help="Remove do índice arquivos que não existem mais no disco.",
    )

    search_cmd = subparsers.add_parser("search", help="Executa busca semântica.")
    search_cmd.add_argument("query", type=str, help="Pergunta ou termo de busca.")
    search_cmd.add_argument("--top-k", type=int, default=5, help="Quantidade de trechos.")
    search_cmd.add_argument("--discipline", type=str, default=None, help="Filtrar por disciplina.")
    search_cmd.add_argument(
        "--type",
        dest="source_type",
        choices=("pdf", "transcript"),
        default=None,
        help="Filtrar por tipo de arquivo.",
    )

    subparsers.add_parser("status", help="Exibe diagnóstico dos serviços e documentos indexados.")

    ask_cmd = subparsers.add_parser("ask", help="Responde uma pergunta usando RAG local (Qwen3.5).")
    ask_cmd.add_argument("query", type=str, help="Pergunta sobre o conteúdo do MBA.")
    ask_cmd.add_argument("--top-k", type=int, default=6, help="Quantidade de trechos enviados ao LLM.")
    ask_cmd.add_argument("--discipline", type=str, default=None, help="Filtrar por disciplina.")
    ask_cmd.add_argument(
        "--type",
        dest="source_type",
        choices=("pdf", "transcript"),
        default=None,
        help="Filtrar por tipo de arquivo.",
    )
    ask_cmd.add_argument("--think", action="store_true", help="Ativa modo de raciocínio do Qwen3.5.")
    ask_cmd.add_argument(
        "--no-route",
        action="store_true",
        help="Desativa o roteamento automático de disciplina.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = KnowledgeBasePipeline.from_settings()

    if args.command == "ingest":
        report = pipeline.ingest(force=args.force, prune=args.prune)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 1 if report.errors else 0

    if args.command == "search":
        results = pipeline.search(
            query=args.query,
            top_k=args.top_k,
            discipline=args.discipline,
            source_type=args.source_type,
        )
        if not results:
            print("Nenhum resultado encontrado.")
            return 0
        for idx, item in enumerate(results, start=1):
            location = (
                f"pág. {item.page}"
                if item.page is not None
                else (f"t={item.timestamp}" if item.timestamp else f"chunk {item.chunk_index}")
            )
            print(
                f"[{idx}] score={item.score:.4f} | {item.discipline} | "
                f"{item.filename} ({item.source_type}, {location})"
            )
            print(item.text)
            print("-" * 60)
        return 0

    if args.command == "status":
        print(json.dumps(pipeline.status(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "ask":
        rag = RAGService.from_settings()
        result = rag.ask(
            question=args.query,
            top_k=args.top_k,
            discipline=args.discipline,
            source_type=args.source_type,
            think=args.think,
            auto_route=not args.no_route,
        )
        if result.routed_discipline or (result.search_query and result.search_query != args.query):
            disc_label = result.routed_discipline or "Todas"
            print(f"[Router] disciplina={disc_label} | busca={result.search_query}")
        print(f"\n=== Resposta ({result.model}) ===\n")
        print(result.answer)
        print("\n=== Fontes utilizadas ===")
        for idx, src in enumerate(result.sources, start=1):
            print(f"[{idx}] ({src.score:.4f}) {src.discipline} | {src.filename} ({format_location(src)})")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
