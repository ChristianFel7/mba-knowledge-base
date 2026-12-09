from __future__ import annotations

import pytest

from src.chunker import build_chunks, chunk_text
from src.models import DocumentSection


def test_chunk_text_respects_size_and_preserves_words() -> None:
    paragraph_a = " ".join(f"palavra{i}" for i in range(40))
    paragraph_b = " ".join(f"termo{i}" for i in range(40))
    text = f"{paragraph_a}\n\n{paragraph_b}"

    chunks = chunk_text(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 240 for c in chunks)
    assert "palavra0" in chunks[0]
    assert "termo39" in chunks[-1]


def test_chunk_text_overlap_shares_context() -> None:
    sentences = [f"Sentenca numero {idx} sobre financas corporativas." for idx in range(12)]
    text = " ".join(sentences)

    chunks = chunk_text(text, chunk_size=180, chunk_overlap=50)
    assert len(chunks) >= 2
    # Verifica que há interseção de palavras entre chunks adjacentes
    first_words = set(chunks[0].split()[-6:])
    second_words = set(chunks[1].split()[:10])
    assert first_words & second_words


def test_chunk_text_invalid_params() -> None:
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=100, chunk_overlap=100)


def test_build_chunks_generates_deterministic_ids() -> None:
    sections = [
        DocumentSection(text="Primeiro bloco sobre CAPM.", page=1),
        DocumentSection(text="Segundo bloco sobre WACC.", page=2),
    ]
    chunks_a = build_chunks(
        sections,
        source_path="financas/aula1.pdf",
        filename="aula1.pdf",
        discipline="financas",
        source_type="pdf",
        file_hash="abc123",
        ingested_at="2026-01-01T00:00:00+00:00",
        chunk_size=100,
        chunk_overlap=20,
    )
    chunks_b = build_chunks(
        sections,
        source_path="financas/aula1.pdf",
        filename="aula1.pdf",
        discipline="financas",
        source_type="pdf",
        file_hash="abc123",
        ingested_at="2026-01-02T00:00:00+00:00",
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks_a) == 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].page == 1
    assert chunks_a[1].page == 2
