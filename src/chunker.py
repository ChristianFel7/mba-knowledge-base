from __future__ import annotations

import re
import uuid

from src.models import DocumentSection, TextChunk

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


def _split_oversized(segment: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Divide recursivamente segmentos maiores que chunk_size."""
    text = segment.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    if not separators:
        words = text.split()
        if len(words) <= 1:
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        pieces: list[str] = []
        current = ""
        for word in words:
            if len(word) > chunk_size:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(word[i : i + chunk_size] for i in range(0, len(word), chunk_size))
                continue
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                pieces.append(current)
                current = word
        if current:
            pieces.append(current)
        return pieces

    sep = separators[0]
    parts = _SENTENCE_BREAK_RE.split(text) if sep == "SENTENCE" else text.split(sep)
    joiner = " " if sep == "SENTENCE" else sep

    units: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        if len(cleaned) <= chunk_size:
            units.append(cleaned)
        else:
            units.extend(_split_oversized(cleaned, chunk_size, separators[1:]))

    merged: list[str] = []
    buffer = ""
    for unit in units:
        candidate = f"{buffer}{joiner}{unit}".strip() if buffer else unit
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            if buffer:
                merged.append(buffer)
            buffer = unit
    if buffer:
        merged.append(buffer)
    return merged


def _apply_overlap(chunks: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped: list[str] = [chunks[0]]
    for prev, curr in zip(chunks, chunks[1:]):
        tail = prev[-chunk_overlap:].strip()
        # Evita cortar uma palavra ao meio no início do overlap
        if " " in tail:
            tail = tail.split(" ", 1)[1].strip()
        if tail and not curr.startswith(tail) and len(tail) + len(curr) + 1 <= chunk_size + chunk_overlap:
            overlapped.append(f"{tail} {curr}".strip())
        else:
            overlapped.append(curr)
    return overlapped


def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[str]:
    """Divide um texto em chunks com overlap preservando parágrafos e sentenças."""
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser positivo")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap deve estar entre 0 e chunk_size - 1")

    base_chunks = _split_oversized(text, chunk_size, ("\n\n", "\n", "SENTENCE"))
    return _apply_overlap(base_chunks, chunk_size, chunk_overlap)


def deterministic_chunk_id(source_path: str, chunk_index: int) -> str:
    """Gera um UUID determinístico por arquivo e posição para permitir upserts idempotentes."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_path}::{chunk_index}"))


def build_chunks(
    sections: list[DocumentSection],
    *,
    source_path: str,
    filename: str,
    discipline: str,
    source_type: str,
    file_hash: str,
    ingested_at: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Transforma seções de um documento em objetos TextChunk prontos para indexação."""
    chunks: list[TextChunk] = []
    chunk_index = 0

    for section in sections:
        pieces = chunk_text(section.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            chunks.append(
                TextChunk(
                    chunk_id=deterministic_chunk_id(source_path, chunk_index),
                    text=piece,
                    source_path=source_path,
                    filename=filename,
                    discipline=discipline,
                    source_type=source_type,
                    page=section.page,
                    timestamp=section.timestamp,
                    chunk_index=chunk_index,
                    file_hash=file_hash,
                    ingested_at=ingested_at,
                )
            )
            chunk_index += 1

    return chunks
