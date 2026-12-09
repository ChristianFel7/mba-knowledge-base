from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from src.models import DocumentSection

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "transcript",
    ".md": "transcript",
    ".vtt": "transcript",
    ".srt": "transcript",
}

_TIMESTAMP_LINE_RE = re.compile(
    r"^(?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d{3})?\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}(?:[.,]\d{3})?"
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")

_LESSON_FILENAME_RE = re.compile(
    r"^\d+\s*-\s*(.+?)\s*-\s*(?:slides|transcri[cç][aã]o)\b",
    re.IGNORECASE,
)

_ROMAN_SUFFIX_RE = re.compile(r"\s+(?:I|II|III|IV|V|VI|VII|VIII|IX|X)$")

_INSTITUTIONAL_KEYWORDS = ("contrato", "regimento", "manual", "ementa", "caderno")

_BOILERPLATE_LINE_PATTERNS = (
    re.compile(r"^A responsabilidade pela idoneidade.*$", re.IGNORECASE),
    re.compile(r"^Proibida a reprodu[cç][aã]o.*9610/98.*$", re.IGNORECASE),
    re.compile(r"^.*\b\d{3}\.\d{3}\.\d{3}-\d{2}\b.*$"),
)


def _strip_boilerplate(text: str) -> str:
    kept = [
        line
        for line in text.split("\n")
        if not any(pattern.match(line.strip()) for pattern in _BOILERPLATE_LINE_PATTERNS)
    ]
    return "\n".join(kept).strip()

def is_supported_file(path: Path) -> bool:
    """Indica se o arquivo possui extensão suportada para ingestão."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS

def infer_discipline(file_path: Path, root_dir: Path) -> str:
    """Infere a disciplina/categoria pela subpasta ou pelo padrão de nome das aulas."""
    try:
        relative = file_path.resolve().relative_to(root_dir.resolve())
    except ValueError:
        return "geral"

    if len(relative.parts) > 1:
        return relative.parts[0]

    match = _LESSON_FILENAME_RE.match(file_path.stem)
    if match:
        return _ROMAN_SUFFIX_RE.sub("", match.group(1)).strip()

    lower_name = file_path.stem.lower()
    if any(keyword in lower_name for keyword in _INSTITUTIONAL_KEYWORDS):
        return "Institucional"

    return "geral"


def infer_source_type(file_path: Path) -> str:
    """Retorna o tipo lógico do documento ('pdf' ou 'transcript')."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extensão não suportada: {ext}")
    return SUPPORTED_EXTENSIONS[ext]


def _read_text_with_fallback(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def _parse_pdf(file_path: Path) -> list[DocumentSection]:
    reader = PdfReader(str(file_path))
    sections: list[DocumentSection] = []
    for index, page in enumerate(reader.pages, start=1):
        extracted = _strip_boilerplate(_clean_whitespace(page.extract_text() or ""))
        if extracted:
            sections.append(DocumentSection(text=extracted, page=index))
    return sections


def _parse_plain_text(file_path: Path) -> list[DocumentSection]:
    content = _clean_whitespace(_read_text_with_fallback(file_path))
    if not content:
        return []
    return [DocumentSection(text=content)]


def _normalize_timestamp(raw_ts: str) -> str:
    return raw_ts.split("-->")[0].strip().split(".")[0].split(",")[0]


def _parse_captions(file_path: Path) -> list[DocumentSection]:
    """Extrai texto limpo de legendas VTT/SRT preservando timestamps de início."""
    raw = _read_text_with_fallback(file_path).replace("\r\n", "\n")
    sections: list[DocumentSection] = []
    current_lines: list[str] = []
    current_ts: str | None = None
    last_line = ""
    skip_header_block = False

    for raw_line in raw.split("\n"):
        line = raw_line.strip()
        if not line:
            skip_header_block = False
            continue
        upper = line.upper()
        if upper.startswith("WEBVTT"):
            continue
        if upper.startswith(("NOTE", "STYLE", "REGION")):
            skip_header_block = True
            continue
        if skip_header_block:
            continue
        if line.isdigit():
            continue
        if _TIMESTAMP_LINE_RE.match(line):
            ts = _normalize_timestamp(line)
            if current_ts is None:
                current_ts = ts
            # Agrupa falas em blocos de tamanho confortável mantendo o timestamp inicial do bloco
            if sum(len(item) for item in current_lines) >= 600:
                sections.append(DocumentSection(text=" ".join(current_lines), timestamp=current_ts))
                current_lines = []
                current_ts = ts
            continue

        cleaned = _HTML_TAG_RE.sub("", line).strip()
        if not cleaned or cleaned == last_line:
            continue
        last_line = cleaned
        current_lines.append(cleaned)

    if current_lines:
        sections.append(DocumentSection(text=" ".join(current_lines), timestamp=current_ts))

    return sections


def parse_document(file_path: Path) -> list[DocumentSection]:
    """Lê um arquivo suportado e retorna suas seções normalizadas."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(file_path)
    if ext in {".txt", ".md"}:
        return _parse_plain_text(file_path)
    if ext in {".vtt", ".srt"}:
        return _parse_captions(file_path)
    raise ValueError(f"Extensão não suportada: {ext}")
