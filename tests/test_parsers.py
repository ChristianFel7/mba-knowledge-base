from __future__ import annotations

from pathlib import Path

from src.parsers import infer_discipline, infer_source_type, parse_document


def _build_minimal_pdf(text: str) -> bytes:
    """Constrói um PDF mínimo válido com uma página contendo texto ASCII extraível."""
    stream_data = f"BT\n/F1 12 Tf\n72 720 Td\n({text}) Tj\nET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
        + stream_data
        + b"endstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        body.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(body)


def test_parse_plain_text_and_discipline(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    aula_dir = root / "financas"
    aula_dir.mkdir(parents=True)
    file_path = aula_dir / "aula01.txt"
    file_path.write_text("Linha 1   com   espacos\n\n\nLinha 2", encoding="utf-8")

    sections = parse_document(file_path)
    assert len(sections) == 1
    assert sections[0].text == "Linha 1 com espacos\n\nLinha 2"
    assert sections[0].page is None
    assert infer_discipline(file_path, root) == "financas"
    assert infer_source_type(file_path) == "transcript"


def test_parse_vtt_removes_tags_and_duplicates(tmp_path: Path) -> None:
    vtt_file = tmp_path / "aula.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.000\n"
        "<v Professor>Bom dia pessoal</v>\n\n"
        "00:00:04.500 --> 00:00:07.000\n"
        "<v Professor>Bom dia pessoal</v>\n"
        "Hoje vamos falar de WACC.\n",
        encoding="utf-8",
    )

    sections = parse_document(vtt_file)
    assert len(sections) == 1
    assert sections[0].timestamp == "00:00:01"
    assert sections[0].text == "Bom dia pessoal Hoje vamos falar de WACC."


def test_parse_srt_captions(tmp_path: Path) -> None:
    srt_file = tmp_path / "aula.srt"
    srt_file.write_text(
        "1\n00:01:10,000 --> 00:01:14,000\nPrimeira frase.\n\n"
        "2\n00:01:14,500 --> 00:01:18,000\nSegunda frase.\n",
        encoding="utf-8",
    )

    sections = parse_document(srt_file)
    assert len(sections) == 1
    assert sections[0].timestamp == "00:01:10"
    assert sections[0].text == "Primeira frase. Segunda frase."


def test_parse_pdf_extracts_page_text(tmp_path: Path) -> None:
    pdf_file = tmp_path / "apostila.pdf"
    pdf_file.write_bytes(_build_minimal_pdf("Valuation por Fluxo de Caixa"))

    sections = parse_document(pdf_file)
    assert len(sections) == 1
    assert sections[0].page == 1
    assert "Valuation por Fluxo de Caixa" in sections[0].text
    assert infer_source_type(pdf_file) == "pdf"
