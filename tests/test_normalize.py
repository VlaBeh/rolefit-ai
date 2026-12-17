from pathlib import Path

from rolefit_ai.ingestion import load_document, normalize_text


def test_joins_hyphenated_word_breaks() -> None:
    assert (
        normalize_text("Built a data pro-\ncessing pipeline.")
        == "Built a data processing pipeline."
    )


def test_removes_soft_hyphens_zero_width_and_ligatures() -> None:
    assert normalize_text("conﬁg\u00adura\u200btion  file") == "configuration file"


def test_normalizes_bullets_and_joins_wrapped_bullet_lines() -> None:
    raw = "Experience\n• Developed REST API\nfor billing service\n▪ Wrote tests"
    assert normalize_text(raw) == (
        "Experience\n- Developed REST API for billing service\n- Wrote tests"
    )


def test_removes_repeated_headers_footers_and_page_numbers() -> None:
    pages = [
        "John Doe - CV\nPython developer\nPage 1 of 2",
        "John Doe - CV\nWorked with Django\nPage 2 of 2",
    ]
    assert normalize_text(pages) == "Python developer\nWorked with Django"


def test_collapses_blank_lines_and_spaces() -> None:
    assert normalize_text("A   b\n\n\n\nC") == "A b\n\nC"


def test_load_docx(tmp_path: Path) -> None:
    import docx

    path = tmp_path / "cv.docx"
    d = docx.Document()
    d.add_paragraph("Jane Doe")
    d.add_paragraph("• Built ETL with Air-")
    d.add_paragraph("flow")
    d.save(str(path))
    assert load_document(path) == "Jane Doe\n- Built ETL with Airflow"


def test_load_pdf_strips_repeated_footer(tmp_path: Path) -> None:
    import pymupdf

    path = tmp_path / "cv.pdf"
    doc = pymupdf.open()
    for body in ["Python developer", "Worked with Django"]:
        page = doc.new_page()
        page.insert_text((72, 72), body)
        page.insert_text((72, 800), "Confidential footer")
    doc.save(str(path))
    doc.close()
    assert load_document(path) == "Python developer\nWorked with Django"
