from __future__ import annotations

from prism.formats import DocumentFormat, SUPPORTED_EXTENSIONS, display_title


def test_format_detection_uses_last_extension() -> None:
    assert DocumentFormat.detect("cours.PDF") is DocumentFormat.PDF
    assert DocumentFormat.detect("a/b/Cours 2024.pdf") is DocumentFormat.PDF
    assert DocumentFormat.detect("notes.md") is DocumentFormat.MARKDOWN
    assert DocumentFormat.detect("notes.MarkDown") is DocumentFormat.MARKDOWN
    assert DocumentFormat.detect("notes.txt") is DocumentFormat.PLAIN_TEXT
    assert DocumentFormat.detect("1.2.3 cours.pdf") is DocumentFormat.PDF
    assert DocumentFormat.detect("folder\\slides.TXT") is DocumentFormat.PLAIN_TEXT


def test_format_detection_rejects_unknown_and_has_labels() -> None:
    assert DocumentFormat.detect("these.docx") is None
    assert DocumentFormat.detect("no_extension") is None
    assert DocumentFormat.detect("") is None
    assert DocumentFormat.detect(".") is None
    assert SUPPORTED_EXTENSIONS == ("pdf", "md", "markdown", "txt")
    assert DocumentFormat.PDF.content_type == "application/pdf"
    assert DocumentFormat.MARKDOWN.content_type.startswith("text/markdown")
    assert DocumentFormat.PLAIN_TEXT.label == "texte"


def test_display_title_strips_file_decoration() -> None:
    assert display_title("01-cryogenic-logistics.md", "01-cryogenic-logistics.md") == (
        "Cryogenic Logistics"
    )
    assert display_title("10_fermentation_batches.md", "10_fermentation_batches.md") == (
        "Fermentation Batches"
    )
    assert display_title("Cardiologie - Semestre 3", "01-cardio.md") == (
        "Cardiologie - Semestre 3"
    )
    assert display_title("", "12.md") == "12"
    assert display_title("", "---.md") == "Document"
