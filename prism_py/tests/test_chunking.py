from __future__ import annotations

from prism.chunking import (
    CHILD_OVERLAP_CHARS,
    CHILD_TARGET_CHARS,
    chunk_document,
    content_hash,
    split_child_text,
)
from prism.formats import DocumentFormat


def test_markdown_section_paths_and_child_inheritance() -> None:
    text = (
        "# Cardiologie\n"
        "Le coeur est un muscle.\n\n"
        "## Insuffisance cardiaque\n"
        "La dyspnee est un signe frequent.\n\n"
        "### Classification\n"
        "NYHA classe les symptomes en quatre stades.\n\n"
        "## Valvulopathies\n"
        "Le souffle systolique est un signe clinique.\n"
    )
    parents = chunk_document(text, DocumentFormat.MARKDOWN, "doc-1")
    paths = [parent.section_path for parent in parents]
    assert "Cardiologie" in paths
    assert "Cardiologie > Insuffisance cardiaque" in paths
    assert "Cardiologie > Insuffisance cardiaque > Classification" in paths
    assert "Cardiologie > Valvulopathies" in paths
    for parent in parents:
        for child in parent.child_chunks:
            assert child.section_path == parent.section_path
            assert child.text_content in parent.text_content
            assert child.text_content.strip()


def test_plain_text_paragraphs_have_no_section_path() -> None:
    text = "Premier paragraphe.\n\nDeuxieme paragraphe.\n\nTroisieme paragraphe."
    parents = chunk_document(text, DocumentFormat.PLAIN_TEXT, "doc-2")
    assert len(parents) == 1
    assert parents[0].section_path is None
    assert "Premier paragraphe." in parents[0].text_content
    assert parents[0].child_chunks


def test_children_are_near_target_size_and_overlap() -> None:
    paragraph = "mot " * 600
    chunks = split_child_text(paragraph.strip())
    assert len(chunks) > 2
    assert all(len(chunk) <= CHILD_TARGET_CHARS for chunk in chunks)
    for previous, following in zip(chunks, chunks[1:]):
        overlap = 0
        for size in range(min(CHILD_OVERLAP_CHARS + 40, len(previous), len(following)), 0, -1):
            if previous[-size:] == following[:size]:
                overlap = size
                break
        assert overlap >= 80


def test_fenced_code_and_tables_stay_whole_blocks() -> None:
    text = (
        "# Traitement\n"
        "Une phrase introductive.\n\n"
        "```python\n"
        "dose = 2\n"
        "print(dose)\n"
        "```\n\n"
        "| Classe | Effet |\n"
        "| --- | --- |\n"
        "| IEC | Hypotenseur |\n"
    )
    parents = chunk_document(text, DocumentFormat.MARKDOWN, "doc-3")
    body = "\n\n".join(parent.text_content for parent in parents)
    assert "```python" in body
    assert "print(dose)" in body
    assert "| IEC | Hypotenseur |" in body


def test_content_hash_is_deterministic_and_chunking_is_stable() -> None:
    text = "# A\nUn texte.\r\n\r\n## B\nUn autre texte.\r\n"
    assert content_hash(text) == content_hash(text.replace("\r\n", "\n"))
    first = chunk_document(text, DocumentFormat.MARKDOWN, "doc-4")
    second = chunk_document(text, DocumentFormat.MARKDOWN, "doc-4")
    assert [parent.id for parent in first] == [parent.id for parent in second]
    assert [child.id for parent in first for child in parent.child_chunks] == [
        child.id for parent in second for child in parent.child_chunks
    ]
