"""Structure-aware chunking for Kaio Prism v2.

Chunking follows the document's own structure instead of counting words:

* Markdown ATX headings build a stack, joined with `` > `` into a section path.
* Paragraphs, fenced code blocks, and simple pipe tables are kept whole.
* A parent is one coherent section (or a manageable part of a long section).
* Children are roughly 900 character windows with 150 characters of overlap.
* Every child is a verbatim slice of its parent, so an answer can quote it.

Everything is deterministic: the same text always produces the same ids,
section paths, and slices.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field

from .formats import DocumentFormat
from .models import ChildChunk, ParentChunk

SECTION_SEPARATOR = " > "
CHILD_TARGET_CHARS = 900
CHILD_OVERLAP_CHARS = 150
MAX_PARENT_CHARS = 4200
MAX_BLOCK_CHARS = MAX_PARENT_CHARS

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^\s*```")
_ID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def normalize_text(text: str) -> str:
    """Normalise line endings and trailing whitespace deterministically."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in normalized.split("\n"))


def content_hash(text: str) -> str:
    """SHA-256 of the normalised extracted text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


@dataclass(slots=True)
class _Block:
    kind: str
    text: str


@dataclass(slots=True)
class _Section:
    path: tuple[str, ...] = ()
    blocks: list[_Block] = field(default_factory=list)

    def section_path(self) -> str | None:
        if not self.path:
            return None
        return SECTION_SEPARATOR.join(self.path)


def _flush_paragraph(buffer: list[str], section: _Section) -> None:
    if not buffer:
        return
    text = "\n".join(buffer).strip()
    buffer.clear()
    if text:
        section.blocks.append(_Block("paragraph", text))


def _flush_table(buffer: list[str], section: _Section) -> None:
    if not buffer:
        return
    text = "\n".join(buffer).strip()
    buffer.clear()
    if text:
        section.blocks.append(_Block("table", text))


def _parse_markdown(text: str) -> list[_Section]:
    """Split Markdown into heading-scoped sections of whole blocks."""
    lines = normalize_text(text).split("\n")
    sections: list[_Section] = []
    current = _Section()
    sections.append(current)
    stack: list[str] = []
    paragraph: list[str] = []
    table: list[str] = []
    fence: list[str] | None = None

    for line in lines:
        if fence is not None:
            fence.append(line)
            if _FENCE_RE.match(line):
                current.blocks.append(_Block("code", "\n".join(fence).strip()))
                fence = None
            continue

        if _FENCE_RE.match(line):
            _flush_paragraph(paragraph, current)
            _flush_table(table, current)
            fence = [line]
            continue

        match = _HEADING_RE.match(line)
        if match:
            _flush_paragraph(paragraph, current)
            _flush_table(table, current)
            level = len(match.group(1))
            title = match.group(2).strip()
            if title:
                stack = stack[: level - 1]
                stack.append(title)
            current = _Section(path=tuple(stack))
            sections.append(current)
            continue

        if line.strip().startswith("|"):
            _flush_paragraph(paragraph, current)
            table.append(line)
            continue

        if not line.strip():
            _flush_paragraph(paragraph, current)
            _flush_table(table, current)
            continue

        _flush_table(table, current)
        paragraph.append(line)

    if fence is not None:
        current.blocks.append(_Block("code", "\n".join(fence).strip()))
    _flush_paragraph(paragraph, current)
    _flush_table(table, current)
    return [section for section in sections if section.blocks]


def _parse_plain(text: str) -> list[_Section]:
    """Split plain text into paragraphs under a single unlabelled section."""
    section = _Section()
    for block in re.split(r"\n\s*\n", normalize_text(text)):
        cleaned = block.strip()
        if cleaned:
            section.blocks.append(_Block("paragraph", cleaned))
    return [section] if section.blocks else []


def _split_oversized_block(block: _Block) -> list[_Block]:
    """Split one oversized block at character windows, keeping exact text."""
    if len(block.text) <= MAX_BLOCK_CHARS:
        return [block]
    pieces: list[_Block] = []
    start = 0
    while start < len(block.text):
        end = min(start + MAX_BLOCK_CHARS, len(block.text))
        if end < len(block.text):
            boundary = block.text.rfind("\n", start + MAX_BLOCK_CHARS // 2, end)
            if boundary <= start:
                boundary = block.text.rfind(" ", start + MAX_BLOCK_CHARS // 2, end)
            if boundary > start:
                end = boundary
        piece = block.text[start:end].strip()
        if piece:
            pieces.append(_Block(block.kind, piece))
        start = max(end, start + 1)
    return pieces or [block]


def _parent_groups(section: _Section) -> list[list[_Block]]:
    """Group a section's blocks into parent-sized runs at block boundaries."""
    blocks: list[_Block] = []
    for block in section.blocks:
        blocks.extend(_split_oversized_block(block))
    groups: list[list[_Block]] = []
    current: list[_Block] = []
    size = 0
    for block in blocks:
        addition = len(block.text) + (2 if current else 0)
        if current and size + addition > MAX_PARENT_CHARS:
            groups.append(current)
            current = []
            size = 0
            addition = len(block.text)
        current.append(block)
        size += addition
    if current:
        groups.append(current)
    return groups


def _snap_end(text: str, start: int, end: int) -> int:
    """Move a cut point back to a word boundary when one is nearby."""
    if end >= len(text):
        return len(text)
    floor = start + max(1, CHILD_TARGET_CHARS // 2)
    newline = text.rfind("\n", floor, end)
    space = text.rfind(" ", floor, end)
    boundary = max(newline, space)
    if boundary > start:
        return boundary + 1
    return end


def _snap_start(text: str, proposed: int) -> int:
    """Avoid starting a child in the middle of a word."""
    if proposed <= 0 or proposed >= len(text):
        return proposed
    if text[proposed - 1].isspace() or text[proposed].isspace():
        return proposed
    for offset in range(proposed, min(proposed + 40, len(text))):
        if text[offset].isspace():
            return offset + 1
    return proposed


def split_child_text(text: str) -> list[str]:
    """Split parent text into overlapping, verbatim child windows."""
    if not text:
        return []
    if len(text) <= CHILD_TARGET_CHARS:
        return [text]
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + CHILD_TARGET_CHARS, length)
        end = _snap_end(text, start, end)
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= length:
            break
        next_start = _snap_start(text, max(end - CHILD_OVERLAP_CHARS, start + 1))
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def chunk_document(
    text: str,
    fmt: DocumentFormat,
    document_key: str = "",
) -> list[ParentChunk]:
    """Split a document into parent and child chunks following its structure."""
    normalized = normalize_text(text)
    digest = content_hash(normalized)
    if not document_key:
        document_key = digest

    sections = _parse_markdown(normalized) if fmt is DocumentFormat.MARKDOWN else _parse_plain(normalized)

    parents: list[ParentChunk] = []
    child_index = 0
    for section in sections:
        section_path = section.section_path()
        for group in _parent_groups(section):
            parent_text = "\n\n".join(block.text for block in group).strip()
            if not parent_text:
                continue
            parent_index = len(parents)
            parent_id = str(
                uuid.uuid5(_ID_NAMESPACE, f"{document_key}:{digest}:parent:{parent_index}")
            )
            children: list[ChildChunk] = []
            for slice_text in split_child_text(parent_text):
                child_id = str(
                    uuid.uuid5(
                        _ID_NAMESPACE,
                        f"{document_key}:{digest}:child:{child_index}",
                    )
                )
                children.append(
                    ChildChunk(
                        id=child_id,
                        document_id="",
                        parent_chunk_id=parent_id,
                        chunk_index=child_index,
                        section_path=section_path,
                        text_content=slice_text,
                    )
                )
                child_index += 1
            parents.append(
                ParentChunk(
                    id=parent_id,
                    document_id="",
                    chunk_index=parent_index,
                    section_path=section_path,
                    text_content=parent_text,
                    child_chunks=children,
                )
            )
    return parents


__all__ = [
    "chunk_document",
    "content_hash",
    "normalize_text",
    "split_child_text",
    "CHILD_OVERLAP_CHARS",
    "CHILD_TARGET_CHARS",
    "MAX_PARENT_CHARS",
    "SECTION_SEPARATOR",
]
