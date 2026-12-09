"""Accepted document formats and human-readable document titles."""

from __future__ import annotations

from enum import Enum

SUPPORTED_EXTENSIONS: tuple[str, ...] = ("pdf", "md", "markdown", "txt")


class DocumentFormat(str, Enum):
    """Source formats accepted by the ingestion pipeline."""

    PDF = "pdf"
    MARKDOWN = "markdown"
    PLAIN_TEXT = "plain_text"

    @classmethod
    def detect(cls, filename: str) -> "DocumentFormat | None":
        """Detect a supported format from a filename, case-insensitively.

        Only the basename and only the final extension matter, so a key such
        as ``folder/1.2.3 cours.PDF`` is still a PDF.
        """
        if not filename:
            return None
        basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
        if "." not in basename:
            return None
        extension = basename.rsplit(".", 1)[1].strip().lower()
        if extension == "pdf":
            return cls.PDF
        if extension in {"md", "markdown"}:
            return cls.MARKDOWN
        if extension == "txt":
            return cls.PLAIN_TEXT
        return None

    @property
    def content_type(self) -> str:
        """Content type stored with the object."""
        if self is DocumentFormat.PDF:
            return "application/pdf"
        if self is DocumentFormat.MARKDOWN:
            return "text/markdown; charset=utf-8"
        return "text/plain; charset=utf-8"

    @property
    def label(self) -> str:
        """Human-readable label used in errors and traces."""
        if self is DocumentFormat.PDF:
            return "PDF"
        if self is DocumentFormat.MARKDOWN:
            return "Markdown"
        return "texte"

    @classmethod
    def require(cls, filename: str) -> "DocumentFormat":
        """Detect a format or raise ``ValueError`` listing accepted types."""
        detected = cls.detect(filename)
        if detected is None:
            accepted = ", ".join(f".{extension}" for extension in SUPPORTED_EXTENSIONS)
            raise ValueError(
                f"Unsupported document type for {filename!r}; accepted extensions: {accepted}"
            )
        return detected


def display_title(title: str, filename: str) -> str:
    """Return a readable title for a source row.

    When the stored title is just the sanitized file name, strip the extension,
    a leading ordinal, and separators, then title-case the words:
    ``01-cryogenic-logistics.md`` becomes ``Cryogenic Logistics``. A real,
    human-written title is returned untouched.
    """
    title = title.strip()
    filename = filename.strip()
    if title and title != filename:
        return title

    raw_stem = filename.rsplit(".", 1)[0] if "." in filename else filename
    stem = raw_stem.lstrip("0123456789").lstrip("-_ ")
    words: list[str] = []
    for word in stem.replace("-", " ").replace("_", " ").split():
        if not word:
            continue
        words.append(word[:1].upper() + word[1:])
    if words:
        return " ".join(words)

    fallback = raw_stem.strip()
    if any(character.isalnum() for character in fallback):
        return fallback
    return "Document"


__all__ = ["DocumentFormat", "SUPPORTED_EXTENSIONS", "display_title"]
