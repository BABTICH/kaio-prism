//! RAG v2: structure-aware retrieval for the zero-hallucination MedBot.
//!
//! The v1 pipeline (`services::rag_service` / `services::ingestion_service`)
//! is a flat, word-counted chunker plus a "hybrid" scorer that is really a
//! weighted sum. This module replaces the ingestion half of it:
//!
//! * chunks follow the document's own structure (headings, paragraphs, tables,
//!   code fences) instead of an arbitrary word count,
//! * every chunk carries its `section_path` so citations point at a place in
//!   the document a reader can actually find,
//! * child chunks are small and overlapping for retrieval, parents are larger
//!   and are what the model reads,
//! * child text is stored verbatim so an answer can quote it exactly.
//!
//! The storage layout is created by migration `20261106000001_rag_v2.sql`.

pub mod embedding;
pub mod gate;
pub mod grounding;
pub mod ingestion;
pub mod prompts;
pub mod rerank;
pub mod retrieval;
pub mod service;
pub mod verify;

use uuid::Uuid;

/// Source formats accepted by the RAG v2 ingestion pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentFormat {
    /// A PDF, parsed with `pdf-extract`.
    Pdf,
    /// Markdown with ATX headings (`#`, `##`, `###`, ...).
    Markdown,
    /// Unstructured plain text: paragraphs only, no headings.
    PlainText,
}

/// File extensions accepted by the admin upload endpoints for RAG v2.
///
/// `.docx` is deliberately absent: there is no DOCX extractor in the
/// dependency tree, and renaming a DOCX to `.txt` is rejected as binary.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["pdf", "md", "markdown", "txt"];

impl DocumentFormat {
    /// Detect a supported format from a filename (case-insensitive).
    ///
    /// Detection is purely by extension; it returns `None` for anything that
    /// is not one of [`SUPPORTED_EXTENSIONS`] so callers can surface a precise
    /// error listing the accepted types.
    pub fn detect(filename: &str) -> Option<Self> {
        // R2 keys may carry directory prefixes; only the basename matters.
        let basename = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
        // Split on the final dot only: "1.2.3 cours.pdf" is still a PDF.
        let (_, extension) = basename.rsplit_once('.')?;
        match extension.trim().to_ascii_lowercase().as_str() {
            "pdf" => Some(Self::Pdf),
            "md" | "markdown" => Some(Self::Markdown),
            "txt" => Some(Self::PlainText),
            _ => None,
        }
    }

    /// Content type stored alongside the object in R2.
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Pdf => "application/pdf",
            Self::Markdown => "text/markdown; charset=utf-8",
            Self::PlainText => "text/plain; charset=utf-8",
        }
    }

    /// Human-readable label for error messages, UI hints and traces.
    pub fn label(self) -> &'static str {
        match self {
            Self::Pdf => "PDF",
            Self::Markdown => "Markdown",
            Self::PlainText => "texte",
        }
    }
}

/// Separator used to join heading levels into a [`ParentChunk::section_path`].
///
/// Chosen so it never appears in a real heading and so the path both renders
/// well in the UI and is greppable in traces.
pub const SECTION_SEPARATOR: &str = " > ";

/// A parent chunk: roughly one coherent section of a document.
///
/// Parents are what the model reads and what a citation points at; the child
/// chunks inside them are what gets embedded and searched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParentChunk {
    /// Identifier for the parent block, stable within one chunking run.
    pub id: Uuid,
    /// Zero-based position of this parent within the document.
    pub chunk_index: i32,
    /// Heading stack, e.g. `"Cardiologie > Insuffisance cardiaque > Classification"`.
    ///
    /// `None` only for leading prose of a document that has no heading yet.
    pub section_path: Option<String>,
    /// The parent's full text, verbatim.
    pub text_content: String,
    /// Non-empty list of searchable sub-chunks, in document order.
    pub child_chunks: Vec<ChildChunk>,
}

/// A child chunk: the unit that is embedded and matched against a query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildChunk {
    /// Identifier for the child chunk.
    pub id: Uuid,
    /// Zero-based position of this child across the whole document.
    pub chunk_index: i32,
    /// Verbatim slice of the parent's text. Never empty.
    pub text_content: String,
    /// Heading trail this child sits under.
    ///
    /// Children always inherit their parent's `section_path`; when the parent
    /// merges several sibling sections a child still reports the path its own
    /// text belongs to, so a citation is never mislabelled.
    pub section_path: Option<String>,
}

/// Aliases kept for callers that prefer the explicit "extracted" spelling.
pub type ExtractedParentChunk = ParentChunk;
/// Alias kept for callers that prefer the explicit "extracted" spelling.
pub type ExtractedChildChunk = ChildChunk;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_pdf_markdown_and_text() {
        assert_eq!(
            DocumentFormat::detect("cours.PDF"),
            Some(DocumentFormat::Pdf)
        );
        assert_eq!(
            DocumentFormat::detect("a/b/Cours 2024.pdf"),
            Some(DocumentFormat::Pdf)
        );
        assert_eq!(
            DocumentFormat::detect("notes.md"),
            Some(DocumentFormat::Markdown)
        );
        assert_eq!(
            DocumentFormat::detect("notes.MarkDown"),
            Some(DocumentFormat::Markdown)
        );
        assert_eq!(
            DocumentFormat::detect("notes.txt"),
            Some(DocumentFormat::PlainText)
        );
        assert_eq!(
            DocumentFormat::detect("Notes.TXT"),
            Some(DocumentFormat::PlainText)
        );
    }

    #[test]
    fn detect_rejects_docx_and_others() {
        assert_eq!(DocumentFormat::detect("these.docx"), None);
        assert_eq!(DocumentFormat::detect("slides.pptx"), None);
        assert_eq!(DocumentFormat::detect("no_extension"), None);
        assert_eq!(DocumentFormat::detect(""), None);
        assert_eq!(DocumentFormat::detect("."), None);
    }

    #[test]
    fn detect_uses_last_extension() {
        assert_eq!(
            DocumentFormat::detect("1.2.3 cours.pdf"),
            Some(DocumentFormat::Pdf)
        );
    }

    #[test]
    fn supported_extensions_are_lowercase_and_distinct() {
        assert_eq!(SUPPORTED_EXTENSIONS, &["pdf", "md", "markdown", "txt"]);
        assert!(SUPPORTED_EXTENSIONS
            .iter()
            .all(|e| *e == e.to_ascii_lowercase()));
    }
}
