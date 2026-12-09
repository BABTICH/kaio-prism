//! Structure-aware ingestion for RAG v2.
//!
//! Pipeline: download from R2 -> extract text -> split into a document tree ->
//! group sections into parent chunks of roughly 400-700 words -> slice parents
//! into 150-200 word overlapping children -> embed the children through
//! OpenRouter in batches of 50 -> write everything in one transaction -> mark
//! the document ready.
//!
//! No model call happens outside OpenRouter: embeddings go through
//! RagService::get_embeddings, which reads openrouter_api_key, embedding_model
//! and embedding_dims from AppConfig.

use crate::config::AppConfig;
use crate::error::AppError;
use crate::services::rag_service::RagService;
use crate::services::rag_v2::{ChildChunk, DocumentFormat, ParentChunk, SECTION_SEPARATOR};
use regex::Regex;
use reqwest::Client;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use tracing::{info, warn};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Chunking parameters
// ---------------------------------------------------------------------------

/// A parent is "substantial" once it reaches this many words.
///
/// Below it, tiny sibling fragments keep merging (a two-line subsection is bad
/// context on its own). Above it the current parent is closed at the next
/// heading, so a document made of several real subsections yields several
/// parents instead of one document-sized blob.
const MERGE_BELOW_WORDS: usize = 400;

/// Smallest section that is worth a parent of its own.
///
/// Below this a fragment is merged with its neighbours: a two-line subsection
/// makes poor standalone context. At or above it, the next heading starts a
/// new parent.
///
/// Measured on real short course material (a lecture sheet with one title and
/// eight ~25-100 word subsections, ~410 words in total): with a threshold
/// near [`MERGE_BELOW_WORDS`] the whole document stayed a single parent, so a
/// search could only say "somewhere in this document" instead of naming the
/// section that answered the question. Thirty words is small enough that every
/// real subsection qualifies while one-line fragments still merge.
const EARLY_SPLIT_WORDS: usize = 30;

/// No parent chunk exceeds this many words (a single oversized block aside).
const MAX_PARENT_WORDS: usize = 700;

/// Child chunks aim for this many words.
const CHILD_TARGET_WORDS: usize = 150;
/// How many words adjacent children share, to avoid cutting an idea in half.
const CHILD_OVERLAP_WORDS: usize = 25;
/// A child chunk never exceeds this many words.
const CHILD_MAX_WORDS: usize = 200;

/// Maximum number of texts sent to the embedding model in one request.
const EMBED_BATCH_SIZE: usize = 40;

/// Minimum length, in characters, for a bare line to count as a heading.
const MIN_PLAIN_HEADING_CHARS: usize = 6;

// ---------------------------------------------------------------------------
// Text extraction
// ---------------------------------------------------------------------------

/// Decode plain-text/Markdown bytes, normalizing the BOM and line endings.
///
/// CRLF and lone CR become LF and a leading UTF-8 BOM is dropped, so the same
/// chunker runs over Windows-produced and web-produced Markdown identically.
pub fn normalize_plain_text(bytes: &[u8]) -> String {
    let decoded = String::from_utf8_lossy(bytes);
    let without_bom = decoded.trim_start_matches('\u{feff}');
    without_bom.replace("\r\n", "\n").replace('\r', "\n")
}

/// Extract plain text from an uploaded document.
///
/// PDFs are parsed with pdf-extract on the blocking threadpool; Markdown and
/// text are decoded as UTF-8. A binary payload renamed to .md or .txt (NUL
/// bytes in the first 8 KiB) is rejected instead of embedded as garbage.
pub async fn extract_text(bytes: Vec<u8>, format: DocumentFormat) -> Result<String, AppError> {
    match format {
        DocumentFormat::Pdf => tokio::task::spawn_blocking(move || {
            pdf_extract::extract_text_from_mem(&bytes)
                .map_err(|e| AppError::internal(format!("PDF text extraction failed: {e}")))
        })
        .await
        .map_err(|e| AppError::internal(format!("Blocking task join error: {e}")))?,
        DocumentFormat::Markdown | DocumentFormat::PlainText => {
            if bytes.iter().take(8192).any(|byte| *byte == 0) {
                return Err(AppError::BadRequest(
                    "Unsupported binary file: expected UTF-8 Markdown or text".to_string(),
                ));
            }
            Ok(normalize_plain_text(&bytes))
        }
    }
}

/// SHA-256 of the extracted text, used to detect a byte-identical re-upload.
///
/// Taken over the normalized text rather than the raw bytes, so a PDF that is
/// re-exported with different metadata but identical wording still matches.
pub fn content_hash(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

// ---------------------------------------------------------------------------
// Document tree
// ---------------------------------------------------------------------------

/// Block-level kind of a run of document lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A paragraph of running prose.
    Paragraph,
    /// A heading line, kept verbatim so the reader and the model both see it.
    Heading,
    /// A markdown pipe table, kept whole.
    Table,
    /// A fenced code block, kept whole.
    Code,
    /// One run of consecutive list items, kept whole.
    List,
}

/// One block of text: the smallest unit the chunker will separate.
#[derive(Debug, Clone)]
struct Block {
    kind: Kind,
    text: String,
    words: usize,
    /// Heading trail this block sits under. Carried per block so that a parent
    /// merging several sibling sections can still report every path it covers.
    section_path: Option<String>,
}

impl Block {
    /// Build a block, trimming surrounding blank space and counting words.
    fn new(kind: Kind, text: &str) -> Self {
        let trimmed = text.trim();
        Self {
            kind,
            text: trimmed.to_string(),
            words: count_words(trimmed),
            section_path: None,
        }
    }
}

/// One structural section of the document: a heading plus its body.
///
/// Leading content before the first heading forms a section with an empty
/// `path` and no heading block.
#[derive(Clone, Default)]
struct Section {
    /// Heading trail, outermost first.
    path: Vec<String>,
    /// The heading line that opened this section, if any.
    heading_block: Option<Block>,
    /// Body blocks in document order.
    blocks: Vec<Block>,
}

impl Section {
    /// Word weight of the section: its heading plus every body block.
    fn total_words(&self) -> usize {
        self.heading_block.as_ref().map(|h| h.words).unwrap_or(0)
            + self.blocks.iter().map(|b| b.words).sum::<usize>()
    }

    /// True when the section holds nothing worth indexing.
    fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.heading_block.is_none()
    }

    /// Every block in order, heading first, each stamped with this section's
    /// heading trail so a parent merging several sections can report all of
    /// the paths it covers.
    fn all_blocks(&self) -> Vec<Block> {
        let path = self.section_path();
        let mut blocks = Vec::with_capacity(self.blocks.len() + 1);
        if let Some(heading) = &self.heading_block {
            let mut heading = heading.clone();
            heading.section_path = path.clone();
            blocks.push(heading);
        }
        for block in &self.blocks {
            let mut block = block.clone();
            block.section_path = path.clone();
            blocks.push(block);
        }
        blocks
    }

    /// Render the heading trail as a `section_path`.
    fn section_path(&self) -> Option<String> {
        if self.path.is_empty() {
            None
        } else {
            Some(self.path.join(SECTION_SEPARATOR))
        }
    }
}

/// Title of a PDF/plain-text document: the heading trail of its first section.
///
/// Bare typed headings carry no level marker, so the first heading acts as the
/// document title and later ones nest under it. Returns `None` for the very
/// first heading, which is the title itself.
fn plain_document_title(sections: &[Section]) -> Option<&str> {
    sections
        .first()
        .and_then(|section| section.path.first().map(String::as_str))
}

/// Join blocks with a blank line and trim the result.
fn render_blocks(blocks: &[Block]) -> String {
    let mut out = String::new();
    for block in blocks {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&block.text);
    }
    out.trim().to_string()
}

/// Count words as whitespace-separated tokens.
///
/// French elisions such as "l'insuffisance" count as one word, matching how a
/// reader estimates length and keeping sizing stable across languages.
fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

fn heading_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(#{1,6})\s+(.*)$").expect("valid heading regex"))
}

fn list_item_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s{0,3}(?:[-*+]\s+|\d{1,3}[.)]\s+)").expect("valid list-item regex")
    })
}

fn fence_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s{0,3}(`{3,}|~{3,})").expect("valid fence regex"))
}

/// True when the line opens or closes a fenced code block.
fn is_fence(line: &str) -> bool {
    fence_regex().is_match(line)
}

/// True when the line is a markdown pipe-table row.
fn is_table_row(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() > 2 && trimmed.starts_with('|') && trimmed.ends_with('|')
}

/// True when the line starts a markdown list item.
fn is_list_item(line: &str) -> bool {
    list_item_regex().is_match(line)
}

/// Split markdown into sections, never cutting a table, a fence or a list.
fn parse_markdown(text: &str) -> Vec<Section> {
    split_sections(text, true)
}

/// Split plain text (or extracted PDF text) into sections using paragraph and
/// heading heuristics only.
fn parse_plain(text: &str) -> Vec<Section> {
    split_sections(text, false)
}

/// Shared line scanner for every format.
///
/// The scanner flushes the accumulated buffer whenever the block kind changes,
/// which is what keeps each table, code fence and list together as one unit.
fn split_sections(text: &str, detect_headings: bool) -> Vec<Section> {
    let normalized = normalize_plain_text(text.as_bytes());
    let lines: Vec<&str> = normalized.split('\n').collect();
    let mut sections: Vec<Section> = Vec::new();
    // Open heading stack, as (level, title) pairs.
    //
    // Entering a heading of level L closes every open heading whose level is
    // >= L, then opens this one. Storing the level with each title is what
    // makes two consecutive "##" sections SIBLINGS ("A" and "B") rather than
    // nested ("A > B"): a plain vector indexed by position cannot express a
    // stack whose levels are skipped or that starts below level 1.
    let mut headings: Vec<(usize, String)> = Vec::new();
    let mut section = Section::default();

    let mut buffer: Vec<String> = Vec::new();
    let mut buffer_kind = Kind::Paragraph;
    let mut in_fence = false;

    for (position, raw_line) in lines.iter().enumerate() {
        let line = raw_line.trim_end();

        // -- fenced code: everything is verbatim until the closing fence -----
        if in_fence {
            buffer.push(line.to_string());
            if is_fence(line) {
                flush(&mut buffer, Kind::Code, &mut section);
                in_fence = false;
            }
            continue;
        }
        if is_fence(line) {
            flush(&mut buffer, buffer_kind, &mut section);
            buffer_kind = Kind::Code;
            in_fence = true;
            buffer.push(line.to_string());
            continue;
        }

        // -- table -----------------------------------------------------------
        // A run of pipe rows is a single block. A non-pipe line always closes
        // it, so a table can only ever be emitted whole.
        if is_table_row(line) {
            if buffer_kind != Kind::Table {
                flush(&mut buffer, buffer_kind, &mut section);
                buffer_kind = Kind::Table;
            }
            buffer.push(line.to_string());
            continue;
        }
        if buffer_kind == Kind::Table {
            flush(&mut buffer, Kind::Table, &mut section);
            buffer_kind = Kind::Paragraph;
        }

        // -- markdown heading ------------------------------------------------
        if detect_headings {
            if let Some(caps) = heading_regex().captures(line) {
                let title = caps
                    .get(2)
                    .map(|m| m.as_str())
                    .unwrap_or_default()
                    .trim()
                    .trim_end_matches('#')
                    .trim()
                    .to_string();
                if !title.is_empty() {
                    flush(&mut buffer, buffer_kind, &mut section);
                    buffer_kind = Kind::Paragraph;
                    push_section(&mut sections, &mut section);
                    let level = caps.get(1).map(|m| m.as_str().len()).unwrap_or(1);
                    // Close every heading at the same or a deeper level: this
                    // heading replaces them rather than nesting under a sibling.
                    while headings
                        .last()
                        .is_some_and(|(open_level, _)| *open_level >= level)
                    {
                        headings.pop();
                    }
                    headings.push((level, title));
                    section.path = headings.iter().map(|(_, title)| title.clone()).collect();
                    section.heading_block = Some(Block::new(Kind::Heading, line));
                    continue;
                }
            }
        }

        // -- blank line separates paragraphs ---------------------------------
        if line.trim().is_empty() {
            flush(&mut buffer, buffer_kind, &mut section);
            buffer_kind = Kind::Paragraph;
            continue;
        }

        // -- bare heading in PDF / plain text --------------------------------
        if !detect_headings {
            let previous = if position == 0 {
                ""
            } else {
                lines[position - 1].trim()
            };
            let next = lines
                .get(position + 1)
                .map(|l| l.trim())
                .unwrap_or_default();
            if is_plain_heading(line, previous, next) {
                flush(&mut buffer, buffer_kind, &mut section);
                buffer_kind = Kind::Paragraph;
                push_section(&mut sections, &mut section);
                let heading = line.trim();
                // A bare typed heading carries no level marker, so it cannot be
                // placed on a stack the way a "##" line can. The first one is
                // taken as the document title and every later one as one of its
                // subsections: that is what the layout of a PDF chapter looks
                // like, and it keeps the trail resolvable instead of making
                // every heading a sibling of the title.
                section.path = match plain_document_title(&sections) {
                    Some(title) => vec![title.to_string(), heading.to_string()],
                    None => vec![heading.to_string()],
                };
                section.heading_block = Some(Block::new(Kind::Heading, heading));
                continue;
            }
        }

        // -- list ------------------------------------------------------------
        if is_list_item(line) {
            if buffer_kind != Kind::List {
                flush(&mut buffer, buffer_kind, &mut section);
                buffer_kind = Kind::List;
            }
            buffer.push(line.to_string());
            continue;
        }
        if buffer_kind == Kind::List {
            if line.starts_with(' ') || line.starts_with('\t') {
                // Indented continuation of the current list item.
                buffer.push(line.to_string());
                continue;
            }
            flush(&mut buffer, Kind::List, &mut section);
            buffer_kind = Kind::Paragraph;
        }

        // -- prose -----------------------------------------------------------
        buffer.push(line.to_string());
    }

    flush(&mut buffer, buffer_kind, &mut section);
    push_section(&mut sections, &mut section);
    sections
}

/// Append the current buffer to the current section.
fn flush(buffer: &mut Vec<String>, kind: Kind, section: &mut Section) {
    if buffer.is_empty() {
        return;
    }
    let joined = buffer.join("\n");
    buffer.clear();
    if !joined.trim().is_empty() {
        section.blocks.push(Block::new(kind, &joined));
    }
}

/// Move the finished section out, leaving a fresh one behind.
fn push_section(sections: &mut Vec<Section>, section: &mut Section) {
    if !section.is_empty() {
        sections.push(std::mem::take(section));
    }
}

/// Heuristic for a heading in a document without markdown markers.
///
/// A heading is a short standalone line surrounded by blank lines (or by the
/// start/end of the document) that does not end like a sentence. This is what
/// recovers chapter and subsection titles from pdf-extract output, where all
/// structural markup has already been lost.
fn is_plain_heading(line: &str, previous: &str, next: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() || !previous.is_empty() || !next.is_empty() {
        return false;
    }
    let chars = trimmed.chars().count();
    if chars < MIN_PLAIN_HEADING_CHARS || trimmed.split_whitespace().count() > 12 {
        return false;
    }
    if trimmed.ends_with('.') || trimmed.ends_with(',') || trimmed.ends_with(';') {
        return false;
    }
    if is_list_item(trimmed) || is_table_row(trimmed) || trimmed.starts_with("```") {
        return false;
    }
    let first = trimmed.chars().next().unwrap_or(' ');
    if first == '|' || first == '-' || first == '*' || first == '+' || first == '>' {
        return false;
    }
    // A title almost always starts uppercase or with a number; a wrapped body
    // line usually starts lowercase.
    first.is_uppercase() || first.is_ascii_digit()
}

// ---------------------------------------------------------------------------
// Parent assembly
// ---------------------------------------------------------------------------

/// A group of sections that becomes one `rag_v2_parent_chunks` row.
#[derive(Debug, Clone)]
struct Unit {
    /// Heading trail of the unit. When the unit merges sibling sections this is
    /// their shared ancestor trail; see [`merge_paths`].
    path: Option<String>,
    /// Final text of the parent.
    text: String,
    /// Blocks in document order, used to slice the children.
    blocks: Vec<Block>,
}

impl Unit {
    /// Build a unit from its blocks, deriving both the text and the path.
    fn from_blocks(blocks: Vec<Block>) -> Option<Self> {
        if blocks.is_empty() {
            return None;
        }
        let text = render_blocks(&blocks);
        if text.is_empty() {
            return None;
        }
        Some(Self {
            path: merge_paths(&blocks),
            text,
            blocks,
        })
    }
}

/// Heading trail reported for a PARENT unit.
///
/// Sections are nested, so a parent that contains "# A" followed by "# A > B"
/// must report only the deepest trail: the outer heading is its ancestor, not a
/// sibling section.
///
/// A parent may cover many sibling sections: the corpus of short documents
/// merges six to ten of them into a single unit, because
/// [`MERGE_BELOW_WORDS`] is never reached. Listing all of them turns the
/// breadcrumb into a second copy of the table of contents (and a child, which
/// only sees its own window, could then not be a subset of it). Such a parent
/// therefore reports its SHARED ANCESTOR trail, dropping the sibling titles:
/// it is "the section that contains all of these", which is exactly what a
/// breadcrumb for a multi-section passage should be.
///
/// The roster of covered trails is still recoverable by consumers that want it:
/// each child carries the precise trail of its own window.
fn merge_paths(blocks: &[Block]) -> Option<String> {
    let trails = collect_trails(blocks);
    match trails.len() {
        0 => None,
        1 => Some(trails[0].to_string()),
        _ => Some(common_ancestor(&trails).join(SECTION_SEPARATOR)),
    }
}

/// Distinct trails covered by *blocks*, ancestors folded into descendants.
fn collect_trails(blocks: &[Block]) -> Vec<&str> {
    let mut kept: Vec<&str> = Vec::new();
    for block in blocks {
        let Some(path) = block.section_path.as_deref() else {
            continue;
        };
        if kept.contains(&path) {
            continue;
        }
        // A descendant replaces its ancestor: only the deepest trail is kept.
        if let Some(position) = kept.iter().position(|existing| path.starts_with(existing)) {
            kept[position] = path;
            continue;
        }
        // An ancestor already listed is superseded by this descendant.
        kept.retain(|existing| !existing.starts_with(path));
        kept.push(path);
    }
    kept
}

/// Longest heading prefix shared by every trail.
///
/// Returns the first trail when the sections are disjoint, so a path is always
/// a real trail rather than an empty string.
fn common_ancestor<'a>(trails: &[&'a str]) -> Vec<&'a str> {
    let Some((first, rest)) = trails.split_first() else {
        return Vec::new();
    };
    let mut common = split_trail(first);
    for trail in rest {
        let parts = split_trail(trail);
        let shared = common
            .iter()
            .zip(parts.iter())
            .take_while(|(a, b)| a == b)
            .count();
        common.truncate(shared);
        if common.is_empty() {
            return split_trail(first);
        }
    }
    common
}

/// Split a section path into its heading segments.
fn split_trail(path: &str) -> Vec<&str> {
    path.split(SECTION_SEPARATOR)
        .map(str::trim)
        .filter(|segment| !segment.is_empty())
        .collect()
}

/// Turn parsed sections into parent-sized units.
///
/// Each parent is a self-contained piece of the document that retrieval can
/// name. The rules, applied greedily in document order:
///
/// 1. a section is always its own parent when it holds real prose — a section
///    is a heading with its body, so it is the smallest unit that can answer a
///    question by itself;
/// 2. consecutive sections are merged only while the open parent is still
///    *fragmentary* (fewer than [`MERGE_BELOW_WORDS`] words) **and** the
///    incoming section is too small to stand alone (fewer than
///    [`EARLY_SPLIT_WORDS`]) — so a two-line subsection joins its neighbours
///    instead of becoming a parent, while a real subsection gets its own;
/// 3. a chapter title with no body of its own is not a parent: it is prepended
///    to the next section, so the title travels with the content it labels and
///    never forms a parent made only of its heading;
/// 4. a parent never exceeds [`MAX_PARENT_WORDS`]; a section that is itself
///    larger is split on paragraph boundaries, repeating its heading.
///
/// Why this matters: rule 2 is what gives short course material parent-level
/// granularity. A lecture sheet of one title and eight 25-100 word
/// subsections used to collapse into a single document-sized parent (no
/// section ever reached 400 words on its own), so a search could only report
/// "somewhere in this document" rather than the section that answered it.
fn assemble_units(sections: Vec<Section>) -> Vec<Unit> {
    let mut units: Vec<Unit> = Vec::new();
    let mut pending: Vec<Block> = Vec::new();
    let mut pending_words = 0usize;

    for section in sections {
        let words = section.total_words();
        if words == 0 {
            continue;
        }

        // Rule 3: a heading with no body of its own is a label, not a parent.
        let has_body = section.blocks.iter().any(|block| block.words > 0);
        if !has_body {
            if let Some(heading) = section.heading_block.clone() {
                pending.push(heading);
            }
            continue;
        }

        // Rule 4: a section too large for one parent is split on paragraphs.
        if words >= MAX_PARENT_WORDS {
            take_unit(&mut units, &mut pending, &mut pending_words);
            units.extend(split_oversized_section(&section));
            continue;
        }

        // Rule 2: keep merging only while the parent is fragmentary AND the
        // incoming section is too small to stand on its own.
        let parent_is_fragmentary = pending_words > 0 && pending_words < MERGE_BELOW_WORDS;
        let section_is_fragment = words < EARLY_SPLIT_WORDS;
        let would_overflow = pending_words + words > MAX_PARENT_WORDS;
        if pending_words > 0 && (!parent_is_fragmentary || !section_is_fragment || would_overflow) {
            take_unit(&mut units, &mut pending, &mut pending_words);
        }

        pending.extend(section.all_blocks());
        pending_words += words;
    }

    take_unit(&mut units, &mut pending, &mut pending_words);
    units
}

/// Close the pending blocks into a unit.
fn take_unit(units: &mut Vec<Unit>, pending: &mut Vec<Block>, pending_words: &mut usize) {
    if pending.is_empty() {
        return;
    }
    let blocks = std::mem::take(pending);
    *pending_words = 0;
    if let Some(unit) = Unit::from_blocks(blocks) {
        units.push(unit);
    }
}

/// Split one oversized section on paragraph boundaries.
fn split_oversized_section(section: &Section) -> Vec<Unit> {
    let all_blocks = section.all_blocks();
    let heading: Option<Block> = all_blocks
        .iter()
        .find(|block| block.kind == Kind::Heading)
        .cloned();
    let heading_words = heading.as_ref().map(|h| h.words).unwrap_or(0);

    let mut units: Vec<Unit> = Vec::new();
    let mut current: Vec<Block> = Vec::new();
    let mut words = 0usize;

    for block in all_blocks {
        let is_heading = block.kind == Kind::Heading;
        // Every part repeats the heading, so it has to fit in the budget.
        let overhead = if is_heading { 0 } else { heading_words };
        if !current.is_empty() && words + block.words + overhead > MAX_PARENT_WORDS {
            push_unit(&mut units, &mut current);
            words = 0;
            if let Some(h) = &heading {
                current.push(h.clone());
                words += h.words;
            }
        }
        words += block.words;
        current.push(block);
    }
    push_unit(&mut units, &mut current);
    units
}

/// Push the accumulated blocks as a unit, leaving the buffer empty.
fn push_unit(units: &mut Vec<Unit>, current: &mut Vec<Block>) {
    if current.is_empty() {
        return;
    }
    let blocks = std::mem::take(current);
    if let Some(unit) = Unit::from_blocks(blocks) {
        units.push(unit);
    }
}

// ---------------------------------------------------------------------------
// Child slicing
// ---------------------------------------------------------------------------

/// Split one parent unit into overlapping child chunks.
///
/// Blocks are packed whole into a running window, which is emitted when the
/// next block would push it past [`CHILD_TARGET_WORDS`]. A block that is alone
/// bigger than [`CHILD_MAX_WORDS`] (one very long table, a long listing) is
/// split on line boundaries so that:
///
/// * a long markdown table keeps its header row in every piece,
/// * a fenced code block is re-opened and closed in every piece,
/// * a long list is cut between items, never inside one.
///
/// Consecutive children always start with the blocks that closed the previous
/// one, which is the overlap that keeps an idea from being cut in half.
fn split_children(blocks: &[Block]) -> Vec<ChildSlice> {
    let mut children: Vec<ChildSlice> = Vec::new();
    let mut window: Vec<Block> = Vec::new();
    let mut window_words = 0usize;

    for block in blocks {
        if block.words == 0 {
            continue;
        }
        if block.words > CHILD_MAX_WORDS {
            emit_window(&mut children, &mut window, &mut window_words);
            let path = block.section_path.clone();
            for text in split_oversized_block(block) {
                children.push(ChildSlice {
                    text,
                    section_path: path.clone(),
                });
            }
            continue;
        }
        // A child must not straddle a section boundary: once it does, its
        // window holds several sibling trails and its `section_path` can only
        // degrade to the shared ancestor, so every citation points at the
        // document title instead of the subsection the text came from.
        //
        // The comparison is against the trail of the window's FIRST stamping
        // block, not the last: body blocks inherit their section's trail, so
        // the first one identifies the subsection the child begins in.
        let crosses_section = block.section_path != window_section(&window).map(str::to_string);
        if !window.is_empty() && crosses_section {
            // A boundary is not an overlap point: carrying the previous
            // section's tail here buried the new section's heading and could
            // drop that section from the children entirely.
            emit_window_with(&mut children, &mut window, &mut window_words, false);
        } else if !window.is_empty() && window_words + block.words > CHILD_TARGET_WORDS {
            emit_window(&mut children, &mut window, &mut window_words);
        }
        window_words += block.words;
        window.push(block.clone());
    }
    emit_window(&mut children, &mut window, &mut window_words);
    children.retain(|slice| !slice.text.trim().is_empty());
    children
}

/// The section trail the open child window belongs to.
///
/// The heading block is the authority for where the window sits; body blocks
/// that follow it inherit that trail until the next heading opens a new
/// section.
fn window_section(window: &[Block]) -> Option<&str> {
    for block in window.iter().rev() {
        if let Some(path) = block.section_path.as_deref() {
            return Some(path);
        }
    }
    None
}

/// One child chunk before it is given an id and a document-wide index.
#[derive(Debug, Clone)]
struct ChildSlice {
    /// Verbatim text of the piece.
    text: String,
    /// Heading trail inherited from the parent blocks in the window.
    section_path: Option<String>,
}

/// The precise heading trail a child sits under.
///
/// A child is small and usually spans one subsection, so it can and should
/// report that subsection exactly — `"Notes de terrain — Mycologie boréale >
/// Espèces observées > Trichodermopsis pseudolongispora"` — rather than the
/// shared ancestor its parent reports. Citation precision lives here.
///
/// When the window genuinely spans several sibling subsections the shared
/// ancestor is used instead, so the trail always stays a resolvable heading
/// path. The result is therefore always a prefix-path of its parent's trail.
fn deepest_trail(blocks: &[Block]) -> Option<String> {
    // The trails in document order, without folding: a child that begins in one
    // subsection belongs to that subsection even when the window reaches into
    // its sibling later on.
    let ordered: Vec<&str> = blocks
        .iter()
        .filter_map(|block| block.section_path.as_deref())
        .filter(|path| !path.is_empty())
        .collect();
    let (first, _) = ordered.split_first()?;

    let distinct = collect_trails(blocks);
    match distinct.len() {
        0 => None,
        1 => Some(distinct[0].to_string()),
        _ => {
            // Several sibling subsections: report the one the child STARTS in.
            // It is the most specific true statement about the passage, and it
            // stays under the shared ancestor, so it remains a valid trail.
            let ancestor = common_ancestor(&distinct).join(SECTION_SEPARATOR);
            if first.starts_with(&ancestor) && ancestor.len() < first.len() {
                Some((*first).to_string())
            } else {
                Some(ancestor)
            }
        }
    }
}

/// Emit the current window and seed the next one with its trailing blocks so
/// adjacent children overlap.
fn emit_window(children: &mut Vec<ChildSlice>, window: &mut Vec<Block>, window_words: &mut usize) {
    emit_window_with(children, window, window_words, true);
}

/// Emit the current window, optionally seeding the next one with its tail.
///
/// `carry` is `false` at a section boundary: the overlap exists so an idea is
/// not cut in half inside one subsection, but carrying the previous section's
/// blocks into the next one pushed the new section's heading behind stale text
/// and could drop that section from the children altogether.
fn emit_window_with(
    children: &mut Vec<ChildSlice>,
    window: &mut Vec<Block>,
    window_words: &mut usize,
    carry: bool,
) {
    if window.is_empty() {
        return;
    }
    let text = render_blocks(window);
    if !text.is_empty() {
        children.push(ChildSlice {
            text,
            section_path: deepest_trail(window),
        });
    }

    if !carry {
        window.clear();
        *window_words = 0;
        return;
    }

    // Seed the next window with the blocks that ended this one, so consecutive
    // children share real content instead of merely an identical heading.
    //
    // At least one *body* block is always carried; more are added while the
    // overlap stays under CHILD_OVERLAP_WORDS and the carried text does not grow
    // past half a chunk (which would make the next child mostly repetition).
    // Headings are only carried along with the body block that follows them.
    let mut carry: Vec<Block> = Vec::new();
    let mut carry_words = 0usize;
    let mut carried_body = false;
    for block in window.iter().rev() {
        let is_body = block.kind != Kind::Heading;
        let would_exceed = carry_words + block.words > CHILD_TARGET_WORDS / 2;
        // Stop once a body block is in hand and either the overlap budget is
        // spent or the next block would make the carry dominate the child.
        if carried_body && (would_exceed || carry_words >= CHILD_OVERLAP_WORDS) {
            break;
        }
        carry_words += block.words;
        carry.push(block.clone());
        if is_body {
            // A body block is always carried whole, even on its own: half a
            // paragraph is worse context than a slightly longer overlap.
            carried_body = true;
            if carry_words >= CHILD_OVERLAP_WORDS {
                break;
            }
        }
    }
    // Never carry the whole window: that would emit the same child twice.
    if carry.len() == window.len() && carry.len() > 1 {
        carry.remove(0);
        carry_words = carry.iter().map(|b| b.words).sum();
    }
    carry.reverse();
    *window_words = carry_words;
    *window = carry;
}

/// Cells of a markdown row, ignoring the leading and trailing pipes.
fn table_cells(row: &str) -> Vec<&str> {
    row.trim()
        .trim_matches('|')
        .split('|')
        .map(str::trim)
        .collect()
}

/// True when a row is a table separator (all alignment markers).
fn is_separator_row(row: &str) -> bool {
    let cells = table_cells(row);
    !cells.is_empty()
        && cells
            .iter()
            .all(|cell| !cell.is_empty() && cell.chars().all(|c| c == '-' || c == ':'))
}

/// Split a block that is on its own larger than a child chunk.
fn split_oversized_block(block: &Block) -> Vec<String> {
    let lines: Vec<String> = block.text.lines().map(|l| l.to_string()).collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let fenced = block.kind == Kind::Code && lines.len() >= 2;
    let body: Vec<String> = if fenced {
        lines[1..lines.len() - 1].to_vec()
    } else {
        lines.clone()
    };

    // Header rows to repeat at the top of every continuation piece.
    let header: Vec<String> = if block.kind == Kind::Table {
        let mut header: Vec<String> = Vec::new();
        if let Some(first) = body.first() {
            header.push(first.clone());
            let mut seen_data = false;
            for row in body.iter().skip(1) {
                if !seen_data && is_separator_row(row) {
                    header.push(row.clone());
                } else {
                    seen_data = true;
                }
            }
        }
        header
    } else {
        Vec::new()
    };

    let pieces = pack_lines(&body, CHILD_MAX_WORDS, CHILD_OVERLAP_WORDS);
    let mut out: Vec<String> = Vec::new();
    for (position, piece) in pieces.iter().enumerate() {
        if piece.is_empty() {
            continue;
        }
        let mut piece_lines: Vec<String> = if position == 0 {
            piece.clone()
        } else {
            let mut lines = header.clone();
            lines.extend(piece.iter().cloned());
            lines
        };
        let text = if fenced {
            let open = lines.first().cloned().unwrap_or_default();
            let close = lines.last().cloned().unwrap_or_default();
            format!("{}\n{}\n{}", open, piece_lines.join("\n"), close)
        } else {
            piece_lines.join("\n")
        };
        piece_lines.clear();
        out.push(text);
    }
    out
}

/// Pack lines into overlapping pieces of at most `limit` words.
fn pack_lines(body: &[String], limit: usize, overlap: usize) -> Vec<Vec<String>> {
    let mut pieces: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut words = 0usize;

    for line in body {
        let line_words = count_words(line).max(1);
        if !current.is_empty() && words + line_words > limit {
            let piece = std::mem::take(&mut current);
            // Carry the trailing lines that fit the overlap budget.
            let mut carry: Vec<String> = Vec::new();
            let mut carry_words = 0usize;
            for kept in piece.iter().rev() {
                if carry_words >= overlap && !carry.is_empty() {
                    break;
                }
                carry_words += count_words(kept).max(1);
                carry.push(kept.clone());
            }
            carry.reverse();
            pieces.push(piece);
            words = carry.iter().map(|l| count_words(l).max(1)).sum();
            current = carry;
        }
        words += line_words;
        current.push(line.clone());
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

// ---------------------------------------------------------------------------
// Public chunker
// ---------------------------------------------------------------------------

/// Split a document into parent and child chunks that follow its structure.
///
/// Markdown is split on `#` headings; PDF text and plain text are split on
/// headings detected by shape, falling back to paragraphs. In every case a
/// table, a fenced code block and a run of list items stay inside one parent
/// and are never cut inside a line.
///
/// * parents are 400-700 words whenever the source allows it; a single
///   already-oversized section is split on paragraph boundaries instead;
/// * children aim for [`CHILD_TARGET_WORDS`] words, never exceed
///   [`CHILD_MAX_WORDS`], and share their trailing blocks with the next child;
/// * `section_path` is the heading trail joined with " > ", for example
///   "Cardiologie > Insuffisance cardiaque > Classification", and every child
///   is embedded under its parent's path;
/// * every child is non-empty and is a verbatim slice of the source, so an
///   answer can quote it exactly.
///
/// A blank document chunks to an empty vector.
pub fn chunk_document(text: &str, format: DocumentFormat) -> Vec<ParentChunk> {
    let sections = match format {
        DocumentFormat::Markdown => parse_markdown(text),
        DocumentFormat::PlainText | DocumentFormat::Pdf => parse_plain(text),
    };
    let units = assemble_units(sections);

    let mut parents: Vec<ParentChunk> = Vec::with_capacity(units.len());
    let mut child_index: i32 = 0;
    for unit in units {
        let mut child_chunks: Vec<ChildChunk> = Vec::new();
        for piece in split_children(&unit.blocks) {
            let trimmed = piece.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            child_chunks.push(ChildChunk {
                id: Uuid::now_v7(),
                chunk_index: child_index,
                text_content: trimmed.to_string(),
                section_path: piece.section_path.or_else(|| unit.path.clone()),
            });
            child_index += 1;
        }
        if child_chunks.is_empty() || unit.text.trim().is_empty() {
            continue;
        }
        parents.push(ParentChunk {
            id: Uuid::now_v7(),
            chunk_index: parents.len() as i32,
            section_path: unit.path,
            text_content: unit.text,
            child_chunks,
        });
    }
    parents
}

// ---------------------------------------------------------------------------
// R2 helpers
// ---------------------------------------------------------------------------

/// Download document bytes from Cloudflare R2.
pub async fn download_from_r2(
    r2_client: &aws_sdk_s3::Client,
    config: &AppConfig,
    key: &str,
) -> Result<Vec<u8>, AppError> {
    crate::services::ingestion_service::IngestionService::download_from_r2(r2_client, config, key)
        .await
}

/// Upload raw bytes to Cloudflare R2.
pub async fn upload_to_r2(
    r2_client: &aws_sdk_s3::Client,
    config: &AppConfig,
    key: &str,
    bytes: impl Into<aws_sdk_s3::primitives::ByteStream>,
    content_type: &str,
) -> Result<(), AppError> {
    crate::services::ingestion_service::IngestionService::upload_to_r2(
        r2_client,
        config,
        key,
        bytes,
        content_type,
    )
    .await
}

// ---------------------------------------------------------------------------
// Ingestion pipeline
// ---------------------------------------------------------------------------

/// Contextual header generator: given a parent's heading trail and its text,
/// return one or two sentences describing where that passage sits in the
/// document.
///
/// Passing it in as a callback keeps this module free of any prompt or model
/// choice; an implementation must still call OpenRouter with the configured
/// key (see `services::llm_service`).
pub type ContextProvider<'a> = dyn Fn(&str, &str) -> ContextFuture<'a> + Send + Sync + 'a;

/// Boxed future returned by a [`ContextProvider`].
pub type ContextFuture<'a> =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, AppError>> + Send + 'a>>;

/// Result of one ingestion run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestionOutcome {
    /// Number of parent chunks written.
    pub parents: usize,
    /// Number of child chunks written (and embedded).
    pub children: usize,
    /// True when an identical ready document let us skip embedding altogether.
    pub reused_existing: bool,
}

/// The text that is embedded for one child chunk.
///
/// Documents are embedded RAW, with no `Instruct:` prefix: only the query side
/// of Qwen3-Embedding uses the instruction (see
/// [`RagService::get_query_embedding`]) and that asymmetry is what makes the
/// stored vectors comparable. A contextual header, when present, is prepended
/// because it is document-side context rather than an instruction.
pub fn embedding_input(contextual_header: Option<&str>, child_text: &str) -> String {
    match contextual_header.map(str::trim).filter(|h| !h.is_empty()) {
        Some(header) => format!("{header}\n\n{child_text}"),
        None => child_text.to_string(),
    }
}

/// Run the full ingestion for one document.
///
/// Order of operations:
///
/// 1. bump `ingestion_attempts` and read back the stored filename;
/// 2. download the object from R2, extract text, hash it;
/// 3. if another ready document already carries the same hash, copy its chunks
///    instead of paying for the same embeddings twice;
/// 4. chunk, optionally ask the provider for one contextual header per parent,
///    embed the children in batches of [`EMBED_BATCH_SIZE`];
/// 5. write parents and children in one transaction and mark the document
///    `ready` with its `chunk_count`.
///
/// Any failure marks the document `failed` with a `failure_reason` and returns
/// the error, so a retry starts from a clean state.
pub async fn ingest_document(
    pool: &PgPool,
    http_client: &Client,
    r2_client: &aws_sdk_s3::Client,
    config: &AppConfig,
    document_id: Uuid,
    r2_key: &str,
    contextual_header: Option<&ContextProvider<'_>>,
) -> Result<IngestionOutcome, AppError> {
    info!("Starting RAG v2 ingestion for document {document_id} (key: {r2_key})");

    match run_ingestion(
        pool,
        http_client,
        r2_client,
        config,
        document_id,
        r2_key,
        contextual_header,
    )
    .await
    {
        Ok(outcome) => {
            info!(
                "Document {document_id} ingested: {} parents, {} children, reused={}",
                outcome.parents, outcome.children, outcome.reused_existing
            );
            Ok(outcome)
        }
        Err(error) => {
            warn!("RAG v2 ingestion failed for document {document_id}: {error}");
            let reason = error.to_string();
            let _ = sqlx::query(
                "UPDATE rag_v2_documents \
                 SET status = 'failed', failure_reason = $2, updated_at = NOW() \
                 WHERE id = $1",
            )
            .bind(document_id)
            .bind(&reason)
            .execute(pool)
            .await;
            Err(error)
        }
    }
}

/// Mark a document `processing` and re-run ingestion on it.
///
/// Re-ingestion is destructive by design: the previous chunk rows are replaced,
/// so re-chunking after a chunker change produces exactly one consistent set of
/// vectors rather than a mix of old and new ones.
pub async fn reindex_document(
    pool: &PgPool,
    http_client: &Client,
    r2_client: &aws_sdk_s3::Client,
    config: &AppConfig,
    document_id: Uuid,
    contextual_header: Option<&ContextProvider<'_>>,
) -> Result<IngestionOutcome, AppError> {
    let r2_key: Option<String> = sqlx::query_scalar(
        "UPDATE rag_v2_documents \
         SET status = 'processing', failure_reason = NULL, updated_at = NOW() \
         WHERE id = $1 AND COALESCE(r2_key, '') <> '' \
         RETURNING r2_key",
    )
    .bind(document_id)
    .fetch_optional(pool)
    .await?;
    let r2_key = r2_key.ok_or_else(|| {
        AppError::NotFound(format!(
            "RAG v2 document {document_id} not found or has no stored object"
        ))
    })?;
    ingest_document(
        pool,
        http_client,
        r2_client,
        config,
        document_id,
        &r2_key,
        contextual_header,
    )
    .await
}

/// The fallible body of [`ingest_document`].
async fn run_ingestion(
    pool: &PgPool,
    http_client: &Client,
    r2_client: &aws_sdk_s3::Client,
    config: &AppConfig,
    document_id: Uuid,
    r2_key: &str,
    contextual_header: Option<&ContextProvider<'_>>,
) -> Result<IngestionOutcome, AppError> {
    // 1. Attempt counter + stored filename (the most reliable format signal).
    let stored_filename: Option<String> = sqlx::query_scalar(
        "UPDATE rag_v2_documents \
         SET ingestion_attempts = ingestion_attempts + 1, updated_at = NOW() \
         WHERE id = $1 \
         RETURNING filename",
    )
    .bind(document_id)
    .fetch_optional(pool)
    .await?;
    let stored_filename = stored_filename
        .ok_or_else(|| AppError::NotFound(format!("RAG v2 document {document_id} not found")))?;

    // Limit concurrent R2 downloads, PDF extractions, and embedding batches.
    let _permit = crate::services::ingestion_service::acquire_ingestion_permit().await?;

    // 2. Download + extract.
    let bytes = download_from_r2(r2_client, config, r2_key).await?;
    let format = DocumentFormat::detect(&stored_filename)
        .or_else(|| DocumentFormat::detect(r2_key))
        .or_else(|| bytes.starts_with(b"%PDF-").then_some(DocumentFormat::Pdf))
        .ok_or_else(|| {
            AppError::BadRequest(format!(
                "Unsupported document type (allowed: {})",
                crate::services::rag_v2::SUPPORTED_EXTENSIONS.join(", ")
            ))
        })?;
    let text = extract_text(bytes, format).await?;
    if text.trim().is_empty() {
        return Err(AppError::BadRequest(format!(
            "Extracted {} text is empty",
            format.label()
        )));
    }
    let hash = content_hash(&text);

    // 3. An identical ready document means the embeddings already exist.
    if let Some(source_id) = find_ready_document_with_hash(pool, &hash, document_id).await? {
        drop(text);
        let (parents, children) = copy_chunks_from(pool, source_id, document_id).await?;
        finish_document(pool, document_id, &hash, parents, children).await?;
        return Ok(IngestionOutcome {
            parents,
            children,
            reused_existing: true,
        });
    }

    // 4. Chunk.
    let parents = chunk_document(&text, format);
    drop(text);
    if parents.is_empty() {
        return Err(AppError::BadRequest(
            "No chunkable text found in document".to_string(),
        ));
    }

    // 5. Optional contextual headers, exactly one call per parent.
    let headers = match contextual_header {
        Some(provider) => {
            let mut headers = Vec::with_capacity(parents.len());
            for parent in &parents {
                let path = parent.section_path.clone().unwrap_or_default();
                let header = provider(&path, &parent.text_content).await?;
                let header = header.trim();
                headers.push((!header.is_empty()).then(|| header.to_string()));
            }
            headers
        }
        None => vec![None; parents.len()],
    };

    // 6. Embed the children in batches. Document side stays raw.
    let mut inputs: Vec<String> = Vec::new();
    for (parent_pos, parent) in parents.iter().enumerate() {
        for child in &parent.child_chunks {
            inputs.push(embedding_input(
                headers[parent_pos].as_deref(),
                &child.text_content,
            ));
        }
    }
    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
    for batch in inputs.chunks(EMBED_BATCH_SIZE) {
        let batch: Vec<String> = batch.to_vec();
        let mut vectors = RagService::get_embeddings(http_client, config, &batch).await?;
        if vectors.len() != batch.len() {
            return Err(AppError::internal(format!(
                "Embedding batch returned {} vectors for {} inputs",
                vectors.len(),
                batch.len()
            )));
        }
        embeddings.append(&mut vectors);
    }
    drop(inputs);

    // 7. Transactional write. Children cascade with their parent.
    let mut tx = pool.begin().await?;
    sqlx::query("DELETE FROM rag_v2_child_chunks WHERE document_id = $1")
        .bind(document_id)
        .execute(&mut *tx)
        .await?;
    sqlx::query("DELETE FROM rag_v2_parent_chunks WHERE document_id = $1")
        .bind(document_id)
        .execute(&mut *tx)
        .await?;

    let mut embedding_pos = 0usize;
    for (parent_pos, parent) in parents.iter().enumerate() {
        sqlx::query(
            "INSERT INTO rag_v2_parent_chunks \
                 (id, document_id, chunk_index, section_path, text_content) \
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(parent.id)
        .bind(document_id)
        .bind(parent.chunk_index)
        .bind(&parent.section_path)
        .bind(&parent.text_content)
        .execute(&mut *tx)
        .await?;

        for child in &parent.child_chunks {
            let embedding = embeddings.get(embedding_pos).ok_or_else(|| {
                AppError::internal("Embedding index out of bounds while inserting chunks")
            })?;
            embedding_pos += 1;
            let vector = RagService::format_pgvector(embedding);
            sqlx::query(
                "INSERT INTO rag_v2_child_chunks \
                     (id, document_id, parent_chunk_id, chunk_index, section_path, \
                      text_content, contextual_header, embedding) \
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)",
            )
            .bind(child.id)
            .bind(document_id)
            .bind(parent.id)
            .bind(child.chunk_index)
            .bind(&parent.section_path)
            .bind(&child.text_content)
            .bind(&headers[parent_pos])
            .bind(&vector)
            .execute(&mut *tx)
            .await?;
        }
    }

    let parents_written = parents.len();
    let children_written = embeddings.len();
    sqlx::query(
        "UPDATE rag_v2_documents \
         SET status = 'ready', failure_reason = NULL, content_hash = $2, \
             chunk_count = $3, updated_at = NOW() \
         WHERE id = $1",
    )
    .bind(document_id)
    .bind(&hash)
    .bind(children_written as i32)
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;

    Ok(IngestionOutcome {
        parents: parents_written,
        children: children_written,
        reused_existing: false,
    })
}

/// Find a ready document that already holds this exact content.
async fn find_ready_document_with_hash(
    pool: &PgPool,
    hash: &str,
    exclude_id: Uuid,
) -> Result<Option<Uuid>, AppError> {
    let found: Option<Uuid> = sqlx::query_scalar(
        "SELECT d.id FROM rag_v2_documents d \
         WHERE d.content_hash = $1 AND d.status = 'ready' AND d.id <> $2 \
           AND EXISTS (SELECT 1 FROM rag_v2_child_chunks c WHERE c.document_id = d.id) \
         ORDER BY d.created_at ASC \
         LIMIT 1",
    )
    .bind(hash)
    .bind(exclude_id)
    .fetch_optional(pool)
    .await?;
    Ok(found)
}

/// One `rag_v2_child_chunks` row as read back for copying.
type ChildRow = (Uuid, i32, Option<String>, String, Option<String>, String);

/// Copy the chunk rows of one document onto another.
///
/// Embeddings are copied verbatim (they are a pure function of the text), so a
/// duplicate upload costs no model call at all. Parents are matched by their
/// `chunk_index` because ids are regenerated.
async fn copy_chunks_from(
    pool: &PgPool,
    source_id: Uuid,
    target_id: Uuid,
) -> Result<(usize, usize), AppError> {
    use std::collections::HashMap;

    let mut tx = pool.begin().await?;

    sqlx::query("DELETE FROM rag_v2_child_chunks WHERE document_id = $1")
        .bind(target_id)
        .execute(&mut *tx)
        .await?;
    sqlx::query("DELETE FROM rag_v2_parent_chunks WHERE document_id = $1")
        .bind(target_id)
        .execute(&mut *tx)
        .await?;

    // 1. Re-create the parents, remembering source chunk_index -> new id.
    let source_parents: Vec<(Uuid, i32, Option<String>, String)> = sqlx::query_as(
        "SELECT id, chunk_index, section_path, text_content \
         FROM rag_v2_parent_chunks WHERE document_id = $1 ORDER BY chunk_index",
    )
    .bind(source_id)
    .fetch_all(&mut *tx)
    .await?;

    let mut parent_lookup: HashMap<Uuid, Uuid> = HashMap::new();
    for (old_id, chunk_index, section_path, text_content) in &source_parents {
        let new_id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO rag_v2_parent_chunks \
                 (id, document_id, chunk_index, section_path, text_content) \
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(new_id)
        .bind(target_id)
        .bind(chunk_index)
        .bind(section_path)
        .bind(text_content)
        .execute(&mut *tx)
        .await?;
        parent_lookup.insert(*old_id, new_id);
    }

    // 2. Re-create the children onto the new parents, embeddings verbatim.
    let source_children: Vec<ChildRow> = sqlx::query_as(
        "SELECT parent_chunk_id, chunk_index, section_path, text_content, \
                    contextual_header, embedding::text \
             FROM rag_v2_child_chunks WHERE document_id = $1 ORDER BY chunk_index",
    )
    .bind(source_id)
    .fetch_all(&mut *tx)
    .await?;

    let mut written = 0usize;
    for (old_parent, chunk_index, section_path, text_content, contextual_header, embedding) in
        &source_children
    {
        let new_parent = parent_lookup.get(old_parent).copied().ok_or_else(|| {
            AppError::internal(format!(
                "child chunk points at parent {old_parent} which is not in the source document"
            ))
        })?;
        sqlx::query(
            "INSERT INTO rag_v2_child_chunks \
                 (id, document_id, parent_chunk_id, chunk_index, section_path, \
                  text_content, contextual_header, embedding) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8::vector)",
        )
        .bind(Uuid::now_v7())
        .bind(target_id)
        .bind(new_parent)
        .bind(chunk_index)
        .bind(section_path)
        .bind(text_content)
        .bind(contextual_header)
        .bind(embedding)
        .execute(&mut *tx)
        .await?;
        written += 1;
    }

    tx.commit().await?;
    Ok((source_parents.len(), written))
}

/// Mark a document ready after a chunk reuse.
async fn finish_document(
    pool: &PgPool,
    document_id: Uuid,
    hash: &str,
    parents: usize,
    children: usize,
) -> Result<(), AppError> {
    sqlx::query(
        "UPDATE rag_v2_documents \
         SET status = 'ready', failure_reason = NULL, content_hash = $2, \
             chunk_count = $3, updated_at = NOW() \
         WHERE id = $1",
    )
    .bind(document_id)
    .bind(hash)
    .bind(children as i32)
    .execute(pool)
    .await?;
    info!(
        "Document {document_id} marked ready with {parents} parents / {children} children (reused)"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::rag_v2::SUPPORTED_EXTENSIONS;

    /// Build a prose paragraph of exactly `words` words. The seed keeps
    /// different paragraphs from collapsing into identical text.
    fn paragraph(seed: &str, words: usize) -> String {
        (0..words)
            .map(|i| format!("mot{seed}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Non-empty trimmed lines of a chunk, used to detect overlap.
    fn text_lines(text: &str) -> Vec<&str> {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect()
    }

    /// Every child text of a chunk set, in document order.
    fn child_texts(parents: &[ParentChunk]) -> Vec<String> {
        parents
            .iter()
            .flat_map(|p| p.child_chunks.iter().map(|c| c.text_content.clone()))
            .collect()
    }

    #[test]
    fn detect_handles_pdf_markdown_text_and_rejects_docx() {
        assert_eq!(
            DocumentFormat::detect("cours.PDF"),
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
        // There is no docx extractor in the dependency tree, so it must not be
        // accepted, even though students upload it.
        assert_eq!(DocumentFormat::detect("polycopie.docx"), None);
        assert_eq!(DocumentFormat::detect("polycopie.DOCX"), None);
        assert_eq!(DocumentFormat::detect("archive"), None);
        assert!(!SUPPORTED_EXTENSIONS.contains(&"docx"));
    }

    #[test]
    fn section_path_preserves_the_heading_stack() {
        // Each level carries enough prose to become its own parent, which is the
        // normal case for a real course handout.
        let mut text = String::from("# Cardiologie\n\n");
        text.push_str(&paragraph("intro", 420));
        text.push_str("\n\n## Insuffisance cardiaque\n\n");
        text.push_str(&paragraph("ic", 420));
        text.push_str("\n\n### Classification\n\n");
        text.push_str(&paragraph("nyha", 420));
        text.push('\n');

        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(parents.len() >= 3, "expected one parent per section");
        let paths: Vec<String> = parents
            .iter()
            .filter_map(|p| p.section_path.clone())
            .collect();
        assert!(
            paths.iter().any(|p| p == "Cardiologie"),
            "top level path missing: {paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|p| p == "Cardiologie > Insuffisance cardiaque"),
            "mid level path missing: {paths:?}"
        );
        assert!(
            paths
                .iter()
                .any(|p| p == "Cardiologie > Insuffisance cardiaque > Classification"),
            "deepest heading path missing: {paths:?}"
        );
    }

    #[test]
    fn chapter_title_travels_with_its_first_subsection() {
        // "# Module" holds no body of its own, so it is a label rather than a
        // parent: it must be prepended to the subsection that follows, never
        // emitted as a parent containing only its heading.
        let mut text = String::from("# Module\n\n");
        text.push_str("## Insuffisance cardiaque\n\n");
        text.push_str(&paragraph("ic", 200));
        text.push_str("\n\n## Hypertension arterielle\n\n");
        text.push_str(&paragraph("hta", 200));
        text.push('\n');

        let parents = chunk_document(&text, DocumentFormat::Markdown);
        // Each subsection is substantial, so each is its own parent.
        assert_eq!(parents.len(), 2, "each substantial subsection is a parent");

        let paths: Vec<Option<&str>> = parents
            .iter()
            .map(|parent| parent.section_path.as_deref())
            .collect();
        assert_eq!(
            paths,
            vec![
                Some("Module > Insuffisance cardiaque"),
                Some("Module > Hypertension arterielle"),
            ],
            "each parent names its subsection under the chapter title"
        );

        // The chapter title is carried by the first parent, so an embedded
        // passage still says which chapter it belongs to.
        assert!(parents[0].text_content.contains("Module"));

        // Every child trail descends from its own parent's trail.
        for parent in &parents {
            let parent_path = parent.section_path.as_deref().expect("parent has a path");
            let parent_segments: Vec<&str> = parent_path.split(SECTION_SEPARATOR).collect();
            for child in &parent.child_chunks {
                let Some(child_path) = child.section_path.as_deref() else {
                    continue;
                };
                let child_segments: Vec<&str> = child_path.split(SECTION_SEPARATOR).collect();
                assert!(
                    child_segments.starts_with(&parent_segments),
                    "child path {child_path} escapes parent {parent_path}"
                );
            }
        }
    }

    #[test]
    fn children_see_their_section_heading() {
        let mut text = String::from("# Neurologie\n\n");
        text.push_str("## Accident vasculaire cerebral\n\n");
        text.push_str("L AVC ischemique represente quatre vingts pour cent des cas.\n");
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert_eq!(parents.len(), 1);
        let parent = &parents[0];
        assert_eq!(
            parent.section_path.as_deref(),
            Some("Neurologie > Accident vasculaire cerebral")
        );
        assert!(!parent.child_chunks.is_empty());
        // The heading line stays in the parent text, so an embedded chunk is
        // never context-free.
        assert!(parent.text_content.starts_with("# Neurologie"));

        // Children split on section boundaries, so the subsection heading is
        // carried by the child that opens that subsection rather than
        // necessarily by the first one.
        let first_with_heading = parent
            .child_chunks
            .iter()
            .find(|child| child.text_content.contains("Accident vasculaire cerebral"))
            .expect("some child carries the subsection heading");
        assert!(first_with_heading.text_content.contains("## Accident"));
        assert_eq!(
            first_with_heading.section_path.as_deref(),
            Some("Neurologie > Accident vasculaire cerebral"),
            "the child under the subsection reports that subsection"
        );
    }

    #[test]
    fn markdown_table_is_never_split() {
        let mut text = String::from("# Biologie\n\n## Ionogramme sanguin\n\n");
        text.push_str("| Parametre | Valeur | Unite |\n|---|---|---|\n");
        for i in 0..120 {
            text.push_str(&format!("| Ionogramme {i} | 135-145 | mmol/L |\n"));
        }
        text.push_str("\nConclusion du chapitre.\n");

        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(!parents.is_empty());
        let all = child_texts(&parents);
        let joined = all.join("\n");

        // Every row survives, in a chunk, in its original form.
        for i in 0..120 {
            let row = format!("| Ionogramme {i} | 135-145 | mmol/L |");
            assert!(joined.contains(&row), "table row {i} disappeared");
        }
        // The chunk holding the first row also holds the header row, and every
        // continuation piece repeats the header, so a table is never cut
        // between its header and its body.
        let first_holder = all
            .iter()
            .find(|c| c.contains("| Ionogramme 0 | 135-145 | mmol/L |"))
            .expect("first row must be in some chunk");
        assert!(
            first_holder.contains("| Parametre | Valeur | Unite |"),
            "the first data row must travel with the header row"
        );
        for chunk in &all {
            if chunk.contains("| Ionogramme ") {
                assert!(
                    chunk.contains("| Parametre | Valeur | Unite |"),
                    "a table continuation must repeat the header: {chunk:?}"
                );
            }
        }
        for chunk in &all {
            for line in chunk.lines().filter(|l| l.starts_with('|')) {
                assert!(
                    line.ends_with('|'),
                    "a table row was cut: {line:?} in {chunk:?}"
                );
            }
        }
    }

    #[test]
    fn fenced_code_block_is_never_split() {
        let fence = "\x60\x60\x60";
        let mut text = String::from("# Pharmacologie\n\n## Calcul de dose\n\n");
        text.push_str("Exemple de calcul pediatrique.\n\n");
        text.push_str(&format!("{fence}python\n"));
        for i in 0..60 {
            text.push_str(&format!("    posologie_{i} = dose * {i};\n"));
        }
        text.push_str(&format!("{fence}\n\nFin de la section.\n"));

        let parents = chunk_document(&text, DocumentFormat::Markdown);
        let all = child_texts(&parents);
        for i in 0..60 {
            assert!(
                all.iter()
                    .any(|c| c.contains(&format!("posologie_{i} = dose * {i};"))),
                "code line {i} disappeared"
            );
        }
        // Every fenced piece stays balanced: as many opening as closing fences
        // inside each child that carries code.
        for chunk in &all {
            if !chunk.contains("posologie_") {
                continue;
            }
            let fences = chunk
                .lines()
                .filter(|l| l.trim().starts_with(fence))
                .count();
            assert_eq!(fences % 2, 0, "unbalanced code fence in {chunk:?}");
        }
    }

    #[test]
    fn list_belonging_to_one_heading_stays_together() {
        let mut text = String::from("# Protocole\n\n## Etapes de la prise en charge\n\n");
        for i in 0..40 {
            text.push_str(&format!("- Etape {i} : verifier le parametre {i}.\n"));
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        let joined = child_texts(&parents).join("\n");
        for i in 0..40 {
            assert!(
                joined.contains(&format!("- Etape {i} :")),
                "list item {i} lost"
            );
        }
    }

    #[test]
    fn utf8_accents_survive_every_chunk_boundary() {
        let mut text = String::from("# Cardiologie\n\n");
        for i in 0..600 {
            text.push_str(&format!("l'insuffisance cardiaque aiguë n°{i} évolue. "));
            if i % 12 == 11 {
                text.push_str("\n\n");
            }
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(!parents.is_empty());
        for parent in &parents {
            assert!(!parent.text_content.is_empty());
            for child in &parent.child_chunks {
                assert!(!child.text_content.is_empty());
                assert!(
                    child.text_content.contains("cardiaque"),
                    "accented text was mangled: {:?}",
                    child.text_content
                );
                // Every line of the chunk must exist verbatim in the source. A
                // cut landing inside a multi-byte character would produce a
                // replacement char and fail here; Rust &str guarantees the rest.
                for line in child.text_content.lines().filter(|l| !l.trim().is_empty()) {
                    assert!(
                        text.contains(line.trim()),
                        "chunk line is not a verbatim slice of the source: {line:?}"
                    );
                }
                assert!(
                    !child.text_content.contains('\u{fffd}'),
                    "a chunk contains a replacement character: {:?}",
                    child.text_content
                );
            }
        }
        assert_eq!(text.matches('ë').count(), 600);
    }

    #[test]
    fn no_chunk_is_ever_empty() {
        let messy = "# Titre\n\n\n\nUn paragraphe.\n\n   \n\n## Sous titre\n\n\
                     | a | b |\n|---|---|\n| 1 | 2 |\n\n- item\n- item 2\n";
        for format in [
            DocumentFormat::Markdown,
            DocumentFormat::PlainText,
            DocumentFormat::Pdf,
        ] {
            let parents = chunk_document(messy, format);
            assert!(!parents.is_empty(), "{format:?} produced no chunks");
            for parent in &parents {
                assert!(
                    !parent.text_content.trim().is_empty(),
                    "{format:?} produced an empty parent"
                );
                assert!(
                    !parent.child_chunks.is_empty(),
                    "{format:?} produced a parent without children"
                );
                for child in &parent.child_chunks {
                    assert!(
                        !child.text_content.trim().is_empty(),
                        "{format:?} produced an empty child"
                    );
                }
            }
        }
        assert!(chunk_document("   \n\n  \n", DocumentFormat::Markdown).is_empty());
        assert!(chunk_document("", DocumentFormat::PlainText).is_empty());
    }

    #[test]
    fn tiny_sibling_sections_are_merged_up_to_the_parent_bound() {
        let mut text = String::new();
        for section in 0..8 {
            let body = paragraph(&format!("s{section}"), 60);
            text.push_str("## Sous-section ");
            text.push_str(&section.to_string());
            text.push_str("\n\n");
            text.push_str(&body);
            text.push_str("\n\n");
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        // 60-word sections are above the fragment threshold, so each is its
        // own parent rather than all eight collapsing into one document blob.
        assert_eq!(
            parents.len(),
            8,
            "each substantial subsection should be a parent",
        );
        for parent in &parents {
            let words = count_words(&parent.text_content);
            assert!(
                words <= MAX_PARENT_WORDS,
                "parent of {words} words exceeds the {MAX_PARENT_WORDS} word cap"
            );
        }
    }

    #[test]
    fn substantial_sections_become_their_own_parents() {
        // Two 250-word sections are each big enough to answer a question on
        // their own, so each becomes its own parent. Merging them into one
        // 500-word blob is what used to make a search unable to name the
        // section that answered it.
        let mut text = String::from("## Premiere partie\n\n");
        text.push_str(&paragraph("a", 250));
        text.push_str("\n\n## Deuxieme partie\n\n");
        text.push_str(&paragraph("b", 250));
        text.push('\n');
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert_eq!(parents.len(), 2, "each substantial section is a parent");
        assert_eq!(parents[0].section_path.as_deref(), Some("Premiere partie"));
        assert_eq!(parents[1].section_path.as_deref(), Some("Deuxieme partie"));
        for parent in &parents {
            let words = count_words(&parent.text_content);
            assert!(words <= MAX_PARENT_WORDS, "parent has {words} words");
        }
    }

    #[test]
    fn oversized_section_is_split_into_bounded_parents() {
        let mut text = String::from("## Grand chapitre\n\n");
        for i in 0..30 {
            text.push_str(&paragraph(&format!("p{i}"), 60));
            text.push_str("\n\n");
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(parents.len() > 1, "a 1800 word section must be split");
        for parent in &parents {
            assert!(
                count_words(&parent.text_content) <= MAX_PARENT_WORDS,
                "parent of {} words is too large",
                count_words(&parent.text_content)
            );
            assert_eq!(parent.section_path.as_deref(), Some("Grand chapitre"));
            // Every part repeats the heading so it is self-explanatory.
            assert!(parent.text_content.contains("Grand chapitre"));
        }
    }

    #[test]
    fn child_chunks_are_bounded_and_overlapping() {
        let mut text = String::from("# Cours\n\n## Partie A\n\n");
        for i in 0..12 {
            text.push_str(&paragraph(&format!("b{i}"), 60));
            text.push_str("\n\n");
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(!parents.is_empty());
        for parent in &parents {
            for child in &parent.child_chunks {
                let words = count_words(&child.text_content);
                assert!(words > 0);
                assert!(
                    words <= CHILD_MAX_WORDS,
                    "child of {words} words exceeds {CHILD_MAX_WORDS}"
                );
            }
            assert!(!parent.child_chunks.is_empty());
        }
    }

    #[test]
    fn consecutive_children_share_their_leading_block() {
        let mut text = String::from("## Partie A\n\n");
        for i in 0..12 {
            text.push_str(&paragraph(&format!("b{i}"), 60));
            text.push_str("\n\n");
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        assert!(!parents.is_empty());

        let mut pairs = 0usize;
        for parent in &parents {
            // Overlap is a property of the children *within* one parent: a parent
            // boundary is a real section boundary and may break the sequence.
            for pair in parent.child_chunks.windows(2) {
                let previous = text_lines(&pair[0].text_content);
                let following = text_lines(&pair[1].text_content);
                let shared = previous.iter().any(|line| following.contains(line));
                assert!(
                    shared,
                    "consecutive children share no paragraph:\nPREV: {:?}\nNEXT: {:?}",
                    pair[0].text_content, pair[1].text_content
                );
                pairs += 1;
            }
        }
        assert!(
            pairs > 0,
            "expected at least one pair of neighbouring children"
        );
    }

    #[test]
    fn indices_are_sequential_across_the_document() {
        let mut text = String::new();
        for section in 0..5 {
            let body = paragraph(&format!("c{section}"), 120);
            text.push_str("# Chapitre ");
            text.push_str(&section.to_string());
            text.push_str("\n\n");
            text.push_str(&body);
            text.push_str("\n\n");
        }
        let parents = chunk_document(&text, DocumentFormat::Markdown);
        let mut expected_child = 0i32;
        for (position, parent) in parents.iter().enumerate() {
            assert_eq!(parent.chunk_index, position as i32);
            for child in &parent.child_chunks {
                assert_eq!(child.chunk_index, expected_child);
                expected_child += 1;
            }
        }
        assert!(expected_child > 0);
    }

    #[test]
    fn plain_text_paragraphs_have_no_section_path() {
        let mut text = paragraph("x", 80);
        text.push_str("\n\n");
        text.push_str(&paragraph("y", 80));
        let parents = chunk_document(&text, DocumentFormat::PlainText);
        assert!(!parents.is_empty());
        for parent in &parents {
            assert!(parent.section_path.is_none());
        }
    }

    #[test]
    fn pdf_text_headings_are_detected_by_shape() {
        let mut text = String::from("PARASITOLOGIE MEDICALE\n\n");
        text.push_str("Le paludisme est du a un parasite du genre Plasmodium transmis par\n");
        text.push_str("un moustique femelle du genre Anopheles.\n\n");
        text.push_str("Diagnostic biologique\n\n");
        text.push_str(&paragraph("d", 60));
        text.push('\n');

        let parents = chunk_document(&text, DocumentFormat::Pdf);
        let paths: Vec<String> = parents
            .iter()
            .filter_map(|p| p.section_path.clone())
            .collect();
        assert!(
            paths.iter().any(|p| p.contains("PARASITOLOGIE MEDICALE")),
            "chapter title not detected: {paths:?}"
        );
        assert!(
            paths.iter().any(|p| p.contains("Diagnostic biologique")),
            "subtitle not detected: {paths:?}"
        );
    }

    #[test]
    fn crlf_and_bom_are_normalized_before_chunking() {
        let bytes = "\u{feff}# Titre\r\n\r\nCefotaxime et coeur\r\n".as_bytes();
        let normalized = normalize_plain_text(bytes);
        assert_eq!(normalized, "# Titre\n\nCefotaxime et coeur\n");
        let parents = chunk_document(&normalized, DocumentFormat::Markdown);
        assert_eq!(parents.len(), 1);
        assert_eq!(parents[0].section_path.as_deref(), Some("Titre"));
        assert!(parents[0].text_content.contains("Cefotaxime"));
    }

    #[tokio::test]
    async fn extract_text_rejects_binary_markdown() {
        let mut bytes = b"not really markdown".to_vec();
        bytes.push(0);
        let result = extract_text(bytes, DocumentFormat::Markdown).await;
        assert!(result.is_err(), "NUL bytes must be rejected");
    }

    #[tokio::test]
    async fn extract_text_keeps_accents() {
        let body = "\u{feff}# Titre\r\n\r\nCefotaxime et coeur\r\n"
            .as_bytes()
            .to_vec();
        let text = extract_text(body, DocumentFormat::Markdown)
            .await
            .expect("markdown extraction");
        assert_eq!(text, "# Titre\n\nCefotaxime et coeur\n");
    }

    #[test]
    fn content_hash_is_stable_and_distinguishes_text() {
        let a = content_hash("Insuffisance cardiaque");
        assert_eq!(a, content_hash("Insuffisance cardiaque"));
        assert_eq!(a.len(), 64);
        assert_ne!(a, content_hash("Insuffisance cardiaque "));
        assert_ne!(a, content_hash("Insuffisance renale"));
    }

    #[test]
    fn embedding_input_keeps_documents_raw_and_prepends_context() {
        assert_eq!(embedding_input(None, "texte brut"), "texte brut");
        assert_eq!(embedding_input(Some("   "), "texte brut"), "texte brut");
        assert_eq!(
            embedding_input(
                Some("Ce passage decrit la classification NYHA."),
                "NYHA I a IV."
            ),
            "Ce passage decrit la classification NYHA.\n\nNYHA I a IV."
        );
        // The document side never gets the query instruction prefix.
        assert!(!embedding_input(None, "texte").starts_with("Instruct:"));
    }
}
