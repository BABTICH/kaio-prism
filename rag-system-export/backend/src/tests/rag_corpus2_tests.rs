//! Corpus "2" regression tests for the RAG v2 chunker.
//!
//! `rag test/2/` holds ten synthetic, deliberately hostile Markdown documents
//! (cryogenic logistics, satellite telemetry, mycology field notes, an invented
//! lexicon, a railway timetable, database migrations, a deep-sea catalogue,
//! archival manuscripts, asteroid tracking, fermentation batches). They are not
//! medical content on purpose: they stress the parts of a document a citation
//! depends on but that a medical corpus would hide behind prose.
//!
//! Every document packs in the shapes that break naive chunkers:
//!
//! * verbose, unbreakable identifiers (`CRYOSTASIS-ALPHA-7741-BETA-9903-GAMMA-OMEGA`),
//! * near-duplicate identifiers differing by one character (`CN-8842-KL` /
//!   `CN-8843-KL`), which must never be merged or case-folded,
//! * pipe tables whose header, separator and rows must stay in one chunk,
//! * fenced code blocks that carry the canonical form of an identifier,
//! * H1/H2/H3 nesting that `section_path` has to reproduce,
//! * French and English mixed, with real UTF-8 accents and em dashes.
//!
//! The tests run the *production* chunker ([chunk_document], [extract_text],
//! [content_hash]) with no database and no network, so they pass under a plain
//! `cargo test`. The corpus is read from disk at run time and a missing document
//! only produces a skip message, so the suite still passes on a checkout that
//! does not ship `rag test/`.
//!
//! Assertion messages always name the document and the offending token: a
//! failure here is meant to be actionable without re-running anything.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::OnceLock;

use regex::Regex;

use crate::services::rag_v2::ingestion::{
    chunk_document, content_hash, embedding_input, extract_text,
};
use crate::services::rag_v2::{DocumentFormat, ParentChunk, SECTION_SEPARATOR};

// ---------------------------------------------------------------------------
// Corpus loading
// ---------------------------------------------------------------------------

/// The ten documents of corpus "2", in file order.
const CORPUS_2: &[&str] = &[
    "01-cryogenic-logistics.md",
    "02-satellite-telemetry.md",
    "03-mycology-field-notes.md",
    "04-invented-lexicon.md",
    "05-railway-timetable.md",
    "06-database-migrations.md",
    "07-deep-sea-catalogue.md",
    "08-archival-manuscripts.md",
    "09-asteroid-tracking.md",
    "10-fermentation-batches.md",
];

/// Documents that carry H3 headings, so at least one `section_path` must nest
/// two levels deep (a single-segment path would prove the H3 was lost).
const DOCS_WITH_H3: &[&str] = &[
    "03-mycology-field-notes.md",
    "04-invented-lexicon.md",
    "07-deep-sea-catalogue.md",
    "08-archival-manuscripts.md",
];

/// Absolute path of one corpus document, or `None` when the corpus is absent.
///
/// The crate lives in `backend-rust/`, the corpus in `<repo>/rag test/2/`, hence
/// the `..` in the path.
fn corpus_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("rag test")
        .join("2")
        .join(name)
}

/// A corpus document together with its raw bytes and extracted text.
struct Doc {
    /// File name, used in every assertion message.
    name: &'static str,
    /// Raw bytes exactly as stored on disk.
    bytes: Vec<u8>,
    /// Production text extraction of those bytes.
    text: String,
}

/// Load every readable corpus document.
///
/// A missing or unreadable file is reported with `eprintln!` and skipped so the
/// suite still passes when the corpus is not checked out.
fn load_corpus() -> Vec<Doc> {
    let mut docs = Vec::with_capacity(CORPUS_2.len());
    for name in CORPUS_2 {
        let path = corpus_path(name);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!(
                    "[rag_corpus2] skipping {name}: cannot read {} ({error})",
                    path.display()
                );
                continue;
            }
        };
        // Route through the same decoder the ingestion pipeline uses, so the
        // tests see exactly what would be chunked in production.
        let extracted = extract_text(bytes.clone(), DocumentFormat::Markdown);
        let text = match block_on(extracted) {
            Ok(text) => text,
            Err(error) => {
                eprintln!("[rag_corpus2] skipping {name}: extract_text failed ({error})");
                continue;
            }
        };
        docs.push(Doc { name, bytes, text });
    }
    docs
}

/// Drive a future to completion on the current thread.
///
/// `extract_text` is async but, for Markdown, only decodes bytes and never
/// yields or touches a timer, so a trivial ready-made waker is enough and the
/// suite needs no async runtime.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn clone(_: *const ()) -> RawWaker {
        RawWaker::new(std::ptr::null(), &VTABLE)
    }
    fn noop(_: *const ()) {}
    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, noop, noop, noop);

    let waker = unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) };
    let mut context = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Load the corpus, or `None` when no document is available.
///
/// Loading is reported once per test binary rather than once per test, so
/// `--nocapture` output stays readable.
fn corpus() -> Option<Vec<Doc>> {
    let docs = load_corpus();
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        for doc in &docs {
            eprintln!(
                "[rag_corpus2] loaded {}: {} bytes, {} chars",
                doc.name,
                doc.bytes.len(),
                doc.text.chars().count()
            );
        }
    }
    if docs.is_empty() {
        eprintln!(
            "[rag_corpus2] no corpus documents found under {}; skipping test",
            corpus_path("")
                .parent()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        );
        return None;
    }
    Some(docs)
}

/// Chunk one document once and return the parents.
fn parents_of(doc: &Doc) -> Vec<ParentChunk> {
    chunk_document(&doc.text, DocumentFormat::Markdown)
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Every child chunk text of a document, in document order.
fn child_texts(parents: &[ParentChunk]) -> Vec<&str> {
    parents
        .iter()
        .flat_map(|p| p.child_chunks.iter())
        .map(|c| c.text_content.as_str())
        .collect()
}

/// Every chunk text of a document, parents and children, in document order.
fn all_chunk_texts(parents: &[ParentChunk]) -> Vec<&str> {
    let mut texts = Vec::with_capacity(parents.len() + child_texts(parents).len());
    for parent in parents {
        texts.push(parent.text_content.as_str());
        for child in &parent.child_chunks {
            texts.push(child.text_content.as_str());
        }
    }
    texts
}

/// Concatenation of the parent texts, separated by blank lines.
fn joined_parent_text(parents: &[ParentChunk]) -> String {
    parents
        .iter()
        .map(|p| p.text_content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Concatenation of the child texts, separated by blank lines.
fn joined_child_text(parents: &[ParentChunk]) -> String {
    child_texts(parents).join("\n\n")
}

/// Depth of a `section_path` as the number of `" > "` segments.
fn section_depth(path: Option<&str>) -> usize {
    match path {
        Some(path) => path.split(SECTION_SEPARATOR).count(),
        None => 0,
    }
}

/// True when `haystack` contains `needle` at a position that is not immediately
/// followed by another identifier character.
///
/// Plain `contains` is not enough for identifier integrity: `CX-5510-QM` must
/// not be accepted merely because `CX-5510-QMX` or `CX-5510-QM-ALPHA` appears.
fn contains_identifier(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut from = 0;
    while let Some(offset) = haystack[from..].find(needle) {
        let start = from + offset;
        let end = start + needle.len();
        let followed_by_identifier_char = bytes
            .get(end)
            .map(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
            .unwrap_or(false);
        if !followed_by_identifier_char {
            return true;
        }
        from = start + 1;
    }
    false
}

fn identifier_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Z]{2,}-[A-Z0-9-]{6,}").expect("valid identifier regex"))
}

/// Every source identifier matching `[A-Z]{2,}-[A-Z0-9-]{6,}`, deduplicated.
fn source_identifiers(text: &str) -> BTreeSet<&str> {
    identifier_regex()
        .find_iter(text)
        .map(|m| m.as_str())
        .collect()
}

fn heading_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(#{1,6})\s+(.*?)\s*#*\s*$").expect("valid heading regex"))
}

fn fence_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s{0,3}(`{3,}|~{3,})").expect("valid fence regex"))
}

/// True when the line is a markdown pipe-table row.
fn is_table_row(line: &str) -> bool {
    let trimmed = line.trim();
    trimmed.len() > 2 && trimmed.starts_with('|') && trimmed.ends_with('|')
}

/// True when a table row is the alignment separator (`|---|:--:|`).
fn is_separator_row(line: &str) -> bool {
    let trimmed = line.trim();
    is_table_row(trimmed)
        && trimmed
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .all(|cell| !cell.is_empty() && cell.chars().all(|c| c == '-' || c == ':'))
}

/// One markdown table found in the source.
struct SourceTable {
    /// 0-based index of the table within the document.
    index: usize,
    /// Header row, separator row and data rows, in source order and verbatim.
    rows: Vec<String>,
    /// 1-based source line number of the header row, for messages.
    source_line: usize,
}

/// Every pipe table of a Markdown document, header row first.
///
/// A table is a maximal run of consecutive pipe rows that contains a separator
/// row (a run without one is not a table at all).
fn source_tables(text: &str) -> Vec<SourceTable> {
    fn close_run(run: &mut Vec<(usize, String)>, tables: &mut Vec<SourceTable>) {
        if run.len() >= 2 && run.iter().any(|(_, line)| is_separator_row(line)) {
            tables.push(SourceTable {
                index: tables.len(),
                rows: run.iter().map(|(_, line)| line.clone()).collect(),
                source_line: run[0].0,
            });
        }
        run.clear();
    }

    let mut tables = Vec::new();
    let mut run: Vec<(usize, String)> = Vec::new();
    for (position, line) in text.lines().enumerate() {
        if is_table_row(line) {
            run.push((position + 1, line.trim().to_string()));
        } else {
            close_run(&mut run, &mut tables);
        }
    }
    close_run(&mut run, &mut tables);
    tables
}

/// One fenced code block found in the source.
struct SourceFence {
    /// 0-based index of the block within the document.
    index: usize,
    /// The opening fence line, verbatim.
    open: String,
    /// The closing fence line, verbatim.
    close: String,
    /// Body lines, verbatim (may be empty).
    body: Vec<String>,
    /// 1-based source line number of the opening fence.
    source_line: usize,
}

impl SourceFence {
    /// The whole block exactly as it appears in the source.
    fn render(&self) -> String {
        let mut out = self.open.clone();
        out.push('\n');
        for line in &self.body {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str(&self.close);
        out
    }
}

/// Every fenced code block of a Markdown document, paired open/close.
fn source_fences(text: &str) -> Vec<SourceFence> {
    let mut fences = Vec::new();
    let mut lines = text.lines().enumerate();
    while let Some((position, line)) = lines.next() {
        if !fence_regex().is_match(line) {
            continue;
        }
        let open = line.trim_end().to_string();
        let mut body = Vec::new();
        let mut close = String::new();
        for (_, inner) in lines.by_ref() {
            if fence_regex().is_match(inner) {
                close = inner.trim_end().to_string();
                break;
            }
            body.push(inner.trim_end().to_string());
        }
        fences.push(SourceFence {
            index: fences.len(),
            open,
            close,
            body,
            source_line: position + 1,
        });
    }
    fences
}

/// Every heading title of the source, in order.
fn source_headings(text: &str) -> BTreeSet<String> {
    text.lines()
        .filter_map(|line| {
            heading_regex()
                .captures(line)
                .and_then(|caps| caps.get(2).map(|m| m.as_str().trim().to_string()))
        })
        .collect()
}

/// True when a line is made only of dash/colon cells, i.e. a table separator.
fn is_separator_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    trimmed
        .chars()
        .all(|c| c == '|' || c == '-' || c == ':' || c.is_whitespace())
}

/// Significant tokens of a source: alphanumeric/`_`/`-` runs of length >= 4,
/// lowercased.
///
/// Tokens that only ever appear on a table separator row (`|---|`) are dropped:
/// those are pure markup, never content worth citing.
fn significant_tokens(text: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut separator_tokens: BTreeSet<String> = BTreeSet::new();
    for line in text.lines() {
        let mut line_tokens = Vec::new();
        let mut current = String::new();
        for ch in line.chars() {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                current.push(ch);
            } else if !current.is_empty() {
                line_tokens.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            line_tokens.push(current);
        }
        let separator_line = is_separator_line(line);
        for token in line_tokens {
            let lowered = token.to_lowercase();
            if lowered.chars().count() >= 4 {
                tokens.insert(lowered.clone());
                if separator_line {
                    separator_tokens.insert(lowered);
                }
            }
        }
    }
    tokens.retain(|token| !separator_tokens.contains(token));
    tokens
}

/// Collapse every whitespace run to a single space, for containment checks that
/// must not care about line breaks a chunker introduced.
fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Separator the chunker uses when one parent covers several sibling sections.
///
/// Kept here as a literal so the tests notice if the production constant
/// changes under them.
const PATH_TRAIL_JOINER: &str = " ; ";

/// Maximum `section_path` depth over a chunk set.
fn max_depth(parents: &[ParentChunk]) -> usize {
    parents
        .iter()
        .map(|p| section_depth(p.section_path.as_deref()))
        .max()
        .unwrap_or(0)
}

/// Print a one-line summary per document, visible under `--nocapture`.
fn report_counts(docs: &[Doc], parents: &[Vec<ParentChunk>], title: &str) {
    eprintln!("--- {title} ---");
    for (doc, chunked) in docs.iter().zip(parents) {
        let children: usize = chunked.iter().map(|p| p.child_chunks.len()).sum();
        let child_depth = chunked
            .iter()
            .flat_map(|parent| parent.child_chunks.iter())
            .map(|child| section_depth(child.section_path.as_deref()))
            .max()
            .unwrap_or(0);
        eprintln!(
            "  {}: {} parents, {} children, max parent depth {}, max child depth {}",
            doc.name,
            chunked.len(),
            children,
            max_depth(chunked),
            child_depth
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Every document yields at least one usable chunk
// ---------------------------------------------------------------------------

#[test]
fn every_document_yields_non_empty_parents_and_children() {
    let Some(docs) = corpus() else { return };
    let all_chunked: Vec<Vec<ParentChunk>> = docs.iter().map(parents_of).collect();

    for (doc, parents) in docs.iter().zip(&all_chunked) {
        assert!(
            !parents.is_empty(),
            "{}: chunk_document returned no parent for a non-empty document",
            doc.name
        );
        for parent in parents {
            assert!(
                !parent.child_chunks.is_empty(),
                "{}: parent #{} has no child chunk (text starts {:?})",
                doc.name,
                parent.chunk_index,
                parent.text_content.chars().take(60).collect::<String>()
            );
            assert!(
                !parent.text_content.trim().is_empty(),
                "{}: parent #{} has empty text_content",
                doc.name,
                parent.chunk_index
            );
            for child in &parent.child_chunks {
                assert!(
                    !child.text_content.trim().is_empty(),
                    "{}: child #{} of parent #{} is empty or whitespace",
                    doc.name,
                    child.chunk_index,
                    parent.chunk_index
                );
            }
        }
        // Parent indices are dense and ordered, which is what callers key on.
        for (expected, parent) in parents.iter().enumerate() {
            assert_eq!(
                parent.chunk_index, expected as i32,
                "{}: parent chunk_index is not dense at position {expected}",
                doc.name
            );
        }
    }

    report_counts(&docs, &all_chunked, "corpus 2: parent/child counts");
}

// ---------------------------------------------------------------------------
// 2. No content loss
// ---------------------------------------------------------------------------

#[test]
fn concatenated_child_texts_contain_every_significant_token() {
    let Some(docs) = corpus() else { return };

    for doc in &docs {
        let parents = parents_of(doc);
        let corpus_text = joined_child_text(&parents).to_lowercase();
        let tokens = significant_tokens(&doc.text);
        assert!(
            !tokens.is_empty(),
            "{}: source produced no significant tokens, the test would be vacuous",
            doc.name
        );

        let missing: Vec<&String> = tokens
            .iter()
            .filter(|token| !corpus_text.contains(token.as_str()))
            .collect();

        eprintln!(
            "  {}: {} significant tokens, {} missing from child texts",
            doc.name,
            tokens.len(),
            missing.len()
        );
        if !missing.is_empty() {
            let sample: Vec<&str> = missing.iter().take(25).map(|t| t.as_str()).collect();
            panic!(
                "{}: {} significant token(s) of the source are absent from the concatenated \
                 child texts, so a citation could never quote them: {:?}",
                doc.name,
                missing.len(),
                sample
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Identifier integrity
// ---------------------------------------------------------------------------

#[test]
fn uppercase_identifiers_survive_verbatim() {
    let Some(docs) = corpus() else { return };
    let mut total_identifiers = 0usize;
    let mut total_occurrences = 0usize;

    for doc in &docs {
        let parents = parents_of(doc);
        let chunks = all_chunk_texts(&parents);
        let identifiers = source_identifiers(&doc.text);
        assert!(
            !identifiers.is_empty(),
            "{}: no identifier matched, the corpus is meant to be full of them",
            doc.name
        );
        eprintln!("  {}: {} distinct identifiers", doc.name, identifiers.len());

        for identifier in &identifiers {
            // Every occurrence must survive, not just one of them: an identifier
            // repeated six times and lost once still breaks a citation.
            for (line_number, line) in doc.text.lines().enumerate() {
                if !line.contains(identifier) {
                    continue;
                }
                total_occurrences += 1;
                let found = chunks
                    .iter()
                    .any(|chunk| contains_identifier(chunk, identifier));
                assert!(
                    found,
                    "{}: identifier {identifier:?} (source line {}) does not appear verbatim \
                     in any chunk text: it was split, truncated or case-folded",
                    doc.name,
                    line_number + 1
                );
            }
            total_identifiers += 1;
        }

        // Case folding check: an identifier that also exists in all-lowercase
        // form must additionally survive with its original casing.
        let joined = joined_child_text(&parents);
        for identifier in &identifiers {
            let identifier: &str = identifier;
            let lowered = identifier.to_lowercase();
            if lowered != identifier && joined.contains(&lowered) {
                assert!(
                    joined.contains(identifier),
                    "{}: identifier {identifier:?} only survives in lowercase form",
                    doc.name
                );
            }
        }
    }

    eprintln!(
        "[rag_corpus2] identifier integrity: {total_identifiers} distinct identifiers, \
         {total_occurrences} occurrences verified verbatim"
    );
    assert!(
        total_identifiers > 0,
        "corpus 2 should contain uppercase identifiers"
    );
}

// ---------------------------------------------------------------------------
// 4. Table integrity
// ---------------------------------------------------------------------------

#[test]
fn every_table_stays_inside_one_chunk() {
    let Some(docs) = corpus() else { return };
    let mut tables_checked = 0usize;

    for doc in &docs {
        let parents = parents_of(doc);
        let chunks = all_chunk_texts(&parents);
        let tables = source_tables(&doc.text);

        for table in &tables {
            let header = table.rows.first().cloned().unwrap_or_default();
            let separator = table
                .rows
                .iter()
                .find(|row| is_separator_row(row))
                .cloned()
                .unwrap_or_default();

            let complete = chunks.iter().find(|chunk| {
                let chunk_lines: BTreeSet<&str> = chunk.lines().map(str::trim).collect();
                table
                    .rows
                    .iter()
                    .all(|row| chunk_lines.contains(row.as_str()))
            });
            let Some(chunk) = complete else {
                let missing = missing_rows(table, &chunks);
                panic!(
                    "{}: table #{} starting at source line {} is split across chunks; rows \
                     missing from every single chunk: {:?}",
                    doc.name, table.index, table.source_line, missing
                );
            };

            // The header and the separator row must sit together in that same
            // chunk, otherwise a reader (and the model) sees unlabelled columns.
            assert!(
                chunk.contains(&header),
                "{}: table #{} header row {header:?} is not in the chunk that holds its rows",
                doc.name,
                table.index
            );
            assert!(
                chunk.contains(&separator),
                "{}: table #{} separator row {separator:?} is not in the chunk that holds its \
                 rows",
                doc.name,
                table.index
            );
            for row in &table.rows {
                assert!(
                    normalize_whitespace(chunk).contains(&normalize_whitespace(row)),
                    "{}: table #{} row {:?} is not intact in the chunk holding the table",
                    doc.name,
                    table.index,
                    row
                );
            }
            tables_checked += 1;
        }
    }

    eprintln!("[rag_corpus2] table integrity: {tables_checked} tables verified whole");
}

/// Rows of a table that appear in none of the chunks, for failure messages.
fn missing_rows(table: &SourceTable, chunks: &[&str]) -> Vec<String> {
    table
        .rows
        .iter()
        .filter(|row| !chunks.iter().any(|chunk| chunk.contains(row.as_str())))
        .cloned()
        .collect()
}

// ---------------------------------------------------------------------------
// 5. Fenced code blocks
// ---------------------------------------------------------------------------

#[test]
fn fenced_code_blocks_open_and_close_in_one_chunk() {
    let Some(docs) = corpus() else { return };
    let mut fences_checked = 0usize;
    let mut docs_with_fences = 0usize;

    for doc in &docs {
        let parents = parents_of(doc);
        let chunks = all_chunk_texts(&parents);
        let fences = source_fences(&doc.text);
        // Not every document ships a code block (03, 04, 07 and 08 do not);
        // the documents that have none are simply not exercised here.
        if fences.is_empty() {
            eprintln!("  {}: no fenced code block, nothing to check", doc.name);
            continue;
        }
        docs_with_fences += 1;

        for fence in &fences {
            let whole = fence.render();

            // Opening and closing fence must land in the same chunk, in order.
            let paired = chunks.iter().find(|chunk| {
                match (chunk.find(&fence.open), chunk.rfind(&fence.close)) {
                    (Some(open_at), Some(close_at)) => open_at <= close_at,
                    _ => false,
                }
            });
            assert!(
                paired.is_some(),
                "{}: fenced code block #{} opening at source line {} has its opening fence \
                 {:?} and closing fence {:?} in different chunks",
                doc.name,
                fence.index,
                fence.source_line,
                fence.open,
                fence.close
            );

            // The body must not be split and the fences must not be rewritten.
            assert!(
                chunks.iter().any(|chunk| chunk.contains(&whole)),
                "{}: fenced code block #{} at source line {} is not preserved verbatim as one \
                 unit; body was split or fences rewritten. Expected {:?}",
                doc.name,
                fence.index,
                fence.source_line,
                whole
            );

            // No chunk may hold an unpaired fence from this block.
            for (number, chunk) in chunks.iter().enumerate() {
                let opens = chunk.matches(&fence.open).count();
                let closes = chunk.matches(&fence.close).count();
                if fence.open == fence.close {
                    assert_eq!(
                        opens % 2,
                        0,
                        "{}: chunk #{number} contains {opens} copies of {:?}, so a fence is \
                         unpaired",
                        doc.name,
                        fence.open
                    );
                } else {
                    assert_eq!(
                        opens, closes,
                        "{}: chunk #{number} contains {opens} opening and {closes} closing \
                         fences for block #{}",
                        doc.name, fence.index
                    );
                }
            }
            fences_checked += 1;
        }
    }

    eprintln!(
        "[rag_corpus2] code fences: {fences_checked} blocks verified whole across \
         {docs_with_fences} documents"
    );
    assert!(
        fences_checked > 0,
        "corpus 2 is meant to contain fenced code blocks, found none in any document"
    );
}

// ---------------------------------------------------------------------------
// 6. section_path quality
// ---------------------------------------------------------------------------

#[test]
fn section_paths_use_real_heading_text() {
    let Some(docs) = corpus() else { return };
    let all_chunked: Vec<Vec<ParentChunk>> = docs.iter().map(parents_of).collect();

    for (doc, parents) in docs.iter().zip(&all_chunked) {
        let headings = source_headings(&doc.text);
        assert!(
            !headings.is_empty(),
            "{}: no markdown heading found in the source",
            doc.name
        );

        for parent in parents {
            // Every corpus document opens with an H1, so no parent may be
            // pathless: a pathless chunk cannot be cited.
            let Some(path) = parent.section_path.as_deref() else {
                panic!(
                    "{}: parent #{} has no section_path although the document opens with a \
                     heading; text starts {:?}",
                    doc.name,
                    parent.chunk_index,
                    parent.text_content.chars().take(60).collect::<String>()
                );
            };
            // Only " > " may separate the segments of a section_path. Any other
            // separator means two trails were glued together, which no citation
            // can follow back to a heading.
            //
            // Removing the canonical separator must leave no other " > " behind,
            // and the sibling-trail joiner must not appear at all.
            let without_separator = path.replace(SECTION_SEPARATOR, "\u{1}");
            assert!(
                !path.contains(PATH_TRAIL_JOINER) && !without_separator.contains('>'),
                "{}: parent #{} section_path {:?} uses a separator other than {:?}: the \
                 chunks report two heading trails (glued with {:?}) instead of one nested \
                 trail. A citation cannot be resolved to a heading",
                doc.name,
                parent.chunk_index,
                path,
                SECTION_SEPARATOR,
                PATH_TRAIL_JOINER
            );

            for segment in path.split(SECTION_SEPARATOR) {
                assert!(
                    !segment.trim().is_empty(),
                    "{}: parent #{} has an empty segment in section_path {path:?}",
                    doc.name,
                    parent.chunk_index
                );
                assert!(
                    !segment.trim().starts_with('#'),
                    "{}: parent #{} keeps the markdown marker in section_path segment {:?}",
                    doc.name,
                    parent.chunk_index,
                    segment
                );
                // Synthetic labels would make a citation useless.
                let synthetic = segment
                    .trim()
                    .strip_prefix("Section ")
                    .map(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
                    .unwrap_or(false);
                assert!(
                    !synthetic,
                    "{}: parent #{} uses a synthetic section_path segment {:?}; every segment \
                     must be real heading text",
                    doc.name, parent.chunk_index, segment
                );
                assert!(
                    headings.contains(segment),
                    "{}: parent #{} section_path segment {:?} is not a heading of the document \
                     (known headings: {:?})",
                    doc.name,
                    parent.chunk_index,
                    segment,
                    headings.iter().take(8).collect::<Vec<_>>()
                );
            }

            // Consecutive segments that are siblings rather than ancestor and
            // descendant mean two sections were merged into one path.
            let segments: Vec<&str> = path.split(SECTION_SEPARATOR).collect();
            let mut repeats = Vec::new();
            let mut seen: BTreeSet<&str> = BTreeSet::new();
            for segment in &segments {
                if seen.contains(segment) {
                    repeats.push(*segment);
                }
                seen.insert(segment);
            }
            assert!(
                repeats.is_empty(),
                "{}: parent #{} section_path {:?} repeats heading(s) {:?}; the path is not one \
                 ancestor-to-descendant trail",
                doc.name,
                parent.chunk_index,
                path,
                repeats
            );
        }

        if DOCS_WITH_H3.contains(&doc.name) {
            // A citation can anchor on either a parent or a child, so the
            // document needs at least one path that reaches below the H1.
            let mut deepest_path: Option<String> = None;
            let mut deepest = 0usize;
            for path in parents
                .iter()
                .map(|parent| parent.section_path.clone())
                .chain(
                    parents
                        .iter()
                        .flat_map(|parent| parent.child_chunks.iter())
                        .map(|child| child.section_path.clone()),
                )
            {
                let depth = section_depth(path.as_deref());
                if depth > deepest {
                    deepest = depth;
                    deepest_path = path;
                }
            }
            assert!(
                deepest >= 2,
                "{}: has H3 headings but no section_path reaches below the H1 — the deepest is \
                 {deepest} level(s) deep ({deepest_path:?}); the nesting was flattened",
                doc.name
            );
        }
    }

    report_counts(&docs, &all_chunked, "corpus 2: section depth");
}

// ---------------------------------------------------------------------------
// 7. Children inherit their parent's section
// ---------------------------------------------------------------------------

#[test]
fn every_child_inherits_its_parent_section_path() {
    let Some(docs) = corpus() else { return };

    // The contract from the module docs: "Children always inherit their parent's
    // section_path".
    //
    // A parent reports the section that CONTAINS its whole unit (the common
    // ancestor when it merged siblings), while a child reports the precise
    // subsection it sits in. The invariant that ties them together — and the
    // only one that makes a citation resolvable — is that the child's trail
    // descends FROM the parent's trail: the parent's segments are a prefix of
    // the child's. A child that reported a trail from another branch, or no
    // path at all under a parent that has one, would be mis-cited.
    for doc in &docs {
        let parents = parents_of(doc);
        for parent in &parents {
            let parent_segments: Vec<&str> = parent
                .section_path
                .as_deref()
                .unwrap_or_default()
                .split(SECTION_SEPARATOR)
                .map(str::trim)
                .filter(|segment| !segment.is_empty())
                .collect();

            let mut mismatched = Vec::new();
            for child in &parent.child_chunks {
                let Some(child_path) = child.section_path.as_deref() else {
                    mismatched.push(format!(
                        "child #{} is pathless under parent #{} ({:?})",
                        child.chunk_index, parent.chunk_index, parent.section_path
                    ));
                    continue;
                };
                let child_segments: Vec<&str> = child_path
                    .split(SECTION_SEPARATOR)
                    .map(str::trim)
                    .filter(|segment| !segment.is_empty())
                    .collect();
                let descends_from_parent = child_segments.len() >= parent_segments.len()
                    && child_segments
                        .iter()
                        .zip(&parent_segments)
                        .all(|(child, parent)| child == parent);
                if !descends_from_parent {
                    mismatched.push(format!(
                        "child #{} path {child_path:?} does not descend from parent #{} path                          {:?}",
                        child.chunk_index, parent.chunk_index, parent.section_path
                    ));
                }
            }

            assert!(
                mismatched.is_empty(),
                "{}: {} child chunk(s) of parent #{} report a section_path that is not under \
                 their parent's: {:?}",
                doc.name,
                mismatched.len(),
                parent.chunk_index,
                mismatched.iter().take(10).collect::<Vec<_>>()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 8. UTF-8 integrity
// ---------------------------------------------------------------------------

#[test]
fn chunk_texts_are_valid_utf8_without_replacement_characters() {
    let Some(docs) = corpus() else { return };

    for doc in &docs {
        // The raw bytes must decode cleanly: a real UTF-8 file that trips
        // from_utf8_lossy would already tell us the corpus is corrupted.
        assert!(
            std::str::from_utf8(&doc.bytes).is_ok(),
            "{}: raw corpus bytes are not valid UTF-8",
            doc.name
        );

        let parents = parents_of(doc);
        for (number, chunk) in all_chunk_texts(&parents).into_iter().enumerate() {
            assert!(
                !chunk.contains('\u{FFFD}'),
                "{}: chunk #{number} contains U+FFFD REPLACEMENT CHARACTER; accents were \
                 mangled. Chunk starts {:?}",
                doc.name,
                chunk.chars().take(80).collect::<String>()
            );
            assert!(
                !chunk.contains('\0'),
                "{}: chunk #{number} contains a NUL byte",
                doc.name
            );
        }

        // Every non-ASCII character of the source must survive somewhere.
        let joined = joined_parent_text(&parents);
        let lost: BTreeSet<char> = doc
            .text
            .chars()
            .filter(|c| !c.is_ascii() && !c.is_whitespace())
            .filter(|c| !joined.contains(*c))
            .collect();
        assert!(
            lost.is_empty(),
            "{}: non-ASCII character(s) {lost:?} present in the source never appear in any \
             chunk",
            doc.name
        );
    }

    // Specific accented vocabulary from the invented lexicon.
    let Some(lexicon) = docs.iter().find(|doc| doc.name == "04-invented-lexicon.md") else {
        eprintln!(
            "[rag_corpus2] 04-invented-lexicon.md not available; \
             skipping the accented-word check"
        );
        return;
    };
    let parents = parents_of(lexicon);
    let chunks = all_chunk_texts(&parents);
    for word in [
        "\u{00c9}dition",          // Édition
        "d\u{00e9}finitions",      // définitions
        "velocitraptorian",        // the invented headword itself
        "acc\u{00e9}l\u{00e9}rer", // accélérer
    ] {
        assert!(
            chunks.iter().any(|chunk| chunk.contains(word)),
            "{}: accented word {word:?} does not survive chunking intact",
            lexicon.name
        );
    }
    // The em dash of the H1 title must survive too.
    assert!(
        chunks.iter().any(|chunk| chunk.contains('\u{2014}')),
        "{}: the em dash (U+2014) of the title is lost",
        lexicon.name
    );
}

// ---------------------------------------------------------------------------
// 9. Determinism
// ---------------------------------------------------------------------------

#[test]
fn chunking_twice_is_deterministic() {
    let Some(docs) = corpus() else { return };

    for doc in &docs {
        let first = parents_of(doc);
        let second = parents_of(doc);

        assert_eq!(
            first.len(),
            second.len(),
            "{}: two chunking runs produced {} and {} parents",
            doc.name,
            first.len(),
            second.len()
        );

        for (number, (left, right)) in first.iter().zip(&second).enumerate() {
            // Compare by index, never by id: ids are v7 UUIDs and differ by
            // construction.
            assert_eq!(
                left.chunk_index, right.chunk_index,
                "{}: parent position {number} has chunk_index {} then {}",
                doc.name, left.chunk_index, right.chunk_index
            );
            assert_eq!(
                left.section_path, right.section_path,
                "{}: parent #{number} section_path differs between runs: {:?} vs {:?}",
                doc.name, left.section_path, right.section_path
            );
            assert_eq!(
                left.text_content, right.text_content,
                "{}: parent #{number} text_content differs between runs",
                doc.name
            );
            assert_eq!(
                left.child_chunks.len(),
                right.child_chunks.len(),
                "{}: parent #{number} has {} children then {}",
                doc.name,
                left.child_chunks.len(),
                right.child_chunks.len()
            );
            for (position, (left_child, right_child)) in left
                .child_chunks
                .iter()
                .zip(&right.child_chunks)
                .enumerate()
            {
                assert_eq!(
                    left_child.text_content, right_child.text_content,
                    "{}: parent #{number} child at position {position} text differs between \
                     runs",
                    doc.name
                );
                assert_eq!(
                    left_child.section_path, right_child.section_path,
                    "{}: parent #{number} child at position {position} section_path differs \
                     between runs: {:?} vs {:?}",
                    doc.name, left_child.section_path, right_child.section_path
                );
            }
        }

        // Child indices are document-wide, dense and ordered.
        let child_indices: Vec<i32> = first
            .iter()
            .flat_map(|p| p.child_chunks.iter().map(|c| c.chunk_index))
            .collect();
        let expected: Vec<i32> = (0..child_indices.len() as i32).collect();
        assert_eq!(
            child_indices, expected,
            "{}: child chunk_index values are not dense document-wide",
            doc.name
        );
    }
}

// ---------------------------------------------------------------------------
// 10. Content hash and embedding input
// ---------------------------------------------------------------------------

#[test]
fn content_hash_is_stable_and_discriminating() {
    let Some(docs) = corpus() else { return };

    let mut hashes: Vec<(&str, String)> = Vec::with_capacity(docs.len());
    for doc in &docs {
        let first = content_hash(&doc.text);
        let second = content_hash(&doc.text);
        let re_extracted = match block_on(extract_text(doc.bytes.clone(), DocumentFormat::Markdown))
        {
            Ok(text) => text,
            Err(error) => {
                eprintln!(
                    "[rag_corpus2] skipping hash check for {}: {error}",
                    doc.name
                );
                continue;
            }
        };
        let third = content_hash(&re_extracted);

        assert_eq!(
            first, second,
            "{}: content_hash is not stable across calls on the same text",
            doc.name
        );
        assert_eq!(
            first, third,
            "{}: content_hash differs between the stored text and a fresh extraction of the \
             same bytes",
            doc.name
        );
        assert_eq!(
            first.len(),
            64,
            "{}: content_hash is not a lowercase hex SHA-256 ({} chars)",
            doc.name,
            first.len()
        );
        assert!(
            first
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_uppercase()),
            "{}: content_hash {first:?} is not lowercase hex",
            doc.name
        );
        // A trivial edit must change the hash, or duplicate detection would
        // collapse two different documents.
        let edited = format!("{}\n", doc.text);
        assert_ne!(
            first,
            content_hash(&edited),
            "{}: content_hash ignores a change to the text",
            doc.name
        );
        hashes.push((doc.name, first));
    }

    // Two different documents must never share a hash.
    for left in 0..hashes.len() {
        for right in (left + 1)..hashes.len() {
            assert_ne!(
                hashes[left].1, hashes[right].1,
                "{} and {} share the same content_hash, so ingestion would reuse one \
                 document's embeddings for the other",
                hashes[left].0, hashes[right].0
            );
        }
    }

    eprintln!(
        "[rag_corpus2] {} distinct content hashes for {} documents",
        hashes.len(),
        docs.len()
    );
}

#[test]
fn embedding_input_keeps_child_text_verbatim() {
    let Some(docs) = corpus() else { return };
    let doc = &docs[0];
    let parents = parents_of(doc);
    let child = &parents[0].child_chunks[0];

    // No header: the child text is embedded raw, exactly as stored.
    assert_eq!(
        embedding_input(None, &child.text_content),
        child.text_content,
        "{}: embedding_input without a header must return the child text unchanged",
        doc.name
    );
    assert_eq!(
        embedding_input(Some("   "), &child.text_content),
        child.text_content,
        "{}: a whitespace-only contextual header must be ignored",
        doc.name
    );

    // With a header: header, a blank line, then the verbatim text.
    let header = "Contexte : logistique cryog\u{e9}nique.";
    let with_header = embedding_input(Some(header), &child.text_content);
    assert_eq!(
        with_header,
        format!("{header}\n\n{}", child.text_content),
        "{}: embedding_input mis-assembled the contextual header",
        doc.name
    );
    assert!(
        with_header.ends_with(&child.text_content),
        "{}: embedding_input altered the child text, breaking verbatim quoting",
        doc.name
    );

    // Identifiers in a child text must reach the embedding input intact.
    let inputs: Vec<String> = parents
        .iter()
        .flat_map(|parent| {
            parent.child_chunks.iter().map(move |child| {
                embedding_input(parent.section_path.as_deref(), &child.text_content)
            })
        })
        .collect();
    for identifier in source_identifiers(&doc.text) {
        assert!(
            inputs
                .iter()
                .any(|input| contains_identifier(input, identifier)),
            "{}: identifier {identifier:?} is lost by the time the child text reaches the \
             embedding input",
            doc.name
        );
    }
}

// ---------------------------------------------------------------------------
// Regression: a sibling section must never disappear from the children
// ---------------------------------------------------------------------------

/// Minimal repro of a chunker bug found by this corpus.
///
/// When a parent merges two sibling subsections, the section-boundary logic in
/// `split_children` used to flush the window and carry the *first* section's
/// blocks forward, so the second subsection's heading and body were swallowed:
/// the parent text was complete but every child belonged to the first
/// subsection. Retrieval then answered questions about the second subsection
/// with text from the first.
#[test]
fn every_sibling_section_reaches_a_child_chunk() {
    fn paragraph(seed: &str, words: usize) -> String {
        (0..words)
            .map(|index| format!("{seed}{index}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    // Two subsections, each longer than a child window, so the boundary really
    // has to be crossed.
    let mut text = String::from("# Module\n\n## Insuffisance cardiaque\n\n");
    text.push_str(&paragraph("ic", 200));
    text.push_str("\n\n## Hypertension arterielle\n\n");
    text.push_str(&paragraph("hta", 200));
    text.push('\n');

    let parents = chunk_document(&text, DocumentFormat::Markdown);

    // Both subsections must be reachable. Whether they share one parent or get
    // one each is a chunking decision; the invariant is that neither section
    // may disappear from the retrievable children.
    let all_children: Vec<&str> = parents
        .iter()
        .flat_map(|parent| parent.child_chunks.iter())
        .filter_map(|child| child.section_path.as_deref())
        .collect();
    assert!(
        all_children.contains(&"Module > Insuffisance cardiaque"),
        "the first subsection vanished from the children; got {all_children:?}"
    );
    assert!(
        all_children.contains(&"Module > Hypertension arterielle"),
        "the second subsection vanished from the children; got {all_children:?}"
    );

    // And its text must really be reachable, not just its trail.
    let child_text = parents
        .iter()
        .flat_map(|parent| parent.child_chunks.iter())
        .filter(|child| child.section_path.as_deref() == Some("Module > Hypertension arterielle"))
        .map(|child| child.text_content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        child_text.contains("hta0"),
        "no child under the hypertension section carries that section body"
    );

    // Every child trail still descends from ITS OWN parent trail.
    for parent in &parents {
        let parent_path = parent
            .section_path
            .as_deref()
            .expect("every parent derived from a heading has a path");
        for child in &parent.child_chunks {
            let Some(child_path) = child.section_path.as_deref() else {
                continue;
            };
            let descends =
                child_path == parent_path || child_path.starts_with(&format!("{parent_path} > "));
            assert!(
                descends,
                "child trail {child_path:?} does not descend from its parent {parent_path:?}"
            );
        }
    }
}
