//! RAG v2 grounding: the contract that makes a hallucinated answer impossible
//! to return.
//!
//! Every factual sentence of a final answer must carry a citation marker
//! ([cN]) that refers to a passage that was actually retrieved, and an
//! independent verifier must confirm that the passage supports it. If that
//! check fails - even after one repair round - the system abstains instead of
//! answering. That single invariant is what zero hallucination means here.
//!
//! This module owns the value types of the contract (passages, citations,
//! claim verdicts, the verification report, the outcome and the trace), plus
//! the decision state machine. The verifier prompt rendering and the HTTP
//! call live in the prompts and verify modules, which import these types -
//! never the other way round.

use std::future::Future;
use std::time::Duration;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AppError;

use super::prompts;
use super::verify;

// ---------------------------------------------------------------------------
// Passages and citations
// ---------------------------------------------------------------------------

/// A retrieved passage, hydrated with the metadata a citation needs.
///
/// `relevance` is the reranker score (higher is better) and is the only input
/// to the context budget: the weakest passage is dropped first so the
/// strongest evidence always survives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HydratedPassage {
    /// Id of the source document (rag_v2_documents.id).
    pub document_id: Uuid,
    /// Human-readable document title, shown in the source label.
    pub document_title: String,
    /// Heading stack, e.g. Cardiologie > Insuffisance cardiaque.
    pub section_path: Option<String>,
    /// Verbatim passage text the model is allowed to read and cite.
    pub text: String,
    /// Reranker relevance, higher is better. Normalised into 0..=100.
    pub relevance: i32,
}

impl HydratedPassage {
    /// Trim the free-text fields and clamp `relevance` into 0..=100.
    ///
    /// Passages arrive straight from SQL and the reranker, so the defensive
    /// normalisation keeps the renderer's budget arithmetic honest.
    pub fn normalized(mut self) -> Self {
        self.document_title = self.document_title.trim().to_string();
        self.section_path = self
            .section_path
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty());
        self.text = self.text.trim().to_string();
        self.relevance = self.relevance.clamp(0, 100);
        self
    }
}

/// A citation label: `c` followed by a positive integer (c1..cN).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CitationId(pub String);

impl CitationId {
    /// Construct the id for the n-th passage (1-based).
    pub fn numbered(n: usize) -> Self {
        Self(format!("c{n}"))
    }

    /// True when the label is exactly `c` plus a positive decimal integer.
    pub fn is_valid(&self) -> bool {
        match self.0.strip_prefix('c') {
            Some(digits) => {
                !digits.is_empty()
                    && digits.len() <= 6
                    && !digits.starts_with('0')
                    && digits.bytes().all(|b| b.is_ascii_digit())
            }
            None => false,
        }
    }

    /// Borrow the raw label, e.g. `c1`.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for CitationId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// A passage footprint inside the rendered context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassageBlock {
    /// Stable label assigned to this passage.
    pub citation_id: CitationId,
    /// Index into the caller's original passage slice.
    pub passage_index: usize,
}
/// A citation the caller can render: one item of the sources payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRef {
    /// c1..cN, matching the markers in the answer.
    pub citation_id: String,
    /// Document the passage came from.
    pub document_id: Uuid,
    /// Document title.
    pub document_title: String,
    /// Heading stack inside the document, when known.
    pub section_path: Option<String>,
    /// The exact passage text the model was shown.
    pub snippet: String,
}

impl SourceRef {
    /// Build a source reference from a labelled passage.
    pub fn from_passage(citation_id: &CitationId, passage: &HydratedPassage) -> Self {
        Self {
            citation_id: citation_id.0.clone(),
            document_id: passage.document_id,
            document_title: passage.document_title.clone(),
            section_path: passage.section_path.clone(),
            snippet: passage.text.clone(),
        }
    }
}

/// The passages the model may cite, plus their stable labels.
///
/// Labels are assigned in the order the passages are supplied and are never
/// renumbered afterwards, so the caller's citation id to source mapping is 1:1
/// even when the budget drops passages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CitationContext {
    blocks: Vec<PassageBlock>,
    passages: Vec<HydratedPassage>,
}

impl CitationContext {
    /// Build a context from hydrated passages, preserving input order.
    ///
    /// Blank passages are discarded before numbering so the markers stay
    /// dense: a blank passage must not consume an id the model could cite.
    pub fn new(passages: impl IntoIterator<Item = HydratedPassage>) -> Self {
        let passages: Vec<HydratedPassage> = passages
            .into_iter()
            .map(HydratedPassage::normalized)
            .filter(|passage| !passage.text.is_empty())
            .collect();
        let blocks = passages
            .iter()
            .enumerate()
            .map(|(index, _)| PassageBlock {
                citation_id: CitationId::numbered(index + 1),
                passage_index: index,
            })
            .collect();
        Self { blocks, passages }
    }

    /// Number of citable passages.
    pub fn len(&self) -> usize {
        self.passages.len()
    }

    /// True when there is nothing to cite; the caller must abstain.
    pub fn is_empty(&self) -> bool {
        self.passages.is_empty()
    }

    /// The citation blocks, in caller order.
    pub fn blocks(&self) -> &[PassageBlock] {
        &self.blocks
    }

    /// The hydrated passages, in caller order.
    pub fn passages(&self) -> &[HydratedPassage] {
        &self.passages
    }

    /// Resolve a citation marker to its passage.
    pub fn passage_for(&self, citation_id: &CitationId) -> Option<&HydratedPassage> {
        self.blocks
            .iter()
            .find(|block| &block.citation_id == citation_id)
            .map(|block| &self.passages[block.passage_index])
    }

    /// True when the label exists in this context.
    pub fn contains(&self, citation_id: &CitationId) -> bool {
        self.blocks
            .iter()
            .any(|block| &block.citation_id == citation_id)
    }
}

// ---------------------------------------------------------------------------
// Claims, verdicts and the verification report
// ---------------------------------------------------------------------------

/// One checkable claim produced by the verifier model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClaimVerdict {
    /// The atomic sentence, verbatim from the answer.
    pub text: String,
    /// The citation the verifier attached, when it cited anything valid.
    pub citation: Option<CitationId>,
    /// The judge's decision.
    pub verdict: ClaimVerdictKind,
}

/// What the verifier decided about one claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimVerdictKind {
    /// The cited passage entails the claim.
    Supported,
    /// The claim contradicts or overreaches its passage.
    Unsupported,
    /// No valid citation marker, or a marker pointing at a missing passage.
    Uncited,
}

impl ClaimVerdictKind {
    /// Parse the verifier's wire value.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "supported" => Some(Self::Supported),
            "unsupported" => Some(Self::Unsupported),
            "uncited" => Some(Self::Uncited),
            _ => None,
        }
    }

    /// Wire value written back to clients and traces.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Unsupported => "unsupported",
            Self::Uncited => "uncited",
        }
    }

    /// True when the claim passed.
    pub fn is_supported(self) -> bool {
        self == Self::Supported
    }
}

/// Outcome of the independent verification pass.
///
/// `passed` is the only field the state machine trusts, and it is derived -
/// never set by hand - so a partially failed run can never be mistaken for a
/// clean one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    /// Every claim the verifier split out of the answer, in order.
    pub claims: Vec<ClaimVerdict>,
    /// Claims backed by their cited passage.
    pub supported: usize,
    /// Claims whose passage does not entail them.
    pub unsupported: usize,
    /// Claims with no valid citation.
    pub uncited: usize,
    /// True only when every claim is supported and the run was conclusive.
    pub passed: bool,
    /// True when the verifier could not deliver a verdict at all.
    pub inconclusive: bool,
    /// Why the verifier gave no verdict. `None` for a conclusive report.
    ///
    /// Carried so an abstention caused by a broken verifier can be told apart
    /// from one caused by an unsupported answer: both surface as
    /// `verifier_unavailable` to the user, and without this string the only
    /// clue in the logs was that a verification had failed at all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl VerificationReport {
    /// Build a report from parsed claims.
    ///
    /// An answer with no claims at all is inconclusive: the verifier produced
    /// nothing to check, and nothing to check must never pass as everything
    /// checks out.
    pub fn from_claims(claims: Vec<ClaimVerdict>) -> Self {
        let supported = claims.iter().filter(|c| c.verdict.is_supported()).count();
        let unsupported = claims
            .iter()
            .filter(|c| c.verdict == ClaimVerdictKind::Unsupported)
            .count();
        let uncited = claims
            .iter()
            .filter(|c| c.verdict == ClaimVerdictKind::Uncited)
            .count();
        let inconclusive = claims.is_empty();
        Self {
            passed: !inconclusive && unsupported == 0 && uncited == 0,
            claims,
            supported,
            unsupported,
            uncited,
            inconclusive,
            reason: None,
        }
    }

    /// The fail-closed report for timeout, HTTP error or unparsable JSON.
    ///
    /// The reason is kept in `self.reason` AND surfaced as the single "uncited"
    /// claim, because the state machine only inspects `passed`. Keeping the
    /// typed copy is what makes the failure readable in the logs.
    pub fn inconclusive(reason: impl Into<String>) -> Self {
        let reason = reason.into();
        Self {
            claims: vec![ClaimVerdict {
                text: reason.clone(),
                citation: None,
                verdict: ClaimVerdictKind::Uncited,
            }],
            supported: 0,
            unsupported: 0,
            uncited: 1,
            passed: false,
            inconclusive: true,
            reason: Some(reason),
        }
    }

    /// Claims the repair pass must drop or ground.
    pub fn flagged(&self) -> Vec<ClaimVerdict> {
        self.claims
            .iter()
            .filter(|claim| !claim.verdict.is_supported())
            .cloned()
            .collect()
    }

    /// Number of claims the repair pass must drop or ground.
    pub fn flagged_count(&self) -> usize {
        self.unsupported + self.uncited
    }
}

// ---------------------------------------------------------------------------
// Outcome and abstain messages
// ---------------------------------------------------------------------------

/// Why the system refused to answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    /// Retrieval produced nothing that can be cited.
    NoPassages,
    /// The generator (or its transport) failed.
    GeneratorFailed,
    /// The generator returned nothing usable.
    EmptyAnswer,
    /// Claims were still unsupported or uncited after the repair attempt.
    VerificationFailed,
    /// The verifier could not deliver a verdict (timeout, HTTP error, JSON).
    VerifierUnavailable,
}

impl AbstainReason {
    /// Short stable slug for rag_v2_answer_traces.gate and the SSE payload.
    pub fn slug(self) -> &'static str {
        match self {
            Self::NoPassages => "no_passages",
            Self::GeneratorFailed => "generator_failed",
            Self::EmptyAnswer => "empty_answer",
            Self::VerificationFailed => "verification_failed",
            Self::VerifierUnavailable => "verifier_unavailable",
        }
    }
}

/// The final, user-visible decision of the grounding stage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GroundingOutcome {
    /// Answered and every claim verified on the first pass.
    Grounded {
        /// The verified answer.
        answer: String,
        /// Citations the answer relies on.
        sources: Vec<SourceRef>,
    },
    /// Answered after the repair pass removed unsupported or uncited claims.
    Repaired {
        /// The verified answer.
        answer: String,
        /// Citations the answer relies on.
        sources: Vec<SourceRef>,
        /// Number of flagged lines the repair pass removed.
        removed: usize,
    },
    /// Refused to answer. The caller must send an abstain message instead.
    Abstained {
        /// Machine-readable reason.
        reason: AbstainReason,
    },
}

impl GroundingOutcome {
    /// grounded, repaired or abstained, for the trace row.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Grounded { .. } => "grounded",
            Self::Repaired { .. } => "repaired",
            Self::Abstained { .. } => "abstained",
        }
    }

    /// True when no answer may be returned.
    pub fn abstained(&self) -> bool {
        matches!(self, Self::Abstained { .. })
    }

    /// True when the answer came from the repair pass.
    pub fn repaired(&self) -> bool {
        matches!(self, Self::Repaired { .. })
    }

    /// The verified answer, when there is one.
    pub fn answer(&self) -> Option<&str> {
        match self {
            Self::Grounded { answer, .. } | Self::Repaired { answer, .. } => Some(answer),
            Self::Abstained { .. } => None,
        }
    }

    /// The citations backing the answer (empty when abstained).
    pub fn sources(&self) -> &[SourceRef] {
        match self {
            Self::Grounded { sources, .. } | Self::Repaired { sources, .. } => sources,
            Self::Abstained { .. } => &[],
        }
    }

    /// The abstain reason, when the outcome is an abstention.
    pub fn abstain_reason(&self) -> Option<AbstainReason> {
        match self {
            Self::Abstained { reason } => Some(*reason),
            _ => None,
        }
    }

    /// Short stable slug: grounded, repaired, or the abstain reason slug.
    pub fn gate_slug(&self) -> &'static str {
        match self {
            Self::Abstained { reason } => reason.slug(),
            other => other.as_str(),
        }
    }

    /// Document ids this answer actually cites, in order of appearance.
    pub fn cited_document_ids(&self) -> Vec<Uuid> {
        self.sources()
            .iter()
            .map(|source| source.document_id)
            .collect()
    }
}

/// The French abstain message, verbatim as specified for the product.
pub const ABSTAIN_MESSAGE_FR: &str = "Ce point n'est pas couvert par les supports de cours disponibles. Je peux t'expliquer \u{e0} partir de mes connaissances g\u{e9}n\u{e9}rales, mais ce ne sera pas sourc\u{e9} de ton cours.";

/// English equivalent of [ABSTAIN_MESSAGE_FR].
pub const ABSTAIN_MESSAGE_EN: &str = "This point is not covered by the available course materials. I can explain it from my general knowledge, but it will not be sourced from your course.";

/// Arabic equivalent of [ABSTAIN_MESSAGE_FR].
pub const ABSTAIN_MESSAGE_AR: &str = "\u{647}\u{630}\u{647} \u{627}\u{644}\u{646}\u{642}\u{637}\u{629} \u{63a}\u{64a}\u{631} \u{645}\u{63a}\u{637}\u{627}\u{629} \u{628}\u{645}\u{648}\u{627}\u{62f} \u{627}\u{644}\u{645}\u{642}\u{631}\u{631} \u{627}\u{644}\u{645}\u{62a}\u{627}\u{62d}\u{629}. \u{64a}\u{645}\u{643}\u{646}\u{646}\u{64a} \u{634}\u{631}\u{62d}\u{647}\u{627} \u{645}\u{646} \u{645}\u{639}\u{631}\u{641}\u{62a}\u{64a} \u{627}\u{644}\u{639}\u{627}\u{645}\u{629}\u{60c} \u{648}\u{644}\u{643}\u{646} \u{630}\u{644}\u{643} \u{644}\u{646} \u{64a}\u{643}\u{648}\u{646} \u{645}\u{648}\u{62b}\u{642}\u{64b}\u{627} \u{645}\u{646} \u{645}\u{642}\u{631}\u{631}\u{643}.";

/// Localised abstain message.
///
/// Unknown languages fall back to French, the dominant teaching language of
/// the students this product serves.
pub fn abstain_message(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "en" | "en-us" | "en-gb" | "english" => ABSTAIN_MESSAGE_EN,
        "ar" | "ar-ma" | "arabe" | "arabic" => ABSTAIN_MESSAGE_AR,
        _ => ABSTAIN_MESSAGE_FR,
    }
}

// ---------------------------------------------------------------------------
// Decision state machine
// ---------------------------------------------------------------------------

/// Everything one grounding run produced, including observability data.
#[derive(Debug, Clone)]
pub struct GroundingRun {
    /// What the API layer must send to the user.
    pub outcome: GroundingOutcome,
    /// Final verifier report (first pass, or the post-repair pass).
    pub report: Option<VerificationReport>,
    /// The failed first-pass report, when the repair path ran.
    pub first_report: Option<VerificationReport>,
    /// Characters the model emitted across all attempts (cost accounting).
    pub generated_chars: usize,
    /// Wall-clock duration of the whole grounding stage.
    pub elapsed: Duration,
}

impl GroundingRun {
    /// A run that never reached the generator.
    pub fn abstained(reason: AbstainReason) -> Self {
        Self {
            outcome: GroundingOutcome::Abstained { reason },
            report: None,
            first_report: None,
            generated_chars: 0,
            elapsed: Duration::ZERO,
        }
    }

    /// True when the run produced no answer.
    pub fn abstained_now(&self) -> bool {
        self.outcome.abstained()
    }

    /// Number of claims the final verifier judged supported.
    pub fn supported_claims(&self) -> usize {
        self.report.as_ref().map_or(0, |report| report.supported)
    }
}

/// The text to send to the user: the verified answer, or the abstain message
/// for the given language.
///
/// This is the only place a caller should read the final text from, because
/// it makes the abstain fallback impossible to forget.
pub fn final_text<'a>(run: &'a GroundingRun, lang: &str) -> std::borrow::Cow<'a, str> {
    match run.outcome.answer() {
        Some(answer) => std::borrow::Cow::Borrowed(answer),
        None => std::borrow::Cow::Borrowed(abstain_message(lang)),
    }
}

/// Render the answer without the lines the verifier flagged.
///
/// This is the local safety net of the repair path: it guarantees the text
/// sent to the second verification pass cannot still contain a line the first
/// pass judged unsupported. It can only remove text, and whatever survives is
/// re-verified from scratch.
pub fn strip_unsupported_lines<'a>(
    answer: &'a str,
    flagged: &[ClaimVerdict],
) -> (std::borrow::Cow<'a, str>, usize) {
    if flagged.is_empty() {
        return (std::borrow::Cow::Borrowed(answer), 0);
    }
    let flagged_keys: Vec<String> = flagged
        .iter()
        .map(|claim| normalize_claim_text(&claim.text))
        .filter(|key| !key.is_empty())
        .collect();
    if flagged_keys.is_empty() {
        return (std::borrow::Cow::Borrowed(answer), 0);
    }
    let mut removed = 0usize;
    let mut kept = String::with_capacity(answer.len());
    for line in answer.split_inclusive('\n') {
        if line.trim().is_empty() {
            kept.push_str(line);
            continue;
        }
        let line_key = normalize_claim_text(line);
        let hit = flagged_keys.iter().any(|claim_key| {
            !line_key.is_empty()
                && flagged.iter().all(|_| true)
                && (claim_key.contains(&line_key) || line_key.contains(claim_key.as_str()))
        });
        if hit {
            removed += 1;
        } else {
            kept.push_str(line);
        }
    }
    (std::borrow::Cow::Owned(kept), removed)
}

/// Collapse whitespace, drop citation markers, and trim the markdown and
/// punctuation that differs between an answer line and the verifier's quote.
///
/// The comparison that matters is "does this answer line still contain what
/// the verifier rejected", so the normal form deliberately keeps words and
/// digits ("200 mg" must survive) and only removes decoration: inline
/// [cN] markers, list bullets, numbering and surrounding punctuation.
pub fn normalize_claim_text(text: &str) -> String {
    let without_citations = strip_citation_markers(text);
    let collapsed = collapse_space_before_punctuation(
        &without_citations
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
    );
    let mut current = collapsed.as_str();
    // Strip a chain of markdown bullet / numbering prefixes: "1. - dose".
    loop {
        let next = current.trim_start_matches(|c: char| {
            matches!(c, '#' | '>' | '|') || c == '-' || c == '*' || c == '+'
        });
        let numbered = next.trim_start_matches(|c: char| c.is_ascii_digit());
        let after_number = numbered.trim_start_matches(['.', ')', ':']);
        let trimmed = after_number.trim_start();
        if trimmed.len() == current.len() {
            break;
        }
        current = trimmed;
    }
    current
        // Trailing punctuation is decoration: "mg." and "mg" are the same
        // claim as far as repair matching is concerned.
        .trim_end_matches(|c: char| {
            matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | '*' | '_' | '`' | '"' | ')' | ']'
            )
        })
        .trim_end()
        .to_string()
}

/// Remove inline [cN] citation markers from text.
///
/// Only the bracketed marker itself is removed; the rest of the sentence is
/// preserved verbatim so the comparison on both sides stays faithful.
fn strip_citation_markers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        // Copy everything before the bracket.
        out.push_str(&rest[..open]);
        let candidate = &rest[open + 1..];
        // Expect "c" followed by one or more ASCII digits then ']'.
        let mut chars = candidate.char_indices();
        let marker = match chars.next() {
            Some((_, 'c')) | Some((_, 'C')) => {
                let start = 1usize;
                let mut end = start;
                for (offset, ch) in candidate.char_indices() {
                    if offset < start {
                        continue;
                    }
                    if ch.is_ascii_digit() {
                        end = offset + 1;
                    } else {
                        break;
                    }
                }
                if end > start && candidate[end..].starts_with(']') {
                    Some(end + 1)
                } else {
                    None
                }
            }
            _ => None,
        };
        match marker {
            // Skip the whole "[cN]" marker.
            Some(after) => rest = &candidate[after..],
            // Not a citation marker: keep the bracket itself.
            None => {
                out.push('[');
                rest = candidate;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Remove a space that a stripped citation marker left before punctuation.
///
/// `Dose de 200 mg [c1].` normalises to `Dose de 200 mg .` once the marker is
/// gone, while the verifier quotes `Dose de 200 mg.`. Collapsing ` .` to `.`
/// makes the two comparable; it is applied to both sides of every comparison,
/// so it can never make two genuinely different claims look equal.
fn collapse_space_before_punctuation(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        if pending_space && !matches!(ch, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']') {
            out.push(' ');
        }
        pending_space = false;
        out.push(ch);
    }
    out
}

/// A generator future: the boxed, sendable result of one LLM call.
pub type GeneratorFuture<'a> =
    std::pin::Pin<Box<dyn Future<Output = Result<String, AppError>> + Send + 'a>>;

/// A verifier future: the boxed, sendable result of one verification.
pub type VerifierFuture<'a> =
    std::pin::Pin<Box<dyn Future<Output = VerificationReport> + Send + 'a>>;

/// Coerce any future into a [GeneratorFuture].
pub fn generator_future<'a, F>(future: F) -> GeneratorFuture<'a>
where
    F: Future<Output = Result<String, AppError>> + Send + 'a,
{
    Box::pin(future)
}

/// Coerce any future into a [VerifierFuture].
pub fn verifier_future<'a, F>(future: F) -> VerifierFuture<'a>
where
    F: Future<Output = VerificationReport> + Send + 'a,
{
    Box::pin(future)
}

/// Build the sources payload: only the citations the verified answer really
/// uses, in order of first appearance.
fn collect_sources(context: &CitationContext, answer: &str) -> Vec<SourceRef> {
    let mut seen: Vec<String> = Vec::new();
    let mut sources = Vec::new();
    for marker in verify::extract_citation_markers(answer) {
        if seen.contains(&marker) {
            continue;
        }
        let citation = CitationId(marker.clone());
        seen.push(marker);
        if let Some(passage) = context.passage_for(&citation) {
            sources.push(SourceRef::from_passage(&citation, passage));
        }
    }
    sources
}

/// Trim an answer and reject the empty ones.
fn normalize_answer(answer: &str) -> Option<String> {
    let trimmed = answer.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Drive the full grounding decision tree.
///
/// Order of operations:
/// 1. No passages => abstain (NoPassages) without calling anything.
/// 2. Generate once with the grounded prompt.
/// 3. Generator error => abstain (GeneratorFailed); blank output => abstain
///    (EmptyAnswer).
/// 4. Verify. A conclusive, clean pass => Grounded.
/// 5. Inconclusive verifier => abstain (VerifierUnavailable); no repair is
///    attempted, because nothing tells us what to repair.
/// 6. Conclusive failure => one repair generation with the flagged claims
///    appended, locally stripped, then verified again.
/// 7. Still failing => abstain (VerificationFailed); a second inconclusive
///    report => abstain (VerifierUnavailable).
///
/// The generator receives the user message returned by
/// [prompts::build_generation_prompt] and must answer with the model's text.
/// Any generator failure is converted into an abstention, never propagated.
pub async fn ground_answer<'a, G, V>(
    context: &CitationContext,
    query: &str,
    generator: G,
    verifier: V,
) -> GroundingRun
where
    G: Fn(&str) -> GeneratorFuture<'a>,
    V: Fn(&str) -> VerifierFuture<'a>,
{
    let started = Instant::now();
    let mut generated_chars = 0usize;

    if context.is_empty() {
        return GroundingRun::abstained(AbstainReason::NoPassages);
    }

    let generation_prompt = prompts::build_generation_prompt(query, context);
    let first_answer = match generator(&generation_prompt.user_message).await {
        Ok(answer) => answer,
        Err(error) => {
            tracing::warn!(error = %error, "RAG v2 generator failed; abstaining");
            return GroundingRun::abstained(AbstainReason::GeneratorFailed);
        }
    };
    let first_answer = match normalize_answer(&first_answer) {
        Some(answer) => {
            generated_chars += answer.chars().count();
            answer
        }
        None => return GroundingRun::abstained(AbstainReason::EmptyAnswer),
    };

    let first_report = verifier(&first_answer).await;
    if first_report.inconclusive {
        // Surface WHY the verifier gave no verdict. Without this the only
        // observable symptom was "verifier_unavailable", which is
        // indistinguishable from a model outage, a bad endpoint or a parse
        // failure - exactly the ambiguity that made this bug hard to find.
        tracing::warn!(
            reason = first_report.reason.as_deref().unwrap_or("unknown"),
            "RAG v2 verifier was inconclusive; abstaining"
        );
        return GroundingRun {
            outcome: GroundingOutcome::Abstained {
                reason: AbstainReason::VerifierUnavailable,
            },
            report: Some(first_report),
            first_report: None,
            generated_chars,
            elapsed: started.elapsed(),
        };
    }
    if first_report.passed {
        return GroundingRun {
            outcome: GroundingOutcome::Grounded {
                sources: collect_sources(context, &first_answer),
                answer: first_answer,
            },
            report: Some(first_report),
            first_report: None,
            generated_chars,
            elapsed: started.elapsed(),
        };
    }

    // One repair attempt, listing exactly what the verifier rejected.
    let flagged = first_report.flagged();
    let repair_message = prompts::build_repair_prompt(&first_answer, &flagged, context);
    let repair_answer = match generator(&repair_message).await {
        Ok(answer) => answer,
        Err(error) => {
            tracing::warn!(error = %error, "RAG v2 repair generation failed; abstaining");
            return GroundingRun {
                outcome: GroundingOutcome::Abstained {
                    reason: AbstainReason::VerificationFailed,
                },
                report: None,
                first_report: Some(first_report),
                generated_chars,
                elapsed: started.elapsed(),
            };
        }
    };
    let repair_answer = match normalize_answer(&repair_answer) {
        Some(answer) => {
            generated_chars += answer.chars().count();
            answer
        }
        None => {
            return GroundingRun {
                outcome: GroundingOutcome::Abstained {
                    reason: AbstainReason::EmptyAnswer,
                },
                report: None,
                first_report: Some(first_report),
                generated_chars,
                elapsed: started.elapsed(),
            };
        }
    };

    // `removed` reports how many flagged lines the repair actually eliminated,
    // measured against the FIRST answer (what the verifier rejected). Running
    // the strip only on the repair answer always reported 0, because a model
    // that rewrote correctly already dropped those lines itself.
    let (_, removed) = strip_unsupported_lines(&first_answer, &flagged);
    let (stripped_cow, _) = strip_unsupported_lines(&repair_answer, &flagged);
    let stripped = stripped_cow.into_owned();
    if stripped.trim().is_empty() {
        // The repair answer was entirely flagged, so there is nothing left to
        // re-verify. Record the first report as the outcome's report too: the
        // caller trace must say what was actually wrong, not "unknown".
        return GroundingRun {
            outcome: GroundingOutcome::Abstained {
                reason: AbstainReason::VerificationFailed,
            },
            report: Some(first_report.clone()),
            first_report: Some(first_report),
            generated_chars,
            elapsed: started.elapsed(),
        };
    }

    let second_report = verifier(&stripped).await;
    if second_report.inconclusive {
        return GroundingRun {
            outcome: GroundingOutcome::Abstained {
                reason: AbstainReason::VerifierUnavailable,
            },
            report: Some(second_report),
            first_report: Some(first_report),
            generated_chars,
            elapsed: started.elapsed(),
        };
    }
    if second_report.passed {
        let sources = collect_sources(context, &stripped);
        return GroundingRun {
            outcome: GroundingOutcome::Repaired {
                sources,
                answer: stripped,
                removed,
            },
            report: Some(second_report),
            first_report: Some(first_report),
            generated_chars,
            elapsed: started.elapsed(),
        };
    }
    GroundingRun {
        outcome: GroundingOutcome::Abstained {
            reason: AbstainReason::VerificationFailed,
        },
        report: Some(second_report),
        first_report: Some(first_report),
        generated_chars,
        elapsed: started.elapsed(),
    }
}

// ---------------------------------------------------------------------------
// Trace row
// ---------------------------------------------------------------------------

/// One row of rag_v2_answer_traces.
///
/// This module never touches the database: it produces the struct and the
/// ordered SQL parameters, and the API layer inserts them. Keeping the shape
/// here makes the zero-hallucination contract auditable row by row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnswerTrace {
    /// The user question, verbatim.
    pub query: String,
    /// grounded, repaired or abstained.
    pub outcome: String,
    /// Short stable gate slug; see [GroundingOutcome::gate_slug].
    pub gate: Option<String>,
    /// Ids of the chunks/documents the answer actually cites.
    pub cited_chunk_ids: Vec<Uuid>,
    /// Rerank score of the best passage, when retrieval produced one.
    pub top_score: Option<f64>,
    /// Wall-clock latency of the whole pipeline, in milliseconds.
    pub latency_ms: i32,
}

impl AnswerTrace {
    /// Build the trace row for a finished grounding run.
    pub fn from_run(query: &str, run: &GroundingRun, top_score: Option<f64>) -> Self {
        Self {
            query: query.to_string(),
            outcome: run.outcome.as_str().to_string(),
            gate: Some(run.outcome.gate_slug().to_string()),
            cited_chunk_ids: run.outcome.cited_document_ids(),
            top_score,
            latency_ms: i32::try_from(run.elapsed.as_millis()).unwrap_or(i32::MAX),
        }
    }

    /// Build a row for an abstain that happened before generation (the gate
    /// refused, or retrieval found nothing).
    pub fn abstained_before_generation(
        query: &str,
        gate: &str,
        reason: AbstainReason,
        top_score: Option<f64>,
        latency_ms: i32,
    ) -> Self {
        let gate = if gate.trim().is_empty() {
            reason.slug()
        } else {
            gate
        };
        Self {
            query: query.to_string(),
            outcome: "abstained".to_string(),
            gate: Some(gate.to_string()),
            cited_chunk_ids: Vec::new(),
            top_score,
            latency_ms: latency_ms.max(0),
        }
    }

    /// Column order of the rag_v2_answer_traces INSERT, after id, user_id,
    /// conversation_id and created_at (which the API layer owns):
    ///
    /// query, outcome, gate, cited_chunk_ids, top_score, latency_ms.
    pub fn sql_params(&self) -> (String, String, Option<String>, Vec<Uuid>, Option<f64>, i32) {
        (
            self.query.clone(),
            self.outcome.clone(),
            self.gate.clone(),
            self.cited_chunk_ids.clone(),
            self.top_score,
            self.latency_ms,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::future::Future;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn doc(id: u8) -> Uuid {
        Uuid::from_u128(id as u128)
    }

    fn passage(index: u8, relevance: i32, text: &str) -> HydratedPassage {
        HydratedPassage {
            document_id: doc(index + 1),
            document_title: format!("Cours {index}"),
            section_path: Some(format!("Chapitre {index}")),
            text: text.to_string(),
            relevance,
        }
    }

    fn supported(text: &str, citation: &str) -> ClaimVerdict {
        ClaimVerdict {
            text: text.to_string(),
            citation: Some(CitationId(citation.to_string())),
            verdict: ClaimVerdictKind::Supported,
        }
    }

    fn unsupported(text: &str, citation: &str) -> ClaimVerdict {
        ClaimVerdict {
            text: text.to_string(),
            citation: Some(CitationId(citation.to_string())),
            verdict: ClaimVerdictKind::Unsupported,
        }
    }

    fn uncited(text: &str) -> ClaimVerdict {
        ClaimVerdict {
            text: text.to_string(),
            citation: None,
            verdict: ClaimVerdictKind::Uncited,
        }
    }

    /// Minimal block_on: every injected future in these tests is ready on the
    /// first poll, so no reactor is needed.
    fn block_on<F: Future>(future: F) -> F::Output {
        fn raw_waker() -> RawWaker {
            fn no_op(_: *const ()) {}
            fn clone(_: *const ()) -> RawWaker {
                raw_waker()
            }
            static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, no_op, no_op, no_op);
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        let waker = unsafe { Waker::from_raw(raw_waker()) };
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    /// Scripted generator + verifier so the whole decision tree runs offline.
    struct Script {
        answers: RefCell<Vec<Result<String, AppError>>>,
        reports: RefCell<Vec<VerificationReport>>,
        prompts: RefCell<Vec<String>>,
    }

    impl Script {
        fn new(answers: Vec<Result<String, AppError>>, reports: Vec<VerificationReport>) -> Self {
            Self {
                answers: RefCell::new(answers),
                reports: RefCell::new(reports.into_iter().rev().collect()),
                prompts: RefCell::new(Vec::new()),
            }
        }

        fn generator<'a>(&'a self) -> impl Fn(&str) -> GeneratorFuture<'a> {
            move |prompt: &str| {
                self.prompts.borrow_mut().push(prompt.to_string());
                let next = self.answers.borrow_mut().remove(0);
                generator_future(async move { next })
            }
        }

        fn verifier<'a>(&'a self) -> impl Fn(&str) -> VerifierFuture<'a> {
            move |_answer: &str| {
                let next = self
                    .reports
                    .borrow_mut()
                    .pop()
                    .unwrap_or_else(|| VerificationReport::inconclusive("script exhausted"));
                verifier_future(async move { next })
            }
        }
    }

    #[test]
    fn citations_are_numbered_in_input_order() {
        let context = CitationContext::new(vec![passage(0, 10, "faible"), passage(1, 90, "fort")]);
        let ids: Vec<&str> = context
            .blocks()
            .iter()
            .map(|block| block.citation_id.as_str())
            .collect();
        assert_eq!(ids, vec!["c1", "c2"]);
        assert_eq!(context.passages()[0].text, "faible");
    }

    #[test]
    fn citation_ids_validate() {
        assert!(CitationId("c1".into()).is_valid());
        assert!(CitationId("c42".into()).is_valid());
        assert!(!CitationId("c0".into()).is_valid());
        assert!(!CitationId("c".into()).is_valid());
        assert!(!CitationId("d1".into()).is_valid());
        assert!(!CitationId("c01".into()).is_valid());
        assert!(!CitationId("c1a".into()).is_valid());
    }

    #[test]
    fn blank_passages_never_consume_a_citation_id() {
        let context = CitationContext::new(vec![passage(0, 90, "   "), passage(1, 10, "reel")]);
        assert_eq!(context.len(), 1);
        assert_eq!(context.blocks()[0].citation_id.as_str(), "c1");
    }

    #[test]
    fn empty_context_abstains_before_any_call() {
        let context = CitationContext::default();
        let script = Script::new(vec![], vec![]);
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::NoPassages)
        );
        assert_eq!(run.outcome.gate_slug(), "no_passages");
        assert!(script.prompts.borrow().is_empty());
    }

    #[test]
    fn grounded_when_every_claim_is_supported() {
        let context = CitationContext::new(vec![passage(0, 90, "L'HTA se traite par IEC.")]);
        let script = Script::new(
            vec![Ok("L'HTA se traite par IEC [c1].".to_string())],
            vec![VerificationReport::from_claims(vec![supported(
                "L'HTA se traite par IEC.",
                "c1",
            )])],
        );
        let run = block_on(ground_answer(
            &context,
            "traitement HTA",
            script.generator(),
            script.verifier(),
        ));
        assert!(matches!(run.outcome, GroundingOutcome::Grounded { .. }));
        assert_eq!(run.outcome.sources().len(), 1);
        assert_eq!(run.outcome.sources()[0].citation_id, "c1");
        assert_eq!(run.outcome.sources()[0].document_title, "Cours 0");
        assert_eq!(run.supported_claims(), 1);
    }

    #[test]
    fn generator_error_abstains_with_generator_failed() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(vec![Err(AppError::internal("upstream 500"))], vec![]);
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::GeneratorFailed)
        );
        assert_eq!(run.outcome.gate_slug(), "generator_failed");
        assert!(run.report.is_none());
    }

    #[test]
    fn blank_answer_abstains_with_empty_answer() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(vec![Ok("   ".to_string())], vec![]);
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::EmptyAnswer)
        );
    }

    #[test]
    fn inconclusive_verifier_abstains_without_repair() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(
            vec![Ok("Une phrase [c1].".to_string())],
            vec![VerificationReport::inconclusive("timeout")],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::VerifierUnavailable)
        );
        assert_eq!(script.prompts.borrow().len(), 1);
    }

    #[test]
    fn uncited_claims_are_failures() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(
            vec![
                Ok("Phrase sans citation.".to_string()),
                Ok("Phrase encore plus vague [c1].".to_string()),
            ],
            vec![
                VerificationReport::from_claims(vec![uncited("Phrase sans citation.")]),
                VerificationReport::from_claims(vec![uncited("Phrase encore plus vague.")]),
            ],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::VerificationFailed)
        );
    }

    #[test]
    fn repair_path_returns_repaired_when_the_second_pass_clears() {
        let context = CitationContext::new(vec![passage(0, 90, "L'HTA se traite par IEC.")]);
        let first = "L'HTA se traite par IEC [c1].\nLe seuil est de 200 mmHg [c1].";
        let script = Script::new(
            vec![
                Ok(first.to_string()),
                Ok("L'HTA se traite par IEC [c1].".to_string()),
            ],
            vec![
                VerificationReport::from_claims(vec![
                    supported("L'HTA se traite par IEC.", "c1"),
                    unsupported("Le seuil est de 200 mmHg.", "c1"),
                ]),
                VerificationReport::from_claims(vec![supported("L'HTA se traite par IEC.", "c1")]),
            ],
        );
        let run = block_on(ground_answer(
            &context,
            "seuil",
            script.generator(),
            script.verifier(),
        ));
        match &run.outcome {
            GroundingOutcome::Repaired {
                answer, removed, ..
            } => {
                assert!(answer.contains("IEC [c1]"));
                assert!(!answer.contains("200 mmHg"));
                assert_eq!(*removed, 1);
            }
            other => panic!("expected repaired, got {other:?}"),
        }
        assert_eq!(script.prompts.borrow().len(), 2);
        assert!(script.prompts.borrow()[1].contains("Le seuil est de 200 mmHg."));
        assert!(run.first_report.is_some());
    }

    #[test]
    fn repair_then_abstain_when_the_second_pass_still_fails() {
        let context = CitationContext::new(vec![passage(0, 90, "L'HTA se traite par IEC.")]);
        let bad = "Une affirmation inventee [c1].".to_string();
        let script = Script::new(
            vec![Ok(bad.clone()), Ok(bad)],
            vec![
                VerificationReport::from_claims(vec![unsupported(
                    "Une affirmation inventee.",
                    "c1",
                )]),
                VerificationReport::from_claims(vec![unsupported(
                    "Une affirmation inventee.",
                    "c1",
                )]),
            ],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::VerificationFailed)
        );
        assert_eq!(script.prompts.borrow().len(), 2);
        assert!(run.report.is_some());
    }

    #[test]
    fn repair_generation_failure_abstains_with_verification_failed() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(
            vec![
                Ok("Affirmation inventee [c1].".to_string()),
                Err(crate::error::AppError::internal("rate limited")),
            ],
            vec![VerificationReport::from_claims(vec![unsupported(
                "Affirmation inventee.",
                "c1",
            )])],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::VerificationFailed)
        );
        assert!(run.outcome.answer().is_none());
    }

    #[test]
    fn second_pass_inconclusive_abstains_with_verifier_unavailable() {
        let context = CitationContext::new(vec![passage(0, 90, "texte")]);
        let script = Script::new(
            vec![
                Ok("Affirmation inventee [c1].".to_string()),
                Ok("Reformulation [c1].".to_string()),
            ],
            vec![
                VerificationReport::from_claims(vec![unsupported("Affirmation inventee.", "c1")]),
                VerificationReport::inconclusive("bad json"),
            ],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        assert_eq!(
            run.outcome.abstain_reason(),
            Some(AbstainReason::VerifierUnavailable)
        );
    }

    #[test]
    fn abstain_messages_are_localised() {
        assert_eq!(abstain_message("fr"), ABSTAIN_MESSAGE_FR);
        assert_eq!(abstain_message("FR"), ABSTAIN_MESSAGE_FR);
        assert_eq!(abstain_message("en"), ABSTAIN_MESSAGE_EN);
        assert_eq!(abstain_message(" ar "), ABSTAIN_MESSAGE_AR);
        assert_eq!(abstain_message("de"), ABSTAIN_MESSAGE_FR);
        assert!(ABSTAIN_MESSAGE_FR.starts_with("Ce point n'est pas couvert"));
        assert!(ABSTAIN_MESSAGE_EN.contains("not covered by the available course materials"));
    }

    #[test]
    fn final_text_falls_back_to_the_abstain_message() {
        let abstained = GroundingRun::abstained(AbstainReason::NoPassages);
        assert_eq!(final_text(&abstained, "fr"), ABSTAIN_MESSAGE_FR);
        assert_eq!(final_text(&abstained, "en"), ABSTAIN_MESSAGE_EN);
        let grounded = GroundingRun {
            outcome: GroundingOutcome::Grounded {
                answer: "ok [c1]".to_string(),
                sources: vec![],
            },
            report: None,
            first_report: None,
            generated_chars: 0,
            elapsed: Duration::ZERO,
        };
        assert_eq!(final_text(&grounded, "fr"), "ok [c1]");
    }

    #[test]
    fn strip_removes_only_flagged_lines() {
        let flagged = vec![unsupported("Dose de 200 mg.", "c1")];
        let one = "Dose de 200 mg [c1].";
        eprintln!(
            "KEY1=[{}] KEY2=[{}]",
            normalize_claim_text("Dose de 200 mg."),
            normalize_claim_text("Dose de 200 mg [c1].")
        );
        let (kept_one, removed_one) = strip_unsupported_lines(one, &flagged);
        assert_eq!((kept_one.as_ref(), removed_one), ("", 1), "single line");

        let two = "Traitement par IEC [c1].\n- Dose de 200 mg [c1].";
        let (kept, removed) = strip_unsupported_lines(two, &flagged);
        assert_eq!(removed, 1, "two lines: kept={kept:?}");
        assert!(kept.contains("Traitement par IEC [c1]."));
        assert!(!kept.contains("200 mg"));
    }

    #[test]
    fn strip_without_flags_borrows_the_original() {
        let (kept, removed) = strip_unsupported_lines("abc", &[]);
        assert_eq!(removed, 0);
        assert_eq!(kept, "abc");
    }

    #[test]
    fn verified_sources_follow_first_appearance() {
        let context = CitationContext::new(vec![passage(0, 90, "A"), passage(1, 80, "B")]);
        let script = Script::new(
            vec![Ok("A est vrai [c2]. B est vrai [c1].".to_string())],
            vec![VerificationReport::from_claims(vec![
                supported("A est vrai.", "c2"),
                supported("B est vrai.", "c1"),
            ])],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        let ids: Vec<&str> = run
            .outcome
            .sources()
            .iter()
            .map(|source| source.citation_id.as_str())
            .collect();
        assert_eq!(ids, vec!["c2", "c1"]);
        assert_eq!(run.outcome.cited_document_ids(), vec![doc(2), doc(1)]);
    }

    #[test]
    fn trace_captures_outcome_gate_and_citations() {
        let context = CitationContext::new(vec![passage(0, 90, "A"), passage(1, 80, "B")]);
        let script = Script::new(
            vec![Ok("A est vrai [c2].".to_string())],
            vec![VerificationReport::from_claims(vec![supported(
                "A est vrai.",
                "c2",
            )])],
        );
        let run = block_on(ground_answer(
            &context,
            "q",
            script.generator(),
            script.verifier(),
        ));
        let trace = AnswerTrace::from_run("q", &run, Some(0.87));
        assert_eq!(trace.outcome, "grounded");
        assert_eq!(trace.gate.as_deref(), Some("grounded"));
        assert_eq!(trace.cited_chunk_ids, vec![doc(2)]);
        assert_eq!(trace.top_score, Some(0.87));
        let params = trace.sql_params();
        assert_eq!(params.0, "q");
        assert_eq!(params.1, "grounded");
        assert_eq!(params.3.len(), 1);
    }

    #[test]
    fn trace_for_a_pre_generation_abstain_uses_the_gate_slug() {
        let trace = AnswerTrace::abstained_before_generation(
            "q",
            "",
            AbstainReason::NoPassages,
            Some(0.1),
            12,
        );
        assert_eq!(trace.outcome, "abstained");
        assert_eq!(trace.gate.as_deref(), Some("no_passages"));
        assert!(trace.cited_chunk_ids.is_empty());
        assert_eq!(trace.latency_ms, 12);
    }

    #[test]
    fn abstain_reason_slugs_are_stable() {
        assert_eq!(AbstainReason::NoPassages.slug(), "no_passages");
        assert_eq!(AbstainReason::GeneratorFailed.slug(), "generator_failed");
        assert_eq!(AbstainReason::EmptyAnswer.slug(), "empty_answer");
        assert_eq!(
            AbstainReason::VerificationFailed.slug(),
            "verification_failed"
        );
        assert_eq!(
            AbstainReason::VerifierUnavailable.slug(),
            "verifier_unavailable"
        );
    }
}
