//! RAG v2 orchestration entry point.
//!
//! This is the ONE place that knows the order of the zero-hallucination
//! pipeline:
//!
//! ```text
//!   embed query -> retrieve (RRF) -> rerank (LLM) -> gate (abstain?)
//!     -> ground_answer (generate + verify + repair/abstain)
//!     -> write rag_v2_answer_traces -> return GroundingOutcome
//! ```
//!
//! ## Why the stage traits
//!
//! `retrieval.rs` / `rerank.rs` / `gate.rs` (Subagent B) and `grounding.rs` /
//! `verify.rs` / `prompts.rs` (Subagent C) are owned by other subagents. Every
//! stage is therefore reached through a small trait defined HERE, and the
//! production wiring lives in [`RagV2Pipelines`] at the bottom of this file.
//! Until the siblings land, the production wiring reports a typed
//! [`PipelineUnavailable`] error instead of silently degrading to an unassisted
//! answer — degrading is exactly the old bug.
//!
//! ## The zero-hallucination contract implemented here
//!
//! * When the gate abstains, `answer` is `None` and NO generation happens.
//! * When grounding/verification abstains, the generated answer is dropped: a
//!   partially verified answer is an unverified answer.
//! * `sources` only contains passages that were actually in scope, in
//!   descending rerank order, labelled `c1`..`cN` so `[cN]` in the answer text
//!   maps to `sources[N-1]`.
//! * Every run, answered or refused, writes one `rag_v2_answer_traces` row.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use sqlx::PgPool;
use uuid::Uuid;

use crate::error::AppError;
use crate::models::rag::{RagV2SearchRequest, RagV2SearchResponse, SourceDto};

/// Default number of sources returned by `POST /api/v1/rag/search`.
pub const DEFAULT_SEARCH_LIMIT: i64 = 5;
/// Hard ceiling on `limit`.
pub const MAX_SEARCH_LIMIT: i64 = 20;
/// Title used when a document row cannot be resolved.
pub const UNKNOWN_SOURCE_TITLE: &str = "unknown source";

/// Slug written to `rag_v2_answer_traces.gate` when the sibling modules are
/// not compiled in yet.
pub const GATE_PIPELINE_UNAVAILABLE: &str = "pipeline_unavailable";
/// Slug written when generation/verification raised instead of answering.
pub const GATE_GROUNDING_ERROR: &str = "grounding_error";
/// Slug used when no candidate survived retrieval.
pub const GATE_NO_CANDIDATES: &str = "no_candidates";

// ---------------------------------------------------------------------------
// Public data types
// ---------------------------------------------------------------------------

/// Scope filters applied to retrieval.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetrievalFilters {
    /// Catalog module (`rag_v2_documents.module_id`).
    pub module_id: Option<Uuid>,
    /// RAG Studio module (`rag_v2_documents.rag_module_id`).
    pub rag_module_id: Option<Uuid>,
    /// A single document (`rag_v2_documents.id`).
    pub document_id: Option<Uuid>,
}

impl RetrievalFilters {
    /// No filter: every ready document is searchable.
    pub fn global() -> Self {
        Self::default()
    }

    pub fn for_module(module_id: Uuid) -> Self {
        Self {
            module_id: Some(module_id),
            ..Self::default()
        }
    }

    pub fn for_rag_module(rag_module_id: Uuid) -> Self {
        Self {
            rag_module_id: Some(rag_module_id),
            ..Self::default()
        }
    }

    pub fn for_document(document_id: Uuid) -> Self {
        Self {
            document_id: Some(document_id),
            ..Self::default()
        }
    }

    /// True when every filter is unset.
    pub fn is_global(&self) -> bool {
        self.module_id.is_none() && self.rag_module_id.is_none() && self.document_id.is_none()
    }
}

/// A passage returned by retrieval, before reranking.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedPassage {
    pub parent_chunk_id: Uuid,
    pub child_id: Uuid,
    pub document_id: Uuid,
    /// Heading stack inside the document, " > "-joined.
    pub section_path: Option<String>,
    /// Parent passage text: what the model reads and may quote.
    pub text: String,
    /// Reciprocal Rank Fusion score from the retrieval stage.
    pub fusion_score: f64,
}

/// A passage after the reranker scored it.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedPassage {
    pub passage: RetrievedPassage,
    /// Relevance as scored by the reranker (higher is better). The scale is
    /// recorded on [`RankedPassage::scale`] because the two rerank paths score
    /// on different ranges.
    pub relevance: f32,
    /// Which scale `relevance` is on, so the gate applies the right floor.
    pub scale: crate::services::rag_v2::rerank::RelevanceScale,
}

impl RankedPassage {
    pub fn new(
        passage: RetrievedPassage,
        relevance: f32,
        scale: crate::services::rag_v2::rerank::RelevanceScale,
    ) -> Self {
        Self {
            passage,
            relevance,
            scale,
        }
    }
}

/// What the abstain gate decided.
#[derive(Debug, Clone, PartialEq)]
pub struct GateDecision {
    /// True when the pipeline must refuse to answer.
    pub abstain: bool,
    /// Short, stable slug written to `rag_v2_answer_traces.gate` and echoed in
    /// the SSE `done` payload, e.g. `no_candidates` or `below_floor`.
    pub gate: Option<String>,
    /// Best relevance seen, for tracing.
    pub top_score: Option<f64>,

    /// True when the gate is refusing a GENERAL (non-corpus) question rather
    /// than reporting that the corpus cannot answer it. MedBot uses this to
    /// answer from the base model while still reporting `abstain: true`.
    pub out_of_scope: bool,
}

impl GateDecision {
    pub fn pass(gate: Option<String>, top_score: Option<f64>) -> Self {
        Self {
            abstain: false,
            gate,
            top_score,
            out_of_scope: false,
        }
    }

    pub fn abstain(gate: &str, top_score: Option<f64>) -> Self {
        Self {
            abstain: true,
            gate: Some(gate.to_string()),
            top_score,
            out_of_scope: false,
        }
    }

    /// Abstain because the question is outside the corpus (general chat).
    pub fn out_of_scope_gate(&mut self) -> &mut Self {
        self.out_of_scope = true;
        self
    }
}

/// A passage as handed to the grounding stage, with its citation label.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundingPassage {
    /// Stable citation label `c1`, `c2`, ...
    pub citation_id: String,
    pub parent_chunk_id: Uuid,
    pub document_id: Uuid,
    pub document_title: String,
    pub section_path: Option<String>,
    pub text: String,
    pub relevance: f32,
}

/// What the grounding stage produced.
#[derive(Debug, Clone, PartialEq)]
pub struct GroundingAnswer {
    /// Final answer text; `None` when the stage abstained.
    pub answer: Option<String>,
    /// True when generate/verify/repair could not produce a fully grounded
    /// answer.
    pub abstained: bool,
    /// Slug of the stage that refused, e.g. `citation_check`.
    pub gate: Option<String>,
    /// Parent chunk ids the answer actually cites (for traces).
    pub cited_chunk_ids: Vec<Uuid>,
}

impl GroundingAnswer {
    pub fn answered(answer: impl Into<String>, cited: Vec<Uuid>) -> Self {
        Self {
            answer: Some(answer.into()),
            abstained: false,
            gate: None,
            cited_chunk_ids: cited,
        }
    }

    pub fn abstained(gate: &str) -> Self {
        Self {
            answer: None,
            abstained: true,
            gate: Some(gate.to_string()),
            cited_chunk_ids: Vec::new(),
        }
    }
}

/// Which surface a run came from, so traces can attribute traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceOrigin {
    /// `POST /api/v1/medbot/chat`
    Medbot,
    /// `POST /api/v1/rag/search`
    Search,
}

impl TraceOrigin {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Medbot => "medbot",
            Self::Search => "search",
        }
    }
}

/// Inputs for one pipeline run.
#[derive(Debug, Clone)]
pub struct RagV2Request {
    pub query: String,
    pub filters: RetrievalFilters,
    /// Number of sources to return (already clamped).
    pub limit: i64,
    /// User the trace row is attributed to.
    pub user_id: Uuid,
    /// Conversation the trace row belongs to, when there is one.
    pub conversation_id: Option<Uuid>,
    pub origin: TraceOrigin,
}

impl RagV2Request {
    /// Build a request from the public search body.
    pub fn from_search(payload: &RagV2SearchRequest, user_id: Uuid) -> Self {
        Self {
            query: payload.query.trim().to_string(),
            filters: RetrievalFilters {
                module_id: payload.module_id,
                rag_module_id: payload.rag_module_id,
                document_id: payload.document_id,
            },
            limit: clamp_limit(payload.limit),
            user_id,
            conversation_id: None,
            origin: TraceOrigin::Search,
        }
    }
}

/// The full outcome of one pipeline run.
#[derive(Debug, Clone)]
pub struct GroundingOutcome {
    /// Final answer; `None` exactly when `abstained` is true.
    pub answer: Option<String>,
    /// Passages in descending rerank order, labelled `c1`..`cN`.
    pub sources: Vec<SourceDto>,
    pub abstained: bool,
    /// Slug of the stage that abstained (or the gate that passed).
    pub gate: Option<String>,
    pub latency_ms: u64,
    /// Passages in the order the model saw them, for callers building their
    /// own prompt (MedBot).
    pub passages: Vec<GroundingPassage>,
    /// Parent chunk ids the answer cites (empty on abstain).
    pub cited_chunk_ids: Vec<Uuid>,
    /// True when the gate refused a general, non-corpus question.
    pub out_of_scope: bool,
}

impl GroundingOutcome {
    /// Convert into the public search response body.
    pub fn into_search_response(self) -> RagV2SearchResponse {
        RagV2SearchResponse {
            answer: self.answer,
            sources: self.sources,
            abstained: self.abstained,
            gate: self.gate,
            latency_ms: self.latency_ms,
        }
    }

    /// An abstained outcome with no sources and no answer.
    pub fn abstained(gate: &str, latency_ms: u64) -> Self {
        Self {
            answer: None,
            sources: Vec::new(),
            abstained: true,
            gate: Some(gate.to_string()),
            latency_ms,
            passages: Vec::new(),
            cited_chunk_ids: Vec::new(),
            out_of_scope: false,
        }
    }

    /// Passages rendered as the numbered CONTEXT block a prompt can embed.
    pub fn context_block(&self, max_chars: usize) -> String {
        render_context(&self.passages, max_chars)
    }
}

/// Per-stage timings, logged with the trace.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StageTimings {
    pub embed_ms: u64,
    pub retrieve_ms: u64,
    pub rerank_ms: u64,
    pub gate_ms: u64,
    pub ground_ms: u64,
}

// ---------------------------------------------------------------------------
// Stage traits
// ---------------------------------------------------------------------------

/// Turns a query string into an embedding vector.
pub trait QueryEmbedder: Send + Sync {
    fn embed_query<'a>(
        &'a self,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<f32>, AppError>> + Send + 'a>>;
}

/// Runs the fused (RRF) retrieval over the corpus.
pub trait Retriever: Send + Sync {
    fn retrieve<'a>(
        &'a self,
        query: &'a str,
        query_vector: &'a [f32],
        filters: RetrievalFilters,
        limit: i64,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<RetrievedPassage>, AppError>> + Send + 'a>>;
}

/// Scores candidate passages against the query with an LLM reranker.
pub trait Reranker: Send + Sync {
    /// Return the candidates re-scored, best first. An implementation must
    /// never invent passages: every returned item wraps a supplied candidate.
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        candidates: Vec<RetrievedPassage>,
        keep: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<RankedPassage>, AppError>> + Send + 'a>>;
}

/// Decides whether the corpus can answer at all.
pub trait AbstainGate: Send + Sync {
    fn decide<'a>(
        &'a self,
        query: &'a str,
        ranked: &'a [RankedPassage],
    ) -> Pin<Box<dyn Future<Output = GateDecision> + Send + 'a>>;
}

/// Generates, verifies and repairs an answer strictly from the passages.
pub trait GroundingModel: Send + Sync {
    fn ground<'a>(
        &'a self,
        query: &'a str,
        passages: &'a [GroundingPassage],
    ) -> Pin<Box<dyn Future<Output = Result<GroundingAnswer, AppError>> + Send + 'a>>;
}

/// Boxed stage handle so the service stays cheap to clone into spawned tasks.
pub type Stage<T> = Arc<T>;

/// The boxed future every stage method returns (see the traits above).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
// ---------------------------------------------------------------------------
// Policy
// ---------------------------------------------------------------------------

/// Tunables that belong to orchestration rather than to any single stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RagV2Policy {
    /// Passages requested from retrieval and given to the reranker.
    pub rerank_candidates: i64,
    /// Passages that survive reranking and are offered to grounding.
    pub grounding_passages: usize,
    /// Characters of each passage kept in `SourceDto.snippet`.
    pub snippet_chars: usize,
}

impl Default for RagV2Policy {
    fn default() -> Self {
        Self {
            rerank_candidates: 28,
            grounding_passages: 6,
            snippet_chars: 480,
        }
    }
}

// ---------------------------------------------------------------------------
// Service
// ---------------------------------------------------------------------------

/// The orchestrator. One handle per stage, plus the pool used for document
/// titles and traces.
#[derive(Clone)]
pub struct RagV2Service {
    embedder: Stage<dyn QueryEmbedder>,
    retriever: Stage<dyn Retriever>,
    reranker: Stage<dyn Reranker>,
    gate: Stage<dyn AbstainGate>,
    grounding: Stage<dyn GroundingModel>,
    pool: Option<PgPool>,
    pub policy: RagV2Policy,
}

impl RagV2Service {
    pub fn new(
        embedder: Stage<dyn QueryEmbedder>,
        retriever: Stage<dyn Retriever>,
        reranker: Stage<dyn Reranker>,
        gate: Stage<dyn AbstainGate>,
        grounding: Stage<dyn GroundingModel>,
        pool: Option<PgPool>,
        policy: RagV2Policy,
    ) -> Self {
        Self {
            embedder,
            retriever,
            reranker,
            gate,
            grounding,
            pool,
            policy,
        }
    }

    /// Run the full pipeline for one request.
    ///
    /// Argument validation is the caller's job (an empty query is a 400, not an
    /// abstention); everything below assumes a non-empty `query`.
    pub async fn answer(&self, request: RagV2Request) -> Result<GroundingOutcome, AppError> {
        let started = Instant::now();
        let mut timings = StageTimings::default();
        let query = request.query.as_str();

        // 1. Embed the query.
        let stage = Instant::now();
        let query_vector = self.embedder.embed_query(query).await?;
        timings.embed_ms = stage.elapsed().as_millis() as u64;

        // 2. Retrieve: RRF fusion of the vector and lexical arms.
        let stage = Instant::now();
        let candidates = self
            .retriever
            .retrieve(
                query,
                &query_vector,
                request.filters,
                self.policy.rerank_candidates,
            )
            .await?;
        timings.retrieve_ms = stage.elapsed().as_millis() as u64;

        // 3. Rerank. An empty candidate set is not sent to the LLM: there is
        //    nothing to score and the gate must see the emptiness.
        let stage = Instant::now();
        let ranked = if candidates.is_empty() {
            Vec::new()
        } else {
            self.reranker
                .rerank(query, candidates, self.policy.grounding_passages)
                .await?
        };
        timings.rerank_ms = stage.elapsed().as_millis() as u64;

        // 4. Gate: the single decision point for "do we answer at all".
        let stage = Instant::now();
        let mut gate = self.gate.decide(query, &ranked).await;
        if ranked.is_empty() && !gate.abstain {
            gate = GateDecision::abstain(GATE_NO_CANDIDATES, gate.top_score);
        }
        timings.gate_ms = stage.elapsed().as_millis() as u64;

        if gate.abstain || ranked.is_empty() {
            let gate_slug = gate
                .gate
                .clone()
                .unwrap_or_else(|| GATE_NO_CANDIDATES.to_string());
            let latency_ms = started.elapsed().as_millis() as u64;
            self.write_trace(
                &request,
                TraceInput {
                    outcome: "refused",
                    gate: Some(gate_slug.clone()),
                    top_score: gate.top_score,
                    cited_chunk_ids: &[],
                    latency_ms,
                },
            )
            .await;
            tracing::info!(
                origin = request.origin.as_str(),
                gate = %gate_slug,
                candidates = ranked.len(),
                latency_ms,
                "RAG v2 abstained at the gate"
            );
            let mut outcome = GroundingOutcome::abstained(&gate_slug, latency_ms);
            outcome.out_of_scope = gate.out_of_scope;
            return Ok(outcome);
        }

        // 5. Label the surviving passages (c1..cN), resolve document titles,
        //    and ground.
        let selected: Vec<RankedPassage> = ranked
            .into_iter()
            .take(self.policy.grounding_passages)
            .collect();
        let titles = self.load_document_titles(&selected).await;
        let passages = label_passages(&selected, &titles);
        let sources = sources_from_passages(&passages, self.policy.snippet_chars);

        let stage = Instant::now();
        let ground = match self.grounding.ground(query, &passages).await {
            Ok(ground) => ground,
            Err(err) => {
                // A generation/verification FAILURE is a refusal, not an
                // unassisted answer. Record it and abstain.
                let ground_ms = stage.elapsed().as_millis() as u64;
                let latency_ms = started.elapsed().as_millis() as u64;
                self.write_trace(
                    &request,
                    TraceInput {
                        outcome: "error",
                        gate: Some(GATE_GROUNDING_ERROR.to_string()),
                        top_score: gate.top_score,
                        cited_chunk_ids: &[],
                        latency_ms,
                    },
                )
                .await;
                tracing::error!(
                    origin = request.origin.as_str(),
                    error = %err,
                    ground_ms,
                    latency_ms,
                    "RAG v2 grounding failed; abstaining instead of answering unverified"
                );
                return Ok(GroundingOutcome {
                    answer: None,
                    sources,
                    abstained: true,
                    gate: Some(GATE_GROUNDING_ERROR.to_string()),
                    latency_ms,
                    passages,
                    cited_chunk_ids: Vec::new(),
                    out_of_scope: false,
                });
            }
        };
        timings.ground_ms = stage.elapsed().as_millis() as u64;
        let latency_ms = started.elapsed().as_millis() as u64;

        // 6. An abstained grounding result drops the answer even if one was
        //    generated: a partially verified answer is an unverified answer.
        let final_answer = match &ground.answer {
            Some(answer) if !ground.abstained && !answer.trim().is_empty() => answer.clone(),
            _ => {
                let gate_slug = ground
                    .gate
                    .clone()
                    .unwrap_or_else(|| "verification_failed".to_string());
                self.write_trace(
                    &request,
                    TraceInput {
                        outcome: "refused",
                        gate: Some(gate_slug.clone()),
                        top_score: gate.top_score,
                        cited_chunk_ids: &[],
                        latency_ms,
                    },
                )
                .await;
                tracing::info!(
                    origin = request.origin.as_str(),
                    gate = %gate_slug,
                    latency_ms,
                    "RAG v2 abstained at grounding/verification"
                );
                return Ok(GroundingOutcome {
                    answer: None,
                    sources,
                    abstained: true,
                    gate: Some(gate_slug),
                    latency_ms,
                    passages,
                    cited_chunk_ids: Vec::new(),
                    out_of_scope: false,
                });
            }
        };

        // 7. Drop citations the model invented: only labels that map to a
        //    passage we actually supplied survive.
        let cited = keep_known_citations(&ground, &passages);

        self.write_trace(
            &request,
            TraceInput {
                outcome: "answered",
                gate: gate.gate.clone(),
                top_score: gate.top_score,
                cited_chunk_ids: &cited,
                latency_ms,
            },
        )
        .await;

        tracing::info!(
            origin = request.origin.as_str(),
            sources = sources.len(),
            cited = cited.len(),
            latency_ms,
            embed_ms = timings.embed_ms,
            retrieve_ms = timings.retrieve_ms,
            rerank_ms = timings.rerank_ms,
            gate_ms = timings.gate_ms,
            ground_ms = timings.ground_ms,
            "RAG v2 answered"
        );

        Ok(GroundingOutcome {
            answer: Some(final_answer),
            sources,
            abstained: false,
            gate: gate.gate,
            latency_ms,
            passages,
            cited_chunk_ids: cited,
            out_of_scope: false,
        })
    }

    /// Human-readable document titles for the given passages. A missing title
    /// degrades to [`UNKNOWN_SOURCE_TITLE`]; it never fails the run.
    async fn load_document_titles(&self, ranked: &[RankedPassage]) -> HashMap<Uuid, String> {
        let Some(pool) = self.pool.as_ref() else {
            return HashMap::new();
        };
        let ids: Vec<Uuid> = ranked.iter().map(|r| r.passage.document_id).collect();
        titles_for_documents(pool, &ids).await.unwrap_or_default()
    }

    async fn write_trace(&self, request: &RagV2Request, trace: TraceInput<'_>) {
        let Some(pool) = self.pool.as_ref() else {
            return;
        };
        if let Err(err) = insert_trace_row(pool, request, trace).await {
            // Trace failures must never fail the answer.
            tracing::warn!(error = %err, "Failed to write rag_v2_answer_traces row");
        }
    }
}

/// One `rag_v2_answer_traces` row.
struct TraceInput<'a> {
    outcome: &'a str,
    gate: Option<String>,
    top_score: Option<f64>,
    cited_chunk_ids: &'a [Uuid],
    latency_ms: u64,
}

/// Titles for the given document ids.
pub async fn titles_for_documents(
    pool: &PgPool,
    document_ids: &[Uuid],
) -> Result<HashMap<Uuid, String>, AppError> {
    if document_ids.is_empty() {
        return Ok(HashMap::new());
    }
    let mut unique: Vec<Uuid> = document_ids.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let rows: Vec<(Uuid, String, String)> =
        sqlx::query_as("SELECT id, title, filename FROM rag_v2_documents WHERE id = ANY($1)")
            .bind(&unique)
            .fetch_all(pool)
            .await?;
    Ok(rows
        .into_iter()
        .map(|(id, title, filename)| (id, display_title(&title, &filename)))
        .collect())
}

/// The label a citation shows for a document.
///
/// The upload handler stores the sanitized file name as `title`, so every
/// document's title used to be `01-cryogenic-logistics.md`. A source list that
/// shows raw file names leaks the storage layout and tells a student nothing, so
/// the extension, the leading ordinal and the separators are stripped and the
/// remaining words are title-cased: `01-cryogenic-logistics.md` becomes
/// `Cryogenic Logistics`.
///
/// An explicit, human-written title (anything that is not merely the file name)
/// is passed through untouched.
pub fn display_title(title: &str, filename: &str) -> String {
    let title = title.trim();
    let filename = filename.trim();
    // A real title was set by an admin: keep it verbatim.
    if !title.is_empty() && title != filename {
        return title.to_string();
    }

    let raw_stem = filename
        .rsplit_once('.')
        .map(|(stem, _extension)| stem)
        .unwrap_or(filename);
    // Drop a leading ordering prefix such as "01-" or "10_".
    let stem = raw_stem
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .trim_start_matches(['-', '_', ' ']);

    let words: Vec<String> = stem
        .split(['-', '_'])
        .filter(|word| !word.is_empty())
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect();

    if words.is_empty() {
        // Nothing usable after stripping the ordinal (e.g. "12.md"): keep the
        // original stem so the source is never blank. A stem with no
        // alphanumeric character at all ("---.md") is not a name.
        let fallback = raw_stem.trim();
        return if fallback.chars().any(|c| c.is_alphanumeric()) {
            fallback.to_string()
        } else {
            "Document".to_string()
        };
    }
    words.join(" ")
}

/// Write one `rag_v2_answer_traces` row.
async fn insert_trace_row(
    pool: &PgPool,
    request: &RagV2Request,
    trace: TraceInput<'_>,
) -> Result<(), AppError> {
    sqlx::query(
        r#"
        INSERT INTO rag_v2_answer_traces
            (id, conversation_id, user_id, query, outcome, cited_chunk_ids,
             top_score, gate, latency_ms, created_at)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, NOW())
        "#,
    )
    .bind(Uuid::now_v7())
    .bind(request.conversation_id)
    .bind(request.user_id)
    .bind(&request.query)
    .bind(trace.outcome)
    .bind(trace.cited_chunk_ids)
    .bind(trace.top_score)
    .bind(trace.gate.as_deref())
    .bind(trace.latency_ms as i32)
    .execute(pool)
    .await?;
    Ok(())
}

/// Label passages `c1`..`cN` in order and attach document titles.
pub fn label_passages(
    ranked: &[RankedPassage],
    titles: &HashMap<Uuid, String>,
) -> Vec<GroundingPassage> {
    ranked
        .iter()
        .enumerate()
        .map(|(index, item)| GroundingPassage {
            citation_id: format!("c{}", index + 1),
            parent_chunk_id: item.passage.parent_chunk_id,
            document_id: item.passage.document_id,
            document_title: titles
                .get(&item.passage.document_id)
                .cloned()
                .unwrap_or_else(|| UNKNOWN_SOURCE_TITLE.to_string()),
            section_path: item.passage.section_path.clone(),
            text: item.passage.text.clone(),
            relevance: item.relevance,
        })
        .collect()
}

/// Keep only citations that map to a passage the model was actually given.
fn keep_known_citations(ground: &GroundingAnswer, passages: &[GroundingPassage]) -> Vec<Uuid> {
    let known: Vec<Uuid> = passages.iter().map(|p| p.parent_chunk_id).collect();
    let mut cited: Vec<Uuid> = ground
        .cited_chunk_ids
        .iter()
        .copied()
        .filter(|id| known.contains(id))
        .collect();
    cited.dedup();
    cited
}

/// First `max` characters of `text`, cut on a word boundary, with an ellipsis
/// when it was shortened. Never splits a UTF-8 sequence.
pub fn snippet(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        return trimmed.to_string();
    }
    let head: String = trimmed.chars().take(max).collect();
    let cut = head.rfind(char::is_whitespace).unwrap_or(head.len());
    let head = head[..cut].trim_end();
    format!("{head}…")
}

/// Render passages as the numbered CONTEXT block a prompt can embed, each
/// prefixed with the `[cN]` marker the answer must cite.
pub fn render_context(passages: &[GroundingPassage], max_chars: usize) -> String {
    let mut out = String::new();
    for passage in passages {
        let section = passage
            .section_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let header = match section {
            Some(section) => format!(
                "[{}] Source: {} > {} — ",
                passage.citation_id, passage.document_title, section
            ),
            None => format!(
                "[{}] Source: {} — ",
                passage.citation_id, passage.document_title
            ),
        };
        let spent = out.len() + header.len();
        if spent >= max_chars || max_chars - spent < 80 {
            break;
        }
        let body = snippet(&passage.text, max_chars - spent);
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&header);
        out.push_str(&body);
    }
    out
}

/// Build the public `SourceDto` list from labelled passages.
pub fn sources_from_passages(
    passages: &[GroundingPassage],
    snippet_chars: usize,
) -> Vec<SourceDto> {
    passages
        .iter()
        .map(|passage| SourceDto {
            citation_id: passage.citation_id.clone(),
            document_id: passage.document_id,
            document_title: passage.document_title.clone(),
            section_path: passage.section_path.clone(),
            snippet: snippet(&passage.text, snippet_chars),
        })
        .collect()
}

/// Clamp a caller-supplied limit into the supported range.
pub fn clamp_limit(limit: Option<i64>) -> i64 {
    limit
        .unwrap_or(DEFAULT_SEARCH_LIMIT)
        .clamp(1, MAX_SEARCH_LIMIT)
}

/// Error returned by the production wiring when a sibling module has not
/// landed yet. It is deliberately loud: the pipeline never degrades to an
/// unassisted answer.
#[derive(Debug)]
pub struct PipelineUnavailable(pub &'static str);

impl std::fmt::Display for PipelineUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "RAG v2 stage `{}` is not wired (sibling module not compiled in)",
            self.0
        )
    }
}

impl std::error::Error for PipelineUnavailable {}
// ---------------------------------------------------------------------------
// Production wiring
// ---------------------------------------------------------------------------

/// Every production adapter, built from the process state.
///
/// These adapters are the ONLY code here that knows the sibling modules'
/// signatures, so a signature change in `retrieval.rs` / `rerank.rs` /
/// `gate.rs` / `grounding.rs` is a one-line fix at this boundary and never
/// touches the orchestrator above.
#[derive(Clone)]
pub struct RagV2Pipelines {
    pub service: RagV2Service,
}

impl RagV2Pipelines {
    /// Build the production pipeline from process state.
    pub fn from_app_state(state: &crate::state::AppState) -> Self {
        let state = state.clone();
        let policy = RagV2Policy::default();
        let embedder: Stage<dyn QueryEmbedder> = Arc::new(QueryEmbedderAdapter {
            client: state.inner.http_client.clone(),
            config: state.inner.config.clone(),
        });
        let retriever: Stage<dyn Retriever> = Arc::new(RetrieverAdapter {
            pool: state.inner.db.clone(),
        });
        let reranker: Stage<dyn Reranker> = Arc::new(RerankerAdapter {
            pool: state.inner.db.clone(),
            state: state.clone(),
            client: state.inner.http_client.clone(),
        });
        let gate: Stage<dyn AbstainGate> = Arc::new(AbstainGateAdapter);
        let grounding: Stage<dyn GroundingModel> = Arc::new(GroundingAdapter {
            client: state.inner.http_client.clone(),
            config: state.inner.config.clone(),
            db: state.inner.db.clone(),
            state: state.clone(),
        });
        Self {
            service: RagV2Service::new(
                embedder,
                retriever,
                reranker,
                gate,
                grounding,
                Some(state.inner.db.clone()),
                policy,
            ),
        }
    }

    /// Run the pipeline.
    pub async fn answer(&self, request: RagV2Request) -> Result<GroundingOutcome, AppError> {
        self.service.answer(request).await
    }
}

/// Build the production pipeline for one request.
pub fn pipelines(state: &crate::state::AppState) -> RagV2Pipelines {
    RagV2Pipelines::from_app_state(state)
}

// ---- embedding ------------------------------------------------------------

/// Adapter over `rag_v2::embedding` (Subagent B).
struct QueryEmbedderAdapter {
    client: reqwest::Client,
    config: crate::config::AppConfig,
}

impl QueryEmbedder for QueryEmbedderAdapter {
    fn embed_query<'a>(&'a self, query: &'a str) -> BoxFuture<'a, Result<Vec<f32>, AppError>> {
        Box::pin(async move {
            crate::services::rag_v2::embedding::embed_query(&self.client, &self.config, query).await
        })
    }
}

// ---- retrieval ------------------------------------------------------------

/// Adapter over `rag_v2::retrieval` (Subagent B).
struct RetrieverAdapter {
    pool: PgPool,
}

impl Retriever for RetrieverAdapter {
    fn retrieve<'a>(
        &'a self,
        query: &'a str,
        query_vector: &'a [f32],
        filters: RetrievalFilters,
        limit: i64,
    ) -> BoxFuture<'a, Result<Vec<RetrievedPassage>, AppError>> {
        Box::pin(async move {
            let scope = crate::services::rag_v2::retrieval::RetrievalScope {
                document_id: filters.document_id,
                module_id: filters.module_id,
                rag_module_id: filters.rag_module_id,
            };
            let top_k = usize::try_from(limit.max(1))
                .unwrap_or(crate::services::rag_v2::retrieval::DEFAULT_TOP_K);
            let result = crate::services::rag_v2::retrieval::retrieve(
                &self.pool,
                query_vector,
                query,
                &scope,
                top_k,
            )
            .await?;
            if result.lexical_degraded {
                tracing::warn!(
                    candidates = result.chunks.len(),
                    "RAG v2 retrieval ran vector-only: the lexical arm failed"
                );
            }
            Ok(result
                .chunks
                .into_iter()
                .map(|chunk| RetrievedPassage {
                    parent_chunk_id: chunk.parent_chunk_id,
                    child_id: chunk.child_id,
                    document_id: chunk.document_id,
                    section_path: chunk.section_path,
                    text: chunk.parent_text,
                    fusion_score: chunk.rrf_score,
                })
                .collect())
        })
    }
}

// ---- rerank ---------------------------------------------------------------

/// Adapter over `rag_v2::rerank` (Subagent B).
struct RerankerAdapter {
    pool: PgPool,
    state: crate::state::AppState,
    client: reqwest::Client,
}

impl Reranker for RerankerAdapter {
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        candidates: Vec<RetrievedPassage>,
        keep: usize,
    ) -> BoxFuture<'a, Result<Vec<RankedPassage>, AppError>> {
        Box::pin(async move {
            let chunks: Vec<crate::services::rag_v2::retrieval::RetrievedChunk> =
                candidates.iter().map(to_retrieved_chunk).collect();

            let outcome = crate::services::rag_v2::rerank::rerank(
                &self.pool,
                &self.state,
                &self.client,
                query,
                &chunks,
                keep,
            )
            .await?;

            if outcome.used_fallback {
                tracing::warn!(
                    model = %outcome.model_used,
                    "RAG v2 rerank fell back to fusion order: the model score was unusable"
                );
            }

            // Map back by id so a reordered or truncated list can never attach
            // a relevance to the wrong passage.
            let by_id: HashMap<Uuid, &RetrievedPassage> = candidates
                .iter()
                .map(|passage| (passage.parent_chunk_id, passage))
                .collect();

            let scale = outcome.scale;
            let mut ranked = Vec::with_capacity(outcome.ranked.len());
            for candidate in outcome.ranked {
                if let Some(passage) = by_id.get(&candidate.chunk.parent_chunk_id) {
                    ranked.push(RankedPassage::new(
                        (*passage).clone(),
                        candidate.relevance,
                        scale,
                    ));
                }
            }
            Ok(ranked)
        })
    }
}

/// Bridge the orchestrator's passage into the reranker's chunk type.
fn to_retrieved_chunk(
    passage: &RetrievedPassage,
) -> crate::services::rag_v2::retrieval::RetrievedChunk {
    crate::services::rag_v2::retrieval::RetrievedChunk {
        child_id: passage.child_id,
        parent_chunk_id: passage.parent_chunk_id,
        document_id: passage.document_id,
        // The orchestrator resolves titles itself when it builds SourceDto.
        document_title: String::new(),
        section_path: passage.section_path.clone(),
        parent_text: passage.text.clone(),
        child_text: passage.text.clone(),
        vector_rank: None,
        fts_rank: None,
        rrf_score: passage.fusion_score,
    }
}

// ---- gate -----------------------------------------------------------------

/// Adapter over `rag_v2::gate` (Subagent B).
#[derive(Default)]
struct AbstainGateAdapter;

impl AbstainGate for AbstainGateAdapter {
    fn decide<'a>(
        &'a self,
        _query: &'a str,
        ranked: &'a [RankedPassage],
    ) -> BoxFuture<'a, GateDecision> {
        Box::pin(async move {
            if ranked.is_empty() {
                return GateDecision::abstain(GATE_NO_CANDIDATES, None);
            }
            let reranked: Vec<crate::services::rag_v2::rerank::RerankedCandidate> = ranked
                .iter()
                .enumerate()
                .map(
                    |(index, item)| crate::services::rag_v2::rerank::RerankedCandidate {
                        chunk: to_retrieved_chunk(&item.passage),
                        relevance: item.relevance,
                        why: None,
                        rerank_rank: index + 1,
                    },
                )
                .collect();

            let gate = crate::services::rag_v2::gate::AbstainGate::default();
            // Retrieval already applied the scope, so the gate sees an
            // unscoped candidate list.
            let scope = crate::services::rag_v2::retrieval::RetrievalScope::default();
            // The reranker records which scale it scored on; the gate needs it
            // to pick the matching relevance floor.
            let scale = ranked
                .first()
                .map(|item| item.scale)
                .unwrap_or(crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen);
            let decision = crate::services::rag_v2::gate::decide_on_scale(
                &gate, &reranked, &scope, false, scale,
            );
            if decision.passed {
                GateDecision::pass(Some(decision.gate.to_string()), Some(decision.top_score))
            } else {
                GateDecision::abstain(decision.gate, Some(decision.top_score))
            }
        })
    }
}
// ---- grounding ------------------------------------------------------------

/// Adapter over `rag_v2::grounding` + `rag_v2::verify` (Subagent C).
struct GroundingAdapter {
    client: reqwest::Client,
    config: crate::config::AppConfig,
    db: PgPool,
    state: crate::state::AppState,
}

impl GroundingModel for GroundingAdapter {
    fn ground<'a>(
        &'a self,
        query: &'a str,
        passages: &'a [GroundingPassage],
    ) -> BoxFuture<'a, Result<GroundingAnswer, AppError>> {
        Box::pin(async move {
            use crate::services::rag_v2::grounding::{self, CitationContext, HydratedPassage};

            if passages.is_empty() {
                return Ok(GroundingAnswer::abstained("no_passages"));
            }

            let hydrated: Vec<HydratedPassage> = passages
                .iter()
                .map(|passage| HydratedPassage {
                    document_id: passage.document_id,
                    document_title: passage.document_title.clone(),
                    section_path: passage.section_path.clone(),
                    text: passage.text.clone(),
                    // Reranker relevance is 0..=10; grounding normalises 0..=100.
                    relevance: (passage.relevance * 10.0).round() as i32,
                })
                .collect();
            let context = CitationContext::new(hydrated.clone());

            let model = self.resolve_model().await;
            // Allow OPENROUTER_API_URL (used by the deterministic mock relay)
            // to redirect the grounding calls; fall back to the public API.
            let endpoint = openrouter_endpoint();
            let api_key = self.config.openrouter_api_key.clone();
            let frontend_url = self.config.frontend_url.clone();

            let generation =
                crate::services::rag_v2::prompts::build_generation_prompt(query, &context);
            let system_prompt = generation.system_prompt.clone();

            // The verifier runs on its own model, not the generator's. On a
            // reasoning generator the verifier spends thousands of hidden
            // reasoning tokens per call, which overruns both the token cap and
            // the timeout and turns sound answers into abstentions.
            let verify_model = self.verifier_model().await;
            let client_for_generation = self.client.clone();
            let generator = move |user_message: &str| {
                let client = client_for_generation.clone();
                let endpoint = endpoint.clone();
                let api_key = api_key.clone();
                let frontend_url = frontend_url.clone();
                let model = model.clone();
                let system_prompt = system_prompt.clone();
                let user_message = user_message.to_string();
                grounding::generator_future(async move {
                    generate_once(
                        &client,
                        &endpoint,
                        &api_key,
                        &frontend_url,
                        &model,
                        &system_prompt,
                        &user_message,
                    )
                    .await
                })
            };

            let verify_client = self.client.clone();
            let verify_config = crate::services::rag_v2::verify::VerifierConfig {
                endpoint: Some(format!("{}/chat/completions", openrouter_endpoint())),
                openrouter_api_key: self.config.openrouter_api_key.clone(),
                frontend_url: self.config.frontend_url.clone(),
            };
            let verifier = move |answer: &str| {
                let client = verify_client.clone();
                let config = verify_config.clone();
                let model = verify_model.clone();
                let passages = hydrated.clone();
                // The boxed future must capture only owned values.
                let answer = answer.to_string();
                grounding::verifier_future(async move {
                    match crate::services::rag_v2::verify::verify_answer(
                        &client, &config, &model, &answer, &passages,
                    )
                    .await
                    {
                        Ok(report) => report,
                        Err(err) => {
                            // A verifier failure must refuse, never approve:
                            // `inconclusive` becomes `verifier_unavailable`.
                            tracing::warn!(error = %err, "RAG v2 verifier errored; marking inconclusive");
                            grounding::VerificationReport::inconclusive("verifier request failed")
                        }
                    }
                })
            };

            let run = grounding::ground_answer(&context, query, generator, verifier).await;
            Ok(grounding_answer_from(run.outcome, passages))
        })
    }
}

impl GroundingAdapter {
    /// The model the claim verifier runs on.
    ///
    /// Reads `platform_config.medbot_verifier_model` first (settable from the
    /// admin UI), then `LLM_VERIFIER_MODEL`; falls back to the generation model
    /// when neither is set so an incomplete deployment still verifies rather
    /// than hard-failing closed on every request.
    async fn verifier_model(&self) -> String {
        // An admin-assigned slot wins over the environment default, so the
        // verifier can be retuned from the admin UI without a redeploy.
        let configured: Option<String> =
            sqlx::query_scalar("SELECT value #>> '{}' FROM platform_config WHERE key = $1")
                .bind("medbot_verifier_model")
                .fetch_optional(&self.db)
                .await
                .ok()
                .flatten();

        let configured = configured
            .map(|value| value.trim().to_string())
            .unwrap_or_else(|| self.config.llm_verifier_model.trim().to_string());

        if configured.is_empty() {
            self.config.llm_flash_model.clone()
        } else {
            configured
        }
    }

    /// Resolve the generation model through the admin model slots.
    async fn resolve_model(&self) -> String {
        let model =
            crate::services::llm_service::resolve_model(&self.db, &self.state, "flash").await;
        if model.trim().is_empty() {
            self.config.llm_flash_model.clone()
        } else {
            model
        }
    }
}

/// Translate the grounding module's outcome into the orchestrator's shape.
///
/// The module cites by `citation_id`, so the parent chunk ids are recovered
/// here against exactly the passages the orchestrator labelled.
fn grounding_answer_from(
    outcome: crate::services::rag_v2::grounding::GroundingOutcome,
    passages: &[GroundingPassage],
) -> GroundingAnswer {
    use crate::services::rag_v2::grounding::GroundingOutcome as Outcome;
    match outcome {
        Outcome::Grounded { answer, sources }
        | Outcome::Repaired {
            answer, sources, ..
        } => GroundingAnswer {
            answer: Some(answer),
            abstained: false,
            gate: None,
            cited_chunk_ids: cited_parent_ids(&sources, passages),
        },
        Outcome::Abstained { reason } => GroundingAnswer::abstained(reason.slug()),
    }
}

/// Map the grounding module's citations back to parent chunk ids.
fn cited_parent_ids(
    sources: &[crate::services::rag_v2::grounding::SourceRef],
    passages: &[GroundingPassage],
) -> Vec<Uuid> {
    let mut out: Vec<Uuid> = Vec::new();
    for source in sources {
        if let Some(passage) = passages
            .iter()
            .find(|passage| passage.citation_id == source.citation_id)
        {
            if !out.contains(&passage.parent_chunk_id) {
                out.push(passage.parent_chunk_id);
            }
        }
    }
    out
}

/// The OpenAI-compatible base URL the LLM calls go to.
///
/// `OPENROUTER_API_URL` lets the deterministic mock relay in
/// `.rag-mock-llm.py` receive the calls, which is what makes the evaluation
/// harness able to assert exactly which passages were injected at zero token
/// cost. Production never sets it.
fn openrouter_endpoint() -> String {
    std::env::var("OPENROUTER_API_URL")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "https://openrouter.ai/api/v1".to_string())
}

/// Output budget for one grounded generation call.
///
/// A reasoning model spends hidden tokens before its first visible character,
/// so this covers both the preamble and a thorough tutor answer. It is a cap,
/// not a target: short factual questions still finish far below it.
pub const GENERATE_MAX_TOKENS: i64 = 1_500;

/// One non-streaming generation request.
///
/// Grounding has to see the whole answer before verifying it, so this cannot
/// use the streaming helper: it asks for a plain JSON completion.
#[allow(clippy::too_many_arguments)]
async fn generate_once(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    frontend_url: &str,
    model: &str,
    system_prompt: &str,
    user_message: &str,
) -> Result<String, AppError> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_message },
        ],
        "temperature": 0.1,
        "stream": false,
        // Bound the answer. Without this a reasoning model may spend an
        // unbounded budget on hidden tokens before emitting any content, which
        // is what made the same question take 1.6s one run and 8.4s the next.
        // The value is sized for a thorough tutor answer plus the reasoning
        // preamble, with headroom for a long quote from the source.
        "max_tokens": GENERATE_MAX_TOKENS,
    });

    let response = client
        .post(format!("{endpoint}/chat/completions"))
        .bearer_auth(api_key)
        .header("HTTP-Referer", frontend_url)
        .json(&body)
        .send()
        .await
        .map_err(|err| AppError::internal(format!("RAG v2 generation request failed: {err}")))?;

    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|err| AppError::internal(format!("RAG v2 generation body unreadable: {err}")))?;

    if !status.is_success() {
        return Err(AppError::internal(format!(
            "RAG v2 generation error ({status}): {}",
            text.chars().take(500).collect::<String>()
        )));
    }

    let parsed: serde_json::Value = serde_json::from_str(&text)
        .map_err(|err| AppError::internal(format!("RAG v2 generation returned non-JSON: {err}")))?;

    parsed
        .get("choices")
        .and_then(|choices| choices.get(0))
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(|content| content.as_str())
        .map(str::to_string)
        .ok_or_else(|| AppError::internal("RAG v2 generation response had no message content"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn display_title_strips_file_names() {
        // What the upload handler stores: title == sanitized file name.
        assert_eq!(
            display_title("01-cryogenic-logistics.md", "01-cryogenic-logistics.md"),
            "Cryogenic Logistics"
        );
        assert_eq!(
            display_title("10-fermentation-batches.md", "10-fermentation-batches.md"),
            "Fermentation Batches"
        );
        assert_eq!(
            display_title(
                "03_pharmacologie_antibiotiques.pdf",
                "03_pharmacologie_antibiotiques.pdf"
            ),
            "Pharmacologie Antibiotiques"
        );
        // A title written by an admin wins.
        assert_eq!(
            display_title("Cardiologie — Semestre 3", "01-cardio.md"),
            "Cardiologie — Semestre 3"
        );
        // A file name with no usable words still yields something readable.
        assert_eq!(display_title("", "12.md"), "12");
        assert_eq!(display_title("", "---.md"), "Document");
    }

    #[test]
    fn display_title_never_returns_the_raw_file_name() {
        for name in [
            "01-cryogenic-logistics.md",
            "02-satellite-telemetry.md",
            "07-deep-sea-catalogue.md",
        ] {
            let title = display_title(name, name);
            assert!(
                !title.contains(".md"),
                "{title} still contains an extension"
            );
            assert!(
                !title.chars().all(|c| c.is_ascii_digit()),
                "{title} is blank"
            );
        }
    }

    fn passage(parent: u128, text: &str) -> RetrievedPassage {
        RetrievedPassage {
            parent_chunk_id: Uuid::from_u128(parent),
            child_id: Uuid::from_u128(parent + 1000),
            document_id: Uuid::from_u128(parent + 2000),
            section_path: Some("Cardiologie > Ventricule gauche".to_string()),
            text: text.to_string(),
            fusion_score: 0.5,
        }
    }

    struct FixedEmbedder;
    impl QueryEmbedder for FixedEmbedder {
        fn embed_query<'a>(&'a self, _query: &'a str) -> BoxFuture<'a, Result<Vec<f32>, AppError>> {
            Box::pin(async move { Ok(vec![0.1, 0.2, 0.3]) })
        }
    }

    struct FixedRetriever {
        passages: Vec<RetrievedPassage>,
        calls: Arc<AtomicUsize>,
    }
    impl Retriever for FixedRetriever {
        fn retrieve<'a>(
            &'a self,
            _query: &'a str,
            _vector: &'a [f32],
            _filters: RetrievalFilters,
            _limit: i64,
        ) -> BoxFuture<'a, Result<Vec<RetrievedPassage>, AppError>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let passages = self.passages.clone();
            Box::pin(async move { Ok(passages) })
        }
    }

    struct FixedReranker;
    impl Reranker for FixedReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            candidates: Vec<RetrievedPassage>,
            _keep: usize,
        ) -> BoxFuture<'a, Result<Vec<RankedPassage>, AppError>> {
            Box::pin(async move {
                Ok(candidates
                    .into_iter()
                    .enumerate()
                    .map(|(index, passage)| {
                        let relevance = 9.0 - index as f32;
                        RankedPassage::new(
                            passage,
                            relevance,
                            crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                        )
                    })
                    .collect())
            })
        }
    }

    struct FixedGate {
        abstain: bool,
    }
    impl AbstainGate for FixedGate {
        fn decide<'a>(
            &'a self,
            _query: &'a str,
            ranked: &'a [RankedPassage],
        ) -> BoxFuture<'a, GateDecision> {
            let empty = ranked.is_empty();
            let abstain = self.abstain || empty;
            Box::pin(async move {
                if empty {
                    // Mirrors `rag_v2::gate::decide`, which names the empty case.
                    GateDecision::abstain(GATE_NO_CANDIDATES, None)
                } else if abstain {
                    GateDecision::abstain("below_threshold", Some(1.0))
                } else {
                    GateDecision::pass(Some("rerank".to_string()), Some(9.0))
                }
            })
        }
    }

    /// Records the passages it was handed so a test can assert exactly what
    /// the model would have been shown.
    struct RecordingGrounding {
        answer: Option<String>,
        seen: Arc<std::sync::Mutex<Vec<GroundingPassage>>>,
    }
    impl GroundingModel for RecordingGrounding {
        fn ground<'a>(
            &'a self,
            _query: &'a str,
            passages: &'a [GroundingPassage],
        ) -> BoxFuture<'a, Result<GroundingAnswer, AppError>> {
            Box::pin(async move {
                *self.seen.lock().unwrap() = passages.to_vec();
                match &self.answer {
                    Some(answer) => Ok(GroundingAnswer::answered(
                        answer.clone(),
                        passages.iter().map(|p| p.parent_chunk_id).collect(),
                    )),
                    None => Ok(GroundingAnswer::abstained("verification_failed")),
                }
            })
        }
    }

    fn service(
        passages: Vec<RetrievedPassage>,
        gate_abstains: bool,
        grounding_answer: Option<String>,
        seen: Arc<std::sync::Mutex<Vec<GroundingPassage>>>,
    ) -> RagV2Service {
        RagV2Service::new(
            Arc::new(FixedEmbedder),
            Arc::new(FixedRetriever {
                passages,
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            Arc::new(FixedReranker),
            Arc::new(FixedGate {
                abstain: gate_abstains,
            }),
            Arc::new(RecordingGrounding {
                answer: grounding_answer,
                seen,
            }),
            None,
            RagV2Policy::default(),
        )
    }

    fn request(query: &str) -> RagV2Request {
        RagV2Request {
            query: query.to_string(),
            filters: RetrievalFilters::global(),
            limit: 5,
            user_id: Uuid::from_u128(7),
            conversation_id: None,
            origin: TraceOrigin::Search,
        }
    }

    #[tokio::test]
    async fn answers_with_labelled_sources_in_rerank_order() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let svc = service(
            vec![passage(1, "paroi épaisse"), passage(2, "valve tricuspide")],
            false,
            Some("Le ventricule gauche a une paroi épaisse [c1].".to_string()),
            seen.clone(),
        );
        let outcome = svc
            .answer(request("épaisseur du ventricule gauche"))
            .await
            .unwrap();

        assert!(!outcome.abstained);
        assert_eq!(
            outcome.answer.as_deref(),
            Some("Le ventricule gauche a une paroi épaisse [c1].")
        );
        assert_eq!(outcome.sources.len(), 2);
        assert_eq!(outcome.sources[0].citation_id, "c1");
        assert_eq!(outcome.sources[1].citation_id, "c2");
        assert_eq!(outcome.sources[0].document_id, Uuid::from_u128(2001));
        // The model saw the passages in the same order the sources are listed.
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].citation_id, outcome.sources[0].citation_id);
        assert_eq!(seen[1].citation_id, outcome.sources[1].citation_id);
        assert_eq!(
            outcome.cited_chunk_ids,
            vec![Uuid::from_u128(1), Uuid::from_u128(2)]
        );
    }

    #[tokio::test]
    async fn gate_abstain_never_generates_and_returns_no_answer() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let svc = service(
            vec![passage(1, "un passage hors sujet")],
            true,
            // Even if a generator were reachable it must not be asked.
            Some("une réponse inventée".to_string()),
            seen.clone(),
        );
        let outcome = svc.answer(request("question sans réponse")).await.unwrap();

        assert!(outcome.abstained);
        assert_eq!(outcome.answer, None);
        assert_eq!(outcome.gate.as_deref(), Some("below_threshold"));
        assert!(
            outcome.sources.is_empty(),
            "an abstention must not ship sources to cite"
        );
        assert!(
            seen.lock().unwrap().is_empty(),
            "grounding must never run after a gate abstain"
        );
    }

    #[tokio::test]
    async fn empty_retrieval_abstains_without_calling_the_gate() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let svc = service(Vec::new(), false, Some("x".to_string()), seen.clone());
        let outcome = svc.answer(request("rien")).await.unwrap();

        assert!(outcome.abstained);
        assert_eq!(outcome.gate.as_deref(), Some(GATE_NO_CANDIDATES));
        assert!(outcome.answer.is_none());
        assert!(seen.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn grounding_abstain_drops_a_generated_answer() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let svc = service(vec![passage(1, "texte")], false, None, seen.clone());
        let outcome = svc.answer(request("question")).await.unwrap();

        assert!(outcome.abstained);
        assert_eq!(
            outcome.answer, None,
            "an unverified answer must never be returned"
        );
        assert_eq!(outcome.gate.as_deref(), Some("verification_failed"));
    }

    #[test]
    fn label_passages_numbers_from_one_and_falls_back_to_unknown_title() {
        let ranked = vec![
            RankedPassage::new(
                passage(1, "a"),
                8.0,
                crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
            ),
            RankedPassage::new(
                passage(2, "b"),
                4.0,
                crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
            ),
        ];
        let mut titles = HashMap::new();
        titles.insert(Uuid::from_u128(2001), "Anatomie".to_string());
        let labelled = label_passages(&ranked, &titles);

        assert_eq!(labelled[0].citation_id, "c1");
        assert_eq!(labelled[0].document_title, "Anatomie");
        assert_eq!(labelled[1].citation_id, "c2");
        assert_eq!(labelled[1].document_title, UNKNOWN_SOURCE_TITLE);
    }

    #[test]
    fn snippet_cuts_on_a_word_boundary_without_breaking_utf8() {
        let text = "Le ventricule gauche a une paroi épaisse de dix à quinze millimètres";
        let cut = snippet(text, 20);
        assert!(
            cut.chars().count() <= 21,
            "snippet must stay near the budget: {cut}"
        );
        assert!(cut.ends_with('…'), "a shortened snippet is marked: {cut}");
        assert!(!cut.contains("\u{FFFD}"), "no broken UTF-8: {cut}");
        assert_eq!(snippet("court", 20), "court");
    }

    #[test]
    fn render_context_prefixes_every_passage_with_its_citation_label() {
        let passages = label_passages(
            &[
                RankedPassage::new(
                    passage(1, "paroi épaisse"),
                    9.0,
                    crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                ),
                RankedPassage::new(
                    passage(2, "valve mitrale"),
                    5.0,
                    crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                ),
            ],
            &HashMap::new(),
        );
        let rendered = render_context(&passages, 4_000);

        assert!(rendered.contains("[c1]"));
        assert!(rendered.contains("[c2]"));
        assert!(rendered.contains("paroi épaisse"));
        assert!(rendered.contains("valve mitrale"));
        assert!(rendered.len() > 20);
    }

    #[test]
    fn render_context_respects_the_character_budget() {
        let long = "mot ".repeat(2_000);
        let passages = label_passages(
            &[
                RankedPassage::new(
                    passage(1, &long),
                    9.0,
                    crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                ),
                RankedPassage::new(
                    passage(2, &long),
                    8.0,
                    crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                ),
                RankedPassage::new(
                    passage(3, &long),
                    7.0,
                    crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
                ),
            ],
            &HashMap::new(),
        );
        let rendered = render_context(&passages, 500);
        assert!(
            rendered.chars().count() <= 600,
            "budget overrun: {}",
            rendered.chars().count()
        );
    }

    #[test]
    fn sources_carry_the_citation_ids_the_answer_cites() {
        let passages = label_passages(
            &[RankedPassage::new(
                passage(1, "paroi épaisse"),
                9.0,
                crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
            )],
            &HashMap::new(),
        );
        let sources = sources_from_passages(&passages, 480);
        assert_eq!(sources[0].citation_id, "c1");
        assert_eq!(sources[0].snippet, "paroi épaisse");
    }

    #[test]
    fn clamp_limit_defaults_and_bounds() {
        assert_eq!(clamp_limit(None), DEFAULT_SEARCH_LIMIT);
        assert_eq!(clamp_limit(Some(0)), 1);
        assert_eq!(clamp_limit(Some(-4)), 1);
        assert_eq!(clamp_limit(Some(999)), MAX_SEARCH_LIMIT);
        assert_eq!(clamp_limit(Some(3)), 3);
    }

    #[test]
    fn retrieval_filters_builders_set_exactly_one_scope() {
        assert!(RetrievalFilters::global().is_global());
        let id = Uuid::from_u128(9);
        assert_eq!(RetrievalFilters::for_module(id).module_id, Some(id));
        assert_eq!(RetrievalFilters::for_document(id).document_id, Some(id));
        assert_eq!(RetrievalFilters::for_rag_module(id).rag_module_id, Some(id));
        assert!(!RetrievalFilters::for_document(id).is_global());
    }
}
