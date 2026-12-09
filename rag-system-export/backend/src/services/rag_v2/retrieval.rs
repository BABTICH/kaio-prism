//! True Reciprocal Rank Fusion retrieval over the `rag_v2_*` tables.
//!
//! ## Why the v1 scorer could never work
//!
//! The v1 hybrid scorer computed
//! `score = 0.9 * cosine_similarity + 0.1 * (ts_rank / (ts_rank + 1))`.
//! `ts_rank/(ts_rank+1)` is bounded above by 1, so the lexical arm could
//! contribute **at most 0.10**, while the weakest admissible vector hit
//! (`cosine >= 0.55` absolute floor) already scored `0.9 * 0.55 = 0.495`. A
//! perfect keyword match therefore lost to a merely tolerable vector match by a
//! factor of five: it was vector-only retrieval wearing a hybrid costume, on
//! top of a brittle absolute cosine floor that quietly discards correct answers
//! when the corpus or the query drifts.
//!
//! ## What this module does instead
//!
//! Classic Reciprocal Rank Fusion (Cormack et al., 2009):
//!
//! ```text
//! rrf_score = 1 / (k + rank_vec) + 1 / (k + rank_fts)      k = 60
//! ```
//!
//! Each arm contributes a rank, never a raw score, so the arms cannot swamp
//! each other and no absolute similarity threshold is needed to decide what is
//! admissible - the LLM reranker and the abstain gate own that decision, on a
//! calibrated scale (see [`crate::services::rag_v2::gate`]). Ranks are 1-based
//! and a passage missing from an arm contributes nothing.
//!
//! RRF deliberately cannot separate a passage ranked #1 by both arms (0.03279)
//! from a passage ranked #1 by one arm and #2 by the other (0.03252); the
//! reranker is what draws that distinction. Fusion only decides *which* 30
//! candidates get looked at.
//!
//! ## Failure behaviour
//!
//! A malformed query must never panic and must never empty the result set: if
//! Postgres rejects the tsquery parse, the lexical arm is replaced by a
//! deliberately OR-joined fallback query (see [`build_or_tsquery`]), and if
//! even that fails we degrade to a pure vector ranking and report
//! [`RetrievalResult::lexical_degraded`].

use serde::Serialize;
use sqlx::PgPool;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::error::AppError;

/// RRF smoothing constant. 60 is the value from the original paper and the one
/// every widely deployed implementation uses; it flattens the contribution of
/// ranks beyond ~20 so late tail hits cannot dominate.
pub const RRF_K: f64 = 60.0;

/// Default number of fused candidates handed to the reranker.
pub const DEFAULT_TOP_K: usize = 30;

/// Hard ceiling on `top_k` so a caller cannot ask for the whole corpus.
pub const MAX_TOP_K: usize = 200;

/// Number of rows each arm contributes before fusion.
///
/// Wider than `top_k` on purpose: a passage that is #1 lexically and #45 on the
/// vector arm has a *lower* fused score than one present in both arms, which is
/// exactly the boost RRF exists to create.
pub const DEFAULT_CANDIDATES_PER_ARM: i64 = 60;

/// The text search configuration created by `20261022000001_init_extensions.sql`.
pub const TS_CONFIG: &str = "french_unaccent";

/// Documents are only ever retrieved when ingestion finished successfully.
pub const READY_STATUS: &str = "ready";

/// Optional narrowing of the search space.
///
/// Every field is `None` by default, meaning "search the whole ready corpus".
/// `module_id` matches the academic catalog module, `rag_module_id` the RAG
/// Studio module namespace (they are different tables), `document_id` a single
/// document for "ask this PDF" flows.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RetrievalScope {
    pub document_id: Option<Uuid>,
    pub module_id: Option<Uuid>,
    pub rag_module_id: Option<Uuid>,
}

impl RetrievalScope {
    /// True when the caller restricted the search in some way.
    ///
    /// The abstain gate uses this: a weak top hit is far more trustworthy when
    /// the user explicitly pointed at a module than when we searched everything.
    pub fn is_scoped(&self) -> bool {
        self.document_id.is_some() || self.module_id.is_some() || self.rag_module_id.is_some()
    }

    pub fn for_document(document_id: Uuid) -> Self {
        Self {
            document_id: Some(document_id),
            ..Self::default()
        }
    }
}

/// One fused passage, ready for reranking and then for grounding.
// u64 matches what Postgres `ROW_NUMBER()` yields (INT8); decoding into a
// narrower type would make the query fail with a decode error at runtime.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RetrievedChunk {
    /// `rag_v2_child_chunks.id` - the id that goes into `cited_chunk_ids`.
    pub child_id: Uuid,
    /// The (larger) parent passage the model reads and cites.
    pub parent_chunk_id: Uuid,
    pub document_id: Uuid,
    pub document_title: String,
    /// Heading stack of the chunk, e.g. `Cardiologie > Insuffisance cardiaque`.
    pub section_path: Option<String>,
    /// Full parent text: what the model is actually shown.
    pub parent_text: String,
    /// The matched child text, verbatim: what a citation can quote exactly.
    pub child_text: String,
    /// 1-based position on the vector arm; `None` when only the lexical arm matched.
    pub vector_rank: Option<i64>,
    /// 1-based position on the french_unaccent lexical arm; `None` when only the
    /// vector arm matched.
    pub fts_rank: Option<i64>,
    /// `1/(60+vector_rank) + 1/(60+fts_rank)`, missing arms contributing nothing.
    pub rrf_score: f64,
}

impl RetrievedChunk {
    /// True when the passage matched both arms.
    pub fn matched_both_arms(&self) -> bool {
        self.vector_rank.is_some() && self.fts_rank.is_some()
    }
}

/// Outcome of one retrieval call.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RetrievalResult {
    pub chunks: Vec<RetrievedChunk>,
    /// True when the lexical arm could not run and the ranking is vector-only.
    /// Callers must report this in the answer trace: a degraded run must be
    /// distinguishable from a healthy one after the fact.
    pub lexical_degraded: bool,
    /// Number of candidates each arm contributed, for tracing.
    pub candidates_per_arm: i64,
}

/// Reciprocal Rank Fusion for a single candidate.
///
/// `rrf_score = 1/(k + vector_rank) + 1/(k + fts_rank)`
///
/// A rank of `None` (or a nonsensical rank of 0) contributes nothing at all -
/// it is *not* neutral, it is absent. This is the property that makes a pure
/// keyword hit competitive: it collects exactly the lexical term and is never
/// penalised for the arm it could not appear on.
pub fn rrf_score(vector_rank: Option<i64>, fts_rank: Option<i64>) -> f64 {
    fn arm(rank: Option<i64>) -> f64 {
        match rank {
            Some(r) if r > 0 => 1.0 / (RRF_K + r as f64),
            _ => 0.0,
        }
    }
    arm(vector_rank) + arm(fts_rank)
}

/// Stable ordering shared by SQL and the in-memory helper: fused score first,
/// then `child_id` so two identical scores never swap places between runs.
pub fn sort_chunks(chunks: &mut [RetrievedChunk]) {
    chunks.sort_by(|a, b| {
        b.rrf_score
            .partial_cmp(&a.rrf_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.child_id.cmp(&b.child_id))
    });
}

/// Lexical tokens kept by the OR fallback.
const MAX_FALLBACK_LEXEMES: usize = 12;

/// Shortest token the OR fallback keeps; shorter ones are almost always
/// articles or elisions that match everything.
const MIN_FALLBACK_TOKEN_CHARS: usize = 2;

/// Build a frequency-ordered, OR-joined tsquery from raw user text.
///
/// `websearch_to_tsquery` is the right parser for the primary arm - it tolerates
/// arbitrary input and turns `-excluded` into `!excluded`. If the *server* ever
/// rejects it anyway (a configuration without the `unaccent` dictionary loaded,
/// a locale-only configuration and so on), we retry with this much dumber query:
/// every non-trivial token, deduplicated case-insensitively, escaped for
/// tsquery syntax, joined with `|`, most frequent first (Postgres weights
/// earlier operands more heavily in `ts_rank_cd`).
///
/// Returns `None` when no usable token is left, in which case the caller must
/// degrade to vector-only rather than send `''::tsquery` (which matches
/// nothing and would silently empty the lexical arm).
pub fn build_or_tsquery(query: &str) -> Option<String> {
    let mut frequencies: Vec<(String, usize)> = Vec::new();
    for raw in query.split(|c: char| !(c.is_alphanumeric())) {
        let token = raw.trim().to_lowercase();
        if token.chars().count() < MIN_FALLBACK_TOKEN_CHARS {
            continue;
        }
        // A token of pure punctuation would be escaped into nothing usable.
        if !token.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        match frequencies.iter_mut().find(|(t, _)| *t == token) {
            Some((_, count)) => *count += 1,
            None => frequencies.push((token, 1)),
        }
    }

    // Stable sort: higher frequency first, otherwise first-seen order.
    frequencies.sort_by_key(|a| std::cmp::Reverse(a.1));
    frequencies.truncate(MAX_FALLBACK_LEXEMES);

    if frequencies.is_empty() {
        return None;
    }

    let lexemes: Vec<String> = frequencies
        .into_iter()
        .map(|(token, _)| escape_tsquery_lexeme(&token))
        .collect();
    Some(lexemes.join(" | "))
}

/// Quote a lexeme so the tsquery parser cannot reinterpret it as an operator.
///
/// Inside a double-quoted tsquery lexeme, `"` and `\` are the only characters
/// that need escaping.
fn escape_tsquery_lexeme(token: &str) -> String {
    let mut escaped = String::with_capacity(token.len() + 4);
    escaped.push('\'');
    for c in token.chars() {
        if c == '\'' || c == '\\' {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped.push('\'');
    escaped
}

/// `true` when an sqlx error is a server-side SQL/parse error rather than a
/// connection or pool problem.
///
/// Only those are worth a second attempt with a different query text: retrying
/// a dropped connection or a missing table with a different tsquery would fail
/// identically and just double the latency.
pub fn is_sql_statement_error(error: &sqlx::Error) -> bool {
    matches!(
        error,
        sqlx::Error::Database(db) if db.code().is_some()
    )
}

/// True when the text has no alphanumeric content worth sending to the lexical
/// arm (punctuation-only input).
pub fn has_searchable_tokens(query_text: &str) -> bool {
    query_text.chars().any(|c| c.is_alphanumeric())
}

/// Shared SQL for both arms.
///
/// `$1` query vector literal, `$2` raw query text, `$3` module_id,
/// `$4` rag_module_id, `$5` document_id, `$6` rows per arm, `$7` final limit,
/// `$8` true to skip the lexical arm entirely (degraded vector-only mode).
///
/// The `$8` guard makes the lexical arm an empty set instead of a second code
/// path: one query shape means one set of bind types and one place where the
/// ranking contract can drift. Both arms share the `filtered` CTE, so the two
/// WHERE clauses cannot drift apart either.
const RRF_SQL: &str = r#"
-- Two ranked arms over the same ready-only, scope-filtered chunk set,
-- fused by a FULL OUTER JOIN. One statement on purpose: SET LOCAL
-- (hnsw.ef_search, see db::postgres) only lives inside a transaction, and
-- one statement is one transaction; it also keeps a single set of binds.
--
-- `NOT MATERIALIZED` is required so Postgres pushes the HNSW vector ORDER BY
-- and GIN FTS filter into `rag_v2_child_chunks` instead of materializing the
-- entire table via a full Seq Scan because both `vec` and `fts` reference it.
WITH filtered AS NOT MATERIALIZED (
    SELECT c.id AS child_id, c.embedding, c.search_vector
    FROM rag_v2_child_chunks c
    JOIN rag_v2_documents d ON d.id = c.document_id
    WHERE d.status = 'ready'
      AND ($3::UUID IS NULL OR d.module_id = $3 OR d.rag_module_id = $3)
      AND ($4::UUID IS NULL OR d.rag_module_id = $4)
      AND ($5::UUID IS NULL OR d.id = $5)
),
vec AS (
    SELECT f.child_id,
           ROW_NUMBER() OVER (ORDER BY f.embedding <=> $1::vector, f.child_id) AS rank_vec
    FROM filtered f
    ORDER BY f.embedding <=> $1::vector, f.child_id
    LIMIT $6
),
fts AS (
    -- $8 true = lexical arm disabled (degraded vector-only mode).
    SELECT f.child_id,
           ROW_NUMBER() OVER (ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', $2)) DESC, f.child_id) AS rank_fts
    FROM filtered f
    WHERE NOT $8::boolean
      AND f.search_vector @@ websearch_to_tsquery('french_unaccent', $2)
    ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', $2)) DESC, f.child_id
    LIMIT $6
)
SELECT COALESCE(v.child_id, t.child_id) AS child_id,
       c.parent_chunk_id,
       c.document_id,
       d.title AS document_title,
       COALESCE(c.section_path, p.section_path) AS section_path,
       p.text_content AS parent_text,
       c.text_content AS child_text,
       v.rank_vec::BIGINT AS vector_rank,
       t.rank_fts::BIGINT AS fts_rank,
       -- DOUBLE PRECISION end to end: Postgres types an unadorned `1.0 / n`
       -- expression as NUMERIC, which sqlx refuses to decode into the f64
       -- field of the row struct ("Rust type f64 (as SQL type FLOAT8) is not
       -- compatible with SQL type NUMERIC"). Casting the literals keeps the
       -- whole expression FLOAT8, matching the Rust type exactly.
       COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8), 0.0::FLOAT8)
         + COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + t.rank_fts::FLOAT8), 0.0::FLOAT8) AS rrf_score
FROM vec v
FULL OUTER JOIN fts t ON t.child_id = v.child_id
JOIN rag_v2_child_chunks c ON c.id = COALESCE(v.child_id, t.child_id)
JOIN rag_v2_parent_chunks p ON p.id = c.parent_chunk_id
JOIN rag_v2_documents d ON d.id = c.document_id
ORDER BY rrf_score DESC, child_id ASC
LIMIT $7
"#;

/// Row shape decoded by [`RRF_SQL`]. Kept private: callers get [`RetrievedChunk`].
#[derive(sqlx::FromRow)]
struct RrfRow {
    child_id: Uuid,
    parent_chunk_id: Uuid,
    document_id: Uuid,
    document_title: String,
    section_path: Option<String>,
    parent_text: String,
    child_text: String,
    vector_rank: Option<i64>,
    fts_rank: Option<i64>,
    rrf_score: f64,
}

impl From<RrfRow> for RetrievedChunk {
    fn from(row: RrfRow) -> Self {
        Self {
            child_id: row.child_id,
            parent_chunk_id: row.parent_chunk_id,
            document_id: row.document_id,
            document_title: row.document_title,
            section_path: row.section_path,
            parent_text: row.parent_text,
            child_text: row.child_text,
            vector_rank: row.vector_rank,
            fts_rank: row.fts_rank,
            rrf_score: row.rrf_score,
        }
    }
}

/// Normalise the requested result count.
pub fn clamp_top_k(top_k: usize) -> i64 {
    (top_k.clamp(1, MAX_TOP_K)) as i64
}

/// Run both arms, fuse them with RRF, and return the best `top_k` passages.
///
/// `query_vector` must already be instruction-formatted and embedded (see
/// [`crate::services::rag_v2::embedding::embed_query`]); this function never
/// talks to a provider, which keeps it trivially testable and lets the caller
/// apply its own caching.
///
/// Failures are handled in three tiers:
/// 1. primary SQL (vector + `websearch_to_tsquery`),
/// 2. statement-level failure -> same SQL with the OR fallback tsquery,
/// 3. statement-level failure again (or no usable tokens) -> vector-only, with
///    [`RetrievalResult::lexical_degraded`] set.
pub async fn retrieve(
    pool: &PgPool,
    query_vector: &[f32],
    query_text: &str,
    scope: &RetrievalScope,
    top_k: usize,
) -> Result<RetrievalResult, AppError> {
    retrieve_with_candidates(
        pool,
        query_vector,
        query_text,
        scope,
        top_k,
        DEFAULT_CANDIDATES_PER_ARM,
    )
    .await
}

/// [`retrieve`] with an explicit per-arm candidate width (used by the eval
/// harness when it wants a wider net than production).
pub async fn retrieve_with_candidates(
    pool: &PgPool,
    query_vector: &[f32],
    query_text: &str,
    scope: &RetrievalScope,
    top_k: usize,
    candidates_per_arm: i64,
) -> Result<RetrievalResult, AppError> {
    if query_vector.is_empty() {
        return Err(AppError::BadRequest(
            "retrieve() requires a non-empty query vector".to_string(),
        ));
    }
    if !has_searchable_tokens(query_text) {
        return Err(AppError::BadRequest(
            "retrieve() requires a query with at least one alphanumeric token".to_string(),
        ));
    }

    let limit = clamp_top_k(top_k);
    let per_arm = candidates_per_arm.clamp(1, MAX_TOP_K as i64 * 2);
    let vector_literal = crate::services::rag_v2::embedding::format_pgvector(query_vector);
    let trimmed = query_text.trim();

    let mut result = RetrievalResult {
        chunks: Vec::new(),
        lexical_degraded: false,
        candidates_per_arm: per_arm,
    };

    // --- Attempt 1: websearch_to_tsquery, the primary and best parser. -----
    match run_query(pool, &vector_literal, trimmed, scope, per_arm, limit, false).await {
        Ok(chunks) => {
            result.chunks = chunks;
            return Ok(result);
        }
        Err(error) if is_sql_statement_error(&error) => {
            warn!(
                error = %error,
                "RRF primary lexical arm failed; falling back to an OR-joined tsquery"
            );
        }
        Err(error) => return Err(AppError::DatabaseError(error)),
    }

    // --- Attempt 2: explicit OR tsquery built from the raw tokens. ---------
    if let Some(or_query) = build_or_tsquery(trimmed) {
        match run_query(
            pool,
            &vector_literal,
            &or_query,
            scope,
            per_arm,
            limit,
            false,
        )
        .await
        {
            Ok(chunks) => {
                result.chunks = chunks;
                return Ok(result);
            }
            Err(error) if is_sql_statement_error(&error) => {
                warn!(
                    error = %error,
                    "RRF OR-fallback lexical arm failed; degrading to vector-only retrieval"
                );
            }
            Err(error) => return Err(AppError::DatabaseError(error)),
        }
    } else {
        debug!("No token survived the OR fallback; degrading to vector-only retrieval");
    }

    // --- Attempt 3: vector-only, flagged. ---------------------------------
    let chunks = run_query(pool, &vector_literal, trimmed, scope, per_arm, limit, true)
        .await
        .map_err(AppError::DatabaseError)?;

    result.chunks = chunks;
    result.lexical_degraded = true;
    Ok(result)
}

async fn run_query(
    pool: &PgPool,
    vector_literal: &str,
    query_text: &str,
    scope: &RetrievalScope,
    per_arm: i64,
    limit: i64,
    lexical_disabled: bool,
) -> Result<Vec<RetrievedChunk>, sqlx::Error> {
    // Force an unnamed (non-persistent) statement so Postgres builds a custom
    // plan for the actual bound scope on every call. With nullable scope binds
    // (`$3::UUID IS NULL OR ...`), PostgreSQL's generic plan (used after 5
    // prepared executions) underestimates row selectivity and abandons the
    // HNSW and GIN indexes in favor of scanning via document_id + Sort.
    let rows: Vec<RrfRow> = sqlx::query_as(RRF_SQL)
        .persistent(false)
        .bind(vector_literal)
        .bind(query_text)
        .bind(scope.module_id)
        .bind(scope.rag_module_id)
        .bind(scope.document_id)
        .bind(per_arm)
        .bind(limit)
        .bind(lexical_disabled)
        .fetch_all(pool)
        .await?;

    Ok(rows.into_iter().map(RetrievedChunk::from).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-12;

    fn chunk(id: u8, vector_rank: Option<i64>, fts_rank: Option<i64>) -> RetrievedChunk {
        RetrievedChunk {
            child_id: Uuid::from_u128(id as u128),
            parent_chunk_id: Uuid::from_u128(1000 + id as u128),
            document_id: Uuid::from_u128(2000 + id as u128),
            document_title: format!("document {id}"),
            section_path: Some("Cardiologie > Insuffisance cardiaque".to_string()),
            parent_text: "parent".to_string(),
            child_text: "child".to_string(),
            vector_rank,
            fts_rank,
            rrf_score: rrf_score(vector_rank, fts_rank),
        }
    }

    // The bug this module removes: under the v1 weighted sum the lexical arm
    // was capped at 0.10 while the worst admissible vector hit already scored
    // 0.9 * 0.55 = 0.495, so a perfect keyword match could never win. Under
    // TRUE RRF a pure FTS hit at the same rank TIES a pure vector hit, and
    // neither arm can be structurally dominated.
    #[test]
    fn pure_fts_hit_beats_a_pure_vector_hit_at_equal_rank() {
        let pure_fts = rrf_score(None, Some(1));
        let pure_vec = rrf_score(Some(1), None);
        assert!(
            (pure_fts - pure_vec).abs() < TOLERANCE,
            "equal rank must fuse equally"
        );
        assert!((pure_fts - 1.0 / 61.0).abs() < TOLERANCE);

        // A weak but agreed-on passage beats a better-ranked vector-only one.
        assert!(rrf_score(Some(40), Some(1)) > pure_vec);
        // ... and the arms are symmetric: neither is structurally dominant.
        let keyword_ahead = rrf_score(Some(50), Some(1));
        let vector_ahead = rrf_score(Some(1), Some(50));
        assert!((keyword_ahead - vector_ahead).abs() < TOLERANCE);
    }

    #[test]
    fn rrf_arithmetic_fuses_ranks_1_based() {
        // k = 60; rank 1 on both arms.
        let both_first = rrf_score(Some(1), Some(1));
        assert!((both_first - 2.0 / 61.0).abs() < TOLERANCE);

        // one arm only
        assert!((rrf_score(Some(1), None) - 1.0 / 61.0).abs() < TOLERANCE);
        assert!((rrf_score(None, Some(3)) - 1.0 / 63.0).abs() < TOLERANCE);
        assert!((rrf_score(Some(3), Some(1)) - (1.0 / 63.0 + 1.0 / 61.0)).abs() < TOLERANCE);

        // absent arms contribute exactly nothing
        assert_eq!(rrf_score(None, None), 0.0);
        assert_eq!(rrf_score(Some(0), None), 0.0, "rank 0 is not a rank");
        assert_eq!(rrf_score(None, Some(0)), 0.0);

        // monotone: an earlier rank never scores lower
        let mut previous = f64::INFINITY;
        for rank in 1..=100 {
            let score = rrf_score(Some(rank), None);
            assert!(
                score < previous,
                "rank {rank} must score below rank {}",
                rank - 1
            );
            previous = score;
        }
    }

    #[test]
    fn agreement_on_both_arms_wins_at_equal_best_rank() {
        let both = rrf_score(Some(1), Some(1));
        let vector_only = rrf_score(Some(1), None);
        let fts_only = rrf_score(None, Some(1));
        assert!(both > vector_only);
        assert!(both > fts_only);
        assert!((both - (vector_only + fts_only)).abs() < TOLERANCE);
    }

    // RRF is rank-only, so it deliberately cannot separate "1 and 2" from
    // "2 and 1". Documented as a test so nobody "fixes" it into a weighted sum.
    #[test]
    fn rrf_is_order_insensitive_between_arms() {
        assert!((rrf_score(Some(1), Some(2)) - rrf_score(Some(2), Some(1))).abs() < TOLERANCE);
        assert!(rrf_score(Some(1), Some(2)) > rrf_score(Some(1), None));
    }

    #[test]
    fn ordering_is_deterministic_with_child_id_tiebreak() {
        let mut chunks = vec![
            chunk(3, Some(1), Some(1)),
            chunk(1, None, Some(1)),
            chunk(2, Some(1), None),
        ];
        sort_chunks(&mut chunks);
        // Rank 1 on both arms first, then the two single-arm rank-1 hits ordered
        // by child id because their fused score is identical.
        assert_eq!(chunks[0].child_id, Uuid::from_u128(3));
        assert_eq!(chunks[1].child_id, Uuid::from_u128(1));
        assert_eq!(chunks[2].child_id, Uuid::from_u128(2));

        // Sorting twice must not change anything.
        let before: Vec<Uuid> = chunks.iter().map(|c| c.child_id).collect();
        sort_chunks(&mut chunks);
        let after: Vec<Uuid> = chunks.iter().map(|c| c.child_id).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn matched_both_arms_reports_agreement() {
        assert!(chunk(1, Some(2), Some(5)).matched_both_arms());
        assert!(!chunk(2, Some(2), None).matched_both_arms());
        assert!(!chunk(3, None, Some(5)).matched_both_arms());
    }

    #[test]
    fn or_tsquery_is_built_from_frequency_ordered_tokens() {
        let tsq = build_or_tsquery("Insuffisance cardiaque insuffisance").expect("usable tokens");
        assert_eq!(tsq, "'insuffisance' | 'cardiaque'");
    }

    #[test]
    fn or_tsquery_escapes_quotes_and_backslashes() {
        // The tokenizer splits on anything non-alphanumeric, so an apostrophe
        // cannot survive into a lexeme; real lexemes with digits and accents do.
        let tsq = build_or_tsquery("O'Brien a\\b").expect("usable tokens");
        assert_eq!(tsq, "'brien'");

        // Escaping still guards the lexeme shape for every token the tokenizer
        // lets through.
        assert_eq!(escape_tsquery_lexeme("plain"), "'plain'");
        assert_eq!(escape_tsquery_lexeme("a'b"), "'a\\'b'");
        assert_eq!(escape_tsquery_lexeme("a\\b"), "'a\\\\b'");
    }

    #[test]
    fn or_tsquery_is_a_single_quoted_or_chain_with_no_bare_operators() {
        let tsq = build_or_tsquery("insuffisance cardiaque gauche").expect("tokens");
        // Every operand is a single-quoted lexeme joined by the OR operator:
        // the shape websearch_to_tsquery-independent code relies on.
        for operand in tsq.split(" | ") {
            assert!(
                operand.starts_with('"') || operand.starts_with('\''),
                "{operand}"
            );
            assert!(
                operand.ends_with('\'') || operand.ends_with('"'),
                "{operand}"
            );
            assert!(!operand.contains('&') && !operand.contains('!'));
        }
    }

    #[test]
    fn or_tsquery_returns_none_when_nothing_survives() {
        assert_eq!(build_or_tsquery(""), None);
        assert_eq!(build_or_tsquery("   "), None);
        // One-character tokens are dropped as noise.
        assert_eq!(build_or_tsquery("a b c"), None);
        assert_eq!(build_or_tsquery("!!! ??? ---"), None);
    }

    #[test]
    fn or_tsquery_caps_the_number_of_lexemes() {
        let long = (0..50)
            .map(|i| format!("mot{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let tsq = build_or_tsquery(&long).expect("usable tokens");
        assert_eq!(tsq.matches(" | ").count() + 1, MAX_FALLBACK_LEXEMES);
    }

    #[test]
    fn or_tsquery_handles_accents_and_digits() {
        let tsq = build_or_tsquery("Sinusite maxillaire 2024").expect("usable tokens");
        assert_eq!(tsq, "'sinusite' | 'maxillaire' | '2024'");
    }

    #[test]
    fn scope_defaults_to_unscoped_and_reports_scoping() {
        let scope = RetrievalScope::default();
        assert!(!scope.is_scoped());

        let scoped = RetrievalScope::for_document(Uuid::from_u128(7));
        assert!(scoped.is_scoped());
        assert_eq!(scoped.document_id, Some(Uuid::from_u128(7)));

        let by_module = RetrievalScope {
            module_id: Some(Uuid::from_u128(9)),
            ..RetrievalScope::default()
        };
        assert!(by_module.is_scoped());

        let by_rag_module = RetrievalScope {
            rag_module_id: Some(Uuid::from_u128(11)),
            ..RetrievalScope::default()
        };
        assert!(by_rag_module.is_scoped());
    }

    #[test]
    fn top_k_is_clamped_into_a_sane_range() {
        assert_eq!(clamp_top_k(0), 1);
        assert_eq!(clamp_top_k(30), 30);
        assert_eq!(clamp_top_k(usize::MAX), MAX_TOP_K as i64);
        assert_eq!(DEFAULT_TOP_K, 30);
    }

    #[test]
    fn statement_errors_are_distinguished_from_transport_errors() {
        assert!(!is_sql_statement_error(&sqlx::Error::RowNotFound));
        assert!(!is_sql_statement_error(&sqlx::Error::PoolTimedOut));
        assert!(!is_sql_statement_error(&sqlx::Error::PoolClosed));
    }

    #[test]
    fn searchable_token_detection() {
        assert!(has_searchable_tokens("cardio"));
        assert!(has_searchable_tokens("2024"));
        assert!(!has_searchable_tokens("?!."));
        assert!(!has_searchable_tokens("   "));
    }

    // The SQL text itself is part of the contract: it must stay on the v2
    // tables only and must keep both arms and the fusion formula.
    #[test]
    fn sql_targets_v2_tables_and_implements_true_rrf() {
        assert!(RRF_SQL.contains("rag_v2_child_chunks"));
        assert!(RRF_SQL.contains("rag_v2_parent_chunks"));
        assert!(RRF_SQL.contains("rag_v2_documents"));
        assert!(
            !RRF_SQL.contains("rag_child_chunks"),
            "v1 tables must not leak in"
        );
        assert!(
            !RRF_SQL.contains("rag_documents "),
            "v1 tables must not leak in"
        );
        assert!(
            !RRF_SQL.contains("rag_parent_chunks "),
            "v1 tables must not leak in"
        );
        assert!(RRF_SQL.contains("FULL OUTER JOIN"));
        // The scoring expression must stay FLOAT8 end to end, otherwise
        // Postgres types it as NUMERIC and sqlx cannot decode it into f64.
        assert!(RRF_SQL.contains("1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8)"));
        assert!(RRF_SQL.contains("1.0::FLOAT8 / (60.0::FLOAT8 + t.rank_fts::FLOAT8)"));
        assert!(
            !RRF_SQL.contains("0.9 *"),
            "the v1 weighted sum must not come back"
        );
        assert!(
            !RRF_SQL.contains("0.55"),
            "the v1 absolute cosine floor must not come back"
        );
        assert!(RRF_SQL.contains("WITH filtered AS NOT MATERIALIZED"));
        assert!(RRF_SQL.contains("d.status = 'ready'"));
        assert!(RRF_SQL.contains("ORDER BY rrf_score DESC, child_id ASC"));
        assert!(RRF_SQL.contains("websearch_to_tsquery('french_unaccent'"));
    }

    #[test]
    fn rrf_constant_matches_the_paper() {
        assert_eq!(RRF_K, 60.0);
    }
}
