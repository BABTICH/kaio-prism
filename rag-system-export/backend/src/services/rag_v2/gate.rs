//! The abstain gate for RAG v2.
//!
//! ## The decision this module owns
//!
//! "Do we have enough evidence to answer, or must we refuse?" is a distinct
//! decision from "which passages look relevant", and it must be made on a
//! *calibrated* scale.
//!
//! The v1 pipeline guessed with an absolute cosine floor (0.55). That is the
//! wrong instrument twice over: cosine similarity is model-specific, varies with
//! corpus density and query length, and says nothing about whether a passage
//! actually answers the question. It also silently produced an empty context
//! with no explanation, so a refusal and a retrieval bug looked identical in the
//! logs.
//!
//! This gate reads the **LLM reranker relevance** instead (0..=10, judged
//! against the actual question), and it always returns an explicit outcome:
//! either `Grounded { chunks, scores }` or `Abstain { reason }`. An empty vector
//! of chunks is never returned without a reason attached.

use serde::Serialize;

use crate::services::rag_v2::rerank::RerankedCandidate;
use crate::services::rag_v2::retrieval::RetrievalScope;

/// Gate slug: the reranker judged at least one passage relevant enough.
pub const GATE_RERANK: &str = "rerank";
/// Gate slug: the reranker failed (timeout, HTTP error, unparseable JSON) and a
/// weaker calibrated rescue accepted a hit. Traces must be able to tell a
/// degraded answer from a clean one.
pub const GATE_RERANK_FALLBACK: &str = "rerank_fallback";
/// Gate slug: every candidate was filtered out by document access rules.
pub const GATE_VAULT_FILTERED: &str = "vault_filtered";
/// Gate slug: the query could not be embedded, so nothing was retrieved.
pub const GATE_EMBEDDING_ERROR: &str = "embedding_error";
/// Gate slug: retrieval produced no candidates at all.
pub const GATE_NO_CANDIDATES: &str = "no_candidates";
/// Gate slug: candidates existed but none cleared the relevance threshold.
pub const GATE_BELOW_THRESHOLD: &str = "below_threshold";

/// Default relevance (0..=10) a passage must reach to answer from.
pub const DEFAULT_MIN_RELEVANCE: f32 = 3.0;

/// Default relevance for the top-1 rescue: a single somewhat-relevant passage in
/// an explicitly scoped search is better than refusing, because the user pointed
/// at the document or module themselves.
pub const DEFAULT_RESCUE_RELEVANCE: f32 = 2.0;

/// Minimum cross-encoder score (0..=1) for a passage to be answerable.
///
/// Measured with `cohere/rerank-5-fast` on the sample corpus: the passage that
/// answers the question scores 0.79, a near-duplicate decoy 0.34, and unrelated
/// passages 0.0019. A floor of 0.20 admits both the answer and the decoy while
/// rejecting noise, leaving room for weaker-but-relevant matches that a strict
/// 0.5 floor would discard.
pub const DEFAULT_MIN_SCORE_01: f32 = 0.20;

/// Minimum cross-encoder score for the top-1 rescue.
pub const DEFAULT_RESCUE_SCORE_01: f32 = 0.10;

/// Thresholds for the gate, tunable per deployment.
#[derive(Debug, Clone, Copy)]
pub struct AbstainGate {
    /// Minimum chat-judgement relevance (0-10) for a passage to be usable.
    pub min_relevance: f32,
    /// Minimum chat-judgement relevance for the top-1 rescue when scoped.
    pub rescue_relevance: f32,
    /// Minimum cross-encoder score (0-1) for a passage to be usable.
    pub min_score_01: f32,
    /// Minimum cross-encoder score for the top-1 rescue when scoped.
    pub rescue_score_01: f32,
    /// Require an explicit scope (document/module) for the rescue to apply.
    pub require_scoped_rescue: bool,
}

impl Default for AbstainGate {
    fn default() -> Self {
        Self {
            min_relevance: DEFAULT_MIN_RELEVANCE,
            rescue_relevance: DEFAULT_RESCUE_RELEVANCE,
            min_score_01: DEFAULT_MIN_SCORE_01,
            rescue_score_01: DEFAULT_RESCUE_SCORE_01,
            require_scoped_rescue: true,
        }
    }
}

impl AbstainGate {
    pub fn new(min_relevance: f32, rescue_relevance: f32) -> Self {
        Self {
            min_relevance,
            rescue_relevance,
            min_score_01: DEFAULT_MIN_SCORE_01,
            rescue_score_01: DEFAULT_RESCUE_SCORE_01,
            require_scoped_rescue: true,
        }
    }

    /// Allow the top-1 rescue even when the caller searched everything.
    pub fn allow_unscoped_rescue(mut self) -> Self {
        self.require_scoped_rescue = false;
        self
    }
}

/// What the pipeline should do next. An enum, never an empty vector.
#[derive(Debug, Clone, Serialize)]
pub enum RetrievalOutcome {
    /// Answer from these passages; `scores` is the matching relevance list.
    Grounded {
        chunks: Vec<RerankedCandidate>,
        scores: Vec<f32>,
    },
    /// Refuse. `reason` is human-readable and always present.
    Abstain { reason: String },
}

/// The gate decision, carrying everything a caller needs to trace it.
#[derive(Debug, Clone)]
pub struct GateDecision {
    pub outcome: RetrievalOutcome,
    /// Short stable slug written to `rag_v2_answer_traces.gate` and echoed in
    /// the SSE payload: rerank, rerank_fallback, vault_filtered, embedding_error,
    /// no_candidates or below_threshold.
    pub gate: &'static str,
    /// Human-readable sentence for the abstain event; `None` when grounded.
    pub message: Option<String>,
    /// Best relevance seen (0.0 when there was nothing to judge).
    pub top_score: f64,
    /// True when the outcome is grounded.
    pub passed: bool,
}

impl GateDecision {
    /// The passages to answer from, or an empty slice when abstaining.
    pub fn chunks(&self) -> &[RerankedCandidate] {
        match &self.outcome {
            RetrievalOutcome::Grounded { chunks, .. } => chunks,
            RetrievalOutcome::Abstain { .. } => &[],
        }
    }

    /// The abstain reason, when the outcome is abstain.
    pub fn abstain_reason(&self) -> Option<&str> {
        match &self.outcome {
            RetrievalOutcome::Abstain { reason } => Some(reason.as_str()),
            RetrievalOutcome::Grounded { .. } => None,
        }
    }
}

/// Build an abstain decision for a nameable pre-retrieval failure
/// (embedding_error, vault_filtered) or for "retrieval found nothing".
///
/// Gives those cases the same shape as a normal decision, so the caller only
/// ever branches once. The slug is used verbatim, so pass one of the
/// GATE_* constants.
pub fn decide_abstain(gate_slug: &'static str, message: impl Into<String>) -> GateDecision {
    abstained(gate_slug, message, 0.0)
}

fn grounded(gate: &'static str, chunks: Vec<RerankedCandidate>, top_score: f64) -> GateDecision {
    let scores: Vec<f32> = chunks.iter().map(|c| c.relevance).collect();
    GateDecision {
        outcome: RetrievalOutcome::Grounded { chunks, scores },
        gate,
        message: None,
        top_score,
        passed: true,
    }
}

fn abstained(gate: &'static str, message: impl Into<String>, top_score: f64) -> GateDecision {
    let text = message.into();
    GateDecision {
        outcome: RetrievalOutcome::Abstain {
            reason: text.clone(),
        },
        gate,
        message: Some(text),
        top_score,
        passed: false,
    }
}

/// Decide whether the reranked candidates are good enough to answer from.
///
/// Rules, in order:
///
/// 1. No candidates: no_candidates.
/// 2. The reranker ran: keep the candidates whose relevance is >= min_relevance.
///    If none passes, and the caller scoped the search (or
///    require_scoped_rescue is off), keep the single best candidate when its
///    relevance is >= rescue_relevance. Otherwise abstain with below_threshold.
/// 3. The reranker fell back to the RRF order: we have no calibrated relevance
///    at all (every score is 0 and means "not measured", not "not relevant"),
///    so the only defensible move is to answer from the top hit of an
///    explicitly scoped search, flagged rerank_fallback.
pub fn decide(
    gate: &AbstainGate,
    reranked: &[RerankedCandidate],
    scope: &RetrievalScope,
    used_fallback: bool,
) -> GateDecision {
    decide_on_scale(
        gate,
        reranked,
        scope,
        used_fallback,
        crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen,
    )
}

/// Relevance floors for one scale.
///
/// The two rerank paths score on different ranges, so the same number means
/// very different things:
///
/// * a chat judgement of 3/10 is the weakest acceptable match;
/// * a cross-encoder score of 0.30/1.0 is already a strong match — real
///   rerankers spread correct passages near 0.5-1.0 and noise below 0.05, so a
///   floor of 3.0 would refuse everything.
fn thresholds_for(
    scale: crate::services::rag_v2::rerank::RelevanceScale,
    gate: &AbstainGate,
) -> (f32, f32, &'static str) {
    match scale {
        crate::services::rag_v2::rerank::RelevanceScale::ZeroToTen => {
            (gate.min_relevance, gate.rescue_relevance, "0-10")
        }
        crate::services::rag_v2::rerank::RelevanceScale::ZeroToOne => {
            (gate.min_score_01, gate.rescue_score_01, "0-1")
        }
    }
}

/// Decide with an explicit relevance scale.
pub fn decide_on_scale(
    gate: &AbstainGate,
    reranked: &[RerankedCandidate],
    scope: &RetrievalScope,
    used_fallback: bool,
    scale: crate::services::rag_v2::rerank::RelevanceScale,
) -> GateDecision {
    if reranked.is_empty() {
        return abstained(
            GATE_NO_CANDIDATES,
            "Aucun passage du corpus ne correspond a cette recherche.",
            0.0,
        );
    }

    let top_score = reranked
        .iter()
        .map(|c| c.relevance as f64)
        .fold(0.0_f64, f64::max);

    if used_fallback {
        return decide_fallback(gate, reranked, scope, top_score);
    }

    let (min_relevance, rescue_relevance, scale_label) = thresholds_for(scale, gate);

    let passing: Vec<RerankedCandidate> = reranked
        .iter()
        .filter(|candidate| candidate.relevance >= min_relevance)
        .cloned()
        .collect();

    if !passing.is_empty() {
        return grounded(GATE_RERANK, passing, top_score);
    }

    // Nothing cleared the main threshold. Rescue exactly ONE hit, never more: a
    // pile of 2/10 passages is not evidence.
    let scoped = scope.is_scoped() || !gate.require_scoped_rescue;
    let best = &reranked[0];
    if scoped && best.relevance >= rescue_relevance {
        return grounded(GATE_RERANK, vec![best.clone()], top_score);
    }

    abstained(
        GATE_BELOW_THRESHOLD,
        format!(
            "Les passages trouves ne sont pas assez pertinents pour repondre              (meilleur score {top_score:.2}, seuil {min_relevance:.2} sur l'echelle {scale_label})."
        ),
        top_score,
    )
}

/// Fallback path: the reranker could not be used.
///
/// We keep the top hit only when the search was explicitly scoped (the user
/// pointed at a document or module, so "the best passage in there" is a
/// defensible answer). An unscoped search with no calibrated signal abstains
/// rather than guessing from a rank-only score.
fn decide_fallback(
    gate: &AbstainGate,
    reranked: &[RerankedCandidate],
    scope: &RetrievalScope,
    top_score: f64,
) -> GateDecision {
    let scoped = scope.is_scoped() || !gate.require_scoped_rescue;
    if scoped && reranked[0].chunk.rrf_score > 0.0 {
        return grounded(GATE_RERANK_FALLBACK, vec![reranked[0].clone()], top_score);
    }
    abstained(
        GATE_RERANK_FALLBACK,
        "Le rerangement automatique a echoue et la recherche n'etait pas ciblee, donc je ne peux pas garantir la pertinence des passages.",
        top_score,
    )
}

/// Decide and, when grounded, truncate to `max_chunks` (0 means no limit).
pub fn decide_with_limit(
    gate: &AbstainGate,
    reranked: &[RerankedCandidate],
    scope: &RetrievalScope,
    used_fallback: bool,
    max_chunks: usize,
) -> GateDecision {
    let mut decision = decide(gate, reranked, scope, used_fallback);
    if max_chunks > 0 {
        if let RetrievalOutcome::Grounded { chunks, scores } = &mut decision.outcome {
            chunks.truncate(max_chunks);
            scores.truncate(max_chunks);
        }
    }
    decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::rag_v2::retrieval::RetrievedChunk;
    use uuid::Uuid;

    fn candidate(id: u8, relevance: f32) -> RerankedCandidate {
        RerankedCandidate {
            chunk: RetrievedChunk {
                child_id: Uuid::from_u128(id as u128),
                parent_chunk_id: Uuid::from_u128(1000 + id as u128),
                document_id: Uuid::from_u128(2000 + id as u128),
                document_title: format!("Cours {id}"),
                section_path: None,
                parent_text: "parent".to_string(),
                child_text: "child".to_string(),
                vector_rank: Some(1),
                fts_rank: None,
                rrf_score: 1.0 / 61.0,
            },
            relevance,
            why: None,
            rerank_rank: id as usize,
        }
    }

    fn scoped() -> RetrievalScope {
        RetrievalScope::for_document(Uuid::from_u128(42))
    }

    // -- dedicated cross-encoder (0-1) thresholds ---------------------------

    #[test]
    fn cross_encoder_score_above_floor_is_grounded() {
        // 0.79 is what `cohere/rerank-5-fast` returns for the passage that
        // actually answers the question; it must be answerable.
        let gate = AbstainGate::default();
        let candidates = vec![candidate(1, 0.79), candidate(2, 0.34), candidate(3, 0.0019)];
        let decision = decide_on_scale(
            &gate,
            &candidates,
            &RetrievalScope::default(),
            false,
            crate::services::rag_v2::rerank::RelevanceScale::ZeroToOne,
        );
        assert!(decision.passed, "0.79 must clear the 0.20 floor");
        assert_eq!(decision.gate, GATE_RERANK);
    }

    #[test]
    fn cross_encoder_noise_is_refused() {
        // All-noise list: every score is far below the 0.20 floor. The 0-10
        // floor of 3.0 would also refuse this, but a 0-10 scale would have
        // admitted it had the model said "3".
        let gate = AbstainGate::default();
        let candidates = vec![candidate(1, 0.004), candidate(2, 0.001)];
        let decision = decide_on_scale(
            &gate,
            &candidates,
            &RetrievalScope::default(),
            false,
            crate::services::rag_v2::rerank::RelevanceScale::ZeroToOne,
        );
        assert!(!decision.passed);
        assert_eq!(decision.gate, GATE_BELOW_THRESHOLD);
    }

    #[test]
    fn cross_encoder_score_between_floors_is_rescued_only_when_scoped() {
        // 0.15 sits above rescue (0.10) but below the main floor (0.20).
        let gate = AbstainGate::default();
        let candidates = vec![candidate(1, 0.15)];

        let unscoped = decide_on_scale(
            &gate,
            &candidates,
            &RetrievalScope::default(),
            false,
            crate::services::rag_v2::rerank::RelevanceScale::ZeroToOne,
        );
        assert!(
            !unscoped.passed,
            "an unscoped search must not answer from a sub-floor score"
        );

        let scoped_result = decide_on_scale(
            &gate,
            &candidates,
            &scoped(),
            false,
            crate::services::rag_v2::rerank::RelevanceScale::ZeroToOne,
        );
        assert!(scoped_result.passed, "a scoped search rescues the top hit");
    }

    #[test]
    fn zero_to_ten_scale_still_uses_the_old_floor() {
        // Regression guard: adding the 0-1 path must not loosen the chat path.
        let gate = AbstainGate::default();
        let passing = vec![candidate(1, 4.0)];
        assert!(decide(&gate, &passing, &scoped(), false).passed);

        let failing = vec![candidate(1, 1.0)];
        assert!(!decide(&gate, &failing, &scoped(), false).passed);
    }

    #[test]
    fn defaults_are_documented_values() {
        let gate = AbstainGate::default();
        assert_eq!(gate.min_relevance, 3.0);
        assert_eq!(gate.rescue_relevance, 2.0);
        assert!(gate.require_scoped_rescue);
        assert_eq!(DEFAULT_MIN_RELEVANCE, 3.0);
        assert_eq!(DEFAULT_RESCUE_RELEVANCE, 2.0);
    }

    #[test]
    fn empty_candidates_abstain_with_a_reason() {
        let decision = decide(
            &AbstainGate::default(),
            &[],
            &RetrievalScope::default(),
            false,
        );
        assert!(!decision.passed);
        assert_eq!(decision.gate, GATE_NO_CANDIDATES);
        assert!(decision.chunks().is_empty());
        assert!(decision.abstain_reason().is_some());
        assert!(decision.message.is_some());
        assert!(matches!(decision.outcome, RetrievalOutcome::Abstain { .. }));
    }

    #[test]
    fn relevance_at_the_threshold_passes_and_below_it_does_not() {
        let gate = AbstainGate::default();
        let scope = RetrievalScope::default();

        // Exactly 3 of 10 passes (>=, not >).
        let decision = decide(&gate, &[candidate(1, 3.0)], &scope, false);
        assert!(decision.passed);
        assert_eq!(decision.gate, GATE_RERANK);
        assert_eq!(decision.chunks().len(), 1);

        // 2 of 10 with an unscoped search is not enough.
        let decision = decide(&gate, &[candidate(1, 2.0)], &scope, false);
        assert!(!decision.passed);
        assert_eq!(decision.gate, GATE_BELOW_THRESHOLD);

        // 1 of 10 is never enough, scoped or not.
        let decision = decide(&gate, &[candidate(1, 1.0)], &scoped(), false);
        assert!(!decision.passed);
        assert_eq!(decision.gate, GATE_BELOW_THRESHOLD);
        assert!(decision.abstain_reason().unwrap().contains("score"));
    }

    #[test]
    fn only_passing_candidates_are_kept() {
        let ranked = vec![
            candidate(1, 9.0),
            candidate(2, 3.0),
            candidate(3, 2.0),
            candidate(4, 0.0),
        ];
        let decision = decide(
            &AbstainGate::default(),
            &ranked,
            &RetrievalScope::default(),
            false,
        );
        assert!(decision.passed);
        assert_eq!(decision.chunks().len(), 2);
        if let RetrievalOutcome::Grounded { scores, .. } = &decision.outcome {
            assert_eq!(scores, &vec![9.0, 3.0]);
        } else {
            panic!("expected a grounded outcome");
        }
        assert_eq!(decision.top_score, 9.0);
    }

    #[test]
    fn scoped_search_rescues_exactly_one_weak_but_promising_hit() {
        let ranked = vec![candidate(1, 2.0), candidate(2, 2.0), candidate(3, 2.0)];
        let decision = decide(&AbstainGate::default(), &ranked, &scoped(), false);
        assert!(decision.passed);
        assert_eq!(decision.gate, GATE_RERANK);
        assert_eq!(
            decision.chunks().len(),
            1,
            "the rescue is one passage, not all of them"
        );
        assert_eq!(decision.chunks()[0].chunk.child_id, Uuid::from_u128(1));
    }

    #[test]
    fn unscoped_search_gets_no_rescue_but_can_opt_in() {
        let ranked = vec![candidate(1, 2.0)];
        let decision = decide(
            &AbstainGate::default(),
            &ranked,
            &RetrievalScope::default(),
            false,
        );
        assert!(!decision.passed);

        let permissive = AbstainGate::default().allow_unscoped_rescue();
        let decision = decide(&permissive, &ranked, &RetrievalScope::default(), false);
        assert!(decision.passed);
        assert_eq!(decision.chunks().len(), 1);
    }

    #[test]
    fn thresholds_are_configurable() {
        let strict = AbstainGate::new(8.0, 6.0);
        let ranked = vec![candidate(1, 5.0)];
        let decision = decide(&strict, &ranked, &RetrievalScope::default(), false);
        assert!(!decision.passed, "5 of 10 must not clear an 8 threshold");

        let lenient = AbstainGate::new(1.0, 1.0);
        let decision = decide(&lenient, &ranked, &RetrievalScope::default(), false);
        assert!(decision.passed);
    }

    #[test]
    fn fallback_scoped_search_is_grounded_and_flagged() {
        let ranked = vec![candidate(1, 0.0), candidate(2, 0.0)];
        let decision = decide(&AbstainGate::default(), &ranked, &scoped(), true);
        assert!(decision.passed);
        assert_eq!(decision.gate, GATE_RERANK_FALLBACK);
        assert_eq!(decision.chunks().len(), 1);
        assert_eq!(decision.chunks()[0].chunk.child_id, Uuid::from_u128(1));
    }

    #[test]
    fn fallback_unscoped_search_abstains_rather_than_guessing() {
        let ranked = vec![candidate(1, 0.0)];
        let decision = decide(
            &AbstainGate::default(),
            &ranked,
            &RetrievalScope::default(),
            true,
        );
        assert!(!decision.passed);
        assert_eq!(decision.gate, GATE_RERANK_FALLBACK);
        assert!(matches!(decision.outcome, RetrievalOutcome::Abstain { .. }));
    }

    #[test]
    fn decide_abstain_uses_the_slug_verbatim() {
        let decision = decide_abstain(GATE_EMBEDDING_ERROR, "embedding provider down");
        assert_eq!(decision.gate, "embedding_error");
        assert!(!decision.passed);
        assert_eq!(decision.abstain_reason(), Some("embedding provider down"));
        assert_eq!(decision.top_score, 0.0);

        let vault = decide_abstain(GATE_VAULT_FILTERED, "no accessible document");
        assert_eq!(vault.gate, "vault_filtered");
    }

    #[test]
    fn gate_slugs_are_the_stable_contract() {
        assert_eq!(GATE_RERANK, "rerank");
        assert_eq!(GATE_RERANK_FALLBACK, "rerank_fallback");
        assert_eq!(GATE_VAULT_FILTERED, "vault_filtered");
        assert_eq!(GATE_EMBEDDING_ERROR, "embedding_error");
        assert_eq!(GATE_NO_CANDIDATES, "no_candidates");
        assert_eq!(GATE_BELOW_THRESHOLD, "below_threshold");
    }

    #[test]
    fn limit_truncates_only_grounded_outcomes() {
        let ranked = vec![candidate(1, 9.0), candidate(2, 8.0), candidate(3, 7.0)];
        let decision = decide_with_limit(
            &AbstainGate::default(),
            &ranked,
            &RetrievalScope::default(),
            false,
            2,
        );
        assert_eq!(decision.chunks().len(), 2);
        if let RetrievalOutcome::Grounded { scores, .. } = &decision.outcome {
            assert_eq!(scores, &vec![9.0, 8.0]);
        }

        let abstain = decide_with_limit(
            &AbstainGate::default(),
            &[],
            &RetrievalScope::default(),
            false,
            2,
        );
        assert!(!abstain.passed);
        assert_eq!(abstain.gate, GATE_NO_CANDIDATES);
    }

    #[test]
    fn grounded_outcome_serializes_with_chunks_and_scores() {
        let decision = decide(
            &AbstainGate::default(),
            &[candidate(1, 7.0)],
            &RetrievalScope::default(),
            false,
        );
        let json = serde_json::to_value(&decision.outcome).expect("serializable");
        assert!(json.get("Grounded").is_some(), "{json}");
        assert_eq!(json["Grounded"]["scores"][0], 7.0);
        assert_eq!(json["Grounded"]["chunks"].as_array().unwrap().len(), 1);

        let abstain = decide(
            &AbstainGate::default(),
            &[],
            &RetrievalScope::default(),
            false,
        );
        let json = serde_json::to_value(&abstain.outcome).expect("serializable");
        assert!(json["Abstain"]["reason"].as_str().unwrap().len() > 10);
    }

    #[test]
    fn every_abstain_explains_itself() {
        let cases = vec![
            decide(
                &AbstainGate::default(),
                &[],
                &RetrievalScope::default(),
                false,
            ),
            decide(
                &AbstainGate::default(),
                &[candidate(1, 1.0)],
                &scoped(),
                false,
            ),
            decide(
                &AbstainGate::default(),
                &[candidate(1, 1.0)],
                &scoped(),
                false,
            ),
            decide(
                &AbstainGate::default(),
                &[candidate(1, 0.0)],
                &RetrievalScope::default(),
                true,
            ),
        ];
        for decision in cases {
            assert!(!decision.passed);
            assert!(!decision.gate.is_empty());
            match &decision.outcome {
                RetrievalOutcome::Abstain { reason } => {
                    assert!(!reason.is_empty());
                    assert!(decision.message.is_some());
                }
                other => panic!("expected an abstain, got {other:?}"),
            }
        }
    }
}
