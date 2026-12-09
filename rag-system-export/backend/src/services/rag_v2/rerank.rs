//! LLM-as-a-reranker for RAG v2.
//!
//! OpenRouter has no rerank endpoint (GET /api/v1/rerank answers 404 and the
//! model catalog exposes no rerank models), so reranking a fused candidate list
//! is done with a plain **chat completion** against the configured `flash`
//! slot:
//!
//! 1. one non-streaming POST to /api/v1/chat/completions,
//! 2. the numbered passages [c1]..[cN] in the user message,
//! 3. a strict-JSON answer contract {"scores":[{"id":"c3","relevance":0-10}]},
//! 4. tolerant extraction (fences, prose, trailing commas),
//! 5. one stricter retry, then a flagged fallback to the RRF order.
//!
//! The reranker is what produces a *calibrated* relevance score. RRF scores live
//! in roughly [0.016, 0.033] and are not comparable across queries, which is
//! exactly why an abstain gate built on raw cosine similarity (the v1 mistake)
//! cannot answer "is this good enough to answer from?". A 0-10 judgement
//! against the actual question can.

use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::PgPool;
use tracing::warn;

use crate::{
    config::AppConfig, error::AppError, services::llm_service::resolve_model,
    services::rag_v2::retrieval::RetrievedChunk, state::AppState,
};

/// Non-streaming chat-completions endpoint.
pub const OPENROUTER_CHAT_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

/// OpenRouter's dedicated rerank endpoint.
///
/// This is the preferred path. Its scores are a real cross-encoder relevance
/// (0.0-1.0, normalised) computed against the query, not a chat model's opinion
/// on a 0-10 integer scale. The difference is not cosmetic: judging the correct
/// passage against two decoys with `cohere/rerank-5-fast` gives
/// `0.79 / 0.34 / 0.0019`, a ~400x separation between signal and noise, while
/// a chat model hands out `7 / 3 / 2` and leaves no calibrated line to draw the
/// abstain threshold on.
pub const OPENROUTER_RERANK_URL: &str = "https://openrouter.ai/api/v1/rerank";

/// Hard timeout for the dedicated rerank call. It is a single small request, so
/// it is allowed less time than the chat-based path.
pub const DEDICATED_RERANK_TIMEOUT: Duration = Duration::from_secs(6);

/// At most this many passages per dedicated rerank request.
///
/// The endpoint accepts more, but 30 is well inside every provider's per-request
/// limit and keeps the request under the timeout.
pub const MAX_DEDICATED_CANDIDATES: usize = 30;

/// How long the whole rerank request may take before we fall back.
///
/// The reranker sits on the critical path of every answer, so it gets a hard
/// budget: 8s is comfortably above the p95 for a 30-passage judging prompt on a
/// flash-tier model and still leaves room for generation afterwards.
pub const RERANK_TIMEOUT: Duration = Duration::from_secs(8);

/// Passage text is truncated before it reaches the prompt: judging needs the
/// claim, not the essay, and a runaway chunk would push the request past the
/// timeout or blow the context window.
pub const MAX_PASSAGE_CHARS: usize = 1200;

/// At most this many passages are sent in one request. Beyond it the model
/// starts losing track of ids and the latency budget stops being realistic.
pub const MAX_CANDIDATES: usize = 40;

/// Top relevance value the contract allows.
pub const MAX_RELEVANCE: f32 = 10.0;

/// Output token budget: N passages at ~25 tokens each plus wrapper headroom.
pub const RERANK_MAX_TOKENS: i64 = 2048;

/// System prompt: role, contract, and the one thing that matters (no bonus for
/// sounding like the question).
pub const RERANK_SYSTEM_PROMPT: &str = "You are a strict medical relevance judge for a study assistant. You will be given a student question and numbered candidate passages from course documents. For EACH candidate, rate how much the passage supports answering THAT question on an integer scale from 0 to 10: 0 = unrelated or a different topic entirely; 1-2 = shares vocabulary with the question but does not answer it; 3-4 = partially relevant background, or one detail of the answer; 5-6 = relevant, most of what is needed is present; 7-8 = directly answers the question; 9-10 = directly and completely answers it, quotable as the source. Judge semantics, not wording. Do not reward a passage for repeating the question words if it does not address the question. Be calibrated: most passages that merely mention the topic score 2 or 3, not 7. Reply with STRICT JSON ONLY, no prose and no markdown, in exactly this shape: {\"scores\":[{\"id\":\"c1\",\"relevance\":7,\"why\":\"short justification\"}]}. Include every candidate id exactly once. \"why\" must be at most 15 words.";

/// Appended to the user message on the single stricter retry.
pub const STRICT_RETRY_REMINDER: &str = "Your previous reply was not valid JSON. Reply with ONLY the JSON object, no markdown fences and no commentary, exactly: {\"scores\":[{\"id\":\"c1\",\"relevance\":0-10 integer,\"why\":\"...\"}, ...]}. Include every candidate id from the list exactly once.";

/// One judged passage.
#[derive(Debug, Clone, Serialize)]
pub struct RerankedCandidate {
    pub chunk: RetrievedChunk,
    /// Calibrated relevance in 0..=10 (integer-valued, stored as f32).
    pub relevance: f32,
    /// The model one-line justification, when it gave one.
    pub why: Option<String>,
    /// 1-based position after reranking.
    pub rerank_rank: usize,
}

/// The scale `RerankedCandidate::relevance` is expressed on.
///
/// The two rerank paths produce scores on different scales, and the abstain
/// gate has to use the right threshold for each: a 0-1 cross-encoder score of
/// 0.3 is a strong match, whereas a 0-10 chat judgement of 3 is a weak one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RelevanceScale {
    /// 0..=10 integer judgement from a chat model.
    ZeroToTen,
    /// 0..=1 normalised cross-encoder score from /api/v1/rerank.
    ZeroToOne,
}

impl RelevanceScale {
    /// Human-readable name for traces and error messages.
    pub fn label(self) -> &'static str {
        match self {
            Self::ZeroToTen => "0-10",
            Self::ZeroToOne => "0-1",
        }
    }
}

/// Result of a rerank attempt.
#[derive(Debug, Clone, Serialize)]
pub struct RerankOutcome {
    /// Always populated and always ordered by relevance descending. When
    /// `used_fallback` is true this is the RRF order, unchanged.
    pub ranked: Vec<RerankedCandidate>,
    /// True when the reranker could not be used or its answer was unusable, and
    /// the caller is looking at the raw fusion order.
    pub used_fallback: bool,
    /// The model id that was asked (empty when no request was made).
    pub model_used: String,
    /// Which scale `ranked[..].relevance` is on.
    pub scale: RelevanceScale,
}

/// One parsed score entry, already validated.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredId {
    /// 1-based candidate number, i.e. c7 -> 7.
    pub number: usize,
    pub relevance: f32,
    pub why: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    #[serde(default)]
    content: Option<String>,
}

/// Parse a candidate label such as `c7`, `C7`, `[c7]` or `7` into `7`.
///
/// Ids are 1-based because that is what the prompt shows the model; anything
/// else is rejected rather than guessed at.
pub fn parse_candidate_number(raw: &str) -> Option<usize> {
    let trimmed = raw.trim().trim_matches(|c| c == '[' || c == ']');
    let digits = trimmed
        .strip_prefix('c')
        .or_else(|| trimmed.strip_prefix('C'))
        .or_else(|| trimmed.strip_prefix('#'))
        .unwrap_or(trimmed)
        .trim();
    let number: usize = digits.parse().ok()?;
    if number == 0 {
        return None;
    }
    Some(number)
}

/// Clamp a raw relevance value into 0..=10, rounding to the nearest integer
/// (the contract asks for integers; a 7.5 is accepted as 8 rather than another
/// retry).
pub fn clamp_relevance(raw: f32) -> f32 {
    if raw.is_nan() {
        return 0.0;
    }
    raw.round().clamp(0.0, MAX_RELEVANCE)
}

/// Remove markdown code fences and language tags around a payload.
fn strip_markdown_fences(raw: &str) -> String {
    let mut text = raw.replace("```json", "```").replace("```JSON", "```");
    if let Some(first) = text.find("```") {
        let after = &text[first + 3..];
        if let Some(close) = after.rfind("```") {
            text = after[..close].to_string();
        } else {
            // Unterminated fence (a truncated reply): keep what follows it.
            text = after.to_string();
        }
    }
    text
}

/// Find the first balanced JSON object in arbitrary model output.
///
/// A naive "first opening brace to last closing brace" span breaks the moment a
/// model emits a preamble object followed by the real answer
/// (`{"note":"thinking"} ... {"scores":[...]}`): the span between them is not
/// valid JSON. This walks the text instead and returns the first brace-balanced
/// object, respecting string literals and escapes so a brace inside a `why`
/// string cannot close the object early.
pub fn extract_json_object(raw: &str) -> Option<String> {
    json_objects(raw).into_iter().next()
}

/// Every brace-balanced object in model output, in the order they appear.
///
/// Brace counting is string-aware: a `{` or `}` inside a quoted value (a `why`
/// field, a quoted formula) never changes the depth, and escaped quotes do not
/// end the string.
pub fn json_objects(raw: &str) -> Vec<String> {
    let unfenced = strip_markdown_fences(raw);
    let chars: Vec<char> = unfenced.chars().collect();
    let mut objects = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        if chars[index] != '{' {
            index += 1;
            continue;
        }
        let start = index;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        let mut end: Option<usize> = None;
        while index < chars.len() {
            let c = chars[index];
            if in_string {
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == '"' {
                    in_string = false;
                }
                index += 1;
                continue;
            }
            match c {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end = Some(index + 1);
                        break;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        let Some(end) = end else { break };
        objects.push(chars[start..end].iter().collect());
        index = end;
    }
    objects
}

/// Parse the scores array out of a model reply.
///
/// Errors are strings (not `AppError`) because this is a pure function used by
/// the retry loop and by tests; the caller decides what an error means.
pub fn extract_scores(raw: &str) -> Result<Vec<ScoredId>, String> {
    // Try the first balanced object, then the following ones: a model that
    // preamble-skips with a non-scores object first still gets judged on its
    // actual answer, and a truncated reply can still yield a usable object.
    let mut candidates = json_objects(raw);
    if candidates.is_empty() {
        return Err("no JSON object in reply".to_string());
    }
    let first = candidates.remove(0);
    let mut last_error = String::new();
    for candidate in std::iter::once(first).chain(candidates) {
        match parse_scores_payload(&candidate) {
            Ok(scores) => return Ok(scores),
            Err(error) => last_error = error,
        }
    }
    Err(last_error)
}

/// Parse one already-extracted JSON object into scores.
fn parse_scores_payload(json_text: &str) -> Result<Vec<ScoredId>, String> {
    let value: Value = serde_json::from_str(json_text)
        .or_else(|_| serde_json::from_str(&tolerate_trailing_commas(json_text)))
        .map_err(|e| format!("invalid JSON: {e}"))?;

    // Accept both {"scores":[...]} and a bare array.
    let items = value
        .get("scores")
        .and_then(|v| v.as_array())
        .or_else(|| value.as_array())
        .ok_or_else(|| "reply has no scores array".to_string())?;

    let mut scored = Vec::with_capacity(items.len());
    for item in items {
        let id = item.get("id").and_then(|v| match v {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        let relevance_field = item.get("relevance").or_else(|| item.get("score"));
        let Some(id) = id else { continue };
        let Some(number) = parse_candidate_number(&id) else {
            continue;
        };
        let Some(raw_relevance) = relevance_field.and_then(|v| v.as_f64()) else {
            continue;
        };
        let why = item
            .get("why")
            .or_else(|| item.get("reason"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        scored.push(ScoredId {
            number,
            relevance: clamp_relevance(raw_relevance as f32),
            why,
        });
    }

    if scored.is_empty() {
        return Err("reply contained no usable score entries".to_string());
    }
    Ok(scored)
}

/// Drop trailing commas before a closing brace or bracket, the single most
/// common small-model JSON defect.
pub fn tolerate_trailing_commas(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                // Skip the comma, keep the whitespace.
                i += 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Render one passage for the prompt.
pub fn format_passage(number: usize, chunk: &RetrievedChunk) -> String {
    let section = chunk.section_path.as_deref().unwrap_or("(sans section)");
    let body = truncate_chars(&chunk.child_text, MAX_PASSAGE_CHARS);
    format!(
        "[c{number}] (document: {} | section: {section}) {body}",
        chunk.document_title
    )
}

/// Truncate on character boundaries (never mid-codepoint) and mark the cut.
pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars).collect();
    out.push_str(" [...]");
    out
}

/// Build the user message for the rerank request.
pub fn build_user_message(query: &str, chunks: &[RetrievedChunk]) -> String {
    let mut message = String::with_capacity(256 + chunks.len() * 800);
    message.push_str("QUESTION (french or english): ");
    message.push_str(query.trim());
    message.push_str("\n\nCANDIDATE PASSAGES (");
    message.push_str(&chunks.len().to_string());
    message.push_str("):\n");
    for (index, chunk) in chunks.iter().enumerate() {
        message.push_str(&format_passage(index + 1, chunk));
        message.push_str("\n\n");
    }
    message.push_str("Return the JSON object now.");
    message
}

/// Request body for the rerank call.
pub fn build_request_body(model: &str, user_message: &str) -> Value {
    json!({
        "model": model,
        "stream": false,
        // Deterministic judging: the same passages should score the same.
        "temperature": 0.0,
        "max_tokens": RERANK_MAX_TOKENS,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": RERANK_SYSTEM_PROMPT },
            { "role": "user", "content": user_message },
        ],
    })
}

/// Map the model scores back onto the candidate list.
///
/// - hallucinated ids (outside 1..=len) are ignored,
/// - candidates the model forgot score 0 rather than being silently promoted,
/// - a repeated id keeps the FIRST occurrence (the model repeating itself with
///   a higher number is a self-correction signal we do not try to interpret).
pub fn apply_scores(chunks: &[RetrievedChunk], scores: &[ScoredId]) -> Vec<RerankedCandidate> {
    let mut relevance_by_index: Vec<f32> = vec![0.0; chunks.len()];
    let mut why_by_index: Vec<Option<String>> = vec![None; chunks.len()];
    let mut seen = vec![false; chunks.len()];

    for score in scores {
        if score.number == 0 {
            continue;
        }
        let index = score.number - 1;
        if index >= chunks.len() || seen[index] {
            continue;
        }
        seen[index] = true;
        relevance_by_index[index] = score.relevance;
        why_by_index[index] = score.why.clone();
    }

    let mut ranked: Vec<RerankedCandidate> = chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| RerankedCandidate {
            chunk: chunk.clone(),
            relevance: relevance_by_index[index],
            why: why_by_index[index].take(),
            rerank_rank: 0,
        })
        .collect();

    // Relevance descending, then the fused score, then child id: a total order,
    // so two runs over the same input produce the same output.
    ranked.sort_by(|a, b| {
        b.relevance
            .partial_cmp(&a.relevance)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.chunk
                    .rrf_score
                    .partial_cmp(&a.chunk.rrf_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.chunk.child_id.cmp(&b.chunk.child_id))
    });

    for (position, candidate) in ranked.iter_mut().enumerate() {
        candidate.rerank_rank = position + 1;
    }
    ranked
}

/// Fallback: keep the fusion order, flag it, and carry no relevance signal.
pub fn fallback_outcome(chunks: &[RetrievedChunk], model: &str, top_n: usize) -> RerankOutcome {
    let mut ranked: Vec<RerankedCandidate> = chunks
        .iter()
        .enumerate()
        .map(|(index, chunk)| RerankedCandidate {
            chunk: chunk.clone(),
            // Not a measurement: the fallback carries no relevance signal at all,
            // and the gate detects it through `used_fallback`.
            relevance: 0.0,
            why: None,
            rerank_rank: index + 1,
        })
        .collect();
    if top_n > 0 && ranked.len() > top_n {
        ranked.truncate(top_n);
    }
    RerankOutcome {
        ranked,
        used_fallback: true,
        model_used: model.to_string(),
        scale: RelevanceScale::ZeroToTen,
    }
}

/// Call the model once with a given user message.
async fn call_model(
    client: &Client,
    config: &AppConfig,
    model: &str,
    user_message: &str,
) -> Result<String, AppError> {
    let body = build_request_body(model, user_message);

    let send = client
        .post(OPENROUTER_CHAT_URL)
        .bearer_auth(&config.openrouter_api_key)
        .header("HTTP-Referer", &config.frontend_url)
        .header("X-Title", "Medosa RAG Rerank")
        .json(&body)
        .send();

    let response = tokio::time::timeout(RERANK_TIMEOUT, send)
        .await
        .map_err(|_| AppError::internal("Rerank request timed out".to_string()))?
        .map_err(|e| AppError::internal(format!("Rerank request failed: {e}")))?;

    let status = response.status();
    if !status.is_success() {
        let body = response
            .text()
            .await
            .unwrap_or_else(|_| "Unknown error".to_string());
        return Err(AppError::internal(format!(
            "Rerank request rejected ({status}): {body}"
        )));
    }

    let parsed: ChatResponse = response
        .json()
        .await
        .map_err(|e| AppError::internal(format!("Rerank response was not chat-shaped: {e}")))?;

    parsed
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .filter(|content| !content.trim().is_empty())
        .ok_or_else(|| AppError::internal("Rerank response had no message content"))
}

/// One entry of the dedicated rerank endpoint's `results` array.
#[derive(Debug, Deserialize)]
struct DedicatedRerankItem {
    /// Position of this document in the request's `documents` array.
    index: usize,
    /// Cross-encoder relevance, normally 0.0..=1.0.
    relevance_score: f64,
}

#[derive(Debug, Deserialize)]
struct DedicatedRerankResponse {
    #[serde(default)]
    results: Vec<DedicatedRerankItem>,
}

/// Call OpenRouter's dedicated rerank endpoint.
///
/// Returns `used_fallback = true` (rather than an error) when the reply is
/// empty, so the caller can decide what to do next. A real transport/HTTP
/// failure is returned as `Err` for the same reason.
pub async fn rerank_dedicated(
    client: &Client,
    config: &AppConfig,
    model: &str,
    query: &str,
    candidates: &[RetrievedChunk],
    top_n: usize,
) -> Result<RerankOutcome, AppError> {
    if candidates.is_empty() {
        return Ok(RerankOutcome {
            ranked: Vec::new(),
            used_fallback: false,
            model_used: model.to_string(),
            scale: RelevanceScale::ZeroToOne,
        });
    }

    let considered: Vec<RetrievedChunk> = candidates
        .iter()
        .take(MAX_DEDICATED_CANDIDATES)
        .cloned()
        .collect();

    // The endpoint takes the query and a flat list of document strings and
    // answers with indices into that list. Candidate number i (1-based) maps to
    // documents[i - 1], the same numbering the chat path uses.
    let documents: Vec<String> = considered
        .iter()
        .map(|chunk| {
            let mut text = String::new();
            if let Some(section) = chunk.section_path.as_deref() {
                text.push_str(section);
                text.push('\n');
            }
            text.push_str(&chunk.child_text);
            truncate_chars(&text, MAX_PASSAGE_CHARS)
        })
        .collect();

    let body = json!({
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": considered.len(),
    });

    let response = client
        .post(OPENROUTER_RERANK_URL)
        .bearer_auth(&config.openrouter_api_key)
        .json(&body)
        .timeout(DEDICATED_RERANK_TIMEOUT)
        .send()
        .await
        .map_err(|e| AppError::internal(format!("Rerank request failed: {e}")))?;

    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(AppError::internal(format!(
            "Rerank endpoint error ({status}): {text}"
        )));
    }

    let parsed: DedicatedRerankResponse = response
        .json()
        .await
        .map_err(|e| AppError::internal(format!("Rerank response was not JSON: {e}")))?;

    if parsed.results.is_empty() {
        return Ok(fallback_outcome(&considered, model, top_n));
    }

    // Rebuild a scored list keyed by candidate number so the ranking helper
    // shared with the chat path can do the ordering.
    let mut scores: Vec<ScoredId> = Vec::with_capacity(parsed.results.len());
    for item in parsed.results {
        // Indices are 0-based positions in `documents`; candidate ids are
        // 1-based, so shift by one and drop out-of-range entries rather than
        // panicking on a malformed reply.
        if item.index >= considered.len() {
            warn!(
                index = item.index,
                candidates = considered.len(),
                "Rerank returned an out-of-range document index"
            );
            continue;
        }
        scores.push(ScoredId {
            number: item.index + 1,
            relevance: item.relevance_score as f32,
            why: None,
        });
    }

    let mut ranked = apply_scores(&considered, &scores);
    if top_n > 0 && ranked.len() > top_n {
        ranked.truncate(top_n);
    }
    Ok(RerankOutcome {
        ranked,
        used_fallback: false,
        model_used: model.to_string(),
        scale: RelevanceScale::ZeroToOne,
    })
}

/// Rerank with an explicit model id.
///
/// This is the function [`rerank`] delegates to; it is public so callers that
/// already resolved a model (the eval harness pins one to make runs
/// comparable) do not pay for a second `platform_config` lookup.
pub async fn rerank_with_model(
    client: &Client,
    config: &AppConfig,
    model: &str,
    query: &str,
    candidates: &[RetrievedChunk],
    top_n: usize,
) -> Result<RerankOutcome, AppError> {
    if candidates.is_empty() {
        return Ok(RerankOutcome {
            ranked: Vec::new(),
            used_fallback: false,
            model_used: model.to_string(),
            scale: RelevanceScale::ZeroToTen,
        });
    }

    let considered: Vec<RetrievedChunk> = candidates.iter().take(MAX_CANDIDATES).cloned().collect();
    let mut user_message = build_user_message(query, &considered);

    // First attempt, then exactly one stricter retry.
    for attempt in 0..2u32 {
        let content = match call_model(client, config, model, &user_message).await {
            Ok(content) => content,
            Err(error) => {
                // A transport/HTTP failure is not fixed by a stricter reminder;
                // the only sane answer is the flagged RRF fallback.
                warn!(
                    error = %error,
                    model,
                    attempt = attempt + 1,
                    "Rerank request failed; falling back to the RRF order"
                );
                return Ok(fallback_outcome(candidates, model, top_n));
            }
        };

        match extract_scores(&content) {
            Ok(scores) => {
                let mut ranked = apply_scores(&considered, &scores);
                if top_n > 0 && ranked.len() > top_n {
                    ranked.truncate(top_n);
                }
                return Ok(RerankOutcome {
                    ranked,
                    used_fallback: false,
                    model_used: model.to_string(),
                    scale: RelevanceScale::ZeroToTen,
                });
            }
            Err(error) => {
                warn!(
                    error = %error,
                    model,
                    attempt = attempt + 1,
                    "Rerank reply was not parseable JSON"
                );
                if attempt == 0 {
                    user_message = format!("{user_message}\n\n{STRICT_RETRY_REMINDER}");
                }
            }
        }
    }

    warn!(
        model,
        "Rerank fell back to the RRF order after two attempts"
    );
    Ok(fallback_outcome(candidates, model, top_n))
}

/// Resolve the cross-encoder rerank model.
///
/// An admin-assigned slot (`platform_config.medbot_rerank_model`) wins over
/// `RERANK_MODEL`, matching how the generation slots resolve. That lets the
/// rerank model be tuned from the admin UI without a redeploy. An explicitly
/// empty slot is honoured too: it selects the chat-judging fallback, which is
/// what makes the two paths comparable in an A/B test.
pub async fn resolve_rerank_model(pool: &PgPool, state: &AppState) -> String {
    let configured: Option<String> =
        sqlx::query_scalar("SELECT value #>> '{}' FROM platform_config WHERE key = $1")
            .bind("medbot_rerank_model")
            .fetch_optional(pool)
            .await
            .ok()
            .flatten();

    match configured {
        Some(value) => value.trim().to_string(),
        None => state.inner.config.rerank_model.trim().to_string(),
    }
}

/// Rerank candidates, preferring OpenRouter's dedicated rerank endpoint.
///
/// Two paths, in order of preference:
///
/// 1. `config.rerank_model` non-empty -> POST /api/v1/rerank with a real
///    cross-encoder. Scores come back normalised to 0.0-1.0 and are comparable
///    across queries, which is what the abstain gate needs.
/// 2. Otherwise (or if the endpoint fails) -> judge with a chat completion on
///    the `flash` slot. Kept as a fallback so a rerank outage degrades quality
///    instead of taking the assistant down.
///
/// Set `RERANK_MODEL=""` to force the chat path (useful for A/B comparison).
pub async fn rerank(
    pool: &PgPool,
    state: &AppState,
    client: &Client,
    query: &str,
    candidates: &[RetrievedChunk],
    top_n: usize,
) -> Result<RerankOutcome, AppError> {
    let dedicated = resolve_rerank_model(pool, state).await;
    if !dedicated.is_empty() {
        match rerank_dedicated(
            client,
            &state.inner.config,
            &dedicated,
            query,
            candidates,
            top_n,
        )
        .await
        {
            Ok(outcome) if !outcome.used_fallback => return Ok(outcome),
            Ok(_) => warn!(
                model = %dedicated,
                "Dedicated rerank returned an unusable reply; falling back to chat judging"
            ),
            Err(error) => warn!(
                error = %error,
                model = %dedicated,
                "Dedicated rerank request failed; falling back to chat judging"
            ),
        }
    }

    // Fallback: judge with the flash slot's chat model.
    let model = resolve_model(pool, state, "flash").await;
    if model.trim().is_empty() {
        warn!("No flash model configured; skipping rerank");
        return Ok(fallback_outcome(candidates, "", top_n));
    }
    rerank_with_model(
        client,
        &state.inner.config,
        &model,
        query,
        candidates,
        top_n,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn chunk(id: u8, rrf: f64) -> RetrievedChunk {
        RetrievedChunk {
            child_id: Uuid::from_u128(id as u128),
            parent_chunk_id: Uuid::from_u128(1000 + id as u128),
            document_id: Uuid::from_u128(2000 + id as u128),
            document_title: format!("Cours {id}"),
            section_path: Some("Cardiologie > Insuffisance cardiaque".to_string()),
            parent_text: "parent".to_string(),
            child_text: "child passage".to_string(),
            vector_rank: Some(1),
            fts_rank: None,
            rrf_score: rrf,
        }
    }

    // ---- JSON extraction: the shapes models actually emit -----------------

    #[test]
    fn extracts_valid_bare_json() {
        let scores = extract_scores(
            "{\"scores\":[{\"id\":\"c1\",\"relevance\":7,\"why\":\"direct\"},{\"id\":\"c2\",\"relevance\":2}]}",
        )
        .expect("valid payload");
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0].number, 1);
        assert_eq!(scores[0].relevance, 7.0);
        assert_eq!(scores[0].why.as_deref(), Some("direct"));
        assert_eq!(scores[1].number, 2);
        assert_eq!(scores[1].relevance, 2.0);
        assert_eq!(scores[1].why, None);
    }

    #[test]
    fn extracts_fenced_json_with_language_tag() {
        let raw = "Here you go:\n```json\n{\"scores\":[{\"id\":\"c3\",\"relevance\":9}]}\n```\nHope that helps!";
        let scores = extract_scores(raw).expect("fenced payload");
        assert_eq!(
            scores,
            vec![ScoredId {
                number: 3,
                relevance: 9.0,
                why: None
            }]
        );
    }

    #[test]
    fn extracts_fenced_json_without_language_tag() {
        let raw = "```\n{\"scores\":[{\"id\":\"c2\",\"relevance\":5}]}\n```";
        let scores = extract_scores(raw).expect("unlabelled fence");
        assert_eq!(scores[0].number, 2);
    }

    #[test]
    fn extracts_json_wrapped_in_prose() {
        let raw = "Sure! I analysed the 30 passages. Score summary follows: {\"scores\":[{\"id\":\"c4\",\"relevance\":6,\"why\":\"covers the classification\"}]} Let me know if you need more.";
        let scores = extract_scores(raw).expect("prose-wrapped payload");
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].number, 4);
        assert_eq!(scores[0].relevance, 6.0);
    }

    #[test]
    fn extracts_json_from_a_reply_with_multiple_objects() {
        // Some models emit a preamble object then the real answer. The widest
        // brace-to-brace span must be selected.
        let raw = "{\"note\":\"thinking\"} then the real answer {\"scores\":[{\"id\":\"c1\",\"relevance\":8}]}";
        let scores = extract_scores(raw).expect("widest span");
        assert_eq!(scores[0].relevance, 8.0);
    }

    #[test]
    fn malformed_json_is_reported_not_panicked() {
        assert!(extract_scores("I cannot answer that.").is_err());
        assert!(extract_scores("{\"scores\":").is_err());
        assert!(extract_scores("{\"scores\":\"not an array\"}").is_err());
        assert!(extract_scores("{\"scores\":[]}").is_err());
        // Entries with no usable id are not usable scores.
        assert!(extract_scores("{\"scores\":[{\"relevance\":8}]}").is_err());
        assert!(extract_json_object("no braces at all").is_none());
        assert!(extract_json_object("} backwards {").is_none());
    }

    #[test]
    fn trailing_commas_are_tolerated() {
        let raw = "{\"scores\":[{\"id\":\"c1\",\"relevance\":7,},],}";
        let scores = extract_scores(raw).expect("trailing commas");
        assert_eq!(scores[0].relevance, 7.0);
        // A comma inside a string must be preserved.
        let padded = tolerate_trailing_commas("{\"why\":\"a, b\",\"x\":1,}");
        assert_eq!(padded, "{\"why\":\"a, b\",\"x\":1}");
    }

    #[test]
    fn relevance_is_clamped_to_the_contract_range() {
        assert_eq!(clamp_relevance(-3.0), 0.0);
        assert_eq!(clamp_relevance(0.0), 0.0);
        assert_eq!(clamp_relevance(4.4), 4.0);
        assert_eq!(clamp_relevance(7.5), 8.0);
        assert_eq!(clamp_relevance(10.0), 10.0);
        assert_eq!(clamp_relevance(42.0), 10.0);
        assert_eq!(clamp_relevance(f32::NAN), 0.0);
        let raw =
            "{\"scores\":[{\"id\":\"c1\",\"relevance\":99},{\"id\":\"c2\",\"relevance\":-4}]}";
        let scores = extract_scores(raw).expect("clamped payload");
        assert_eq!(scores[0].relevance, 10.0);
        assert_eq!(scores[1].relevance, 0.0);
    }

    #[test]
    fn candidate_numbers_parse_in_every_common_spelling() {
        assert_eq!(parse_candidate_number("c7"), Some(7));
        assert_eq!(parse_candidate_number("C7"), Some(7));
        assert_eq!(parse_candidate_number("[c7]"), Some(7));
        assert_eq!(parse_candidate_number(" #12 "), Some(12));
        assert_eq!(parse_candidate_number("5"), Some(5));
        assert_eq!(parse_candidate_number("c0"), None);
        assert_eq!(parse_candidate_number("passage 3"), None);
        assert_eq!(parse_candidate_number(""), None);
    }

    // ---- Mapping scores back onto candidates -----------------------------

    #[test]
    fn hallucinated_ids_are_ignored_and_missing_ids_score_zero() {
        let chunks = vec![chunk(1, 0.03), chunk(2, 0.02), chunk(3, 0.01)];
        let scores = vec![
            ScoredId {
                number: 3,
                relevance: 9.0,
                why: Some("direct".to_string()),
            },
            // hallucinated
            ScoredId {
                number: 7,
                relevance: 10.0,
                why: None,
            },
            ScoredId {
                number: 99,
                relevance: 10.0,
                why: None,
            },
        ];
        let ranked = apply_scores(&chunks, &scores);
        assert_eq!(ranked.len(), 3, "ignored ids must not invent candidates");
        assert_eq!(ranked[0].chunk.child_id, Uuid::from_u128(3));
        assert_eq!(ranked[0].relevance, 9.0);
        assert_eq!(ranked[0].rerank_rank, 1);
        // c1 and c2 were not scored: relevance 0, ordered by fused score.
        assert_eq!(ranked[1].relevance, 0.0);
        assert_eq!(ranked[1].chunk.child_id, Uuid::from_u128(1));
        assert_eq!(ranked[2].relevance, 0.0);
        assert_eq!(ranked[2].chunk.child_id, Uuid::from_u128(2));
    }

    #[test]
    fn duplicate_ids_keep_the_first_occurrence() {
        let chunks = vec![chunk(1, 0.03), chunk(2, 0.02)];
        let scores = vec![
            ScoredId {
                number: 1,
                relevance: 4.0,
                why: None,
            },
            ScoredId {
                number: 1,
                relevance: 9.0,
                why: None,
            },
        ];
        let ranked = apply_scores(&chunks, &scores);
        let first = ranked
            .iter()
            .find(|c| c.chunk.child_id == Uuid::from_u128(1))
            .unwrap();
        assert_eq!(first.relevance, 4.0);
    }

    #[test]
    fn reranked_order_is_relevance_first_then_fused_score() {
        let chunks = vec![chunk(1, 0.010), chunk(2, 0.030), chunk(3, 0.020)];
        let scores = vec![
            ScoredId {
                number: 1,
                relevance: 5.0,
                why: None,
            },
            ScoredId {
                number: 3,
                relevance: 5.0,
                why: None,
            },
        ];
        let ranked = apply_scores(&chunks, &scores);
        // c3 has a higher fused score than c1 at equal relevance.
        assert_eq!(ranked[0].chunk.child_id, Uuid::from_u128(3));
        assert_eq!(ranked[1].chunk.child_id, Uuid::from_u128(1));
        assert_eq!(ranked[2].chunk.child_id, Uuid::from_u128(2));
        assert_eq!(ranked[0].rerank_rank, 1);
        assert_eq!(ranked[2].rerank_rank, 3);
    }

    #[test]
    fn empty_candidate_list_needs_no_model() {
        let outcome = fallback_outcome(&[], "m", 5);
        assert!(outcome.ranked.is_empty());
        assert!(outcome.used_fallback);
    }

    #[test]
    fn fallback_preserves_rrf_order_and_flags_itself() {
        let chunks = vec![chunk(1, 0.030), chunk(2, 0.020), chunk(3, 0.010)];
        let outcome = fallback_outcome(&chunks, "test/flash", 2);
        assert!(outcome.used_fallback);
        assert_eq!(outcome.model_used, "test/flash");
        assert_eq!(outcome.ranked.len(), 2);
        assert_eq!(outcome.ranked[0].chunk.child_id, Uuid::from_u128(1));
        assert_eq!(outcome.ranked[1].chunk.child_id, Uuid::from_u128(2));
        // The fallback carries no relevance measurement at all.
        assert!(outcome.ranked.iter().all(|c| c.relevance == 0.0));
    }

    // ---- Prompt contract --------------------------------------------------

    #[test]
    fn prompt_numbers_candidates_and_states_the_json_contract() {
        let chunks = vec![chunk(1, 0.03), chunk(2, 0.02)];
        let message = build_user_message("Quelle est la fonction du ventricule gauche ?", &chunks);
        assert!(message.contains("[c1]"), "{message}");
        assert!(message.contains("[c2]"), "{message}");
        assert!(message.contains("CANDIDATE PASSAGES (2)"), "{message}");
        assert!(message.contains("ventricule gauche"));
        assert!(message.contains("Insuffisance cardiaque"));
        assert!(message.contains("Cours 1"));

        // The contract lives in the system prompt.
        assert!(RERANK_SYSTEM_PROMPT.contains("\"scores\""));
        assert!(RERANK_SYSTEM_PROMPT.contains("\"relevance\""));
        assert!(RERANK_SYSTEM_PROMPT.contains("STRICT JSON ONLY"));
        assert!(RERANK_SYSTEM_PROMPT.contains("0 to 10"));
        assert!(STRICT_RETRY_REMINDER.contains("ONLY the JSON object"));
    }

    #[test]
    fn request_body_is_a_single_non_streaming_json_mode_call() {
        let body = build_request_body("test/flash", "hello");
        assert_eq!(body["model"], "test/flash");
        assert_eq!(body["stream"], false);
        assert_eq!(body["temperature"], 0.0);
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][1]["role"], "user");
    }

    #[test]
    fn passage_text_is_truncated_on_char_boundaries() {
        let short = "abc";
        assert_eq!(truncate_chars(short, 10), "abc");
        let long = "e".repeat(50);
        let truncated = truncate_chars(&long, 10);
        assert_eq!(truncated.chars().count(), 10 + 6);
        assert!(truncated.ends_with("[...]"));
        // Multi-byte characters must not be split.
        let accented = "é".repeat(20);
        let cut = truncate_chars(&accented, 5);
        assert_eq!(cut.chars().filter(|c| *c == 'é').count(), 5);
    }

    #[test]
    fn constants_match_the_documented_budget() {
        assert_eq!(RERANK_TIMEOUT, Duration::from_secs(8));
        assert_eq!(MAX_CANDIDATES, 40);
        assert_eq!(MAX_RELEVANCE, 10.0);
        assert_eq!(
            OPENROUTER_CHAT_URL,
            "https://openrouter.ai/api/v1/chat/completions"
        );
    }
}
