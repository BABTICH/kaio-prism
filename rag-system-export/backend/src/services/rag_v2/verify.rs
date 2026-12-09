//! RAG v2 claim verifier: the independent model that decides whether the
//! cited passage really supports each factual sentence of an answer.
//!
//! The verifier is deliberately separate from the generator: a model cannot
//! be trusted to police itself, and the whole zero-hallucination guarantee
//! rests on this second opinion.
//!
//! Failure policy: every failure mode that does not produce a clean,
//! conclusive verdict - timeout, HTTP error, provider error, malformed JSON
//! after one retry - yields a report with inconclusive set to true and passed
//! set to false. The grounding layer turns that into an abstention. Nothing
//! here may make a broken verification look like a passing one.

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::AppConfig;

use super::grounding::{
    CitationId, ClaimVerdict, ClaimVerdictKind, HydratedPassage, VerificationReport,
};

// Re-exported so callers can build a fail-closed report without reaching into
// the grounding module.
pub use super::grounding::VerificationReport as VerifierReport;
use super::prompts;

/// OpenRouter chat-completions endpoint (same provider as the rest of the app).
pub const VERIFICATION_ENDPOINT: &str = "https://openrouter.ai/api/v1/chat/completions";

/// Hard timeout for a verification round-trip.
///
/// The verifier runs on a reasoning model, which emits 100-550 hidden reasoning
/// tokens before its JSON. Measured p50 is ~1.5s and p99 is ~4s, but a cold
/// provider or a long answer pushes well past that, and the old 15s budget
/// turned those slow-but-fine runs into `verifier_unavailable` abstentions
/// (observed: roughly 1 in 5 requests refused while the answer was correct and
/// the verifier simply had not finished).
///
/// 30s is above the worst observed round-trip and still bounded, so a genuinely
/// dead provider fails the turn instead of hanging it.
pub const VERIFY_TIMEOUT: Duration = Duration::from_secs(30);

/// Output budget for one verification round-trip.
///
/// This is a HARD cap that includes the model's hidden reasoning tokens. On a
/// reasoning model `max_tokens` is spent on the reasoning preamble before the
/// first visible character, so a budget sized only for the JSON answer is
/// consumed by thinking and the reply comes back with
/// `finish_reason: "length"` and `content: null` — which the parser (correctly)
/// records as "no assistant content".
///
/// Measured on `deepseek/deepseek-v4.1-flash` with a realistic verifier prompt
/// (a full answer plus six passages): 1,600-2,200 reasoning tokens, with a wide
/// spread across providers. The old 2,000 cap was therefore consumed by the
/// preamble on nearly every request and the reply came back with
/// `finish_reason: "length"` and `content: null` — the single most common cause
/// of `verifier_unavailable` abstentions.
///
/// 8,000 covers the p100 of the reasoning preamble with room for the JSON
/// verdicts, and still bounds a pathological run so the request cannot hang the
/// turn. This is a ceiling, not a target: a normal verification stops well below
/// it.
pub const VERIFY_MAX_TOKENS: i64 = 8_000;

/// Verifier temperature. Zero: the same answer must get the same verdict.
pub const VERIFY_TEMPERATURE: f32 = 0.0;

/// Wire-format view of one claim as the verifier model emits it.
#[derive(Debug, Clone, Deserialize)]
struct RawClaim {
    #[serde(default)]
    text: String,
    #[serde(default)]
    citation: Option<String>,
    #[serde(default)]
    verdict: String,
}

/// Wire-format view of the verifier's JSON payload.
#[derive(Debug, Clone, Deserialize)]
struct RawReport {
    #[serde(default)]
    claims: Option<Vec<RawClaim>>,
}

/// Everything the verifier needs to reach OpenRouter.
///
/// A dedicated struct instead of a whole AppConfig keeps this module testable
/// and makes the fail-closed path independent of unrelated configuration.
#[derive(Debug, Clone)]
pub struct VerifierConfig {
    /// Overrides [VERIFICATION_ENDPOINT] when set (tests, or a future
    /// self-hosted OpenRouter-compatible gateway).
    pub endpoint: Option<String>,
    /// OPENROUTER_API_KEY.
    pub openrouter_api_key: String,
    /// Sent as HTTP-Referer, as the rest of the app does.
    pub frontend_url: String,
}

impl VerifierConfig {
    /// Build the verifier config from the application config.
    pub fn from_app_config(config: &AppConfig) -> Self {
        Self {
            endpoint: None,
            openrouter_api_key: config.openrouter_api_key.clone(),
            frontend_url: config.frontend_url.clone(),
        }
    }

    /// The endpoint actually used.
    pub fn endpoint(&self) -> &str {
        self.endpoint.as_deref().unwrap_or(VERIFICATION_ENDPOINT)
    }
}

/// Why one verification round-trip produced no usable verdict.
#[derive(Debug, Clone)]
pub enum VerifierError {
    /// The request or the response body timed out.
    Timeout,
    /// The request never reached a response.
    Transport(String),
    /// OpenRouter answered with an error status.
    Upstream(String),
    /// The response had no usable claims array.
    Malformed(String),
}

impl std::fmt::Display for VerifierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => write!(
                f,
                "verification timed out after {}s",
                VERIFY_TIMEOUT.as_secs()
            ),
            Self::Transport(detail) => write!(f, "transport error: {detail}"),
            Self::Upstream(detail) => write!(f, "upstream error: {detail}"),
            Self::Malformed(detail) => write!(f, "malformed verifier output: {detail}"),
        }
    }
}
/// Extract the citation markers of an answer, in order of appearance.
///
/// Returns the raw labels (c1, c10) without brackets, deduplicated. Markers
/// that cannot exist (c0) are still returned so the verifier can treat them
/// as un-cited rather than have them silently disappear.
pub fn extract_citation_markers(answer: &str) -> Vec<String> {
    prompts::extract_citation_markers(answer)
}

/// Remove the sentences the report judged unsupported or uncited.
///
/// Used only on the repair path and for logging: the authoritative check is a
/// fresh verification of whatever survives. Sentences are split on terminal
/// punctuation and line breaks, and both sides are compared on a
/// whitespace-normalised form, so a verifier that quoted a sentence without
/// its bullet still matches.
pub fn strip_unsupported_sentences(answer: &str, report: &VerificationReport) -> (String, usize) {
    let flagged: Vec<String> = report
        .claims
        .iter()
        .filter(|claim| !claim.verdict.is_supported())
        .map(|claim| normalize_sentence(&claim.text))
        .filter(|key| !key.is_empty())
        .collect();
    if flagged.is_empty() {
        return (answer.to_string(), 0);
    }

    let mut kept = String::new();
    let mut removed = 0usize;
    for sentence in split_sentences(answer) {
        let key = normalize_sentence(&sentence);
        let hit = flagged
            .iter()
            .any(|flagged_key| !key.is_empty() && (key.contains(flagged_key.as_str())));
        if hit {
            removed += 1;
            continue;
        }
        kept.push_str(&sentence);
    }
    (kept.trim().to_string(), removed)
}

/// Split an answer into sentences, keeping the trailing punctuation.
fn split_sentences(answer: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    for ch in answer.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') {
            sentences.push(std::mem::take(&mut current));
        }
    }
    if !current.trim().is_empty() {
        sentences.push(current);
    }
    sentences
}

/// Whitespace-normalised sentence, used for matching only.
fn normalize_sentence(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_for_log(text: &str) -> String {
    const MAX: usize = 400;
    let trimmed = text.trim();
    if trimmed.chars().count() <= MAX {
        return trimmed.to_string();
    }
    let head: String = trimmed.chars().take(MAX).collect();
    format!("{head}...")
}

/// Pull choices[0].message.content out of a chat-completions response.
pub fn extract_message_content(raw: &str) -> Option<String> {
    let value: Value = serde_json::from_str(raw).ok()?;
    let content = value
        .get("choices")?
        .get(0)?
        .get("message")?
        .get("content")?;
    match content {
        Value::String(text) => Some(text.clone()),
        // Some providers return content parts rather than a plain string.
        Value::Array(parts) => {
            let joined: String = parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("");
            if joined.is_empty() {
                None
            } else {
                Some(joined)
            }
        }
        _ => None,
    }
}
/// Parse the verifier's JSON payload into claim verdicts.
///
/// Tolerates markdown fences and prose around the object (models add both):
/// the first { to the last } is tried, then the whole string, then a bare
/// array. Returns None when there is no parseable claims payload, which the
/// caller turns into an inconclusive report.
pub fn parse_verification_json(raw: &str) -> Option<Vec<ClaimVerdict>> {
    for candidate in json_candidates(raw) {
        if let Ok(report) = serde_json::from_str::<RawReport>(&candidate) {
            if let Some(claims) = report.claims {
                return Some(claims.into_iter().filter_map(to_verdict).collect());
            }
        }
        // Some models answer with the array directly.
        if let Ok(claims) = serde_json::from_str::<Vec<RawClaim>>(&candidate) {
            return Some(claims.into_iter().filter_map(to_verdict).collect());
        }
    }
    None
}

/// Candidate JSON substrings, most specific first.
fn json_candidates(raw: &str) -> Vec<String> {
    let mut candidates = Vec::new();
    let unfenced = strip_markdown_fences(raw);
    if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if start < end {
            candidates.push(unfenced[start..=end].to_string());
        }
    }
    let trimmed = unfenced.trim();
    if !trimmed.is_empty() && !candidates.iter().any(|candidate| candidate == trimmed) {
        candidates.push(trimmed.to_string());
    }
    candidates
}

/// Keep only the contents of fenced blocks; fall back to the raw text when
/// the model did not fence anything.
fn strip_markdown_fences(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_fence = false;
    for line in raw.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    if out.trim().is_empty() {
        raw.to_string()
    } else {
        out
    }
}

/// Convert one raw claim, dropping entries with no usable verdict.
fn to_verdict(raw: RawClaim) -> Option<ClaimVerdict> {
    let verdict = ClaimVerdictKind::parse(&raw.verdict)?;
    let text = raw.text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    let citation = raw
        .citation
        .map(|value| strip_brackets(&value))
        .filter(|value| !value.is_empty())
        .map(CitationId);
    Some(ClaimVerdict {
        text,
        citation,
        verdict,
    })
}

/// Normalise a wire citation such as [c2] to c2.
fn strip_brackets(value: &str) -> String {
    let trimmed = value.trim();
    let trimmed = trimmed
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(trimmed);
    trimmed.trim().to_ascii_lowercase()
}
/// Ask the verifier model whether every claim in an answer is supported by
/// the passages it cites.
///
/// Never returns an error for a verifier-side problem: a transport failure, an
/// HTTP error or unparsable JSON after one retry yields
/// [VerificationReport::inconclusive], which the caller must treat as an
/// abstention. The Err arm only ever carries an internal programming error.
pub async fn verify_answer(
    http_client: &reqwest::Client,
    config: &VerifierConfig,
    model: &str,
    answer: &str,
    passages: &[HydratedPassage],
) -> Result<VerificationReport, crate::error::AppError> {
    if passages.is_empty() {
        return Ok(VerificationReport::inconclusive(
            "no passages to verify against",
        ));
    }
    let context = super::grounding::CitationContext::new(passages.to_vec());
    let request = prompts::build_verifier_prompt(answer, &context);

    match request_verdicts(http_client, config, model, &request).await {
        Ok(report) => Ok(report),
        Err(first_error) => {
            // A timeout means the provider was slow, not wrong: retrying the
            // identical request usually times out again and doubles the user's
            // wait before the same abstention. Only retry failures that might
            // genuinely succeed on a second attempt (a 5xx, a malformed reply,
            // a dropped connection).
            if matches!(first_error, VerifierError::Timeout) {
                tracing::warn!(
                    error = %first_error,
                    "RAG v2 verifier timed out; not retrying (a slow provider fails the same way twice)"
                );
                return Ok(VerificationReport::inconclusive(format!(
                    "verifier timed out after {}s",
                    VERIFY_TIMEOUT.as_secs()
                )));
            }
            tracing::warn!(error = %first_error, "RAG v2 verifier call failed; retrying once");
            match request_verdicts(http_client, config, model, &request).await {
                Ok(report) => Ok(report),
                Err(second_error) => Ok(VerificationReport::inconclusive(format!(
                    "verifier unavailable: {first_error}; retry: {second_error}"
                ))),
            }
        }
    }
}

/// One verification round-trip: send, extract, parse, fail closed.
pub async fn request_verdicts(
    http_client: &reqwest::Client,
    config: &VerifierConfig,
    model: &str,
    request: &prompts::VerifierPrompt,
) -> Result<VerificationReport, VerifierError> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            { "role": "system", "content": request.system_prompt },
            { "role": "user", "content": request.user_message },
        ],
        "stream": false,
        "temperature": VERIFY_TEMPERATURE,
        "max_tokens": VERIFY_MAX_TOKENS,
    });

    let mut builder = http_client
        .post(config.endpoint())
        .bearer_auth(&config.openrouter_api_key)
        .header("X-Title", "Medosa RAG v2 Verifier")
        .json(&body);
    if !config.frontend_url.trim().is_empty() {
        builder = builder.header("HTTP-Referer", &config.frontend_url);
    }

    let response = tokio::time::timeout(VERIFY_TIMEOUT, builder.send())
        .await
        .map_err(|_| VerifierError::Timeout)?
        .map_err(|error| VerifierError::Transport(err_chain(&error)))?;

    let status = response.status();
    let text = tokio::time::timeout(VERIFY_TIMEOUT, response.text())
        .await
        .map_err(|_| VerifierError::Timeout)?
        .map_err(|error| VerifierError::Transport(err_chain(&error)))?;

    if !status.is_success() {
        return Err(VerifierError::Upstream(format!(
            "HTTP {status}: {}",
            truncate_for_log(&text)
        )));
    }

    let content = extract_message_content(&text).ok_or_else(|| {
        VerifierError::Malformed(format!("no assistant content: {}", truncate_for_log(&text)))
    })?;
    let claims = parse_verification_json(&content).ok_or_else(|| {
        VerifierError::Malformed(format!("unparsable claims: {}", truncate_for_log(&content)))
    })?;
    Ok(VerificationReport::from_claims(claims))
}

/// Walk the reqwest/source error chain into one readable line.
fn err_chain(error: &dyn std::error::Error) -> String {
    let mut parts = vec![error.to_string()];
    let mut source = error.source();
    while let Some(inner) = source {
        let text = inner.to_string();
        if !parts.contains(&text) {
            parts.push(text);
        }
        source = inner.source();
    }
    parts.join(": ")
}

/// Short summary of a verification, for the SSE verification event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationSummary {
    /// Claims judged supported.
    pub supported: usize,
    /// Claims judged unsupported.
    pub unsupported: usize,
    /// Claims without a valid citation.
    pub uncited: usize,
    /// True only for a clean, conclusive pass.
    pub passed: bool,
    /// True when the verifier itself could not deliver a verdict.
    pub inconclusive: bool,
}

impl From<&VerificationReport> for VerificationSummary {
    fn from(report: &VerificationReport) -> Self {
        Self {
            supported: report.supported,
            unsupported: report.unsupported,
            uncited: report.uncited,
            passed: report.passed,
            inconclusive: report.inconclusive,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn claim(text: &str, citation: Option<&str>, verdict: ClaimVerdictKind) -> ClaimVerdict {
        ClaimVerdict {
            text: text.to_string(),
            citation: citation.map(|value| CitationId(value.to_string())),
            verdict,
        }
    }

    #[test]
    fn parses_plain_json() {
        let raw = r#"{"claims":[{"text":"A.","citation":"c1","verdict":"supported"}]}"#;
        let claims = parse_verification_json(raw).expect("parsed");
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].verdict, ClaimVerdictKind::Supported);
        assert_eq!(claims[0].citation.as_ref().unwrap().as_str(), "c1");
    }

    #[test]
    fn parses_fenced_json() {
        let raw = "```json\n{\"claims\":[{\"text\":\"B.\",\"citation\":\"c2\",\"verdict\":\"uncited\"}]}\n```";
        let claims = parse_verification_json(raw).expect("parsed");
        assert_eq!(claims[0].verdict, ClaimVerdictKind::Uncited);
        assert_eq!(claims[0].citation.as_ref().unwrap().as_str(), "c2");
    }

    #[test]
    fn parses_json_embedded_in_prose() {
        let raw = "Sure! My verdict: {\"claims\":[{\"text\":\"C.\",\"citation\":\"c1\",\"verdict\":\"unsupported\"}]} Thanks.";
        let claims = parse_verification_json(raw).expect("parsed");
        assert_eq!(claims[0].verdict, ClaimVerdictKind::Unsupported);
    }

    #[test]
    fn parses_a_bare_array() {
        let raw = r#"[{"text":"D.","citation":"c3","verdict":"supported"}]"#;
        let claims = parse_verification_json(raw).expect("parsed");
        assert_eq!(claims[0].text, "D.");
    }

    #[test]
    fn rejects_malformed_json() {
        assert!(parse_verification_json("{\"claims\": [ {").is_none());
        assert!(parse_verification_json("not json at all").is_none());
        assert!(parse_verification_json("{\"result\": []}").is_none());
    }

    #[test]
    fn rejects_empty_output() {
        assert!(parse_verification_json("").is_none());
        assert!(parse_verification_json("   ").is_none());
        assert!(parse_verification_json("{}").is_none());
    }

    #[test]
    fn drops_claims_without_a_known_verdict() {
        let raw =
            r#"{"claims":[{"text":"E.","verdict":"maybe"},{"text":"F.","verdict":"supported"}]}"#;
        let claims = parse_verification_json(raw).expect("parsed");
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].text, "F.");
    }

    #[test]
    fn an_empty_claims_list_is_inconclusive_not_passing() {
        let report = VerificationReport::from_claims(Vec::new());
        assert!(report.inconclusive);
        assert!(!report.passed);
    }

    #[test]
    fn a_report_passes_only_when_every_claim_is_supported() {
        let passing = VerificationReport::from_claims(vec![
            claim("a", Some("c1"), ClaimVerdictKind::Supported),
            claim("b", Some("c2"), ClaimVerdictKind::Supported),
        ]);
        assert!(passing.passed);
        assert!(!passing.inconclusive);
        assert_eq!(passing.supported, 2);

        let failing = VerificationReport::from_claims(vec![
            claim("a", Some("c1"), ClaimVerdictKind::Supported),
            claim("b", Some("c1"), ClaimVerdictKind::Unsupported),
        ]);
        assert!(!failing.passed);
        assert_eq!(failing.unsupported, 1);
        assert_eq!(failing.flagged_count(), 1);
    }

    #[test]
    fn uncited_claims_never_pass() {
        let report =
            VerificationReport::from_claims(vec![claim("a", None, ClaimVerdictKind::Uncited)]);
        assert!(!report.passed);
        assert_eq!(report.uncited, 1);
    }

    #[test]
    fn an_inconclusive_report_never_passes() {
        let report = VerificationReport::inconclusive("timeout");
        assert!(report.inconclusive);
        assert!(!report.passed);
        assert!(report.claims[0].text.contains("timeout"));
    }

    #[test]
    fn extracts_citation_markers_in_order() {
        let markers = extract_citation_markers("A [c1]. B [c2], C [c10] and again [c1].");
        assert_eq!(markers, vec!["c1", "c2", "c10"]);
        assert!(extract_citation_markers("no citations here").is_empty());
    }

    #[test]
    fn strips_unsupported_sentences() {
        let report = VerificationReport::from_claims(vec![
            claim(
                "Le seuil est de 200 mmHg.",
                Some("c1"),
                ClaimVerdictKind::Unsupported,
            ),
            claim(
                "Le traitement repose sur les IEC.",
                Some("c1"),
                ClaimVerdictKind::Supported,
            ),
        ]);
        let answer = "Le seuil est de 200 mmHg. Le traitement repose sur les IEC.";
        let (kept, removed) = strip_unsupported_sentences(answer, &report);
        assert_eq!(removed, 1);
        assert_eq!(kept, "Le traitement repose sur les IEC.");
    }

    #[test]
    fn strip_with_nothing_flagged_is_the_identity() {
        let report =
            VerificationReport::from_claims(vec![claim("ok.", None, ClaimVerdictKind::Supported)]);
        let (kept, removed) = strip_unsupported_sentences("ok.", &report);
        assert_eq!(removed, 0);
        assert_eq!(kept, "ok.");
    }

    #[test]
    fn extracts_content_from_a_chat_completion_response() {
        let raw = r#"{"choices":[{"message":{"role":"assistant","content":"{\"claims\":[]}"}}]}"#;
        assert_eq!(extract_message_content(raw).unwrap(), "{\"claims\":[]}");
        assert!(extract_message_content("{\"choices\":[]}").is_none());
    }

    #[test]
    fn summary_mirrors_the_report() {
        let report =
            VerificationReport::from_claims(vec![claim("a", None, ClaimVerdictKind::Supported)]);
        let summary = VerificationSummary::from(&report);
        assert_eq!(summary.supported, 1);
        assert!(summary.passed);
    }

    #[test]
    fn verifier_timeout_allows_for_a_reasoning_model() {
        // Guards the regression that made ~1 request in 5 abstain with
        // verifier_unavailable: the budget must exceed the observed p99 for a
        // reasoning model (seconds) but stay bounded.
        assert!(VERIFY_TIMEOUT >= Duration::from_secs(20));
        assert!(VERIFY_TIMEOUT <= Duration::from_secs(60));
    }

    #[test]
    fn verifier_token_budget_covers_the_reasoning_preamble() {
        // max_tokens includes hidden reasoning tokens, so a budget sized only
        // for the JSON answer truncates to content:null and the request
        // abstains. This must stay comfortably above the reasoning preamble.
        // A realistic verifier prompt spends 1,600-2,200 tokens reasoning
        // before the first byte of JSON, so anything near that bound truncates.
        const { assert!(VERIFY_MAX_TOKENS >= 8_000) };
        const { assert!(VERIFY_MAX_TOKENS <= 16_000) };
    }

    #[test]
    fn verifier_config_defaults_to_the_openrouter_endpoint() {
        let config = VerifierConfig {
            endpoint: None,
            openrouter_api_key: "key".to_string(),
            frontend_url: String::new(),
        };
        assert_eq!(config.endpoint(), VERIFICATION_ENDPOINT);
    }
}
