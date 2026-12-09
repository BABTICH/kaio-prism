//! OpenRouter embedding client for the RAG v2 pipeline.
//!
//! This mirrors the behaviour proven in production by
//! `crate::services::rag_service`: same endpoint (`/api/v1/embeddings`), same
//! model knob (`config.embedding_model`, `qwen/qwen3-embedding-8b`), same
//! dimension check (`config.embedding_dims`, 1024 via Matryoshka), same bearer
//! auth (`config.openrouter_api_key`). It adds the two things v1 lacked:
//!
//! * **retry with exponential backoff** on 429 / 5xx / network errors, so a
//!   transient provider hiccup does not turn into a degraded answer, and
//! * an explicit, testable **query/document asymmetry**: instruction-aware
//!   models (Qwen3-Embedding) expect `Instruct: <task>\nQuery: <query>` for
//!   queries while documents are embedded raw. Mixing that up silently costs
//!   recall, so the formatting lives in one unit-tested function.
//!
//! The model and its dimensions are pinned by the database schema
//! (`rag_v2_child_chunks.embedding vector(1024)`); changing them here without a
//! migration makes every insert fail, so `embedding_dims` is validated on
//! *every* returned vector rather than trusted.

use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::{config::AppConfig, error::AppError};

/// OpenRouter's embeddings endpoint.
pub const OPENROUTER_EMBEDDINGS_URL: &str = "https://openrouter.ai/api/v1/embeddings";

/// Total attempts (first try included) before an embedding call gives up.
pub const EMBEDDING_ATTEMPTS: u32 = 3;

/// Base delay for the exponential backoff between attempts.
pub const EMBEDDING_RETRY_BASE: Duration = Duration::from_millis(400);

/// Per-attempt timeout. An embedding batch is a small payload, but the provider
/// queues on load spikes; 30s is generous without hanging a request for
/// minutes.
pub const EMBEDDING_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
    #[serde(default)]
    index: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

/// How the document/query asymmetry is rendered for the model.
///
/// Instruction-aware embedding models are trained on
/// `Instruct: <task description>\nQuery: <query>` for the short side of the
/// pair. Documents are embedded as-is. An empty instruction disables the
/// wrapper entirely (correct for non-instruction models such as
/// `openai/text-embedding-3-large`).
pub fn format_query_text(instruction: &str, query: &str) -> String {
    let instruction = instruction.trim();
    if instruction.is_empty() {
        query.to_string()
    } else {
        format!("Instruct: {instruction}\nQuery: {query}")
    }
}

/// Formats a float slice as a Postgres pgvector literal: `[0.1,-0.2,...]`.
///
/// Bit-identical to `rag_service::RagService::format_pgvector` so a vector
/// formatted by either pipeline means the same thing.
pub fn format_pgvector(vector: &[f32]) -> String {
    let mut s = String::with_capacity(vector.len() * 10 + 2);
    s.push('[');
    for (i, v) in vector.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&v.to_string());
    }
    s.push(']');
    s
}

/// Whether an HTTP status is worth retrying.
///
/// 429 (rate limited) and every 5xx are transient by definition. Everything
/// else - bad model name, bad key, malformed input - fails identically on the
/// next attempt, so it is surfaced immediately instead of burning the caller's
/// latency budget.
pub fn is_retryable_status(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

/// Backoff delay before attempt `attempt` (0-based): 400ms, 800ms, 1600ms, ...
pub fn backoff_delay(attempt: u32) -> Duration {
    EMBEDDING_RETRY_BASE * 2u32.saturating_pow(attempt.min(5))
}

/// Validate and normalise the provider response.
///
/// Extracted from the network call so the ordering and dimension contract can
/// be unit-tested without a provider.
fn collect_vectors(
    mut items: Vec<EmbeddingItem>,
    expected_len: usize,
    expected_dims: usize,
    model: &str,
) -> Result<Vec<Vec<f32>>, AppError> {
    // OpenRouter may return items in any order; `index` is the only reliable
    // mapping back to the input list.
    items.sort_by_key(|item| item.index);

    if items.len() != expected_len {
        return Err(AppError::internal(format!(
            "Embedding count mismatch from {model}: requested {expected_len} inputs, received {} vectors",
            items.len()
        )));
    }

    let mut vectors = Vec::with_capacity(items.len());
    for item in items {
        if item.embedding.len() != expected_dims {
            return Err(AppError::internal(format!(
                "Embedding dimension mismatch: {model} returned {} dims, expected {expected_dims} (check EMBEDDING_DIMS matches the vector column width)",
                item.embedding.len()
            )));
        }
        if item.embedding.iter().any(|v| !v.is_finite()) {
            return Err(AppError::internal(format!(
                "Embedding from {model} contains a non-finite component (NaN or infinity)"
            )));
        }
        vectors.push(item.embedding);
    }
    Ok(vectors)
}

/// Request embeddings for a batch of texts from OpenRouter.
///
/// Texts are sent **verbatim**: this is the document side of the asymmetry.
/// Use [`embed_query`] for the query side.
pub async fn embed_documents(
    client: &Client,
    config: &AppConfig,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, AppError> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }

    if config.embedding_model.trim().is_empty() {
        return Err(AppError::internal(
            "EMBEDDING_MODEL is empty: refusing to embed with a blank model name",
        ));
    }

    let body = EmbeddingRequest {
        model: config.embedding_model.trim(),
        input: texts,
        dimensions: config.embedding_dims,
    };

    let mut last_error: Option<AppError> = None;

    for attempt in 0..EMBEDDING_ATTEMPTS {
        if attempt > 0 {
            tokio::time::sleep(backoff_delay(attempt - 1)).await;
        }

        let send = client
            .post(OPENROUTER_EMBEDDINGS_URL)
            .bearer_auth(&config.openrouter_api_key)
            .json(&body)
            .send();

        let response = match tokio::time::timeout(EMBEDDING_TIMEOUT, send).await {
            Err(_elapsed) => {
                warn!(
                    attempt = attempt + 1,
                    "OpenRouter embeddings request timed out; retrying"
                );
                last_error = Some(AppError::internal(
                    "OpenRouter embeddings request timed out".to_string(),
                ));
                continue;
            }
            Ok(Err(e)) => {
                warn!(
                    attempt = attempt + 1,
                    error = %e,
                    "OpenRouter embeddings transport error; retrying"
                );
                last_error = Some(AppError::internal(format!(
                    "Failed to connect to OpenRouter embeddings: {e}"
                )));
                continue;
            }
            Ok(Ok(response)) => response,
        };

        let status = response.status();
        if !status.is_success() {
            let err_body = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            if is_retryable_status(status.as_u16()) {
                warn!(
                    attempt = attempt + 1,
                    status = status.as_u16(),
                    "OpenRouter embeddings returned a retryable status"
                );
                last_error = Some(AppError::internal(format!(
                    "OpenRouter embedding error ({status}): {err_body}"
                )));
                continue;
            }
            return Err(AppError::internal(format!(
                "OpenRouter embedding error ({status}): {err_body}"
            )));
        }

        let parsed: EmbeddingResponse = response.json().await.map_err(|e| {
            AppError::internal(format!(
                "Failed to parse OpenRouter embedding response: {e}"
            ))
        })?;

        return collect_vectors(
            parsed.data,
            texts.len(),
            config.embedding_dims,
            &config.embedding_model,
        );
    }

    Err(last_error.unwrap_or_else(|| {
        AppError::internal("OpenRouter embeddings failed after every retry".to_string())
    }))
}

/// Embed a single search query with the instruction prefix applied.
pub async fn embed_query(
    client: &Client,
    config: &AppConfig,
    query: &str,
) -> Result<Vec<f32>, AppError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(AppError::BadRequest(
            "Cannot embed an empty query".to_string(),
        ));
    }

    let texts = vec![format_query_text(
        &config.embedding_query_instruction,
        trimmed,
    )];
    let mut vectors = embed_documents(client, config, &texts).await?;
    vectors
        .pop()
        .ok_or_else(|| AppError::internal("No embedding returned for query"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(index: usize, dims: usize, first: f32) -> EmbeddingItem {
        let mut embedding = vec![0.0_f32; dims];
        embedding[0] = first;
        EmbeddingItem { embedding, index }
    }

    #[test]
    fn pgvector_format_matches_postgres_literal() {
        assert_eq!(
            format_pgvector(&[0.123, -0.456, 0.789]),
            "[0.123,-0.456,0.789]"
        );
        assert_eq!(format_pgvector(&[]), "[]");
        assert_eq!(format_pgvector(&[1.0]), "[1]");
        let literal = format_pgvector(&[0.5, -1.0, 2.25]);
        assert!(literal.starts_with('[') && literal.ends_with(']'));
        assert_eq!(literal.matches(',').count(), 2);
    }

    #[test]
    fn pgvector_format_keeps_full_precision_for_1024_dims() {
        let vector: Vec<f32> = (0..1024).map(|i| (i as f32) / 1024.0).collect();
        let literal = format_pgvector(&vector);
        assert_eq!(literal.matches(',').count(), 1023);
        assert!(literal.contains("0.99902344"), "{literal}");
    }

    #[test]
    fn query_gets_instruction_prefix_and_documents_stay_raw() {
        assert_eq!(
            format_query_text("retrieve medical passages", "anatomie"),
            "Instruct: retrieve medical passages\nQuery: anatomie"
        );
        // Empty / whitespace instruction disables the wrapper entirely.
        assert_eq!(format_query_text("", "anatomie"), "anatomie");
        assert_eq!(format_query_text("   ", "anatomie"), "anatomie");
        // The document path never applies an instruction at all.
        let document = "Le ventricule gauche ejecte le sang dans l'aorte.";
        assert_eq!(format_query_text("", document), document);
        assert!(!format_query_text("", document).starts_with("Instruct:"));
    }

    #[test]
    fn retry_policy_covers_429_and_5xx_only() {
        assert!(is_retryable_status(429));
        assert!(is_retryable_status(500));
        assert!(is_retryable_status(502));
        assert!(is_retryable_status(503));
        assert!(is_retryable_status(599));
        assert!(!is_retryable_status(400));
        assert!(!is_retryable_status(401));
        assert!(!is_retryable_status(404));
        assert!(!is_retryable_status(422));
        assert!(!is_retryable_status(200));
    }

    #[test]
    fn backoff_grows_exponentially() {
        assert_eq!(backoff_delay(0), Duration::from_millis(400));
        assert_eq!(backoff_delay(1), Duration::from_millis(800));
        assert_eq!(backoff_delay(2), Duration::from_millis(1600));
        // Saturation guard: an absurd attempt count must not overflow.
        assert!(backoff_delay(64) <= Duration::from_secs(400));
        assert_eq!(EMBEDDING_ATTEMPTS, 3);
    }

    #[test]
    fn response_items_are_sorted_by_index() {
        let items = vec![item(2, 4, 3.0), item(0, 4, 1.0), item(1, 4, 2.0)];
        let vectors = collect_vectors(items, 3, 4, "test/model").expect("valid response");
        assert_eq!(vectors.len(), 3);
        assert_eq!(vectors[0][0], 1.0);
        assert_eq!(vectors[1][0], 2.0);
        assert_eq!(vectors[2][0], 3.0);
    }

    #[test]
    fn dimension_mismatch_is_a_clear_error() {
        let items = vec![item(0, 768, 1.0)];
        let err = collect_vectors(items, 1, 1024, "qwen/qwen3-embedding-8b")
            .expect_err("768 dims must be rejected when 1024 are expected");
        let message = err.to_string();
        assert!(message.contains("768"), "{message}");
        assert!(message.contains("1024"), "{message}");
        assert!(message.contains("EMBEDDING_DIMS"), "{message}");
    }

    #[test]
    fn item_count_mismatch_is_rejected() {
        let items = vec![item(0, 4, 1.0)];
        let err = collect_vectors(items, 2, 4, "test/model")
            .expect_err("one vector for two inputs must be rejected");
        assert!(err.to_string().contains("requested 2"), "{err}");
    }

    #[test]
    fn non_finite_components_are_rejected() {
        let mut bad = item(0, 4, 1.0);
        bad.embedding[3] = f32::NAN;
        let err = collect_vectors(vec![bad], 1, 4, "test/model")
            .expect_err("NaN must never reach pgvector");
        assert!(err.to_string().contains("non-finite"), "{err}");
    }

    #[tokio::test]
    async fn empty_document_batch_short_circuits_without_network() {
        let config =
            crate::config::AppConfig::for_tests("postgres://unused/unused", "redis://unused");
        let client = Client::new();
        let result = embed_documents(&client, &config, &[]).await;
        assert!(matches!(result, Ok(v) if v.is_empty()));
    }

    #[tokio::test]
    async fn empty_query_is_rejected_before_any_network_call() {
        let config =
            crate::config::AppConfig::for_tests("postgres://unused/unused", "redis://unused");
        let client = Client::new();
        let err = embed_query(&client, &config, "   ")
            .await
            .expect_err("blank query must be rejected");
        assert!(matches!(err, AppError::BadRequest(_)));
    }
}
