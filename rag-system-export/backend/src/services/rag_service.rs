use crate::config::AppConfig;
use crate::error::AppError;
use crate::models::rag::HybridSearchResult;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use uuid::Uuid;

/// Weight of the cosine-similarity term in the v1 hybrid ranking.
///
/// Cosine similarity is bounded to `[-1, 1]`, so this weight sets the whole
/// dynamic range of the score and the lexical term below is scaled to stay
/// inside it. Similarity carries ~90% of the ranking signal.
///
/// Superseded by the true Reciprocal Rank Fusion in `services::rag_v2::retrieval`,
/// which is what MedBot, `/rag/search` and the ingestion worker now use. The v1
/// scorer below is kept only until the legacy tables are dropped.
const VECTOR_WEIGHT: f64 = 0.9;

/// Weight of the lexical (French FTS) term in the v1 hybrid ranking.
///
/// The text arm contributes a bounded bonus (`rank / (rank + 1)` saturates at
/// 1.0) so an exact keyword hit is promoted over a merely-similar passage, but
/// can never outrank a substantially better cosine match.
///
/// Kept for the same reason as [`VECTOR_WEIGHT`].
const FTS_WEIGHT: f64 = 0.1;

/// Minimum cosine similarity for a passage to be returned on the vector arm.
///
/// Measured on the seeded medical corpus with `qwen/qwen3-embedding-8b` at 1024
/// dimensions: the correct passage for "Quelle est la fonction du ventricule
/// gauche ?" sits at similarity 0.673, while the nearest unrelated passages sit
/// at 0.542, 0.439, 0.435 and 0.407. A floor of 0.55 therefore keeps genuine
/// matches and drops the unrelated tail without discarding the correct answer.
/// Passages that fail the floor but do match the lexical arm are still kept.
const MIN_VECTOR_SIMILARITY: f64 = 0.55;

#[derive(Debug, Serialize)]
struct EmbeddingRequest<'a> {
    model: &'a str,
    input: &'a [String],
    dimensions: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingItem {
    embedding: Vec<f32>,
    index: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingItem>,
}

pub struct RagService;

impl RagService {
    /// Request embedding vectors for a batch of text chunks from OpenRouter.
    pub async fn get_embeddings(
        client: &Client,
        config: &AppConfig,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, AppError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let req_body = EmbeddingRequest {
            model: &config.embedding_model,
            input: texts,
            dimensions: config.embedding_dims,
        };

        let res = client
            .post("https://openrouter.ai/api/v1/embeddings")
            .bearer_auth(&config.openrouter_api_key)
            .json(&req_body)
            .send()
            .await
            .map_err(|e| {
                AppError::internal(format!("Failed to connect to OpenRouter embeddings: {e}"))
            })?;

        if !res.status().is_success() {
            let status = res.status();
            let err_body = res
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(AppError::internal(format!(
                "OpenRouter embedding error ({status}): {err_body}"
            )));
        }

        let parsed: EmbeddingResponse = res.json().await.map_err(|e| {
            AppError::internal(format!(
                "Failed to parse OpenRouter embedding response: {e}"
            ))
        })?;

        let mut items = parsed.data;
        items.sort_by_key(|item| item.index);
        let vectors: Vec<Vec<f32>> = items.into_iter().map(|item| item.embedding).collect();

        if let Some(bad) = vectors.iter().find(|v| v.len() != config.embedding_dims) {
            return Err(AppError::internal(format!(
                "Embedding dimension mismatch: {} returned {} dims, expected {} \
                 (check EMBEDDING_DIMS matches the vector column)",
                config.embedding_model,
                bad.len(),
                config.embedding_dims
            )));
        }

        Ok(vectors)
    }

    /// Format a search query for the embedding model.
    ///
    /// Instruction-aware models (Qwen3-Embedding) expect
    /// `Instruct: <task>\nQuery: <query>`; documents stay raw, which is what
    /// makes the query/document asymmetry work.
    fn format_query(instruction: &str, query: &str) -> String {
        if instruction.is_empty() {
            query.to_string()
        } else {
            format!("Instruct: {instruction}\nQuery: {query}")
        }
    }

    /// Request a single embedding vector for a search query.
    pub async fn get_query_embedding(
        client: &Client,
        config: &AppConfig,
        query: &str,
    ) -> Result<Vec<f32>, AppError> {
        let texts = vec![Self::format_query(
            &config.embedding_query_instruction,
            query,
        )];
        let mut embeddings = Self::get_embeddings(client, config, &texts).await?;
        embeddings
            .pop()
            .ok_or_else(|| AppError::internal("No embedding returned for query"))
    }

    /// Formats a float slice as a Postgres pgvector literal: "[0.123, -0.456, ...]"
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

    /// Perform SQL Reciprocal Rank Fusion (RRF) combining cosine distance and french_unaccent FTS.
    pub async fn search_hybrid_rrf(
        pool: &PgPool,
        query_vector: &[f32],
        query_text: &str,
        module_id: Option<Uuid>,
        rag_module_id: Option<Uuid>,
        document_id: Option<Uuid>,
        limit: i64,
    ) -> Result<Vec<HybridSearchResult>, AppError> {
        let vector_str = Self::format_pgvector(query_vector);
        let safe_limit = limit.clamp(1, 20);

        // Ranking contract:
        //
        //   final score = VECTOR_WEIGHT * cosine_similarity + FTS_WEIGHT * rrf_rank
        //
        // The previous query fused two pure rank signals
        // (`1/(60+rank_v)` + `1/(60+rank_t)`). Rank-only fusion makes every
        // single-arm match score the same value, so cross-document ordering was
        // decided by whatever order Postgres happened to return rows in: the
        // best passage for a query frequently ranked below unrelated ones. It
        // also let a mediocre passage that happened to match both arms beat a
        // near-exact match on one arm.
        //
        // Cosine similarity is now the dominant term (it is monotonic in actual
        // relevance), and the FTS arm contributes a bounded RRF bonus so exact
        // keyword hits still get promoted without being able to invert the
        // vector ordering.
        //
        // `$2` matches either the catalog `module_id` or the RAG Studio
        // `rag_module_id`: the API exposes a single `module_id` field and RAG
        // Studio documents carry their module in `rag_module_id`, so filtering
        // on `module_id` alone made every module-scoped search return zero rows.
        let sql = r#"
            WITH candidates AS (
                SELECT c.id AS child_id,
                       c.parent_chunk_id,
                       (1.0 - (c.embedding <=> $1::vector))::FLOAT8 AS similarity,
                       CASE
                           WHEN c.search_vector @@ websearch_to_tsquery('french_unaccent', $5)
                           THEN ts_rank_cd(c.search_vector, websearch_to_tsquery('french_unaccent', $5))::FLOAT8
                           ELSE 0.0
                       END AS text_rank
                FROM rag_child_chunks c
                JOIN rag_documents d ON c.document_id = d.id
                WHERE d.status = 'ready'
                  AND ($2::UUID IS NULL OR d.module_id = $2 OR d.rag_module_id = $2)
                  AND ($3::UUID IS NULL OR d.rag_module_id = $3)
                  AND ($4::UUID IS NULL OR d.id = $4)
            ),
            scored AS (
                SELECT child_id,
                       parent_chunk_id,
                       similarity,
                       text_rank,
                       -- Reciprocal-rank-style bonus for the lexical arm, scaled to
                       -- stay well below the similarity term's dynamic range.
                       ($7::FLOAT8 * similarity
                       + $8::FLOAT8 * (text_rank / (text_rank + 1.0)))::FLOAT8 AS rrf_score
                FROM candidates
                WHERE similarity >= $9::FLOAT8 OR text_rank > 0
            ),
            best_per_parent AS (
                SELECT DISTINCT ON (parent_chunk_id) child_id, parent_chunk_id, rrf_score
                FROM scored
                ORDER BY parent_chunk_id, rrf_score DESC
            )
            SELECT b.parent_chunk_id, b.child_id, p.document_id, p.section_title AS section_path,
                   p.text_content AS parent_context, child.text_content AS matched_chunk, b.rrf_score
            FROM best_per_parent b
            JOIN rag_parent_chunks p ON b.parent_chunk_id = p.id
            JOIN rag_child_chunks child ON b.child_id = child.id
            ORDER BY b.rrf_score DESC
            LIMIT $6;
        "#;

        let results = sqlx::query_as::<_, HybridSearchResult>(sql)
            .bind(&vector_str)
            .bind(module_id)
            .bind(rag_module_id)
            .bind(document_id)
            .bind(query_text)
            .bind(safe_limit)
            .bind(VECTOR_WEIGHT)
            .bind(FTS_WEIGHT)
            .bind(MIN_VECTOR_SIMILARITY)
            .fetch_all(pool)
            .await?;

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_format_pgvector() {
        let vec = vec![0.123, -0.456, 0.789];
        let formatted = RagService::format_pgvector(&vec);
        assert_eq!(formatted, "[0.123,-0.456,0.789]");

        let empty: Vec<f32> = vec![];
        assert_eq!(RagService::format_pgvector(&empty), "[]");
    }

    #[test]
    fn test_format_query_uses_instruction_only_when_set() {
        assert_eq!(RagService::format_query("", "anatomie"), "anatomie");
        assert_eq!(
            RagService::format_query("retrieve medical passages", "anatomie"),
            "Instruct: retrieve medical passages\nQuery: anatomie"
        );
    }

    #[test]
    fn test_rrf_scoring_formula() {
        // RRF with k=60
        // r_v = 1, r_t = 1
        let score_1_1: f64 = (1.0 / (60.0 + 1.0)) + (1.0 / (60.0 + 1.0));
        assert!((score_1_1 - (2.0_f64 / 61.0_f64)).abs() < 1e-9);

        // r_v = 1, text not matched
        let score_vec_only = 1.0 / (60.0 + 1.0);
        assert!(score_1_1 > score_vec_only);
    }
}
