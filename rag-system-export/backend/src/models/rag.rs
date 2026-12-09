use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::FromRow;
use utoipa::ToSchema;
use uuid::Uuid;

/// A RAG v2 document as exposed over the API.
///
/// Mirrors the v1 wire shape field-for-field so the existing admin RAG Studio
/// page keeps rendering without changes; the backing table is now
/// `rag_v2_documents` (see migration `20261106000001_rag_v2.sql`).
#[derive(Debug, Clone, Serialize, Deserialize, FromRow, ToSchema)]
pub struct RagDocument {
    pub id: Uuid,
    pub title: String,
    pub filename: String,
    pub r2_key: String,
    pub module_id: Option<Uuid>,
    pub semester_id: Option<Uuid>,
    pub status: String, // processing | ready | failed
    pub failure_reason: Option<String>,
    pub page_count: Option<i32>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// A parent chunk of a RAG v2 document (the unit handed to the model).
#[derive(Debug, Clone, Serialize, Deserialize, FromRow, ToSchema)]
pub struct RagParentChunk {
    pub id: Uuid,
    pub document_id: Uuid,
    pub chunk_index: i32,
    pub section_path: Option<String>,
    pub text_content: String,
    pub created_at: DateTime<Utc>,
}

/// A child chunk of a RAG v2 document (the unit that is embedded and searched).
#[derive(Debug, Clone, Serialize, Deserialize, FromRow, ToSchema)]
pub struct RagChildChunk {
    pub id: Uuid,
    pub document_id: Uuid,
    pub parent_chunk_id: Uuid,
    pub chunk_index: i32,
    pub text_content: String,
    pub created_at: DateTime<Utc>,
}

/// One fused retrieval hit before reranking/grounding.
///
/// `rrf_score` is the Reciprocal Rank Fusion score computed by the retrieval
/// stage (higher is better). It is *not* a cosine similarity.
#[derive(Debug, Clone, Serialize, Deserialize, FromRow, ToSchema)]
pub struct HybridSearchResult {
    pub parent_chunk_id: Uuid,
    pub child_id: Uuid,
    pub document_id: Uuid,
    pub section_path: Option<String>,
    pub parent_context: String,
    pub matched_chunk: String,
    pub rrf_score: f64,
}

/// Request body for `POST /api/v1/rag/search` (the v2 pipeline).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct RagSearchRequest {
    pub query: String,
    /// Catalog module filter.
    pub module_id: Option<Uuid>,
    /// RAG Studio module filter.
    pub rag_module_id: Option<Uuid>,
    pub document_id: Option<Uuid>,
    pub limit: Option<i64>,
}

/// A citation target returned to the client.
///
/// `citation_id` is the stable label the answer text refers to (`c1`..`cN`
/// for `[cN]` markers), so a client can map an inline citation to exactly one
/// source without re-deriving the order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, ToSchema)]
pub struct SourceDto {
    /// Stable citation label, e.g. `c1`.
    pub citation_id: String,
    pub document_id: Uuid,
    pub document_title: String,
    /// Heading stack inside the document, `" > "`-joined.
    pub section_path: Option<String>,
    /// Verbatim excerpt the answer is allowed to cite.
    pub snippet: String,
}

/// Request body for the v2 search endpoint.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct RagV2SearchRequest {
    pub query: String,
    pub module_id: Option<Uuid>,
    pub rag_module_id: Option<Uuid>,
    pub document_id: Option<Uuid>,
    /// Number of sources requested (1..=20, default 5).
    pub limit: Option<i64>,
}

/// Response body for the v2 search endpoint.
///
/// `answer` is `None` exactly when the pipeline abstained; `gate` then names
/// the stage that refused to answer (`no_candidates`, `below_floor`,
/// `citation_check`, `verification_failed`, ...).
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct RagV2SearchResponse {
    pub answer: Option<String>,
    pub sources: Vec<SourceDto>,
    pub abstained: bool,
    pub gate: Option<String>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct IngestDocumentRequest {
    pub title: String,
    pub filename: String,
    pub r2_key: String,
    pub module_id: Option<Uuid>,
    pub semester_id: Option<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct IngestResponse {
    pub document_id: Uuid,
    pub status: String,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_request_accepts_both_module_filters() {
        let json = r#"{
            "query": "ventricule gauche",
            "module_id": "018f0000-0000-7000-8000-000000000001",
            "rag_module_id": "018f0000-0000-7000-8000-000000000002",
            "document_id": null,
            "limit": 5
        }"#;
        let req: RagV2SearchRequest = serde_json::from_str(json).expect("deserializes");
        assert_eq!(req.query, "ventricule gauche");
        assert!(req.module_id.is_some());
        assert!(req.rag_module_id.is_some());
        assert_eq!(req.limit, Some(5));
    }

    #[test]
    fn search_request_treats_missing_filters_as_none() {
        let req: RagV2SearchRequest =
            serde_json::from_str(r#"{"query":"abc"}"#).expect("deserializes");
        assert_eq!(req.module_id, None);
        assert_eq!(req.rag_module_id, None);
        assert_eq!(req.document_id, None);
        assert_eq!(req.limit, None);
    }

    #[test]
    fn search_response_round_trips_abstain_state() {
        let resp = RagV2SearchResponse {
            answer: None,
            sources: vec![],
            abstained: true,
            gate: Some("below_floor".to_string()),
            latency_ms: 42,
        };
        let json = serde_json::to_string(&resp).expect("serializes");
        assert!(json.contains("\"abstained\":true"));
        assert!(json.contains("\"answer\":null"));
        let back: RagV2SearchResponse = serde_json::from_str(&json).expect("deserializes");
        assert!(back.abstained);
        assert_eq!(back.gate.as_deref(), Some("below_floor"));
    }

    #[test]
    fn source_dto_serializes_citation_label() {
        let source = SourceDto {
            citation_id: "c1".to_string(),
            document_id: Uuid::nil(),
            document_title: "Anatomie".to_string(),
            section_path: Some("Cœur > Ventricule gauche".to_string()),
            snippet: "paroi épaisse (10 à 15 mm)".to_string(),
        };
        let value = serde_json::to_value(&source).expect("serializes");
        assert_eq!(value["citation_id"], "c1");
        assert_eq!(value["section_path"], "Cœur > Ventricule gauche");
    }
}
