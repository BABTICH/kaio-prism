use crate::error::AppError;
use crate::extractors::auth::{AuthUser, RequireAdmin};
use crate::models::rag::{
    IngestDocumentRequest, IngestResponse, RagDocument, RagSearchRequest, RagV2SearchResponse,
};
use crate::services::ingestion_service::{DocumentFormat, IngestionService, SUPPORTED_EXTENSIONS};
use crate::services::rag_v2::service::{
    clamp_limit, pipelines, RagV2Request, RetrievalFilters, TraceOrigin, MAX_SEARCH_LIMIT,
};
use crate::services::{ai_usage_service, entitlement_service, quota_service, vault_service};
use crate::state::AppState;
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use utoipa::IntoParams;
use uuid::Uuid;

#[derive(Debug, Deserialize, IntoParams)]
pub struct ListDocumentsQuery {
    pub module_id: Option<Uuid>,
}

/// RAG v2 routes. Every v1 URL is preserved; the handlers now drive the v2
/// pipeline (structure-aware ingestion + RRF retrieval + LLM rerank +
/// abstain gate + verified grounding).
pub fn router() -> Router<AppState> {
    Router::new()
        .route("/documents/ingest", post(ingest_document))
        .route("/documents", get(list_documents))
        .route("/documents/{id}", get(get_document_status))
        .route("/documents/{id}/status", get(get_document_status))
        .route("/documents/{id}/reindex", post(reindex_document))
        .route("/search", post(search_rag))
}

#[utoipa::path(
    post,
    path = "/api/v1/rag/documents/ingest",
    request_body = IngestDocumentRequest,
    responses(
        (status = 202, description = "Document ingestion queued in background", body = IngestResponse),
        (status = 400, description = "Unsupported file type"),
        (status = 401, description = "Unauthorized"),
        (status = 403, description = "Forbidden - Admin required")
    ),
    security(("bearer_auth" = []))
)]
pub async fn ingest_document(
    State(state): State<AppState>,
    _admin: RequireAdmin,
    Json(payload): Json<IngestDocumentRequest>,
) -> Result<impl IntoResponse, AppError> {
    DocumentFormat::detect(&payload.filename).ok_or_else(|| {
        AppError::BadRequest(format!(
            "Unsupported file type. Allowed: {}",
            SUPPORTED_EXTENSIONS.join(", ")
        ))
    })?;

    let doc_id = Uuid::now_v7();

    // `rag_v2_documents` mirrors the v1 column set (see migration
    // 20261106000001_rag_v2.sql), so the admin studio keeps its payload.
    sqlx::query(
        r#"
        INSERT INTO rag_v2_documents
            (id, title, filename, r2_key, module_id, rag_module_id, semester_id,
             language, doc_kind, status, created_at, updated_at)
        VALUES ($1, $2, $3, $4, $5, NULL, $6, 'fr', 'course', 'processing', NOW(), NOW())
        "#,
    )
    .bind(doc_id)
    .bind(&payload.title)
    .bind(&payload.filename)
    .bind(&payload.r2_key)
    .bind(payload.module_id)
    .bind(payload.semester_id)
    .execute(&state.inner.db)
    .await?;

    // Spawn the v2 ingestion pipeline on a background Tokio worker.
    let pool = state.inner.db.clone();
    let http_client = state.inner.http_client.clone();
    let r2_client = state.inner.r2_client.clone();
    let config = state.inner.config.clone();
    let r2_key = payload.r2_key.clone();

    tokio::spawn(async move {
        if let Err(err) = IngestionService::process_document(
            &pool,
            &http_client,
            &r2_client,
            &config,
            doc_id,
            &r2_key,
        )
        .await
        {
            tracing::error!(document_id = %doc_id, error = %err, "RAG v2 ingestion failed");
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(IngestResponse {
            document_id: doc_id,
            status: "processing".to_string(),
            message: "Document ingestion started in background".to_string(),
        }),
    ))
}

#[utoipa::path(
    get,
    path = "/api/v1/rag/documents",
    params(ListDocumentsQuery),
    responses(
        (status = 200, description = "List of RAG documents", body = Vec<RagDocument>),
        (status = 401, description = "Unauthorized")
    ),
    security(("bearer_auth" = []))
)]
pub async fn list_documents(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Query(query): Query<ListDocumentsQuery>,
) -> Result<impl IntoResponse, AppError> {
    let mut docs = sqlx::query_as::<_, RagDocument>(
        r#"
        SELECT id, title, filename, r2_key, module_id, semester_id, status,
               failure_reason, page_count, created_at, updated_at
        FROM rag_v2_documents
        WHERE ($1::UUID IS NULL OR module_id = $1)
        ORDER BY created_at DESC
        "#,
    )
    .bind(query.module_id)
    .fetch_all(&state.inner.db)
    .await?;

    if !entitlement_service::has_site_all_access(&state, &user) {
        if state.inner.config.subscription_v2_enabled {
            let previews = vault_service::preview_ids(&state, "rag_document").await?;
            docs.retain(|doc| previews.contains(&doc.id));
        } else {
            let locked = vault_service::locked_rag_document_ids(&state).await?;
            docs.retain(|doc| !locked.contains(&doc.id));
        }
    }

    Ok(Json(docs))
}

#[utoipa::path(
    get,
    path = "/api/v1/rag/documents/{id}",
    params(
        ("id" = Uuid, Path, description = "RAG document ID")
    ),
    responses(
        (status = 200, description = "RAG document status and metadata", body = RagDocument),
        (status = 401, description = "Unauthorized"),
        (status = 404, description = "Document not found")
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_document_status(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Path(doc_id): Path<Uuid>,
) -> Result<impl IntoResponse, AppError> {
    entitlement_service::ensure_rag_document_access(&state, &user, doc_id).await?;

    let doc = sqlx::query_as::<_, RagDocument>(
        r#"
        SELECT id, title, filename, r2_key, module_id, semester_id, status,
               failure_reason, page_count, created_at, updated_at
        FROM rag_v2_documents
        WHERE id = $1
        "#,
    )
    .bind(doc_id)
    .fetch_optional(&state.inner.db)
    .await?
    .ok_or_else(|| AppError::NotFound(format!("Document {doc_id} not found")))?;

    Ok(Json(doc))
}

#[utoipa::path(
    post,
    path = "/api/v1/rag/documents/{id}/reindex",
    params(
        ("id" = Uuid, Path, description = "RAG document ID")
    ),
    responses(
        (status = 202, description = "Re-chunking queued in background", body = IngestResponse),
        (status = 401, description = "Unauthorized"),
        (status = 403, description = "Forbidden - Admin required"),
        (status = 404, description = "Document not found")
    ),
    security(("bearer_auth" = []))
)]
pub async fn reindex_document(
    State(state): State<AppState>,
    _admin: RequireAdmin,
    Path(doc_id): Path<Uuid>,
) -> Result<impl IntoResponse, AppError> {
    let updated = sqlx::query(
        r#"
        UPDATE rag_v2_documents
        SET status = 'processing', failure_reason = NULL, updated_at = NOW()
        WHERE id = $1
        RETURNING r2_key
        "#,
    )
    .bind(doc_id)
    .fetch_optional(&state.inner.db)
    .await?
    .ok_or_else(|| AppError::NotFound(format!("Document {doc_id} not found")))?;
    let r2_key: String = sqlx::Row::get(&updated, "r2_key");

    let pool = state.inner.db.clone();
    let http_client = state.inner.http_client.clone();
    let r2_client = state.inner.r2_client.clone();
    let config = state.inner.config.clone();
    tokio::spawn(async move {
        if let Err(err) = IngestionService::process_document(
            &pool,
            &http_client,
            &r2_client,
            &config,
            doc_id,
            &r2_key,
        )
        .await
        {
            tracing::error!(document_id = %doc_id, error = %err, "RAG v2 re-index failed");
        }
    });

    Ok((
        StatusCode::ACCEPTED,
        Json(IngestResponse {
            document_id: doc_id,
            status: "processing".to_string(),
            message: "Document re-indexing started in background".to_string(),
        }),
    ))
}

#[utoipa::path(
    post,
    path = "/api/v1/rag/search",
    request_body = RagSearchRequest,
    responses(
        (status = 200, description = "Grounded answer with citations, or an explicit abstention", body = RagV2SearchResponse),
        (status = 400, description = "Empty search query"),
        (status = 401, description = "Unauthorized")
    ),
    security(("bearer_auth" = []))
)]
pub async fn search_rag(
    State(state): State<AppState>,
    AuthUser(user): AuthUser,
    Json(payload): Json<RagSearchRequest>,
) -> Result<impl IntoResponse, AppError> {
    if payload.query.trim().is_empty() {
        return Err(AppError::BadRequest(
            "Search query cannot be empty".to_string(),
        ));
    }

    entitlement_service::ensure_ai_access(&state, &user)?;

    if let Some(document_id) = payload.document_id {
        entitlement_service::ensure_rag_document_access(&state, &user, document_id).await?;
    }

    let mut valkey_conn = state.inner.valkey.clone();
    let user_id_str = user.sub.to_string();
    let quota_policy = if state.inner.config.subscription_v2_enabled {
        ai_usage_service::check_monthly_spend_ceiling(&state, &user).await?;
        let policy = quota_service::load_quota_policy_for_claims(
            &state.inner.db,
            &state.inner.config,
            &user,
        )
        .await?;
        quota_service::check_and_consume_for_claims(
            &state.inner.db,
            &mut valkey_conn,
            &user,
            &policy,
            state.inner.config.medbot_flash_cost.max(1),
        )
        .await?;
        Some(policy)
    } else {
        None
    };

    let mut request = RagV2Request {
        query: payload.query.trim().to_string(),
        filters: RetrievalFilters {
            module_id: payload.module_id,
            rag_module_id: payload.rag_module_id,
            document_id: payload.document_id,
        },
        limit: clamp_limit(payload.limit),
        user_id: user.sub,
        conversation_id: None,
        origin: TraceOrigin::Search,
    };
    if let Some(limit) = payload.limit.filter(|l| *l > 0 && *l <= MAX_SEARCH_LIMIT) {
        request.limit = limit;
    }

    let rag_started = std::time::Instant::now();
    let outcome = match pipelines(&state).answer(request).await {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Some(policy) = &quota_policy {
                let _ = quota_service::refund_quota_for_policy(
                    &mut valkey_conn,
                    &user_id_str,
                    state.inner.config.medbot_flash_cost.max(1),
                    policy.mode,
                )
                .await;
            }
            return Err(err);
        }
    };

    let rag_model =
        crate::services::llm_service::resolve_model(&state.inner.db, &state, "flash").await;
    let est_in = ((payload.query.len() as i64) / 4).max(120)
        + outcome
            .passages
            .iter()
            .map(|p| (p.text.len() as i64) / 4)
            .sum::<i64>();
    let est_out = outcome
        .answer
        .as_deref()
        .map(|a| (a.len() as i64) / 4)
        .unwrap_or(0);
    ai_usage_service::record_usage(
        &state.inner.db,
        &state.inner.valkey,
        ai_usage_service::UsageEventInput {
            user_id: Some(user.sub),
            source: "rag_v2",
            model: &rag_model,
            tier_hint: "rag_v2",
            plan: &user.plan,
            success: true,
            degraded: false,
            input_tokens: est_in,
            output_tokens: est_out,
            provider_cost_usd: None,
            latency_ms: rag_started.elapsed().as_millis() as i64,
        },
    )
    .await;

    // Vault-locked documents must never leak through a search result, even
    // if the retrieval scope was global.
    let mut outcome = outcome;
    if !entitlement_service::has_site_all_access(&state, &user) {
        let locked = vault_service::locked_rag_document_ids(&state).await?;
        let before = outcome.sources.len();
        outcome.sources.retain(|s| !locked.contains(&s.document_id));
        if before > 0 && outcome.sources.is_empty() {
            tracing::warn!(
                user_plan = %user.plan,
                user_role = %user.role,
                "RAG v2 search dropped every source because all matched documents are Vault-locked"
            );
        }
    }

    Ok(Json(outcome.into_search_response()))
}
