use crate::config::AppConfig;
use crate::error::AppError;
use crate::services::rag_service::RagService;
use reqwest::Client;
use sqlx::PgPool;
use std::sync::LazyLock;
use tokio::sync::{Semaphore, SemaphorePermit};
use tracing::{error, info};
use uuid::Uuid;

const MAX_CONCURRENT_INGESTIONS: usize = 2;
static INGESTION_SEMAPHORE: LazyLock<Semaphore> =
    LazyLock::new(|| Semaphore::new(MAX_CONCURRENT_INGESTIONS));

pub(crate) async fn acquire_ingestion_permit() -> Result<SemaphorePermit<'static>, AppError> {
    INGESTION_SEMAPHORE
        .acquire()
        .await
        .map_err(|_| AppError::internal("Ingestion concurrency limiter closed"))
}

/// Build a reusable S3-compatible client pointed at the configured Cloudflare R2 bucket.
pub fn build_r2_client(config: &AppConfig) -> aws_sdk_s3::Client {
    let endpoint = format!("https://{}.r2.cloudflarestorage.com", config.r2_account_id);
    let credentials = aws_sdk_s3::config::Credentials::new(
        &config.r2_access_key_id,
        &config.r2_secret_access_key,
        None,
        None,
        "cloudflare-r2",
    );
    let s3_config = aws_sdk_s3::config::Builder::default()
        .behavior_version(aws_sdk_s3::config::BehaviorVersion::latest())
        .endpoint_url(endpoint)
        .credentials_provider(credentials)
        .region(aws_sdk_s3::config::Region::new("auto"))
        .build();
    aws_sdk_s3::Client::from_conf(s3_config)
}

/// Source formats accepted by the RAG ingestion pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocumentFormat {
    Pdf,
    Markdown,
    PlainText,
}

/// Extensions accepted by the admin upload endpoints.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["pdf", "md", "markdown", "txt"];

impl DocumentFormat {
    /// Detect a supported format from a filename (case-insensitive).
    pub fn detect(filename: &str) -> Option<Self> {
        let (_, extension) = filename.rsplit_once('.')?;
        match extension.to_ascii_lowercase().as_str() {
            "pdf" => Some(Self::Pdf),
            "md" | "markdown" => Some(Self::Markdown),
            "txt" => Some(Self::PlainText),
            _ => None,
        }
    }

    /// Content type stored alongside the object in R2.
    pub fn content_type(self) -> &'static str {
        match self {
            Self::Pdf => "application/pdf",
            Self::Markdown => "text/markdown; charset=utf-8",
            Self::PlainText => "text/plain; charset=utf-8",
        }
    }

    /// Human-readable label for error messages and UI hints.
    pub fn label(self) -> &'static str {
        match self {
            Self::Pdf => "PDF",
            Self::Markdown => "Markdown",
            Self::PlainText => "text",
        }
    }
}

/// Decode plain-text/Markdown bytes, normalizing BOM and line endings.
fn normalize_plain_text(bytes: &[u8]) -> String {
    let decoded = String::from_utf8_lossy(bytes);
    let without_bom = decoded.trim_start_matches('\u{feff}');
    without_bom.replace("\r\n", "\n").replace('\r', "\n")
}

pub struct IngestionService;

#[derive(Debug, Clone)]
pub struct ExtractedParentChunk {
    pub id: Uuid,
    pub index: i32,
    pub section_title: Option<String>,
    pub text_content: String,
    pub child_chunks: Vec<ExtractedChildChunk>,
}

#[derive(Debug, Clone)]
pub struct ExtractedChildChunk {
    pub id: Uuid,
    pub index: i32,
    pub text_content: String,
}

impl IngestionService {
    /// Upload raw bytes to Cloudflare R2.
    pub async fn upload_to_r2(
        r2_client: &aws_sdk_s3::Client,
        config: &AppConfig,
        r2_key: &str,
        bytes: impl Into<aws_sdk_s3::primitives::ByteStream>,
        content_type: &str,
    ) -> Result<(), AppError> {
        r2_client
            .put_object()
            .bucket(&config.r2_bucket_name)
            .key(r2_key)
            .content_type(content_type)
            .body(bytes.into())
            .send()
            .await
            .map_err(|e| {
                AppError::internal(format!("Failed to upload object to R2 ({r2_key}): {e}"))
            })?;

        Ok(())
    }

    /// Download document bytes from Cloudflare R2
    pub async fn download_from_r2(
        r2_client: &aws_sdk_s3::Client,
        config: &AppConfig,
        r2_key: &str,
    ) -> Result<Vec<u8>, AppError> {
        let res = r2_client
            .get_object()
            .bucket(&config.r2_bucket_name)
            .key(r2_key)
            .send()
            .await
            .map_err(|e| {
                AppError::internal(format!("Failed to download object from R2 ({r2_key}): {e}"))
            })?;

        let body = res
            .body
            .collect()
            .await
            .map_err(|e| AppError::internal(format!("Failed to read R2 object body: {e}")))?;

        Ok(body.to_vec())
    }

    /// Extract plain text from an uploaded document.
    ///
    /// PDFs are parsed with `pdf-extract` on the blocking threadpool; Markdown
    /// and text are decoded as UTF-8. Binary payloads renamed to `.md` are
    /// rejected instead of being embedded as garbage.
    pub async fn extract_text(bytes: Vec<u8>, format: DocumentFormat) -> Result<String, AppError> {
        match format {
            DocumentFormat::Pdf => tokio::task::spawn_blocking(move || {
                pdf_extract::extract_text_from_mem(&bytes)
                    .map_err(|e| AppError::internal(format!("PDF text extraction failed: {e}")))
            })
            .await
            .map_err(|e| AppError::internal(format!("Blocking task join error: {e}")))?,
            DocumentFormat::Markdown | DocumentFormat::PlainText => {
                if bytes.iter().take(8192).any(|byte| *byte == 0) {
                    return Err(AppError::BadRequest(
                        "Unsupported binary file: expected UTF-8 Markdown or text".to_string(),
                    ));
                }
                Ok(normalize_plain_text(&bytes))
            }
        }
    }

    /// Hierarchical chunking: splits text into parent chunks (~500 words) and child chunks (~150 words)
    pub fn chunk_text(text: &str) -> Vec<ExtractedParentChunk> {
        let paragraphs: Vec<&str> = text
            .split("\n\n")
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();

        let mut parents = Vec::new();
        let mut current_parent_words = Vec::new();
        let mut parent_index = 0;
        let mut global_child_index = 0;

        for p in paragraphs {
            let words: Vec<&str> = p.split_whitespace().collect();
            current_parent_words.extend(words);

            if current_parent_words.len() >= 450 {
                let parent_text = current_parent_words.join(" ");
                current_parent_words.clear();

                let parent_id = Uuid::now_v7();
                let child_chunks = Self::chunk_parent_into_children(
                    &parent_text,
                    parent_id,
                    &mut global_child_index,
                );

                parents.push(ExtractedParentChunk {
                    id: parent_id,
                    index: parent_index,
                    section_title: Some(format!("Section {}", parent_index + 1)),
                    text_content: parent_text,
                    child_chunks,
                });
                parent_index += 1;
            }
        }

        if !current_parent_words.is_empty() {
            let parent_text = current_parent_words.join(" ");
            let parent_id = Uuid::now_v7();
            let child_chunks =
                Self::chunk_parent_into_children(&parent_text, parent_id, &mut global_child_index);

            parents.push(ExtractedParentChunk {
                id: parent_id,
                index: parent_index,
                section_title: Some(format!("Section {}", parent_index + 1)),
                text_content: parent_text,
                child_chunks,
            });
        }

        parents
    }

    fn chunk_parent_into_children(
        parent_text: &str,
        _parent_id: Uuid,
        global_index: &mut i32,
    ) -> Vec<ExtractedChildChunk> {
        let words: Vec<&str> = parent_text.split_whitespace().collect();
        let mut children = Vec::new();

        for chunk_words in words.chunks(130) {
            let child_text = chunk_words.join(" ");
            children.push(ExtractedChildChunk {
                id: Uuid::now_v7(),
                index: *global_index,
                text_content: child_text,
            });
            *global_index += 1;
        }

        children
    }

    /// Background ingestion runner for a document
    pub async fn process_document(
        pool: &PgPool,
        http_client: &Client,
        r2_client: &aws_sdk_s3::Client,
        config: &AppConfig,
        document_id: Uuid,
        r2_key: &str,
    ) -> Result<(), AppError> {
        info!("Starting RAG ingestion for document {document_id} (key: {r2_key})");

        sqlx::query(
            "UPDATE rag_documents \
             SET ingestion_attempts = ingestion_attempts + 1, \
                 processing_started_at = NOW(), updated_at = NOW() \
             WHERE id = $1 AND status = 'processing'",
        )
        .bind(document_id)
        .execute(pool)
        .await?;

        let run = async {
            let _permit = acquire_ingestion_permit().await?;

            // 1. Resolve the source format from the stored filename (or the R2
            //    key as a fallback), so legacy rows without an extension still
            //    ingest when the payload is clearly a PDF.
            let stored_filename: Option<String> =
                sqlx::query_scalar("SELECT filename FROM rag_documents WHERE id = $1")
                    .bind(document_id)
                    .fetch_optional(pool)
                    .await?;

            // 2. Download from R2
            let bytes = Self::download_from_r2(r2_client, config, r2_key).await?;

            let format = stored_filename
                .as_deref()
                .and_then(DocumentFormat::detect)
                .or_else(|| DocumentFormat::detect(r2_key))
                .or_else(|| bytes.starts_with(b"%PDF-").then_some(DocumentFormat::Pdf))
                .ok_or_else(|| {
                    AppError::BadRequest(format!(
                        "Unsupported document type (allowed: {})",
                        SUPPORTED_EXTENSIONS.join(", ")
                    ))
                })?;

            // 3. Extract text off the async runtime
            let text = Self::extract_text(bytes, format).await?;
            if text.trim().is_empty() {
                return Err(AppError::BadRequest(format!(
                    "Extracted {} text is empty",
                    format.label()
                )));
            }

            // 4. Hierarchical chunking
            let parents = Self::chunk_text(&text);
            drop(text);
            if parents.is_empty() {
                return Err(AppError::BadRequest(
                    "No chunkable text found in document".to_string(),
                ));
            }

            // 5. Batch embed child chunks
            let all_child_texts: Vec<String> = parents
                .iter()
                .flat_map(|p| p.child_chunks.iter().map(|c| c.text_content.clone()))
                .collect();

            let mut all_embeddings = Vec::with_capacity(all_child_texts.len());
            for chunk_slice in all_child_texts.chunks(40) {
                let emb_batch = RagService::get_embeddings(http_client, config, chunk_slice).await?;
                all_embeddings.extend(emb_batch);
            }
            drop(all_child_texts);

            // 6. Transactional insert
            let mut tx = pool.begin().await?;

            let mut emb_idx = 0;
            for parent in &parents {
                sqlx::query(
                    r#"
                    INSERT INTO rag_parent_chunks (id, document_id, chunk_index, section_title, text_content)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (document_id, chunk_index) DO NOTHING
                    "#
                )
                .bind(parent.id)
                .bind(document_id)
                .bind(parent.index)
                .bind(&parent.section_title)
                .bind(&parent.text_content)
                .execute(&mut *tx)
                .await?;

                for child in &parent.child_chunks {
                    let embedding = all_embeddings.get(emb_idx).ok_or_else(|| {
                        AppError::internal("Embedding index out of bounds")
                    })?;
                    emb_idx += 1;

                    let vector_str = RagService::format_pgvector(embedding);

                    sqlx::query(
                        r#"
                        INSERT INTO rag_child_chunks (id, document_id, parent_chunk_id, chunk_index, text_content, embedding)
                        VALUES ($1, $2, $3, $4, $5, $6::vector)
                        ON CONFLICT (document_id, chunk_index) DO NOTHING
                        "#
                    )
                    .bind(child.id)
                    .bind(document_id)
                    .bind(parent.id)
                    .bind(child.index)
                    .bind(&child.text_content)
                    .bind(&vector_str)
                    .execute(&mut *tx)
                    .await?;
                }
            }

            // Mark document ready
            sqlx::query(
                r#"
                UPDATE rag_documents
                SET status = 'ready', failure_reason = NULL, page_count = $2,
                    chunk_count = $3, processing_started_at = NULL, updated_at = NOW()
                WHERE id = $1
                "#
            )
            .bind(document_id)
            .bind(parents.len() as i32)
            .bind(all_embeddings.len() as i32)
            .execute(&mut *tx)
            .await?;

            tx.commit().await?;

            sqlx::query(
                r#"
                UPDATE rag_modules m
                SET document_count = (
                        SELECT COUNT(*) FROM rag_documents d
                        WHERE d.rag_module_id = m.id AND d.status = 'ready'
                    ),
                    chunk_count = COALESCE((
                        SELECT SUM(d.chunk_count) FROM rag_documents d
                        WHERE d.rag_module_id = m.id
                    ), 0),
                    updated_at = NOW()
                WHERE m.id = (SELECT rag_module_id FROM rag_documents WHERE id = $1)
                "#,
            )
            .bind(document_id)
            .execute(pool)
            .await?;
            info!("Document {document_id} ingested successfully with {} parent chunks and {} child chunks", parents.len(), all_embeddings.len());
            Ok::<(), AppError>(())
        }.await;

        if let Err(e) = run {
            error!("Failed to ingest document {document_id}: {e}");
            let reason = e.to_string();
            let _ = sqlx::query(
                r#"
                UPDATE rag_documents
                SET status = 'failed', failure_reason = $2, updated_at = NOW()
                WHERE id = $1
                "#,
            )
            .bind(document_id)
            .bind(&reason)
            .execute(pool)
            .await;
            return Err(e);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_text_empty() {
        let chunks = IngestionService::chunk_text("");
        assert!(chunks.is_empty());
    }

    #[test]
    fn test_hierarchical_chunking_parents_and_children() {
        // Construct text with 600 words across 3 paragraphs
        let para1 = (0..200)
            .map(|i| format!("mot{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let para2 = (0..200)
            .map(|i| format!("terme{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let para3 = (0..250)
            .map(|i| format!("concept{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let full_text = format!("{para1}\n\n{para2}\n\n{para3}");

        let parents = IngestionService::chunk_text(&full_text);
        assert!(!parents.is_empty(), "Parents should not be empty");

        // Verify parent chunks have child chunks
        for parent in &parents {
            assert!(
                !parent.child_chunks.is_empty(),
                "Parent chunk must have child chunks"
            );
            assert!(parent.section_title.is_some());
        }

        // Verify child indices are sequentially ordered
        let all_child_indices: Vec<i32> = parents
            .iter()
            .flat_map(|p| p.child_chunks.iter().map(|c| c.index))
            .collect();
        for (i, &idx) in all_child_indices.iter().enumerate() {
            assert_eq!(idx, i as i32);
        }
    }

    #[test]
    fn test_document_format_detection() {
        assert_eq!(
            DocumentFormat::detect("cours.PDF"),
            Some(DocumentFormat::Pdf)
        );
        assert_eq!(
            DocumentFormat::detect("notes.md"),
            Some(DocumentFormat::Markdown)
        );
        assert_eq!(
            DocumentFormat::detect("notes.Markdown"),
            Some(DocumentFormat::Markdown)
        );
        assert_eq!(
            DocumentFormat::detect("notes.txt"),
            Some(DocumentFormat::PlainText)
        );
        assert_eq!(DocumentFormat::detect("archive.docx"), None);
        assert_eq!(DocumentFormat::detect("no_extension"), None);
    }

    #[tokio::test]
    async fn test_extract_markdown_normalizes_bom_and_line_endings() {
        let body = "\u{feff}# Titre\r\n\r\nCéfotaxime et cœur\r\n"
            .as_bytes()
            .to_vec();
        let text = IngestionService::extract_text(body, DocumentFormat::Markdown)
            .await
            .expect("markdown extraction");
        assert_eq!(text, "# Titre\n\nCéfotaxime et cœur\n");
    }

    #[tokio::test]
    async fn test_extract_rejects_binary_markdown() {
        let mut bytes = b"not really markdown".to_vec();
        bytes.push(0);
        let result = IngestionService::extract_text(bytes, DocumentFormat::Markdown).await;
        assert!(result.is_err(), "NUL bytes must be rejected");
    }
}
