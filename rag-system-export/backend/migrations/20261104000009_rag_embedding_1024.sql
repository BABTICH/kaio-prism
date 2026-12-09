-- 20261104000009_rag_embedding_1024.sql
--
-- Embeddings move to Qwen3-Embedding-8B at 1024 dimensions (Matryoshka).
-- Vectors are derived data: they are rebuilt from R2 by the ingestion worker,
-- so truncating the chunk tables is safe. Document rows and their metadata are
-- preserved and requeued for re-ingestion.

DROP INDEX IF EXISTS idx_rag_child_embedding_hnsw;

-- Parent delete cascades to child chunks.
DELETE FROM rag_parent_chunks;

ALTER TABLE rag_child_chunks
    ALTER COLUMN embedding TYPE vector(1024);

CREATE INDEX idx_rag_child_embedding_hnsw
    ON rag_child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Requeue every document that still has source bytes. The updated_at trigger
-- would stamp NOW(), which would hide these from the stuck-ingestion recovery
-- scan, so disable it while backdating the rows.
ALTER TABLE rag_documents DISABLE TRIGGER rag_documents_updated_at;

UPDATE rag_documents
SET status = 'processing',
    failure_reason = NULL,
    chunk_count = 0,
    ingestion_attempts = 0,
    processing_started_at = NULL,
    updated_at = NOW() - INTERVAL '1 hour'
WHERE COALESCE(r2_key, '') <> '';

ALTER TABLE rag_documents ENABLE TRIGGER rag_documents_updated_at;
