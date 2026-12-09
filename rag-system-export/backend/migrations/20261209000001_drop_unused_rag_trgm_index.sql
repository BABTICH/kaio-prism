-- Drop unused trigram GIN index on rag_v2_child_chunks (25 MB on disk/cache, 0 scans).
-- RAG v2 hybrid retrieval uses HNSW cosine vector search + french_unaccent FTS GIN;
-- no query runs pg_trgm similarity or ILIKE against rag_v2_child_chunks.text_content.
DROP INDEX IF EXISTS idx_rag_v2_child_chunks_trgm;
