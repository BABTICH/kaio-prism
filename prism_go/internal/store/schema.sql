-- Kaio Prism v2 schema for Postgres 16+ with pgvector.
--
-- This is the standalone Go port of migration 20261106000001_rag_v2.sql. The
-- module/semester foreign keys are intentionally plain UUID columns so the
-- schema can be applied to a database that does not host the Medosa catalog.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS unaccent;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_ts_config WHERE cfgname = 'french_unaccent') THEN
        CREATE TEXT SEARCH CONFIGURATION french_unaccent (COPY = french);
        ALTER TEXT SEARCH CONFIGURATION french_unaccent
            ALTER MAPPING FOR asciiword, asciihword, hword_asciipart, word, hword, hword_part
            WITH unaccent, french_stem;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS rag_v2_documents (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    r2_key TEXT NOT NULL DEFAULT '',
    module_id UUID,
    rag_module_id UUID,
    semester_id UUID,
    language TEXT NOT NULL DEFAULT 'fr',
    doc_kind TEXT NOT NULL DEFAULT 'course',
    status TEXT NOT NULL DEFAULT 'processing',
    failure_reason TEXT,
    page_count INT,
    chunk_count INT NOT NULL DEFAULT 0,
    ingestion_attempts INT NOT NULL DEFAULT 0,
    content_hash TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_v2_documents_content_hash
    ON rag_v2_documents (content_hash)
    WHERE content_hash IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_rag_v2_documents_rag_module
    ON rag_v2_documents (rag_module_id, created_at DESC);

CREATE TABLE IF NOT EXISTS rag_v2_parent_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_v2_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section_path TEXT,
    text_content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_v2_doc_parent_index UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_rag_v2_parent_chunks_document
    ON rag_v2_parent_chunks (document_id);

CREATE TABLE IF NOT EXISTS rag_v2_child_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_v2_documents(id) ON DELETE CASCADE,
    parent_chunk_id UUID NOT NULL REFERENCES rag_v2_parent_chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section_path TEXT,
    text_content TEXT NOT NULL,
    contextual_header TEXT,
    embedding vector(1024) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS
        (to_tsvector('french_unaccent', text_content)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_v2_doc_child_index UNIQUE (document_id, chunk_index)
);

-- Databases created by the first draft used chunk_id. Rename it to the final
-- chunk_index name when the old column is still present.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'rag_v2_parent_chunks'
          AND column_name = 'chunk_id'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'rag_v2_parent_chunks'
          AND column_name = 'chunk_index'
    ) THEN
        ALTER TABLE rag_v2_parent_chunks RENAME COLUMN chunk_id TO chunk_index;
    END IF;

    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'rag_v2_child_chunks'
          AND column_name = 'chunk_id'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = current_schema()
          AND table_name = 'rag_v2_child_chunks'
          AND column_name = 'chunk_index'
    ) THEN
        ALTER TABLE rag_v2_child_chunks RENAME COLUMN chunk_id TO chunk_index;
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_rag_v2_child_chunks_embedding_hnsw
    ON rag_v2_child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_rag_v2_child_chunks_search_vector
    ON rag_v2_child_chunks USING gin (search_vector);
CREATE INDEX IF NOT EXISTS idx_rag_v2_child_chunks_trgm
    ON rag_v2_child_chunks USING gin (text_content gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_rag_v2_child_chunks_document
    ON rag_v2_child_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_rag_v2_child_chunks_parent
    ON rag_v2_child_chunks (parent_chunk_id);

CREATE TABLE IF NOT EXISTS rag_v2_answer_traces (
    id UUID PRIMARY KEY,
    conversation_id UUID,
    user_id UUID,
    query TEXT NOT NULL,
    outcome TEXT NOT NULL,
    cited_chunk_ids UUID[] NOT NULL DEFAULT '{}',
    top_score FLOAT8,
    gate TEXT,
    latency_ms INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_v2_answer_traces_created
    ON rag_v2_answer_traces (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_rag_v2_answer_traces_outcome
    ON rag_v2_answer_traces (outcome, created_at DESC);
