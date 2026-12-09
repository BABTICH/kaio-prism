-- 20261106000001_rag_v2.sql
--
-- RAG v2: structure-aware ingestion with hierarchical (parent/child) chunks.
--
-- The v1 tables (rag_documents / rag_parent_chunks / rag_child_chunks) stay in
-- place; v2 lives in its own namespace so both pipelines can coexist while the new one
-- is brought online and evaluated.
--
-- Extension prerequisites (vector, pg_trgm, unaccent) and the
-- 'french_unaccent' text search configuration are created by migration
-- 20261022000001_init_extensions.sql.

-- ---------------------------------------------------------------------------
-- Documents
-- ---------------------------------------------------------------------------
CREATE TABLE rag_v2_documents (
    id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    r2_key TEXT NOT NULL,
    module_id UUID REFERENCES modules(id) ON DELETE SET NULL,
    rag_module_id UUID REFERENCES rag_modules(id) ON DELETE CASCADE,
    semester_id UUID REFERENCES semesters(id) ON DELETE SET NULL,
    language TEXT NOT NULL DEFAULT 'fr',
    doc_kind TEXT NOT NULL DEFAULT 'course',
    -- processing | ready | failed
    status TEXT NOT NULL DEFAULT 'processing',
    failure_reason TEXT,
    page_count INT,
    chunk_count INT,
    ingestion_attempts INT NOT NULL DEFAULT 0,
    -- sha256 of the extracted text; used to skip re-embedding a byte-identical
    -- document that is already 'ready'.
    content_hash TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Re-ingestion of a known document looks the hash up by document; the
-- partial index keeps that lookup cheap without scanning failed rows.
CREATE INDEX idx_rag_v2_documents_content_hash
    ON rag_v2_documents (content_hash)
    WHERE content_hash IS NOT NULL;

CREATE INDEX idx_rag_v2_documents_rag_module
    ON rag_v2_documents (rag_module_id, created_at DESC);

-- Recovery of stuck ingestion runs.
CREATE INDEX idx_rag_v2_documents_processing
    ON rag_v2_documents (status, updated_at)
    WHERE status = 'processing';

CREATE TRIGGER rag_v2_documents_updated_at BEFORE UPDATE ON rag_v2_documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ---------------------------------------------------------------------------
-- Parent chunks: the unit returned to the model as context.
-- ---------------------------------------------------------------------------
CREATE TABLE rag_v2_parent_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_v2_documents(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL,
    -- Heading stack joined with " > ", e.g.
    -- 'Cardiologie > Insuffisance cardiaque > Classification'.
    section_path TEXT,
    text_content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_v2_doc_parent_index UNIQUE (document_id, chunk_id)
);

CREATE INDEX idx_rag_v2_parent_chunks_document
    ON rag_v2_parent_chunks (document_id);

-- ---------------------------------------------------------------------------
-- Child chunks: the unit that is embedded and searched.
-- ---------------------------------------------------------------------------
CREATE TABLE rag_v2_child_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_v2_documents(id) ON DELETE CASCADE,
    parent_chunk_id UUID NOT NULL REFERENCES rag_v2_parent_chunks(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL,
    -- Denormalized copy of the parent's section_path so the retrieval query can
    -- filter/display it without a join.
    section_path TEXT,
    text_content TEXT NOT NULL,
    -- Optional LLM-generated 1-2 sentence prefix describing where this chunk
    -- sits in the document. It is prepended to text_content before embedding
    -- but is NOT part of text_content, so citations stay verbatim.
    contextual_header TEXT,
    embedding vector(1024) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS
        (to_tsvector('french_unaccent', text_content)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_rag_v2_doc_child_index UNIQUE (document_id, chunk_id)
);

-- HNSW vector index (cosine distance), same parameters as the v1 index.
CREATE INDEX idx_rag_v2_child_chunks_embedding_hnsw
    ON rag_v2_child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN index on the full-text search vector.
CREATE INDEX idx_rag_v2_child_chunks_search_vector
    ON rag_v2_child_chunks USING gin (search_vector);

-- Trigram index for substring / typo matching on medical terms.
CREATE INDEX idx_rag_v2_child_chunks_trgm
    ON rag_v2_child_chunks USING gin (text_content gin_trgm_ops);

CREATE INDEX idx_rag_v2_child_chunks_document
    ON rag_v2_child_chunks (document_id);

CREATE INDEX idx_rag_v2_child_chunks_parent
    ON rag_v2_child_chunks (parent_chunk_id);

-- ---------------------------------------------------------------------------
-- Answer traces: one row per RAG answer, for evaluation and triage. This is
-- what makes the "zero hallucination" contract measurable after the fact.
-- ---------------------------------------------------------------------------
CREATE TABLE rag_v2_answer_traces (
    id UUID PRIMARY KEY,
    conversation_id UUID REFERENCES medbot_conversations(id) ON DELETE CASCADE,
    user_id UUID NOT NULL,
    query TEXT NOT NULL,
    -- answered | refused | error
    outcome TEXT NOT NULL,
    cited_chunk_ids UUID[] NOT NULL DEFAULT '{}',
    top_score FLOAT8,
    -- Name of the gate that decided the outcome (e.g. 'no_candidates',
    -- 'below_floor', 'citation_check').
    gate TEXT,
    latency_ms INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_rag_v2_answer_traces_created
    ON rag_v2_answer_traces (created_at DESC);

CREATE INDEX idx_rag_v2_answer_traces_conversation
    ON rag_v2_answer_traces (conversation_id);

CREATE INDEX idx_rag_v2_answer_traces_outcome
    ON rag_v2_answer_traces (outcome, created_at DESC);
