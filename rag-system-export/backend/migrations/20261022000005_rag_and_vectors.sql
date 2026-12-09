-- 20261022000005_rag_and_vectors.sql
CREATE TABLE rag_documents (
    id UUID PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    r2_key VARCHAR(500) NOT NULL,
    module_id UUID REFERENCES modules(id) ON DELETE SET NULL,
    semester_id UUID REFERENCES semesters(id) ON DELETE SET NULL,
    status VARCHAR(50) NOT NULL DEFAULT 'processing', -- processing | ready | failed
    failure_reason TEXT,
    page_count INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE rag_parent_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section_title VARCHAR(255),
    text_content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_doc_parent_index UNIQUE (document_id, chunk_index)
);

CREATE TABLE rag_child_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES rag_documents(id) ON DELETE CASCADE,
    parent_chunk_id UUID NOT NULL REFERENCES rag_parent_chunks(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text_content TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS
        (to_tsvector('french_unaccent', text_content)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_doc_child_index UNIQUE (document_id, chunk_index)
);

-- HNSW Vector Index (Cosine Distance)
CREATE INDEX idx_rag_child_embedding_hnsw
    ON rag_child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- GIN Index on Full-Text Search Vector
CREATE INDEX idx_rag_child_search_vector ON rag_child_chunks USING gin (search_vector);

-- Trigram Index for Substring / Typo Matching on Medical Terms
CREATE INDEX idx_rag_child_trgm ON rag_child_chunks USING gin (text_content gin_trgm_ops);

CREATE TRIGGER rag_documents_updated_at BEFORE UPDATE ON rag_documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
