-- 20261107000001_rag_v2_chunk_index_rename.sql
--
-- The RAG v2 ingestion code writes and reads the chunk position as
-- `chunk_index`, but the original table definition (20261106000001) named the
-- column `chunk_id`. Every ingestion therefore failed with
--
--     column "chunk_index" of relation "rag_v2_parent_chunks" does not exist
--
-- and so no document could ever reach `ready`, leaving retrieval with an
-- always-empty corpus.
--
-- `chunk_id` was also a misleading name: the value is a zero-based POSITION
-- within the document, not an identifier (the identifier is the `id` column).
-- Renaming keeps one spelling across SQL, Rust structs and traces.
--
-- Migrations are append-only, so the original file is left untouched.
--
-- The guard is what makes this safe to run on a database where the column was
-- already renamed by hand: `ADD COLUMN IF NOT EXISTS` + `DROP COLUMN IF EXISTS`
-- is a no-op when only `chunk_index` exists, and a no-op when only `chunk_id`
-- exists, so the migration is idempotent instead of aborting the whole boot.

-- Parent chunks: rename `chunk_id` -> `chunk_index` when the old name is there.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'rag_v2_parent_chunks'
          AND column_name = 'chunk_id'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'rag_v2_parent_chunks'
          AND column_name = 'chunk_index'
    ) THEN
        ALTER TABLE rag_v2_parent_chunks RENAME COLUMN chunk_id TO chunk_index;
    END IF;
END $$;

-- Child chunks: same rename.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'rag_v2_child_chunks'
          AND column_name = 'chunk_id'
    ) AND NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'rag_v2_child_chunks'
          AND column_name = 'chunk_index'
    ) THEN
        ALTER TABLE rag_v2_child_chunks RENAME COLUMN chunk_id TO chunk_index;
    END IF;
END $$;

-- The unique constraints were generated from the old name; rename them when
-- they still carry it. A constraint that is already renamed is skipped.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'uq_rag_v2_doc_parent_index'
          AND conrelid = 'rag_v2_parent_chunks'::regclass
    ) THEN
        ALTER TABLE rag_v2_parent_chunks
            RENAME CONSTRAINT uq_rag_v2_doc_parent_index TO uq_rag_v2_doc_parent_chunk_index;
    END IF;
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'uq_rag_v2_doc_child_index'
          AND conrelid = 'rag_v2_child_chunks'::regclass
    ) THEN
        ALTER TABLE rag_v2_child_chunks
            RENAME CONSTRAINT uq_rag_v2_doc_child_index TO uq_rag_v2_doc_child_chunk_index;
    END IF;
END $$;
