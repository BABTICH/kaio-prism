-- 20261022000001_init_extensions.sql
CREATE EXTENSION IF NOT EXISTS "vector";    -- pgvector 0.8+ (HNSW + iterative scans)
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- fuzzy matching for medical typos
CREATE EXTENSION IF NOT EXISTS "unaccent";  -- REQUIRED for French search
CREATE EXTENSION IF NOT EXISTS "citext";    -- case-insensitive emails

-- The built-in 'french' config does NOT fold accents: "cefotaxime" would never
-- match "Céfotaxime". Build a custom config that unaccents first, then stems.
CREATE TEXT SEARCH CONFIGURATION french_unaccent ( COPY = french );
ALTER TEXT SEARCH CONFIGURATION french_unaccent
    ALTER MAPPING FOR hword, hword_part, word
    WITH unaccent, french_stem;

-- Shared updated_at trigger function
CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
