# 02 — Database & Hybrid RAG Engine

This document details the PostgreSQL 16+ relational schema, vector indexing via `pgvector`, French full-text search with accent folding, and the SQL implementation of **Reciprocal Rank Fusion (RRF)** for medical RAG.

> Conventions (binding): every PK is `id UUID`, **app-generated UUIDv7** (`uuid::Uuid::now_v7()`), passed on INSERT — no DB-side v4 defaults. Every mutable table has `created_at`/`updated_at TIMESTAMPTZ`, and `updated_at` is maintained by the shared trigger defined in migration 0001 (§1).

---

## 1. Extensions & Text-Search Configuration

```sql
-- 20261022000001_init_extensions.sql
CREATE EXTENSION IF NOT EXISTS "vector";    -- pgvector 0.8+ (HNSW + iterative scans)
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- fuzzy matching for medical typos
CREATE EXTENSION IF NOT EXISTS "unaccent";  -- REQUIRED for French search (see below)
CREATE EXTENSION IF NOT EXISTS "citext";    -- case-insensitive emails

-- The built-in 'french' config does NOT fold accents: "cefotaxime" would never
-- match "Céfotaxime". Build a custom config that unaccents first, then stems.
CREATE TEXT SEARCH CONFIGURATION french_unaccent ( COPY = french );
ALTER TEXT SEARCH CONFIGURATION french_unaccent
    ALTER MAPPING FOR hword, hword_part, word
    WITH unaccent, french_stem;

-- Shared updated_at trigger function (applied per-table below)
CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
```

**Deployment note:** all of the above install cleanly on plain PG16/17, Supabase, and RDS. No BM25 extension (`pg_search`/ParadeDB) is used or permitted — it is unavailable on managed hosts, and `ts_rank_cd` over `french_unaccent` is the approved lexical scorer.

---

## 2. Core Relational Tables (Summary DDL)

### 2.1 Users & Identity
```sql
CREATE TYPE user_role AS ENUM ('student', 'doctor', 'admin');
CREATE TYPE subscription_tier AS ENUM ('free', 'semester_standard', 'semester_all_access', 'annual_pass');

CREATE TABLE users (
    id UUID PRIMARY KEY,                        -- app-generated UUIDv7
    email CITEXT NOT NULL UNIQUE,               -- citext: Alice@x.ma == alice@x.ma
    password_hash VARCHAR(255) NOT NULL,        -- argon2id (new) or bcrypt (migrated legacy)
    full_name VARCHAR(150),
    role user_role NOT NULL DEFAULT 'student',
    plan subscription_tier NOT NULL DEFAULT 'free',
    plan_expires_at TIMESTAMPTZ,
    is_active BOOLEAN NOT NULL DEFAULT true,    -- ban switch; checked at token refresh
    token_version INTEGER NOT NULL DEFAULT 0,   -- bump to invalidate all issued access tokens
    xp INTEGER NOT NULL DEFAULT 0,              -- INTEGER everywhere (Redis sync uses i64, not f64)
    streak_days INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TRIGGER users_updated_at BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();
-- No extra email index: the UNIQUE constraint already provides it.
```

**Postgres is the source of truth for XP.** Valkey ZSETs are a read-optimization rebuilt from `users.xp` (see `03` §4).

### 2.2 Academic Catalog (Semesters, Modules, Lessons)
```sql
CREATE TABLE semesters (
    id UUID PRIMARY KEY,
    code VARCHAR(50) NOT NULL UNIQUE,           -- "S1", "S2"
    name VARCHAR(150) NOT NULL,
    order_index INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE modules (
    id UUID PRIMARY KEY,
    semester_id UUID NOT NULL REFERENCES semesters(id) ON DELETE RESTRICT,
    title VARCHAR(200) NOT NULL,
    slug VARCHAR(200) NOT NULL UNIQUE,
    icon VARCHAR(100) DEFAULT 'Stethoscope',
    order_index INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE lessons (
    id UUID PRIMARY KEY,
    module_id UUID NOT NULL REFERENCES modules(id) ON DELETE CASCADE,
    title VARCHAR(255) NOT NULL,
    slug VARCHAR(255) NOT NULL,
    content_html TEXT,
    order_index INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_module_lesson_slug UNIQUE (module_id, slug)
);
```

### 2.3 Progress (idempotent by contract)
```sql
CREATE TABLE progress_entries (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    lesson_id UUID NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
    completed BOOLEAN NOT NULL DEFAULT false,
    score_pct NUMERIC(5,2),
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_user_lesson_progress UNIQUE (user_id, lesson_id)
);
```

All progress writes use `INSERT ... ON CONFLICT (user_id, lesson_id) DO UPDATE SET completed = true, completed_at = COALESCE(progress_entries.completed_at, NOW()) RETURNING id`. Re-completing a lesson is a **200 no-op**, never an error (see §6).

### 2.4 QCM (packs → questions; choices as JSONB)
```sql
CREATE TABLE qcm_packs (
    id UUID PRIMARY KEY,
    module_id UUID REFERENCES modules(id) ON DELETE SET NULL,
    title VARCHAR(255) NOT NULL,
    slug VARCHAR(255) NOT NULL UNIQUE,
    description TEXT,
    is_active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE qcm_questions (
    id UUID PRIMARY KEY,
    pack_id UUID NOT NULL REFERENCES qcm_packs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    -- [{ "id": "a", "text": "...", "is_correct": true }, ...]
    choices JSONB NOT NULL,
    explanation TEXT,
    -- attempt stats, updated atomically per submission:
    attempt_count INTEGER NOT NULL DEFAULT 0,
    correct_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_pack_question_position UNIQUE (pack_id, position)
);

CREATE TABLE qcm_attempts (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    pack_id UUID NOT NULL REFERENCES qcm_packs(id) ON DELETE CASCADE,
    score_pct NUMERIC(5,2) NOT NULL,
    answers JSONB NOT NULL,          -- [{question_id, selected, is_correct}] snapshot
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_qcm_attempts_user ON qcm_attempts (user_id, created_at DESC);
```

**`/qcm/submit` contract:** body = `{ pack_id, answers: [{question_id, selected_choice_id}] }` → server grades against `qcm_questions.choices`, inserts one `qcm_attempts` row, bumps question stats with a single `UPDATE ... SET attempt_count = attempt_count + 1, correct_count = correct_count + <n>`, and awards XP via `leaderboard_service` (`03` §4). Response = `{ score_pct, correct_count, total, xp_awarded, explanations[] }`.

### 2.5 Flashcards & SM-2 Spaced Repetition
```sql
CREATE TABLE flashcard_decks (
    id UUID PRIMARY KEY,
    module_id UUID REFERENCES modules(id) ON DELETE SET NULL,
    title VARCHAR(255) NOT NULL,
    slug VARCHAR(255) NOT NULL UNIQUE,
    is_active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE flashcards (
    id UUID PRIMARY KEY,
    deck_id UUID NOT NULL REFERENCES flashcard_decks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    front TEXT NOT NULL,
    back TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_deck_card_position UNIQUE (deck_id, position)
);

CREATE TABLE flashcard_reviews (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    card_id UUID NOT NULL REFERENCES flashcards(id) ON DELETE CASCADE,  -- real FK (was dangling)
    ease_factor NUMERIC(4,2) NOT NULL DEFAULT 2.50,
    interval_days INTEGER NOT NULL DEFAULT 0,
    repetition_number INTEGER NOT NULL DEFAULT 0,
    due_date DATE NOT NULL DEFAULT CURRENT_DATE,
    last_reviewed_at TIMESTAMPTZ,
    CONSTRAINT uq_user_card_review UNIQUE (user_id, card_id)
);
CREATE INDEX idx_flashcard_reviews_due ON flashcard_reviews (user_id, due_date);
```

**SM-2 update rules (binding).** `POST /flashcards/review { card_id, grade }`, `grade ∈ 0..5`. Upsert the review row `ON CONFLICT (user_id, card_id)`, then apply:
- `grade < 3` → `repetition_number = 0`, `interval_days = 1`, `due_date = CURRENT_DATE + 1`.
- `grade ≥ 3` → `repetition_number += 1`; interval = 1 (rep 1), 6 (rep 2), else `round(interval_days * ease_factor)`.
- `ease_factor = max(1.30, ease_factor + (0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)))`.
`GET /flashcards/due?deck_id=` returns cards whose review row is missing or `due_date <= CURRENT_DATE`.

---

## 3. RAG Engine: Parent-Child Chunking, Vectors & Ingestion

Medical textbooks and lecture slides use **hierarchical chunking**:
1. **Child chunks (~150 tokens):** embedded for granular vector matching.
2. **Parent chunks (~600 tokens):** surrounding narrative delivered to the LLM when a child matches.

```sql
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
    -- 768-dim: EMBEDDING_MODEL + EMBEDDING_DIMS come from config (see below).
    embedding vector(768) NOT NULL,
    search_vector tsvector GENERATED ALWAYS AS
        (to_tsvector('french_unaccent', text_content)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Retry guard for ingestion re-runs (same as parent table):
    CONSTRAINT uq_doc_child_index UNIQUE (document_id, chunk_index)
);
```

**Embedding provider (binding):** OpenRouter does **not** offer embeddings. Use a direct provider — default: OpenAI `text-embedding-3-small` with `dimensions: 768` in the request (matches `vector(768)`). Model name and dims live in config; changing dims later requires a full re-index (new column + backfill), so treat it as a one-way decision.

**Ingestion pipeline (`services/ingestion_service.rs`):**
1. Admin upload → validate (size/type) → store in **Cloudflare R2** via S3-compatible API (`aws-sdk-s3` crate; `R2_*` config) → insert `rag_documents(status='processing')`.
2. Background job (Tokio task now; apalis if durability is needed): download → extract text (PDFs via `pdf-extract` crate — pure Rust, works in a scratch/distroless container; no poppler; Markdown/text decoded as UTF-8) → chunk parent (~600 tokens, section-aware) → split children (~150 tokens) → embed in batches of ≤100 with retry/backoff → insert chunks **in one transaction per document** (unique indexes make re-runs idempotent: `ON CONFLICT DO NOTHING`).
3. Success → `status='ready'`; any failure → `status='failed', failure_reason=...`. **Only `ready` documents are searchable** (§4).

### Vector & Keyword Indexing (HNSW + GIN)
```sql
-- 1. HNSW vector index (cosine). m=16, ef_construction=64: latency/recall sweet spot.
CREATE INDEX idx_rag_child_embedding_hnsw
    ON rag_child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- 2. GIN on the FTS vector
CREATE INDEX idx_rag_child_search_vector ON rag_child_chunks USING gin (search_vector);

-- 3. Trigram index for substring/typo matching on medical terms
CREATE INDEX idx_rag_child_trgm ON rag_child_chunks USING gin (text_content gin_trgm_ops);
```

**Filtered ANN recall (binding):** module/semester filters are applied *after* HNSW fetches candidates, so filtered queries can come back nearly empty. The pool's `after_connect` hook runs `SET hnsw.iterative_scan = relaxed` (pgvector 0.8+) on every connection — do not remove it.

---

## 4. Hybrid Search via Reciprocal Rank Fusion (RRF) in SQL

Medical queries mix exact terms (*"Syndrome de Guillain-Barré"*, *"Posologie Céfotaxime"*) with paraphrases. Vector-only misses exact terms; lexical-only misses paraphrases. RRF merges both ranked lists with the standard constant k = 60:

RRF(d) = 1/(60 + rank_vector(d)) + 1/(60 + rank_text(d))

### The Hybrid Query (`sqlx`)
```sql
WITH vector_ranked AS (
    SELECT
        c.id AS child_id,
        c.parent_chunk_id,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> $1::vector) AS rank_v
    FROM rag_child_chunks c
    JOIN rag_documents d ON c.document_id = d.id
    WHERE d.status = 'ready'                              -- never search half-ingested docs
      AND ($2::UUID IS NULL OR d.module_id = $2)
    ORDER BY c.embedding <=> $1::vector
    LIMIT 30
),
text_ranked AS (
    SELECT
        c.id AS child_id,
        c.parent_chunk_id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(c.search_vector, websearch_to_tsquery('french_unaccent', $3)) DESC
        ) AS rank_t
    FROM rag_child_chunks c
    JOIN rag_documents d ON c.document_id = d.id
    WHERE d.status = 'ready'
      AND ($2::UUID IS NULL OR d.module_id = $2)
      AND c.search_vector @@ websearch_to_tsquery('french_unaccent', $3)
    LIMIT 30
),
combined AS (
    SELECT
        COALESCE(v.child_id, t.child_id) AS child_id,
        COALESCE(v.parent_chunk_id, t.parent_chunk_id) AS parent_chunk_id,
        COALESCE(1.0 / (60.0 + v.rank_v), 0.0) +
        COALESCE(1.0 / (60.0 + t.rank_t), 0.0) AS rrf_score
    FROM vector_ranked v
    FULL OUTER JOIN text_ranked t ON v.child_id = t.child_id
),
best_per_parent AS (
    -- Deduplicate: keep the single best-scoring child per parent context,
    -- so "top $4" means $4 distinct parent passages.
    SELECT DISTINCT ON (parent_chunk_id) child_id, parent_chunk_id, rrf_score
    FROM combined
    ORDER BY parent_chunk_id, rrf_score DESC
)
SELECT
    b.parent_chunk_id,
    b.child_id,
    p.section_title,
    p.text_content AS parent_context,
    child.text_content AS matched_chunk,
    b.rrf_score
FROM best_per_parent b
JOIN rag_parent_chunks p ON b.parent_chunk_id = p.id
JOIN rag_child_chunks child ON b.child_id = child.id
ORDER BY b.rrf_score DESC
LIMIT $4;
```

Notes:
- `websearch_to_tsquery` (not `plainto_tsquery`) so user-typed operators/quotes don't error or silently drop terms.
- If no parent ever has more than one matching child, `DISTINCT ON` is a cheap no-op; keep it — it bounds LLM context size.

### Advantages of This Design
1. **Zero external sync:** chunks are inserted and indexed transactionally; deletes CASCADE.
2. **Parent context delivery:** the LLM receives whole ~600-token passages, not fragments.
3. **Low latency:** HNSW + GIN + `iterative_scan` typically single-digit-to-15 ms at this corpus size (measure; don't quote numbers in prod docs).

### Retrieval activation modes (MedBot)

`POST /api/v1/medbot/chat` resolves retrieval in this order:

1. **Explicit mention** — `@module`, `@rag_module` or `@filename` scopes the search to that target.
2. **Active module chip** — the frontend's `active_module` slug is treated as an implicit mention.
3. **Auto-RAG** — when no mention resolves and `MEDBOT_AUTO_RAG=true` (default), the search runs across every `ready` document and injects up to `MEDBOT_AUTO_RAG_LIMIT` parent passages.
4. **Bypass** — `/generale`, slash commands, greetings/acknowledgements, and messages shorter than `MEDBOT_AUTO_RAG_MIN_CHARS` skip retrieval entirely (0 embedding calls).

In every mode, Vault-locked documents are filtered out for users without all-access. The `⚠️ No relevant textbook context` note is only injected for an explicit mention that returned zero hits; an empty auto-RAG lookup stays silent and the model answers from general knowledge.

---

## 5. MedBot Conversations (memory)

The chat endpoint is multi-turn (see `05` §3). Persistence:

```sql
CREATE TABLE medbot_conversations (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    module_id UUID REFERENCES modules(id) ON DELETE SET NULL,
    title VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE medbot_messages (
    id UUID PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES medbot_conversations(id) ON DELETE CASCADE,
    role VARCHAR(20) NOT NULL,          -- 'user' | 'assistant'
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_medbot_messages_conv ON medbot_messages (conversation_id, id);
```

---

## 6. Write-Conflict & Idempotency Protocol (binding)

- **Every "user did X again" path is `ON CONFLICT`, never catch-23505-in-app:** progress completion, flashcard review upsert, question stats (`+= 1` in one UPDATE).
- Duplicate submissions return **200 with the current state** (idempotent no-op), matching the webhook-idempotency lessons from `docs/MIGRATION_POSTGRES_STUDY.md` §4.
- True conflicts that the client must know about (e.g. duplicate slug on admin create) surface as **409** via the `AppError` mapping (`01` §5).
- XP awards and stat bumps are single-statement atomic updates (`SET xp = xp + $1`), never read-modify-write.
