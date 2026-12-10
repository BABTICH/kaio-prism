package store

import (
	"context"
	_ "embed"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/BABTICH/kaio-prism/prism_go/internal/embedding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

//go:embed schema.sql
var schemaSQL string

// PostgresStore is the durable Store implementation.
type PostgresStore struct {
	pool *pgxpool.Pool
}

// NewPostgres opens a pgx v5 pool and verifies the connection.
func NewPostgres(ctx context.Context, databaseURL string) (*PostgresStore, error) {
	if strings.TrimSpace(databaseURL) == "" {
		return nil, models.BadRequest("DATABASE_URL is empty")
	}
	pool, err := pgxpool.New(ctx, databaseURL)
	if err != nil {
		return nil, models.Internal("store: open Postgres pool", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		return nil, models.Internal("store: ping Postgres", err)
	}
	return &PostgresStore{pool: pool}, nil
}

// Migrate applies the embedded schema. It is idempotent and safe on startup.
func (s *PostgresStore) Migrate(ctx context.Context) error {
	conn, err := s.pool.Acquire(ctx)
	if err != nil {
		return models.Internal("store: acquire connection for migration", err)
	}
	defer conn.Release()
	// PgConn.Exec uses the simple protocol, which is required for a multi
	// statement schema containing dollar-quoted blocks.
	if err := conn.Conn().PgConn().Exec(ctx, schemaSQL).Close(); err != nil {
		return models.Internal("store: apply schema", err)
	}
	return nil
}

// CreateDocument implements Store.
func (s *PostgresStore) CreateDocument(ctx context.Context, document *models.Document) error {
	if document == nil {
		return models.BadRequest("document is nil")
	}
	if document.ID == "" {
		document.ID = models.NewID()
	}
	now := time.Now().UTC()
	if document.CreatedAt.IsZero() {
		document.CreatedAt = now
	}
	document.UpdatedAt = now
	if document.Status == "" {
		document.Status = models.StatusProcessing
	}
	if document.Language == "" {
		document.Language = "fr"
	}
	if document.DocKind == "" {
		document.DocKind = "course"
	}
	_, err := s.pool.Exec(ctx, `
		INSERT INTO rag_v2_documents
			(id, title, filename, r2_key, module_id, rag_module_id, semester_id,
			 language, doc_kind, status, failure_reason, page_count, chunk_count,
			 content_hash, created_at, updated_at)
		VALUES ($1::uuid, $2, $3, $4, $5::uuid, $6::uuid, $7::uuid,
			$8, $9, $10, $11, $12, $13, $14, $15, $16)`,
		document.ID, document.Title, document.Filename, document.R2Key,
		nullable(document.ModuleID), nullable(document.RagModuleID), nullable(document.SemesterID),
		document.Language, document.DocKind, document.Status, nullable(document.FailureReason),
		nilIfZero(document.PageCount), document.ChunkCount, nullable(document.ContentHash),
		document.CreatedAt, document.UpdatedAt,
	)
	if err != nil {
		return models.Internal("store: insert document", err)
	}
	return nil
}

// UpdateDocument implements Store.
func (s *PostgresStore) UpdateDocument(ctx context.Context, document *models.Document) error {
	if document == nil {
		return models.BadRequest("document is nil")
	}
	if document.UpdatedAt.IsZero() {
		document.UpdatedAt = time.Now().UTC()
	}
	tag, err := s.pool.Exec(ctx, `
		UPDATE rag_v2_documents SET
			title = $2, filename = $3, r2_key = $4,
			module_id = $5::uuid, rag_module_id = $6::uuid, semester_id = $7::uuid,
			language = $8, doc_kind = $9, status = $10, failure_reason = $11,
			page_count = $12, chunk_count = $13, content_hash = $14, updated_at = $15
		WHERE id = $1::uuid`,
		document.ID, document.Title, document.Filename, document.R2Key,
		nullable(document.ModuleID), nullable(document.RagModuleID), nullable(document.SemesterID),
		document.Language, document.DocKind, document.Status, nullable(document.FailureReason),
		nilIfZero(document.PageCount), document.ChunkCount, nullable(document.ContentHash),
		document.UpdatedAt,
	)
	if err != nil {
		return models.Internal("store: update document", err)
	}
	if tag.RowsAffected() == 0 {
		return models.NotFound("document " + document.ID + " not found")
	}
	return nil
}

// GetDocument implements Store.
func (s *PostgresStore) GetDocument(ctx context.Context, id string) (*models.Document, error) {
	row := s.pool.QueryRow(ctx, documentSelect+` WHERE id = $1::uuid`, id)
	document, err := scanDocument(row)
	if err != nil {
		if err == pgx.ErrNoRows {
			return nil, models.NotFound("document " + id + " not found")
		}
		return nil, models.Internal("store: get document", err)
	}
	return document, nil
}

// ListDocuments implements Store.
func (s *PostgresStore) ListDocuments(ctx context.Context) ([]models.Document, error) {
	rows, err := s.pool.Query(ctx, documentSelect+` ORDER BY created_at DESC`)
	if err != nil {
		return nil, models.Internal("store: list documents", err)
	}
	defer rows.Close()
	documents := make([]models.Document, 0, 8)
	for rows.Next() {
		document, err := scanDocument(rows)
		if err != nil {
			return nil, models.Internal("store: scan document", err)
		}
		documents = append(documents, *document)
	}
	if err := rows.Err(); err != nil {
		return nil, models.Internal("store: list documents", err)
	}
	return documents, nil
}

const documentSelect = `
	SELECT id::text, title, filename, COALESCE(r2_key, ''),
	       COALESCE(module_id::text, ''), COALESCE(rag_module_id::text, ''),
	       COALESCE(semester_id::text, ''), language, doc_kind, status,
	       failure_reason, page_count, chunk_count, COALESCE(content_hash, ''),
	       created_at, updated_at
	FROM rag_v2_documents`

type scanner interface {
	Scan(dest ...any) error
}

func scanDocument(row scanner) (*models.Document, error) {
	var (
		document      models.Document
		failureReason *string
		pageCount     *int
	)
	if err := row.Scan(
		&document.ID, &document.Title, &document.Filename, &document.R2Key,
		&document.ModuleID, &document.RagModuleID, &document.SemesterID,
		&document.Language, &document.DocKind, &document.Status,
		&failureReason, &pageCount, &document.ChunkCount, &document.ContentHash,
		&document.CreatedAt, &document.UpdatedAt,
	); err != nil {
		return nil, err
	}
	if failureReason != nil {
		document.FailureReason = *failureReason
	}
	if pageCount != nil {
		document.PageCount = *pageCount
	}
	return &document, nil
}

// DeleteChunks implements Store.
func (s *PostgresStore) DeleteChunks(ctx context.Context, documentID string) error {
	_, err := s.pool.Exec(ctx, `DELETE FROM rag_v2_child_chunks WHERE document_id = $1::uuid`, documentID)
	if err != nil {
		return models.Internal("store: delete child chunks", err)
	}
	_, err = s.pool.Exec(ctx, `DELETE FROM rag_v2_parent_chunks WHERE document_id = $1::uuid`, documentID)
	if err != nil {
		return models.Internal("store: delete parent chunks", err)
	}
	return nil
}

// SaveChunks implements Store and replaces the document's chunks atomically.
func (s *PostgresStore) SaveChunks(ctx context.Context, documentID string, parents []models.ParentChunk, children []models.ChildChunk) error {
	tx, err := s.pool.Begin(ctx)
	if err != nil {
		return models.Internal("store: begin chunk transaction", err)
	}
	defer func() { _ = tx.Rollback(ctx) }()

	if _, err := tx.Exec(ctx, `DELETE FROM rag_v2_child_chunks WHERE document_id = $1::uuid`, documentID); err != nil {
		return models.Internal("store: delete old child chunks", err)
	}
	if _, err := tx.Exec(ctx, `DELETE FROM rag_v2_parent_chunks WHERE document_id = $1::uuid`, documentID); err != nil {
		return models.Internal("store: delete old parent chunks", err)
	}
	for _, parent := range parents {
		if _, err := tx.Exec(ctx, `
			INSERT INTO rag_v2_parent_chunks (id, document_id, chunk_index, section_path, text_content)
			VALUES ($1::uuid, $2::uuid, $3, $4, $5)`,
			parent.ID, documentID, parent.ChunkIndex, nullable(parent.SectionPath), parent.Text,
		); err != nil {
			return models.Internal("store: insert parent chunk", err)
		}
	}
	for _, child := range children {
		if len(child.Embedding) == 0 {
			return models.BadRequestf("child chunk %s has no embedding", child.ID)
		}
		if _, err := tx.Exec(ctx, `
			INSERT INTO rag_v2_child_chunks
				(id, document_id, parent_chunk_id, chunk_index, section_path, text_content, embedding)
			VALUES ($1::uuid, $2::uuid, $3::uuid, $4, $5, $6, $7::vector)`,
			child.ID, documentID, child.ParentID, child.ChunkIndex,
			nullable(child.SectionPath), child.Text, embedding.FormatPgVector(child.Embedding),
		); err != nil {
			return models.Internal("store: insert child chunk", err)
		}
	}
	if err := tx.Commit(ctx); err != nil {
		return models.Internal("store: commit chunk transaction", err)
	}
	return nil
}

// ListChunks implements Store.
func (s *PostgresStore) ListChunks(ctx context.Context, documentID string) ([]models.ParentChunk, []models.ChildChunk, error) {
	parentRows, err := s.pool.Query(ctx, `
		SELECT id::text, document_id::text, chunk_index, COALESCE(section_path, ''), text_content
		FROM rag_v2_parent_chunks WHERE document_id = $1::uuid ORDER BY chunk_index`, documentID)
	if err != nil {
		return nil, nil, models.Internal("store: list parent chunks", err)
	}
	defer parentRows.Close()
	parents := make([]models.ParentChunk, 0, 8)
	for parentRows.Next() {
		var parent models.ParentChunk
		if err := parentRows.Scan(&parent.ID, &parent.DocumentID, &parent.ChunkIndex, &parent.SectionPath, &parent.Text); err != nil {
			return nil, nil, models.Internal("store: scan parent chunk", err)
		}
		parents = append(parents, parent)
	}
	if err := parentRows.Err(); err != nil {
		return nil, nil, models.Internal("store: list parent chunks", err)
	}

	childRows, err := s.pool.Query(ctx, `
		SELECT id::text, document_id::text, parent_chunk_id::text, chunk_index,
		       COALESCE(section_path, ''), text_content
		FROM rag_v2_child_chunks WHERE document_id = $1::uuid ORDER BY chunk_index`, documentID)
	if err != nil {
		return nil, nil, models.Internal("store: list child chunks", err)
	}
	defer childRows.Close()
	children := make([]models.ChildChunk, 0, 8)
	for childRows.Next() {
		var child models.ChildChunk
		if err := childRows.Scan(&child.ID, &child.DocumentID, &child.ParentID, &child.ChunkIndex, &child.SectionPath, &child.Text); err != nil {
			return nil, nil, models.Internal("store: scan child chunk", err)
		}
		children = append(children, child)
	}
	if err := childRows.Err(); err != nil {
		return nil, nil, models.Internal("store: list child chunks", err)
	}
	return parents, children, nil
}

// IndexedChunks implements retrieval.ChunkSource.
func (s *PostgresStore) IndexedChunks(ctx context.Context) ([]models.IndexedChunk, error) {
	rows, err := s.pool.Query(ctx, `
		SELECT c.id::text, c.parent_chunk_id::text, c.document_id::text,
		       d.title, d.filename,
		       COALESCE(d.module_id::text, ''), COALESCE(d.rag_module_id::text, ''),
		       COALESCE(c.section_path, ''), p.text_content, c.text_content,
		       c.embedding::text
		FROM rag_v2_child_chunks c
		JOIN rag_v2_parent_chunks p ON p.id = c.parent_chunk_id
		JOIN rag_v2_documents d ON d.id = c.document_id
		WHERE d.status = 'ready'
		ORDER BY c.document_id, c.chunk_index`)
	if err != nil {
		return nil, models.Internal("store: load index", err)
	}
	defer rows.Close()
	indexed := make([]models.IndexedChunk, 0, 64)
	for rows.Next() {
		var (
			chunk         models.IndexedChunk
			embeddingText string
		)
		if err := rows.Scan(&chunk.ChildID, &chunk.ParentID, &chunk.DocumentID,
			&chunk.DocumentTitle, &chunk.DocumentFilename, &chunk.ModuleID, &chunk.RagModuleID,
			&chunk.SectionPath, &chunk.ParentText, &chunk.ChildText, &embeddingText); err != nil {
			return nil, models.Internal("store: scan indexed chunk", err)
		}
		chunk.Embedding = parseVector(embeddingText)
		indexed = append(indexed, chunk)
	}
	if err := rows.Err(); err != nil {
		return nil, models.Internal("store: load index", err)
	}
	return indexed, nil
}

// WriteTrace implements Store.
func (s *PostgresStore) WriteTrace(ctx context.Context, trace models.Trace) error {
	if trace.ID == "" {
		trace.ID = models.NewID()
	}
	if trace.CreatedAt.IsZero() {
		trace.CreatedAt = time.Now().UTC()
	}
	if trace.CitedChunkIDs == nil {
		trace.CitedChunkIDs = []string{}
	}
	_, err := s.pool.Exec(ctx, `
		INSERT INTO rag_v2_answer_traces
			(id, query, outcome, cited_chunk_ids, top_score, gate, latency_ms, created_at)
		VALUES ($1::uuid, $2, $3, $4::text[]::uuid[], $5, $6, $7, $8)`,
		trace.ID, trace.Query, trace.Outcome, trace.CitedChunkIDs,
		trace.TopScore, nullable(trace.Gate), trace.LatencyMs, trace.CreatedAt,
	)
	if err != nil {
		return models.Internal("store: insert trace", err)
	}
	return nil
}

// ListTraces implements Store.
func (s *PostgresStore) ListTraces(ctx context.Context, limit int) ([]models.Trace, error) {
	if limit <= 0 {
		limit = 50
	}
	rows, err := s.pool.Query(ctx, `
		SELECT id::text, query, outcome,
		       COALESCE(array(SELECT item::text FROM unnest(cited_chunk_ids) AS item), '{}'),
		       top_score, COALESCE(gate, ''), COALESCE(latency_ms, 0), created_at
		FROM rag_v2_answer_traces
		ORDER BY created_at DESC
		LIMIT $1`, limit)
	if err != nil {
		return nil, models.Internal("store: list traces", err)
	}
	defer rows.Close()
	traces := make([]models.Trace, 0, limit)
	for rows.Next() {
		var (
			trace    models.Trace
			topScore *float64
		)
		if err := rows.Scan(&trace.ID, &trace.Query, &trace.Outcome, &trace.CitedChunkIDs,
			&topScore, &trace.Gate, &trace.LatencyMs, &trace.CreatedAt); err != nil {
			return nil, models.Internal("store: scan trace", err)
		}
		trace.TopScore = topScore
		traces = append(traces, trace)
	}
	if err := rows.Err(); err != nil {
		return nil, models.Internal("store: list traces", err)
	}
	return traces, nil
}

// Close implements Store.
func (s *PostgresStore) Close() {
	if s.pool != nil {
		s.pool.Close()
	}
}

// Pool exposes the underlying pool for callers that need it (retrievers).
func (s *PostgresStore) Pool() *pgxpool.Pool { return s.pool }

func nilIfZero(value int) any {
	if value == 0 {
		return nil
	}
	return value
}

func parseVector(text string) []float32 {
	text = strings.TrimSpace(text)
	text = strings.TrimPrefix(text, "[")
	text = strings.TrimSuffix(text, "]")
	if text == "" {
		return nil
	}
	parts := strings.Split(text, ",")
	vector := make([]float32, 0, len(parts))
	for _, part := range parts {
		value, err := strconv.ParseFloat(strings.TrimSpace(part), 32)
		if err != nil {
			return nil
		}
		vector = append(vector, float32(value))
	}
	return vector
}
