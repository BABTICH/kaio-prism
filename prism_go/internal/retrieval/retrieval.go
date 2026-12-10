// Package retrieval implements Reciprocal Rank Fusion over a vector arm and a
// lexical arm.
//
// The fusion score is 1/(60+vector_rank) + 1/(60+fts_rank) with 1-based ranks;
// an arm a passage is missing from contributes nothing. RRF is rank-only on
// purpose: the calibrated reranker decides relevance, not an absolute cosine
// floor.
package retrieval

import (
	"context"
	"math"
	"sort"
	"strings"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/BABTICH/kaio-prism/prism_go/internal/embedding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

// RRFK is the smoothing constant from the original RRF paper.
const RRFK = 60.0

// DefaultTopK is the number of fused candidates handed to the reranker.
const DefaultTopK = 30

// MaxTopK is the hard ceiling on a caller-supplied limit.
const MaxTopK = 200

// DefaultCandidatesPerArm is how many rows each arm contributes before fusion.
const DefaultCandidatesPerArm = 60

// ReadyStatus is the only document status that is searchable.
const ReadyStatus = models.StatusReady

// Scope narrows the search space. Empty fields mean "no filter".
type Scope struct {
	DocumentID  string
	ModuleID    string
	RagModuleID string
}

// IsScoped reports whether the caller restricted the search.
func (s Scope) IsScoped() bool {
	return s.DocumentID != "" || s.ModuleID != "" || s.RagModuleID != ""
}

// ForDocument restricts the search to one document.
func ForDocument(documentID string) Scope { return Scope{DocumentID: documentID} }

// Chunk is one fused retrieval hit, before reranking.
type Chunk struct {
	ChildID       string
	ParentID      string
	DocumentID    string
	DocumentTitle string
	SectionPath   string
	ParentText    string
	ChildText     string
	VectorRank    *int
	FTSRank       *int
	FusedScore    float64
}

// MatchedBothArms reports whether the passage appeared on both arms.
func (c Chunk) MatchedBothArms() bool { return c.VectorRank != nil && c.FTSRank != nil }

// Result is the outcome of one retrieval call.
type Result struct {
	Chunks           []Chunk
	LexicalDegraded  bool
	CandidatesPerArm int
}

// Retriever is the retrieval stage interface.
type Retriever interface {
	Retrieve(ctx context.Context, query string, queryVector []float32, scope Scope, limit int) (Result, error)
}

// ChunkSource supplies the indexed chunks the memory retriever searches.
type ChunkSource interface {
	IndexedChunks(ctx context.Context) ([]models.IndexedChunk, error)
}

// RRFScore fuses two 1-based ranks. A nil or non-positive rank is absent.
func RRFScore(vectorRank, ftsRank *int) float64 {
	arm := func(rank *int) float64 {
		if rank == nil || *rank <= 0 {
			return 0
		}
		return 1.0 / (RRFK + float64(*rank))
	}
	return arm(vectorRank) + arm(ftsRank)
}

// SortChunks orders by fused score descending, then child id ascending so two
// equal scores never swap between runs.
func SortChunks(chunks []Chunk) {
	sort.SliceStable(chunks, func(i, j int) bool {
		if chunks[i].FusedScore != chunks[j].FusedScore {
			return chunks[i].FusedScore > chunks[j].FusedScore
		}
		return chunks[i].ChildID < chunks[j].ChildID
	})
}

// ClampTopK normalises a requested result count.
func ClampTopK(limit int) int {
	if limit < 1 {
		return 1
	}
	if limit > MaxTopK {
		return MaxTopK
	}
	return limit
}

// HasSearchableTokens reports whether text has at least one alphanumeric
// character worth sending to the lexical arm.
func HasSearchableTokens(query string) bool {
	for _, r := range query {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r > 127 {
			return true
		}
	}
	return false
}

// MemoryRetriever fuses cosine similarity and BM25 over an in-memory catalogue.
type MemoryRetriever struct {
	source ChunkSource
}

// NewMemoryRetriever builds a retriever over a chunk source.
func NewMemoryRetriever(source ChunkSource) *MemoryRetriever {
	return &MemoryRetriever{source: source}
}

// Retrieve implements Retriever.
func (m *MemoryRetriever) Retrieve(ctx context.Context, query string, queryVector []float32, scope Scope, limit int) (Result, error) {
	if len(queryVector) == 0 {
		return Result{}, models.BadRequest("retrieval requires a non-empty query vector")
	}
	if !HasSearchableTokens(query) {
		return Result{}, models.BadRequest("retrieval requires a query with at least one alphanumeric token")
	}
	limit = ClampTopK(limit)
	perArm := DefaultCandidatesPerArm
	if limit*2 > perArm {
		perArm = limit * 2
	}

	catalogue, err := m.source.IndexedChunks(ctx)
	if err != nil {
		return Result{}, models.Internal("retrieval: load index", err)
	}

	type scored struct {
		chunk models.IndexedChunk
		score float64
	}
	filtered := make([]models.IndexedChunk, 0, len(catalogue))
	for _, chunk := range catalogue {
		if !matchesScope(chunk, scope) {
			continue
		}
		if len(chunk.Embedding) != len(queryVector) {
			continue
		}
		filtered = append(filtered, chunk)
	}
	if len(filtered) == 0 {
		return Result{Chunks: []Chunk{}, CandidatesPerArm: perArm}, nil
	}

	// Vector arm.
	vectorHits := make([]scored, 0, len(filtered))
	for _, chunk := range filtered {
		similarity := cosine(queryVector, chunk.Embedding)
		if similarity <= 0 {
			continue
		}
		vectorHits = append(vectorHits, scored{chunk: chunk, score: similarity})
	}
	sort.SliceStable(vectorHits, func(i, j int) bool {
		if vectorHits[i].score != vectorHits[j].score {
			return vectorHits[i].score > vectorHits[j].score
		}
		return vectorHits[i].chunk.ChildID < vectorHits[j].chunk.ChildID
	})
	if len(vectorHits) > perArm {
		vectorHits = vectorHits[:perArm]
	}

	// Lexical arm.
	lexicalHits := lexical(filtered, query)
	if len(lexicalHits) > perArm {
		lexicalHits = lexicalHits[:perArm]
	}

	vectorRank := make(map[string]int, len(vectorHits))
	for index, hit := range vectorHits {
		vectorRank[hit.chunk.ChildID] = index + 1
	}
	ftsRank := make(map[string]int, len(lexicalHits))
	for index, hit := range lexicalHits {
		ftsRank[hit.chunk.ChildID] = index + 1
	}

	byID := make(map[string]models.IndexedChunk, len(filtered))
	for _, chunk := range filtered {
		byID[chunk.ChildID] = chunk
	}

	fused := make([]Chunk, 0, len(vectorRank)+len(ftsRank))
	seen := make(map[string]bool)
	for childID := range vectorRank {
		seen[childID] = true
	}
	for childID := range ftsRank {
		seen[childID] = true
	}
	for childID := range seen {
		chunk := byID[childID]
		var vectorPtr, ftsPtr *int
		if rank, ok := vectorRank[childID]; ok {
			rankCopy := rank
			vectorPtr = &rankCopy
		}
		if rank, ok := ftsRank[childID]; ok {
			rankCopy := rank
			ftsPtr = &rankCopy
		}
		fused = append(fused, Chunk{
			ChildID:       chunk.ChildID,
			ParentID:      chunk.ParentID,
			DocumentID:    chunk.DocumentID,
			DocumentTitle: chunk.DocumentTitle,
			SectionPath:   chunk.SectionPath,
			ParentText:    chunk.ParentText,
			ChildText:     chunk.ChildText,
			VectorRank:    vectorPtr,
			FTSRank:       ftsPtr,
			FusedScore:    RRFScore(vectorPtr, ftsPtr),
		})
	}
	SortChunks(fused)

	// Deduplicate by parent: one parent is one citation target, so two children
	// of the same parent must never appear twice.
	out := make([]Chunk, 0, limit)
	seenParents := make(map[string]bool)
	for _, chunk := range fused {
		if seenParents[chunk.ParentID] {
			continue
		}
		seenParents[chunk.ParentID] = true
		out = append(out, chunk)
		if len(out) >= limit {
			break
		}
	}
	return Result{Chunks: out, CandidatesPerArm: perArm}, nil
}

func matchesScope(chunk models.IndexedChunk, scope Scope) bool {
	if scope.DocumentID != "" && chunk.DocumentID != scope.DocumentID {
		return false
	}
	if scope.ModuleID != "" && chunk.ModuleID != scope.ModuleID && chunk.RagModuleID != scope.ModuleID {
		return false
	}
	if scope.RagModuleID != "" && chunk.RagModuleID != scope.RagModuleID {
		return false
	}
	return true
}

func cosine(a, b []float32) float64 {
	var dot, normA, normB float64
	for index := range a {
		dot += float64(a[index]) * float64(b[index])
		normA += float64(a[index]) * float64(a[index])
		normB += float64(b[index]) * float64(b[index])
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

type lexicalHit struct {
	chunk models.IndexedChunk
	score float64
}

// lexical ranks chunks with Okapi BM25 (k1=1.2, b=0.75).
func lexical(chunks []models.IndexedChunk, query string) []lexicalHit {
	queryTokens := embedding.Tokenize(query)
	if len(queryTokens) == 0 {
		return nil
	}
	type document struct {
		chunk  models.IndexedChunk
		tokens []string
		freq   map[string]int
		length int
	}
	documents := make([]document, 0, len(chunks))
	totalLength := 0
	documentFrequency := make(map[string]int)
	for _, chunk := range chunks {
		tokens := embedding.Tokenize(chunk.ChildText)
		freq := make(map[string]int, len(tokens))
		for _, token := range tokens {
			freq[token]++
		}
		for token := range freq {
			documentFrequency[token]++
		}
		totalLength += len(tokens)
		documents = append(documents, document{chunk: chunk, tokens: tokens, freq: freq, length: len(tokens)})
	}
	if len(documents) == 0 || totalLength == 0 {
		return nil
	}
	const k1 = 1.2
	const b = 0.75
	averageLength := float64(totalLength) / float64(len(documents))
	total := float64(len(documents))

	hits := make([]lexicalHit, 0, len(documents))
	for _, doc := range documents {
		score := 0.0
		for _, token := range queryTokens {
			frequency := doc.freq[token]
			if frequency == 0 {
				continue
			}
			df := float64(documentFrequency[token])
			idf := math.Log(1 + (total-df+0.5)/(df+0.5))
			denominator := float64(frequency) + k1*(1-b+b*float64(doc.length)/averageLength)
			score += idf * float64(frequency) * (k1 + 1) / denominator
		}
		if score > 0 {
			hits = append(hits, lexicalHit{chunk: doc.chunk, score: score})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].score != hits[j].score {
			return hits[i].score > hits[j].score
		}
		return hits[i].chunk.ChildID < hits[j].chunk.ChildID
	})
	return hits
}

// BuildORTSQuery builds a frequency-ordered, OR-joined tsquery from raw text.
// It is the fallback used when the primary websearch parser is rejected.
func BuildORTSQuery(query string) string {
	tokens := embedding.Tokenize(query)
	if len(tokens) == 0 {
		return ""
	}
	order := make([]string, 0, len(tokens))
	freq := make(map[string]int)
	for _, token := range tokens {
		if len([]rune(token)) < 2 {
			continue
		}
		if freq[token] == 0 {
			order = append(order, token)
		}
		freq[token]++
	}
	sort.SliceStable(order, func(i, j int) bool { return freq[order[i]] > freq[order[j]] })
	if len(order) > 12 {
		order = order[:12]
	}
	escaped := make([]string, 0, len(order))
	for _, token := range order {
		escaped = append(escaped, "'"+strings.ReplaceAll(token, "'", "\\'")+"'")
	}
	return strings.Join(escaped, " | ")
}

// RRFSQL mirrors the Rust v2 query: two ranked arms over the same ready-only,
// scope-filtered chunk set, fused by a FULL OUTER JOIN.
const RRFSQL = `
WITH filtered AS NOT MATERIALIZED (
    SELECT c.id AS child_id, c.embedding, c.search_vector
    FROM rag_v2_child_chunks c
    JOIN rag_v2_documents d ON d.id = c.document_id
    WHERE d.status = 'ready'
      AND ($3::UUID IS NULL OR d.module_id = $3 OR d.rag_module_id = $3)
      AND ($4::UUID IS NULL OR d.rag_module_id = $4)
      AND ($5::UUID IS NULL OR d.id = $5)
),
vec AS (
    SELECT f.child_id,
           ROW_NUMBER() OVER (ORDER BY f.embedding <=> $1::vector, f.child_id) AS rank_vec
    FROM filtered f
    ORDER BY f.embedding <=> $1::vector, f.child_id
    LIMIT $6
),
fts AS (
    SELECT f.child_id,
           ROW_NUMBER() OVER (ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', $2)) DESC, f.child_id) AS rank_fts
    FROM filtered f
    WHERE NOT $8::boolean
      AND f.search_vector @@ websearch_to_tsquery('french_unaccent', $2)
    ORDER BY ts_rank_cd(f.search_vector, websearch_to_tsquery('french_unaccent', $2)) DESC, f.child_id
    LIMIT $6
)
SELECT COALESCE(v.child_id, t.child_id) AS child_id,
       c.parent_chunk_id,
       c.document_id,
       d.title AS document_title,
       COALESCE(c.section_path, p.section_path) AS section_path,
       p.text_content AS parent_text,
       c.text_content AS child_text,
       v.rank_vec::BIGINT AS vector_rank,
       t.rank_fts::BIGINT AS fts_rank,
       COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8), 0.0::FLOAT8)
         + COALESCE(1.0::FLOAT8 / (60.0::FLOAT8 + t.rank_fts::FLOAT8), 0.0::FLOAT8) AS rrf_score
FROM vec v
FULL OUTER JOIN fts t ON t.child_id = v.child_id
JOIN rag_v2_child_chunks c ON c.id = COALESCE(v.child_id, t.child_id)
JOIN rag_v2_parent_chunks p ON p.id = c.parent_chunk_id
JOIN rag_v2_documents d ON d.id = c.document_id
ORDER BY rrf_score DESC, child_id ASC
LIMIT $7
`

// PostgresRetriever runs the RRF query on Postgres with pgvector.
type PostgresRetriever struct {
	pool *pgxpool.Pool
}

// NewPostgresRetriever builds a Postgres-backed retriever.
func NewPostgresRetriever(pool *pgxpool.Pool) *PostgresRetriever {
	return &PostgresRetriever{pool: pool}
}

// Retrieve implements Retriever. A failed lexical arm is retried with a simpler
// tsquery and finally degraded to vector-only, flagged in the result.
func (p *PostgresRetriever) Retrieve(ctx context.Context, query string, queryVector []float32, scope Scope, limit int) (Result, error) {
	if len(queryVector) == 0 {
		return Result{}, models.BadRequest("retrieval requires a non-empty query vector")
	}
	if !HasSearchableTokens(query) {
		return Result{}, models.BadRequest("retrieval requires a query with at least one alphanumeric token")
	}
	limit = ClampTopK(limit)
	perArm := DefaultCandidatesPerArm
	if limit*2 > perArm {
		perArm = limit * 2
	}
	vectorLiteral := embedding.FormatPgVector(queryVector)
	trimmed := strings.TrimSpace(query)

	if chunks, err := p.run(ctx, vectorLiteral, trimmed, scope, perArm, limit, false); err == nil {
		return Result{Chunks: chunks, CandidatesPerArm: perArm}, nil
	}
	if fallback := BuildORTSQuery(trimmed); fallback != "" {
		if chunks, err := p.run(ctx, vectorLiteral, fallback, scope, perArm, limit, false); err == nil {
			return Result{Chunks: chunks, CandidatesPerArm: perArm}, nil
		}
	}
	chunks, err := p.run(ctx, vectorLiteral, trimmed, scope, perArm, limit, true)
	if err != nil {
		return Result{}, models.Internal("retrieval: Postgres query failed", err)
	}
	return Result{Chunks: chunks, LexicalDegraded: true, CandidatesPerArm: perArm}, nil
}

func (p *PostgresRetriever) run(ctx context.Context, vectorLiteral, queryText string, scope Scope, perArm, limit int, lexicalDisabled bool) ([]Chunk, error) {
	rows, err := p.pool.Query(ctx, RRFSQL,
		vectorLiteral,
		queryText,
		nullable(scope.ModuleID),
		nullable(scope.RagModuleID),
		nullable(scope.DocumentID),
		perArm,
		limit,
		lexicalDisabled,
	)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	chunks := make([]Chunk, 0, limit)
	for rows.Next() {
		var (
			chunk      Chunk
			section    *string
			vectorRank *int64
			ftsRank    *int64
			fused      float64
			parentID   string
			documentID string
			title      string
			parentText string
			childText  string
			childID    string
		)
		if err := rows.Scan(&childID, &parentID, &documentID, &title, &section, &parentText, &childText, &vectorRank, &ftsRank, &fused); err != nil {
			return nil, err
		}
		chunk = Chunk{
			ChildID:       childID,
			ParentID:      parentID,
			DocumentID:    documentID,
			DocumentTitle: title,
			ParentText:    parentText,
			ChildText:     childText,
			FusedScore:    fused,
		}
		if section != nil {
			chunk.SectionPath = *section
		}
		if vectorRank != nil {
			value := int(*vectorRank)
			chunk.VectorRank = &value
		}
		if ftsRank != nil {
			value := int(*ftsRank)
			chunk.FTSRank = &value
		}
		chunks = append(chunks, chunk)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	return chunks, nil
}

func nullable(value string) any {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	return value
}

// QueryString is a small debug helper returning the SQL text.
func QueryString() string { return RRFSQL }
