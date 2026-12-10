// Package service orchestrates the zero-hallucination pipeline:
//
//	embed query -> retrieve (RRF) -> rerank -> gate -> label passages
//	  -> ground (generate + verify + repair/abstain) -> sources -> trace
//
// Exactly one trace is written per run, answered or refused.
package service

import (
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/embedding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/gate"
	"github.com/BABTICH/kaio-prism/prism_go/internal/grounding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/ingest"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/rerank"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
	"github.com/BABTICH/kaio-prism/prism_go/internal/store"
	"github.com/BABTICH/kaio-prism/prism_go/internal/verify"
)

// Search defaults and ceilings.
const (
	DefaultLimit = 5
	MaxLimit     = 20
	// UnknownSourceTitle is used when a document row cannot be resolved.
	UnknownSourceTitle = "unknown source"
	// Trace outcomes.
	OutcomeAnswered = "answered"
	OutcomeRefused  = "refused"
	OutcomeError    = "error"
)

// Policy holds orchestration tunables.
type Policy struct {
	RerankCandidates  int
	GroundingPassages int
	SnippetChars      int
	DefaultLimit      int
	MaxLimit          int
	EmbeddingBatch    int
}

// DefaultPolicy mirrors the Rust v2 policy.
func DefaultPolicy() Policy {
	return Policy{
		RerankCandidates:  config.DefaultRerankCandidates,
		GroundingPassages: config.DefaultGroundingPassages,
		SnippetChars:      config.DefaultSnippetChars,
		DefaultLimit:      DefaultLimit,
		MaxLimit:          MaxLimit,
		EmbeddingBatch:    config.DefaultEmbeddingBatch,
	}
}

// Deps are the collaborators the service needs.
type Deps struct {
	Store     store.Store
	Embedder  embedding.Embedder
	Retriever retrieval.Retriever
	Reranker  rerank.Reranker
	Generator grounding.Generator
	Verifier  verify.Verifier
	Blobs     store.BlobStore
	Policy    Policy
}

// Service is the pipeline orchestrator.
type Service struct {
	store     store.Store
	embedder  embedding.Embedder
	retriever retrieval.Retriever
	reranker  rerank.Reranker
	generator grounding.Generator
	verifier  verify.Verifier
	blobs     store.BlobStore
	policy    Policy
	now       func() time.Time
}

// New builds a service from its collaborators.
func New(deps Deps) *Service {
	policy := deps.Policy
	if policy.RerankCandidates <= 0 {
		policy = DefaultPolicy()
	}
	return &Service{
		store:     deps.Store,
		embedder:  deps.Embedder,
		retriever: deps.Retriever,
		reranker:  deps.Reranker,
		generator: deps.Generator,
		verifier:  deps.Verifier,
		blobs:     deps.Blobs,
		policy:    policy,
		now:       time.Now,
	}
}

// Store exposes the backing store for the HTTP layer.
func (s *Service) Store() store.Store { return s.store }

// Policy exposes the resolved policy.
func (s *Service) Policy() Policy { return s.policy }

// ClampLimit applies the 1..20 contract with a default of 5.
func ClampLimit(limit *int) int {
	value := DefaultLimit
	if limit != nil {
		value = *limit
	}
	if value < 1 {
		return 1
	}
	if value > MaxLimit {
		return MaxLimit
	}
	return value
}

// Search runs the full pipeline for one query.
func (s *Service) Search(ctx context.Context, request models.SearchRequest) (models.SearchResponse, error) {
	started := s.now()
	query := strings.TrimSpace(request.Query)
	if query == "" {
		return models.SearchResponse{}, models.BadRequest("query must not be empty")
	}
	limit := ClampLimit(request.Limit)
	scope := retrieval.Scope{
		DocumentID:  strings.TrimSpace(request.DocumentID),
		ModuleID:    strings.TrimSpace(request.ModuleID),
		RagModuleID: strings.TrimSpace(request.RagModuleID),
	}

	queryVector, err := s.embedder.EmbedQuery(ctx, query)
	if err != nil {
		s.writeTrace(ctx, models.Trace{
			Query: query, Outcome: OutcomeRefused, Gate: gate.GateEmbeddingError,
			LatencyMs: s.elapsed(started),
		})
		return abstainedResponse(gate.GateEmbeddingError, started, s.now), nil
	}

	retrievalLimit := s.policy.RerankCandidates
	if retrievalLimit <= 0 {
		retrievalLimit = retrieval.DefaultTopK
	}
	result, err := s.retriever.Retrieve(ctx, query, queryVector, scope, retrievalLimit)
	if err != nil {
		s.writeTrace(ctx, models.Trace{
			Query: query, Outcome: OutcomeError, Gate: "retrieval_error",
			LatencyMs: s.elapsed(started),
		})
		return models.SearchResponse{}, err
	}

	outcome := rerank.Outcome{Ranked: []rerank.Candidate{}, Scale: rerank.ScaleZeroToTen}
	if len(result.Chunks) > 0 {
		outcome, err = s.reranker.Rerank(ctx, query, result.Chunks, limit)
		if err != nil {
			s.writeTrace(ctx, models.Trace{
				Query: query, Outcome: OutcomeError, Gate: "rerank_error",
				LatencyMs: s.elapsed(started),
			})
			return models.SearchResponse{}, err
		}
	}

	decision := gate.Decide(gate.Default(), outcome.Ranked, scope, outcome.UsedFallback, outcome.Scale)
	if !decision.Passed || len(decision.Chunks) == 0 {
		topScore := decision.TopScore
		s.writeTrace(ctx, models.Trace{
			Query: query, Outcome: OutcomeRefused, Gate: decision.Gate,
			TopScore: &topScore, LatencyMs: s.elapsed(started),
		})
		return abstainedResponse(decision.Gate, started, s.now), nil
	}

	selected := decision.Chunks
	if len(selected) > limit {
		selected = selected[:limit]
	}
	documents := s.loadDocuments(ctx, selected)
	passages := make([]models.Passage, 0, len(selected))
	for _, candidate := range selected {
		title := candidate.Chunk.DocumentTitle
		if document, ok := documents[candidate.Chunk.DocumentID]; ok {
			title = models.DisplayTitle(document.Title, document.Filename)
		} else {
			title = models.DisplayTitle(title, "")
		}
		text := candidate.Chunk.ParentText
		if strings.TrimSpace(text) == "" {
			text = candidate.Chunk.ChildText
		}
		passages = append(passages, models.Passage{
			ChunkID:       candidate.Chunk.ParentID,
			DocumentID:    candidate.Chunk.DocumentID,
			DocumentTitle: title,
			SectionPath:   candidate.Chunk.SectionPath,
			Text:          text,
			Relevance:     float64(candidate.Relevance),
		})
	}

	citationContext := models.NewCitationContext(passages)
	grounded := grounding.Ground(ctx, citationContext, query, s.generator, s.verifier)
	latency := s.elapsed(started)
	if grounded.Abstained || strings.TrimSpace(grounded.Answer) == "" {
		topScore := decision.TopScore
		s.writeTrace(ctx, models.Trace{
			Query: query, Outcome: OutcomeRefused, Gate: grounded.Gate,
			TopScore: &topScore, LatencyMs: latency,
		})
		return abstainedResponse(grounded.Gate, started, s.now), nil
	}

	sources := make([]models.SourceRef, 0, len(citationContext.Blocks()))
	for _, block := range citationContext.Blocks() {
		passage, _ := citationContext.PassageFor(block.CitationID)
		source := models.NewSourceRef(block.CitationID, passage)
		source.Snippet = Snippet(passage.Text, s.policy.SnippetChars)
		sources = append(sources, source)
	}

	topScore := decision.TopScore
	s.writeTrace(ctx, models.Trace{
		Query:         query,
		Outcome:       OutcomeAnswered,
		Gate:          decision.Gate,
		CitedChunkIDs: grounded.CitedChunkIDs,
		TopScore:      &topScore,
		LatencyMs:     latency,
	})

	answer := grounded.Answer
	return models.SearchResponse{
		Answer:    &answer,
		Sources:   sources,
		Abstained: false,
		Gate:      decision.Gate,
		LatencyMs: latency,
	}, nil
}

func abstainedResponse(gateSlug string, started time.Time, now func() time.Time) models.SearchResponse {
	return models.SearchResponse{
		Answer:    nil,
		Sources:   []models.SourceRef{},
		Abstained: true,
		Gate:      gateSlug,
		LatencyMs: elapsedSince(started, now()),
	}
}

func (s *Service) elapsed(started time.Time) int64 { return elapsedSince(started, s.now()) }

func elapsedSince(started, finished time.Time) int64 {
	millis := finished.Sub(started).Milliseconds()
	if millis < 0 {
		return 0
	}
	return millis
}

func (s *Service) writeTrace(ctx context.Context, trace models.Trace) {
	if s.store == nil {
		return
	}
	if trace.CitedChunkIDs == nil {
		trace.CitedChunkIDs = []string{}
	}
	// Trace failures must never fail the answer.
	_ = s.store.WriteTrace(ctx, trace)
}

func (s *Service) loadDocuments(ctx context.Context, ranked []rerank.Candidate) map[string]*models.Document {
	documents := make(map[string]*models.Document, len(ranked))
	if s.store == nil {
		return documents
	}
	for _, candidate := range ranked {
		id := candidate.Chunk.DocumentID
		if _, ok := documents[id]; ok {
			continue
		}
		if document, err := s.store.GetDocument(ctx, id); err == nil {
			documents[id] = document
		}
	}
	return documents
}

// ListDocuments returns every document, newest first.
func (s *Service) ListDocuments(ctx context.Context) ([]models.Document, error) {
	return s.store.ListDocuments(ctx)
}

// GetDocument returns one document.
func (s *Service) GetDocument(ctx context.Context, id string) (*models.Document, error) {
	return s.store.GetDocument(ctx, id)
}

// DocumentStatus returns the ingestion status of one document.
func (s *Service) DocumentStatus(ctx context.Context, id string) (models.DocumentStatus, error) {
	document, err := s.store.GetDocument(ctx, id)
	if err != nil {
		return models.DocumentStatus{}, err
	}
	return models.DocumentStatus{
		DocumentID:    document.ID,
		Status:        document.Status,
		FailureReason: document.FailureReason,
		ChunkCount:    document.ChunkCount,
	}, nil
}

// ListTraces returns recent answer traces.
func (s *Service) ListTraces(ctx context.Context, limit int) ([]models.Trace, error) {
	return s.store.ListTraces(ctx, limit)
}

// IngestOptions describes one document ingestion.
type IngestOptions struct {
	Title       string
	Filename    string
	Content     []byte
	R2Key       string
	ModuleID    string
	RagModuleID string
	SemesterID  string
}

// Ingest chunks, embeds and stores a document. Re-running ingestion replaces
// the previous chunks.
func (s *Service) Ingest(ctx context.Context, options IngestOptions) (models.Document, error) {
	filename := strings.TrimSpace(options.Filename)
	if filename == "" {
		return models.Document{}, models.BadRequest("filename is required")
	}
	format, ok := models.DetectFormat(filename)
	if !ok {
		return models.Document{}, models.Unsupported("unsupported document type (allowed: " + strings.Join(models.SupportedExtensions, ", ") + ")")
	}

	title := strings.TrimSpace(options.Title)
	if title == "" {
		title = models.DisplayTitle("", filename)
	}
	document := &models.Document{
		Title:       title,
		Filename:    filename,
		R2Key:       strings.TrimSpace(options.R2Key),
		ModuleID:    options.ModuleID,
		RagModuleID: options.RagModuleID,
		SemesterID:  options.SemesterID,
		Language:    "fr",
		DocKind:     "course",
		Status:      models.StatusProcessing,
	}
	if err := s.store.CreateDocument(ctx, document); err != nil {
		return models.Document{}, err
	}

	content := options.Content
	if len(content) == 0 && document.R2Key != "" && s.blobs != nil {
		stored, err := s.blobs.Get(ctx, document.R2Key)
		if err != nil {
			return s.failDocument(ctx, document, err)
		}
		content = stored
	}
	if len(content) == 0 {
		return s.failDocument(ctx, document, models.BadRequest("document content is empty"))
	}

	if s.blobs != nil && document.R2Key == "" {
		key := "documents/" + document.ID + "/" + models.BaseName(filename)
		if err := s.blobs.Put(ctx, key, content, format.ContentType()); err == nil {
			document.R2Key = key
		}
	}
	return s.ingestInto(ctx, document, format, content)
}

// Reindex re-extracts a stored document and replaces its chunks.
func (s *Service) Reindex(ctx context.Context, id string) (models.Document, error) {
	document, err := s.store.GetDocument(ctx, id)
	if err != nil {
		return models.Document{}, err
	}
	format, ok := models.DetectFormat(document.Filename)
	if !ok {
		return models.Document{}, models.Unsupported("unsupported document type for " + document.Filename)
	}
	if s.blobs == nil || document.R2Key == "" {
		return models.Document{}, models.BadRequest("document " + id + " has no stored object to reindex")
	}
	content, err := s.blobs.Get(ctx, document.R2Key)
	if err != nil {
		return models.Document{}, err
	}
	document.Status = models.StatusProcessing
	document.FailureReason = ""
	document.UpdatedAt = s.now().UTC()
	if err := s.store.UpdateDocument(ctx, document); err != nil {
		return models.Document{}, err
	}
	return s.ingestInto(ctx, document, format, content)
}

func (s *Service) ingestInto(ctx context.Context, document *models.Document, format models.DocumentFormat, content []byte) (models.Document, error) {
	text, err := ingest.ExtractText(content, format)
	if err != nil {
		return s.failDocument(ctx, document, err)
	}
	if strings.TrimSpace(text) == "" {
		return s.failDocument(ctx, document, models.BadRequest("extracted "+format.Label()+" text is empty"))
	}

	parents, hash := ingest.ChunkDocument(text, format, document.ID)
	if len(parents) == 0 {
		return s.failDocument(ctx, document, models.BadRequest("no chunkable text found in document"))
	}

	children := make([]models.ChildChunk, 0, len(parents)*2)
	for _, parent := range parents {
		children = append(children, parent.Children...)
	}
	texts := make([]string, len(children))
	for index, child := range children {
		texts[index] = child.Text
	}

	batch := s.policy.EmbeddingBatch
	if batch <= 0 {
		batch = config.DefaultEmbeddingBatch
	}
	vectors := make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += batch {
		end := start + batch
		if end > len(texts) {
			end = len(texts)
		}
		embedded, err := s.embedder.EmbedDocuments(ctx, texts[start:end])
		if err != nil {
			return s.failDocument(ctx, document, err)
		}
		vectors = append(vectors, embedded...)
	}
	if len(vectors) != len(children) {
		return s.failDocument(ctx, document, models.Internalf("embedding count mismatch: %d vectors for %d children", len(vectors), len(children)))
	}
	for index := range children {
		children[index].Embedding = vectors[index]
	}

	if err := s.store.SaveChunks(ctx, document.ID, parents, children); err != nil {
		return s.failDocument(ctx, document, err)
	}

	document.Status = models.StatusReady
	document.FailureReason = ""
	document.ChunkCount = len(children)
	document.ContentHash = hash
	document.UpdatedAt = s.now().UTC()
	if err := s.store.UpdateDocument(ctx, document); err != nil {
		return models.Document{}, err
	}
	return *document, nil
}

func (s *Service) failDocument(ctx context.Context, document *models.Document, cause error) (models.Document, error) {
	document.Status = models.StatusFailed
	document.FailureReason = cause.Error()
	document.UpdatedAt = s.now().UTC()
	_ = s.store.UpdateDocument(ctx, document)
	return models.Document{}, cause
}

// Snippet returns at most max runes, cut on a word boundary and marked when
// shortened.
func Snippet(text string, max int) string {
	trimmed := strings.TrimSpace(text)
	if utf8.RuneCountInString(trimmed) <= max {
		return trimmed
	}
	if max <= 0 {
		return ""
	}
	runes := []rune(trimmed)
	head := string(runes[:max])
	if cut := strings.LastIndexFunc(head, func(r rune) bool { return r == ' ' || r == '\n' || r == '\t' }); cut > 0 {
		head = strings.TrimSpace(head[:cut])
	}
	return head + "\u2026"
}

// FromConfig wires the production pipeline. It returns the service and the
// backing store so the caller can close it.
func FromConfig(ctx context.Context, cfg config.Config) (*Service, store.Store, error) {
	embedder, err := embedding.New(cfg)
	if err != nil {
		return nil, nil, err
	}

	var (
		backing   store.Store
		retriever retrieval.Retriever
	)
	if strings.TrimSpace(cfg.DatabaseURL) != "" {
		postgres, err := store.NewPostgres(ctx, cfg.DatabaseURL)
		if err != nil {
			return nil, nil, err
		}
		if err := postgres.Migrate(ctx); err != nil {
			postgres.Close()
			return nil, nil, err
		}
		backing = postgres
		retriever = retrieval.NewPostgresRetriever(postgres.Pool())
	} else {
		memory := store.NewMemoryStore()
		backing = memory
		retriever = retrieval.NewMemoryRetriever(memory)
	}

	blobs, err := store.NewBlobStore(cfg)
	if err != nil {
		backing.Close()
		return nil, nil, err
	}

	pipeline := New(Deps{
		Store:     backing,
		Embedder:  embedder,
		Retriever: retriever,
		Reranker:  rerank.NewClient(cfg),
		Generator: NewChatGenerator(cfg),
		Verifier:  verify.NewClient(cfg),
		Blobs:     blobs,
		Policy:    DefaultPolicy(),
	})
	return pipeline, backing, nil
}

// Describe renders a one-line description of the configured pipeline.
func Describe(cfg config.Config) string {
	target := "memory store"
	if strings.TrimSpace(cfg.DatabaseURL) != "" {
		target = "postgres"
	}
	return fmt.Sprintf("kaio-prism embedder=%s store=%s rerank=%s verifier=%s",
		cfg.EmbeddingMode, target, emptyAs(cfg.RerankModel, "chat"), emptyAs(cfg.LLMVerifierModel, cfg.LLMFlashModel))
}

func emptyAs(value, fallback string) string {
	if strings.TrimSpace(value) == "" {
		return fallback
	}
	return value
}
