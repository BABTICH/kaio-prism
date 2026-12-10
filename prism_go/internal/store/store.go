// Package store persists documents, hierarchical chunks and answer traces.
// MemoryStore is concurrency safe and needs no external services; PostgresStore
// uses pgx v5 and pgvector. Both implement the same Store interface.
package store

import (
	"context"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

// Store persists everything the pipeline owns.
type Store interface {
	// CreateDocument inserts a new document row.
	CreateDocument(ctx context.Context, document *models.Document) error
	// UpdateDocument replaces the mutable fields of an existing document.
	UpdateDocument(ctx context.Context, document *models.Document) error
	// GetDocument returns one document or a typed NotFound error.
	GetDocument(ctx context.Context, id string) (*models.Document, error)
	// ListDocuments returns every document, newest first.
	ListDocuments(ctx context.Context) ([]models.Document, error)
	// DeleteChunks removes every parent and child chunk of a document.
	DeleteChunks(ctx context.Context, documentID string) error
	// SaveChunks replaces a document's chunks in one transaction.
	SaveChunks(ctx context.Context, documentID string, parents []models.ParentChunk, children []models.ChildChunk) error
	// ListChunks returns a document's parents and children.
	ListChunks(ctx context.Context, documentID string) ([]models.ParentChunk, []models.ChildChunk, error)
	// IndexedChunks returns the denormalised rows the retriever searches.
	IndexedChunks(ctx context.Context) ([]models.IndexedChunk, error)
	// WriteTrace appends one answer trace.
	WriteTrace(ctx context.Context, trace models.Trace) error
	// ListTraces returns the newest traces first.
	ListTraces(ctx context.Context, limit int) ([]models.Trace, error)
	// Close releases resources.
	Close()
}

// MemoryStore is an in-process Store used by tests, the CLI when no database is
// configured, and small single-node deployments.
type MemoryStore struct {
	mu        sync.RWMutex
	documents map[string]models.Document
	order     []string
	parents   map[string][]models.ParentChunk
	children  map[string][]models.ChildChunk
	traces    []models.Trace
}

// NewMemoryStore builds an empty in-memory store.
func NewMemoryStore() *MemoryStore {
	return &MemoryStore{
		documents: make(map[string]models.Document),
		parents:   make(map[string][]models.ParentChunk),
		children:  make(map[string][]models.ChildChunk),
	}
}

// CreateDocument implements Store.
func (m *MemoryStore) CreateDocument(_ context.Context, document *models.Document) error {
	if document == nil {
		return models.BadRequest("document is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if document.ID == "" {
		document.ID = models.NewID()
	}
	if _, exists := m.documents[document.ID]; exists {
		return models.BadRequestf("document %s already exists", document.ID)
	}
	now := time.Now().UTC()
	if document.CreatedAt.IsZero() {
		document.CreatedAt = now
	}
	document.UpdatedAt = now
	if document.Status == "" {
		document.Status = models.StatusProcessing
	}
	m.documents[document.ID] = cloneDocument(*document)
	m.order = append(m.order, document.ID)
	return nil
}

// UpdateDocument implements Store.
func (m *MemoryStore) UpdateDocument(_ context.Context, document *models.Document) error {
	if document == nil {
		return models.BadRequest("document is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	existing, ok := m.documents[document.ID]
	if !ok {
		return models.NotFound("document " + document.ID + " not found")
	}
	if document.CreatedAt.IsZero() {
		document.CreatedAt = existing.CreatedAt
	}
	document.UpdatedAt = time.Now().UTC()
	m.documents[document.ID] = cloneDocument(*document)
	return nil
}

// GetDocument implements Store.
func (m *MemoryStore) GetDocument(_ context.Context, id string) (*models.Document, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	document, ok := m.documents[id]
	if !ok {
		return nil, models.NotFound("document " + id + " not found")
	}
	copied := cloneDocument(document)
	return &copied, nil
}

// ListDocuments implements Store.
func (m *MemoryStore) ListDocuments(_ context.Context) ([]models.Document, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	documents := make([]models.Document, 0, len(m.order))
	for _, id := range m.order {
		if document, ok := m.documents[id]; ok {
			documents = append(documents, cloneDocument(document))
		}
	}
	sort.SliceStable(documents, func(i, j int) bool {
		return documents[i].CreatedAt.After(documents[j].CreatedAt)
	})
	return documents, nil
}

// DeleteChunks implements Store.
func (m *MemoryStore) DeleteChunks(_ context.Context, documentID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.parents, documentID)
	delete(m.children, documentID)
	return nil
}

// SaveChunks implements Store.
func (m *MemoryStore) SaveChunks(_ context.Context, documentID string, parents []models.ParentChunk, children []models.ChildChunk) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.documents[documentID]; !ok {
		return models.NotFound("document " + documentID + " not found")
	}
	m.parents[documentID] = cloneParents(parents)
	m.children[documentID] = cloneChildren(children)
	return nil
}

// ListChunks implements Store.
func (m *MemoryStore) ListChunks(_ context.Context, documentID string) ([]models.ParentChunk, []models.ChildChunk, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if _, ok := m.documents[documentID]; !ok {
		return nil, nil, models.NotFound("document " + documentID + " not found")
	}
	return cloneParents(m.parents[documentID]), cloneChildren(m.children[documentID]), nil
}

// IndexedChunks implements retrieval.ChunkSource.
func (m *MemoryStore) IndexedChunks(_ context.Context) ([]models.IndexedChunk, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	indexed := make([]models.IndexedChunk, 0)
	for _, id := range m.order {
		document, ok := m.documents[id]
		if !ok || document.Status != models.StatusReady {
			continue
		}
		parentByID := make(map[string]models.ParentChunk, len(m.parents[id]))
		for _, parent := range m.parents[id] {
			parentByID[parent.ID] = parent
		}
		for _, child := range m.children[id] {
			parent, ok := parentByID[child.ParentID]
			if !ok {
				continue
			}
			indexed = append(indexed, models.IndexedChunk{
				ChildID:          child.ID,
				ParentID:         child.ParentID,
				DocumentID:       id,
				DocumentTitle:    document.Title,
				DocumentFilename: document.Filename,
				ModuleID:         document.ModuleID,
				RagModuleID:      document.RagModuleID,
				SectionPath:      child.SectionPath,
				ParentText:       parent.Text,
				ChildText:        child.Text,
				Embedding:        append([]float32(nil), child.Embedding...),
			})
		}
	}
	return indexed, nil
}

// WriteTrace implements Store.
func (m *MemoryStore) WriteTrace(_ context.Context, trace models.Trace) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if trace.ID == "" {
		trace.ID = models.NewID()
	}
	if trace.CreatedAt.IsZero() {
		trace.CreatedAt = time.Now().UTC()
	}
	if trace.CitedChunkIDs == nil {
		trace.CitedChunkIDs = []string{}
	}
	m.traces = append(m.traces, trace)
	return nil
}

// ListTraces implements Store.
func (m *MemoryStore) ListTraces(_ context.Context, limit int) ([]models.Trace, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if limit <= 0 {
		limit = 50
	}
	traces := make([]models.Trace, 0, len(m.traces))
	for index := len(m.traces) - 1; index >= 0 && len(traces) < limit; index-- {
		traces = append(traces, cloneTrace(m.traces[index]))
	}
	return traces, nil
}

// Close implements Store.
func (m *MemoryStore) Close() {}

// TraceCount is a test and diagnostics helper.
func (m *MemoryStore) TraceCount() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.traces)
}

func cloneDocument(document models.Document) models.Document {
	return document
}

func cloneParents(parents []models.ParentChunk) []models.ParentChunk {
	out := make([]models.ParentChunk, len(parents))
	copy(out, parents)
	return out
}

func cloneChildren(children []models.ChildChunk) []models.ChildChunk {
	out := make([]models.ChildChunk, len(children))
	for index, child := range children {
		out[index] = child
		out[index].Embedding = append([]float32(nil), child.Embedding...)
	}
	return out
}

func cloneTrace(trace models.Trace) models.Trace {
	if trace.CitedChunkIDs == nil {
		trace.CitedChunkIDs = []string{}
	} else {
		trace.CitedChunkIDs = append([]string{}, trace.CitedChunkIDs...)
	}
	return trace
}

func nullable(value string) any {
	if strings.TrimSpace(value) == "" {
		return nil
	}
	return value
}
