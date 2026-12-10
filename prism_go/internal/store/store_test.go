package store

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

func testDocument(id string) *models.Document {
	return &models.Document{ID: id, Title: id, Filename: id + ".md", Status: models.StatusReady}
}

func TestMemoryStoreChunksTracesAndIndex(t *testing.T) {
	ctx := context.Background()
	memory := NewMemoryStore()
	if err := memory.CreateDocument(ctx, testDocument("doc1")); err != nil {
		t.Fatal(err)
	}
	if err := memory.CreateDocument(ctx, testDocument("doc2")); err != nil {
		t.Fatal(err)
	}

	parent := models.ParentChunk{ID: "p1", DocumentID: "doc1", ChunkIndex: 0, SectionPath: "A > B", Text: "parent text"}
	child := models.ChildChunk{ID: "c1", DocumentID: "doc1", ParentID: "p1", ChunkIndex: 0, SectionPath: "A > B", Text: "child text", Embedding: []float32{1, 0}}
	if err := memory.SaveChunks(ctx, "doc1", []models.ParentChunk{parent}, []models.ChildChunk{child}); err != nil {
		t.Fatal(err)
	}

	parents, children, err := memory.ListChunks(ctx, "doc1")
	if err != nil {
		t.Fatal(err)
	}
	if len(parents) != 1 || len(children) != 1 || children[0].Text != "child text" {
		t.Fatalf("unexpected chunks %+v %+v", parents, children)
	}

	indexed, err := memory.IndexedChunks(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(indexed) != 1 || indexed[0].DocumentTitle != "doc1" || len(indexed[0].Embedding) != 2 {
		t.Fatalf("unexpected index %+v", indexed)
	}

	// Re-ingestion replaces the previous chunks instead of appending.
	replacement := models.ChildChunk{ID: "c2", DocumentID: "doc1", ParentID: "p2", ChunkIndex: 0, Text: "new text", Embedding: []float32{0, 1}}
	if err := memory.SaveChunks(ctx, "doc1", []models.ParentChunk{{ID: "p2", DocumentID: "doc1", Text: "new parent"}}, []models.ChildChunk{replacement}); err != nil {
		t.Fatal(err)
	}
	parents, children, _ = memory.ListChunks(ctx, "doc1")
	if len(parents) != 1 || len(children) != 1 || children[0].ID != "c2" {
		t.Fatalf("chunks were not replaced: %+v", children)
	}

	topScore := 4.2
	if err := memory.WriteTrace(ctx, models.Trace{Query: "q", Outcome: "answered", Gate: "rerank", CitedChunkIDs: []string{"c1"}, TopScore: &topScore}); err != nil {
		t.Fatal(err)
	}
	if err := memory.WriteTrace(ctx, models.Trace{Query: "q2", Outcome: "refused", Gate: "below_threshold"}); err != nil {
		t.Fatal(err)
	}
	traces, err := memory.ListTraces(ctx, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(traces) != 2 || traces[0].Query != "q2" || traces[1].Query != "q" {
		t.Fatalf("traces must be newest first: %+v", traces)
	}
	if traces[0].CitedChunkIDs == nil {
		t.Fatal("trace citation ids must never be nil")
	}
}

func TestMemoryStoreConcurrentAccess(t *testing.T) {
	ctx := context.Background()
	memory := NewMemoryStore()
	var wait sync.WaitGroup
	for worker := 0; worker < 16; worker++ {
		wait.Add(1)
		go func(worker int) {
			defer wait.Done()
			id := fmt.Sprintf("doc-%d", worker)
			if err := memory.CreateDocument(ctx, testDocument(id)); err != nil {
				t.Errorf("create %s: %v", id, err)
				return
			}
			if err := memory.WriteTrace(ctx, models.Trace{Query: id, Outcome: "answered"}); err != nil {
				t.Errorf("trace %s: %v", id, err)
			}
			if _, err := memory.ListDocuments(ctx); err != nil {
				t.Errorf("list: %v", err)
			}
		}(worker)
	}
	wait.Wait()
	documents, err := memory.ListDocuments(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(documents) != 16 || memory.TraceCount() != 16 {
		t.Fatalf("unexpected counts docs=%d traces=%d", len(documents), memory.TraceCount())
	}
}

func TestMemoryStoreMissingDocumentIsTyped(t *testing.T) {
	memory := NewMemoryStore()
	_, err := memory.GetDocument(context.Background(), "nope")
	if err == nil || !models.IsKind(err, models.KindNotFound) {
		t.Fatalf("expected a NotFound error, got %v", err)
	}
}
