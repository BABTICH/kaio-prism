package retrieval

import (
	"context"
	"strings"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

type fakeSource struct {
	chunks []models.IndexedChunk
}

func (f fakeSource) IndexedChunks(context.Context) ([]models.IndexedChunk, error) {
	return f.chunks, nil
}

func indexed(child, parent, document, module, ragModule, text string, embedding []float32) models.IndexedChunk {
	return models.IndexedChunk{
		ChildID:       child,
		ParentID:      parent,
		DocumentID:    document,
		DocumentTitle: document,
		ModuleID:      module,
		RagModuleID:   ragModule,
		SectionPath:   "Section",
		ParentText:    text,
		ChildText:     text,
		Embedding:     embedding,
	}
}

func TestRRFScoreArithmeticAndOrdering(t *testing.T) {
	one, two := 1, 2
	bothFirst := RRFScore(&one, &one)
	single := RRFScore(&one, nil)
	if bothFirst <= single {
		t.Fatal("agreement on both arms must beat a single-arm hit")
	}
	var absent *int
	if RRFScore(absent, absent) != 0 {
		t.Fatal("absent arms must contribute nothing")
	}
	zero := 0
	if RRFScore(&zero, nil) != 0 {
		t.Fatal("rank 0 is not a rank")
	}
	if RRFScore(&one, &two) != RRFScore(&two, &one) {
		t.Fatal("RRF must be symmetric between arms")
	}
	if RRFScore(&two, nil) >= RRFScore(&one, nil) {
		t.Fatal("an earlier rank must never score lower")
	}
}

func TestRRFSortsDeterministically(t *testing.T) {
	one := 1
	chunks := []Chunk{
		{ChildID: "c3", FusedScore: RRFScore(&one, &one)},
		{ChildID: "c1", FusedScore: RRFScore(&one, nil)},
		{ChildID: "c2", FusedScore: RRFScore(nil, &one)},
	}
	SortChunks(chunks)
	if chunks[0].ChildID != "c3" || chunks[1].ChildID != "c1" || chunks[2].ChildID != "c2" {
		t.Fatalf("unexpected order %+v", chunks)
	}
}

func TestMemoryRetrieverDedupesParentsAndFiltersScope(t *testing.T) {
	retriever := NewMemoryRetriever(fakeSource{chunks: []models.IndexedChunk{
		indexed("c1", "p1", "doc1", "m1", "rm1", "ventricule gauche", []float32{1, 0}),
		indexed("c2", "p1", "doc1", "m1", "rm1", "ventricule droit", []float32{0.99, 0.01}),
		indexed("c3", "p2", "doc2", "m2", "rm2", "aorte", []float32{0.9, 0.1}),
	}})

	result, err := retriever.Retrieve(context.Background(), "ventricule", []float32{1, 0}, Scope{}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Chunks) != 2 {
		t.Fatalf("two parents must yield two chunks, got %d", len(result.Chunks))
	}
	for _, chunk := range result.Chunks {
		if chunk.ParentID == "p1" && chunk.ChildID != "c1" {
			t.Fatalf("dedupe must keep the best child of a parent, got %s", chunk.ChildID)
		}
	}

	scoped, err := retriever.Retrieve(context.Background(), "ventricule", []float32{1, 0}, Scope{DocumentID: "doc2"}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(scoped.Chunks) != 1 || scoped.Chunks[0].DocumentID != "doc2" {
		t.Fatalf("document scope failed: %+v", scoped.Chunks)
	}

	byModule, err := retriever.Retrieve(context.Background(), "ventricule", []float32{1, 0}, Scope{ModuleID: "m1"}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(byModule.Chunks) != 1 || byModule.Chunks[0].DocumentID != "doc1" {
		t.Fatalf("module scope failed: %+v", byModule.Chunks)
	}

	byRag, err := retriever.Retrieve(context.Background(), "ventricule", []float32{1, 0}, Scope{RagModuleID: "rm2"}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(byRag.Chunks) != 1 || byRag.Chunks[0].DocumentID != "doc2" {
		t.Fatalf("rag module scope failed: %+v", byRag.Chunks)
	}
}

func TestMemoryRetrieverLexicalArmPromotesMatchingPassage(t *testing.T) {
	retriever := NewMemoryRetriever(fakeSource{chunks: []models.IndexedChunk{
		indexed("c1", "p1", "doc1", "", "", "ventricule gauche paroi epaisse", []float32{0.2, 0.98}),
		indexed("c2", "p2", "doc2", "", "", "sujet totalement different", []float32{1, 0}),
	}})
	result, err := retriever.Retrieve(context.Background(), "ventricule gauche", []float32{1, 0}, Scope{}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Chunks) != 2 {
		t.Fatalf("expected two chunks, got %d", len(result.Chunks))
	}
	top := result.Chunks[0]
	if top.ChildID != "c1" || top.VectorRank == nil || top.FTSRank == nil {
		t.Fatalf("the passage matching both arms must win: %+v", top)
	}
}

func TestBuildORTSQuery(t *testing.T) {
	if got := BuildORTSQuery("Insuffisance cardiaque insuffisance"); got != "'insuffisance' | 'cardiaque'" {
		t.Fatalf("unexpected OR query %q", got)
	}
	if BuildORTSQuery("a b c !?") != "" {
		t.Fatal("no usable token must produce an empty query")
	}
}

func TestRRFSQLImplementsTheContract(t *testing.T) {
	for _, fragment := range []string{
		"rag_v2_child_chunks", "rag_v2_parent_chunks", "rag_v2_documents",
		"FULL OUTER JOIN", "WITH filtered AS NOT MATERIALIZED",
		"d.status = 'ready'", "ORDER BY rrf_score DESC, child_id ASC",
		"websearch_to_tsquery('french_unaccent'",
		"1.0::FLOAT8 / (60.0::FLOAT8 + v.rank_vec::FLOAT8)",
		"1.0::FLOAT8 / (60.0::FLOAT8 + t.rank_fts::FLOAT8)",
	} {
		if !strings.Contains(QueryString(), fragment) {
			t.Fatalf("RRF SQL lost %q", fragment)
		}
	}
	for _, forbidden := range []string{"0.9 *", "0.55", "rag_child_chunks"} {
		if strings.Contains(QueryString(), forbidden) {
			t.Fatalf("RRF SQL must not contain %q", forbidden)
		}
	}
}
