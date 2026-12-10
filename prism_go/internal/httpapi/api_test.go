package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sort"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/embedding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/rerank"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
	"github.com/BABTICH/kaio-prism/prism_go/internal/service"
	"github.com/BABTICH/kaio-prism/prism_go/internal/store"
)

type testReranker struct{}

func (testReranker) Rerank(_ context.Context, _ string, candidates []retrieval.Chunk, keep int) (rerank.Outcome, error) {
	ranked := make([]rerank.Candidate, len(candidates))
	for index, candidate := range candidates {
		ranked[index] = rerank.Candidate{Chunk: candidate, Relevance: 9, RerankRank: index + 1}
	}
	if keep > 0 && len(ranked) > keep {
		ranked = ranked[:keep]
	}
	return rerank.Outcome{Ranked: ranked, Scale: rerank.ScaleZeroToTen}, nil
}

type testVerifier struct{}

func (testVerifier) Verify(context.Context, string, []models.Passage) (models.VerificationReport, error) {
	return models.NewVerificationReport([]models.Claim{
		{Text: "Le ventricule gauche ejecte le sang dans l'aorte.", Citation: "c1", Verdict: models.VerdictSupported},
	}), nil
}

func testPipeline(t *testing.T) *service.Service {
	t.Helper()
	memory := store.NewMemoryStore()
	pipeline := service.New(service.Deps{
		Store:     memory,
		Embedder:  embedding.NewHashEmbedder(128, ""),
		Retriever: retrieval.NewMemoryRetriever(memory),
		Reranker:  testReranker{},
		Generator: func(context.Context, string, string) (string, error) {
			return "Le ventricule gauche ejecte le sang dans l'aorte [c1].", nil
		},
		Verifier: testVerifier{},
		Policy:   service.DefaultPolicy(),
	})
	if _, err := pipeline.Ingest(context.Background(), service.IngestOptions{
		Filename: "01-cardiologie.md",
		Content:  []byte("# Cardiologie\n\n## Ventricule gauche\n\nLe ventricule gauche ejecte le sang dans l'aorte.\n"),
	}); err != nil {
		t.Fatalf("ingest failed: %v", err)
	}
	return pipeline
}

func TestSearchWireShapeIsExact(t *testing.T) {
	server := httptest.NewServer(NewServer(testPipeline(t)))
	defer server.Close()

	body := bytes.NewBufferString(`{"query":"ventricule gauche","limit":5}`)
	response, err := http.Post(server.URL+"/api/v1/rag/search", "application/json", body)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("unexpected status %d", response.StatusCode)
	}
	var payload map[string]any
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	assertKeys(t, payload, []string{"answer", "sources", "abstained", "gate", "latency_ms"})
	if payload["answer"] == nil || payload["abstained"] != false {
		t.Fatalf("unexpected payload %+v", payload)
	}
	sources, ok := payload["sources"].([]any)
	if !ok || len(sources) != 1 {
		t.Fatalf("expected one source, got %+v", payload["sources"])
	}
	source, ok := sources[0].(map[string]any)
	if !ok {
		t.Fatalf("source is not an object: %+v", sources[0])
	}
	assertKeys(t, source, []string{"citation_id", "document_id", "document_title", "section_path", "snippet"})
	if source["citation_id"] != "c1" || source["document_title"] != "Cardiologie" {
		t.Fatalf("unexpected source labels %+v", source)
	}
}

func TestEmptyQueryIsBadRequestJSON(t *testing.T) {
	server := httptest.NewServer(NewServer(testPipeline(t)))
	defer server.Close()

	response, err := http.Post(server.URL+"/api/v1/rag/search", "application/json", bytes.NewBufferString(`{"query":"   "}`))
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusBadRequest {
		t.Fatalf("empty query must be 400, got %d", response.StatusCode)
	}
	var payload map[string]any
	if err := json.NewDecoder(response.Body).Decode(&payload); err != nil {
		t.Fatal(err)
	}
	if _, ok := payload["error"].(string); !ok {
		t.Fatalf("expected a JSON error body, got %+v", payload)
	}
}

func TestDocumentRoutesAndJSONIngest(t *testing.T) {
	server := httptest.NewServer(NewServer(testPipeline(t)))
	defer server.Close()

	response, err := http.Get(server.URL + "/api/v1/rag/documents")
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	var documents []models.Document
	if err := json.NewDecoder(response.Body).Decode(&documents); err != nil {
		t.Fatal(err)
	}
	if len(documents) != 1 || documents[0].Status != models.StatusReady {
		t.Fatalf("unexpected documents %+v", documents)
	}
	id := documents[0].ID

	statusResponse, err := http.Get(fmt.Sprintf("%s/api/v1/rag/documents/%s/status", server.URL, id))
	if err != nil {
		t.Fatal(err)
	}
	defer statusResponse.Body.Close()
	var status models.DocumentStatus
	if err := json.NewDecoder(statusResponse.Body).Decode(&status); err != nil {
		t.Fatal(err)
	}
	if status.DocumentID != id || status.Status != models.StatusReady || status.ChunkCount == 0 {
		t.Fatalf("unexpected status %+v", status)
	}

	ingestBody := `{"title":"Anatomie","filename":"anatomie.txt","content":"Le coeur possede quatre cavites."}`
	ingestResponse, err := http.Post(server.URL+"/api/v1/rag/documents/ingest", "application/json", bytes.NewBufferString(ingestBody))
	if err != nil {
		t.Fatal(err)
	}
	defer ingestResponse.Body.Close()
	if ingestResponse.StatusCode != http.StatusCreated {
		t.Fatalf("unexpected ingest status %d", ingestResponse.StatusCode)
	}
	var ingested models.IngestResponse
	if err := json.NewDecoder(ingestResponse.Body).Decode(&ingested); err != nil {
		t.Fatal(err)
	}
	if ingested.DocumentID == "" || ingested.Status != models.StatusReady {
		t.Fatalf("unexpected ingest response %+v", ingested)
	}
}

func assertKeys(t *testing.T, object map[string]any, want []string) {
	t.Helper()
	got := make([]string, 0, len(object))
	for key := range object {
		got = append(got, key)
	}
	sort.Strings(got)
	sort.Strings(want)
	if len(got) != len(want) {
		t.Fatalf("keys = %v, want %v", got, want)
	}
	for index := range want {
		if got[index] != want[index] {
			t.Fatalf("keys = %v, want %v", got, want)
		}
	}
}
