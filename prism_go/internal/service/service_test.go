package service

import (
	"context"
	"strings"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/embedding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/grounding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/rerank"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
	"github.com/BABTICH/kaio-prism/prism_go/internal/store"
	"github.com/BABTICH/kaio-prism/prism_go/internal/verify"
)

type fakeReranker struct {
	score float32
}

func (f fakeReranker) Rerank(_ context.Context, _ string, candidates []retrieval.Chunk, keep int) (rerank.Outcome, error) {
	ranked := make([]rerank.Candidate, len(candidates))
	for index, candidate := range candidates {
		ranked[index] = rerank.Candidate{Chunk: candidate, Relevance: f.score, RerankRank: index + 1}
	}
	if keep > 0 && len(ranked) > keep {
		ranked = ranked[:keep]
	}
	return rerank.Outcome{Ranked: ranked, Scale: rerank.ScaleZeroToTen}, nil
}

type fixedVerifier struct {
	report models.VerificationReport
	calls  int
}

func (f *fixedVerifier) Verify(_ context.Context, _ string, _ []models.Passage) (models.VerificationReport, error) {
	f.calls++
	return f.report, nil
}

func fixedGenerator(answer string) grounding.Generator {
	return func(_ context.Context, _, _ string) (string, error) { return answer, nil }
}

func newPipeline(t *testing.T, score float32, answer string, verifier *fixedVerifier) (*Service, *store.MemoryStore, models.Document) {
	t.Helper()
	memory := store.NewMemoryStore()
	embedder := embedding.NewHashEmbedder(128, "")
	pipeline := New(Deps{
		Store:     memory,
		Embedder:  embedder,
		Retriever: retrieval.NewMemoryRetriever(memory),
		Reranker:  fakeReranker{score: score},
		Generator: fixedGenerator(answer),
		Verifier:  verifier,
		Policy:    DefaultPolicy(),
	})
	document, err := pipeline.Ingest(context.Background(), IngestOptions{
		Filename: "01-cardiologie.md",
		Content: []byte("# Cardiologie\n\n## Ventricule gauche\n\n" +
			"Le ventricule gauche ejecte le sang dans l'aorte. " +
			"Sa paroi est epaisse et sa pression systolique est elevee.\n"),
	})
	if err != nil {
		t.Fatalf("ingest failed: %v", err)
	}
	return pipeline, memory, document
}

func supportedReport() models.VerificationReport {
	return models.NewVerificationReport([]models.Claim{
		{Text: "Le ventricule gauche ejecte le sang dans l'aorte.", Citation: "c1", Verdict: models.VerdictSupported},
	})
}

func TestServiceAnswersWithCitationLabelsAndOneTrace(t *testing.T) {
	verifier := &fixedVerifier{report: supportedReport()}
	pipeline, memory, _ := newPipeline(t, 8, "Le ventricule gauche ejecte le sang dans l'aorte [c1].", verifier)
	limit := 3
	response, err := pipeline.Search(context.Background(), models.SearchRequest{
		Query: "ventricule gauche",
		Limit: &limit,
	})
	if err != nil {
		t.Fatal(err)
	}
	if response.Abstained || response.Answer == nil || !strings.Contains(*response.Answer, "[c1]") {
		t.Fatalf("expected a grounded answer, got %+v", response)
	}
	if response.Gate != "rerank" {
		t.Fatalf("unexpected gate %q", response.Gate)
	}
	if len(response.Sources) != 1 {
		t.Fatalf("expected one source, got %d", len(response.Sources))
	}
	source := response.Sources[0]
	if source.CitationID != "c1" {
		t.Fatalf("unexpected citation id %q", source.CitationID)
	}
	if source.DocumentTitle != "Cardiologie" {
		t.Fatalf("display title not applied: %q", source.DocumentTitle)
	}
	if source.SectionPath == nil || *source.SectionPath != "Cardiologie > Ventricule gauche" {
		t.Fatalf("unexpected section path %+v", source.SectionPath)
	}
	if source.Snippet == "" || !strings.Contains(source.Snippet, "ventricule gauche") {
		t.Fatalf("unexpected snippet %q", source.Snippet)
	}
	if memory.TraceCount() != 1 {
		t.Fatalf("exactly one trace must be written, got %d", memory.TraceCount())
	}
	traces, _ := memory.ListTraces(context.Background(), 10)
	if traces[0].Outcome != OutcomeAnswered || traces[0].Gate != "rerank" || len(traces[0].CitedChunkIDs) != 1 {
		t.Fatalf("unexpected trace %+v", traces[0])
	}
	if verifier.calls != 1 {
		t.Fatalf("expected one verification, got %d", verifier.calls)
	}
}

func TestServiceAbstainsOnLowRelevanceAndWritesTrace(t *testing.T) {
	verifier := &fixedVerifier{report: supportedReport()}
	pipeline, memory, _ := newPipeline(t, 1, "should never be generated [c1].", verifier)
	response, err := pipeline.Search(context.Background(), models.SearchRequest{Query: "ventricule gauche"})
	if err != nil {
		t.Fatal(err)
	}
	if !response.Abstained || response.Answer != nil {
		t.Fatalf("low relevance must abstain, got %+v", response)
	}
	if response.Gate != "below_threshold" {
		t.Fatalf("unexpected gate %q", response.Gate)
	}
	if len(response.Sources) != 0 {
		t.Fatalf("an abstention must not return sources")
	}
	if verifier.calls != 0 {
		t.Fatal("the generator/verifier must not run after the gate refuses")
	}
	if memory.TraceCount() != 1 {
		t.Fatalf("exactly one trace must be written, got %d", memory.TraceCount())
	}
	traces, _ := memory.ListTraces(context.Background(), 10)
	if traces[0].Outcome != OutcomeRefused || traces[0].Gate != "below_threshold" {
		t.Fatalf("unexpected trace %+v", traces[0])
	}
}

func TestServiceRejectsEmptyQueryAndClampsLimit(t *testing.T) {
	pipeline, _, _ := newPipeline(t, 8, "x [c1].", &fixedVerifier{report: supportedReport()})
	if _, err := pipeline.Search(context.Background(), models.SearchRequest{Query: "   "}); err == nil {
		t.Fatal("empty query must be a bad request")
	}
	zero, twentyFive := 0, 25
	if ClampLimit(&zero) != 1 || ClampLimit(&twentyFive) != 20 {
		t.Fatal("limit must clamp into 1..20")
	}
	if ClampLimit(nil) != 5 {
		t.Fatal("default limit must be 5")
	}
}

func TestServiceGroundingAbstentionDropsAnswerAndKeepsOneTrace(t *testing.T) {
	verifier := &fixedVerifier{report: models.InconclusiveReport("timeout")}
	pipeline, memory, _ := newPipeline(t, 8, "Le ventricule gauche ejecte le sang [c1].", verifier)
	response, err := pipeline.Search(context.Background(), models.SearchRequest{Query: "ventricule gauche"})
	if err != nil {
		t.Fatal(err)
	}
	if !response.Abstained || response.Answer != nil || response.Gate != "verifier_unavailable" {
		t.Fatalf("unexpected abstention %+v", response)
	}
	if memory.TraceCount() != 1 {
		t.Fatalf("exactly one trace must be written, got %d", memory.TraceCount())
	}
}

var _ verify.Verifier = (*fixedVerifier)(nil)
