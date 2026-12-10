package rerank

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
)

func testChunk(id string, fused float64) retrieval.Chunk {
	return retrieval.Chunk{
		ChildID:       id,
		ParentID:      "p-" + id,
		DocumentID:    "d-" + id,
		DocumentTitle: "Cours",
		SectionPath:   "Cardiologie",
		ChildText:     "child passage",
		FusedScore:    fused,
	}
}

func TestParseScoresToleratesModelShapes(t *testing.T) {
	cases := []string{
		`{"scores":[{"id":"c1","relevance":7,"why":"direct"},{"id":"c2","relevance":2}]}`,
		"Here you go:\n```json\n{\"scores\":[{\"id\":\"c1\",\"relevance\":7,\"why\":\"direct\"},{\"id\":\"c2\",\"relevance\":2}]}\n```\nDone.",
		`{"note":"thinking"} then {"scores":[{"id":"c1","relevance":7,"why":"direct"},{"id":"c2","relevance":2}]}`,
		`{"scores":[{"id":"c1","relevance":7,},{"id":"c2","relevance":2,},],}`,
	}
	for _, raw := range cases {
		scores, err := ParseScores(raw)
		if err != nil {
			t.Fatalf("ParseScores(%q): %v", raw, err)
		}
		if len(scores) != 2 || scores[0].Number != 1 || scores[0].Relevance != 7 {
			t.Fatalf("unexpected scores %+v", scores)
		}
	}
	if _, err := ParseScores("I cannot answer that."); err == nil {
		t.Fatal("prose without JSON must fail")
	}
	if _, err := ParseScores(`{"scores":[]}`); err == nil {
		t.Fatal("an empty scores array must fail")
	}
	if got := ClampRelevance(42); got != 10 {
		t.Fatalf("relevance must clamp to 10, got %v", got)
	}
	if got := ClampRelevance(-3); got != 0 {
		t.Fatalf("relevance must clamp to 0, got %v", got)
	}
}

func TestApplyScoresIgnoresHallucinatedIdsAndMissingCandidates(t *testing.T) {
	chunks := []retrieval.Chunk{testChunk("1", 0.03), testChunk("2", 0.02), testChunk("3", 0.01)}
	ranked := ApplyScores(chunks, []ScoredID{
		{Number: 3, Relevance: 9, Why: "direct"},
		{Number: 7, Relevance: 10},
		{Number: 99, Relevance: 10},
	})
	if len(ranked) != 3 {
		t.Fatalf("reranking must never invent candidates, got %d", len(ranked))
	}
	if ranked[0].Chunk.ChildID != "3" || ranked[0].Relevance != 9 || ranked[0].RerankRank != 1 {
		t.Fatalf("unexpected first candidate %+v", ranked[0])
	}
	if ranked[1].Relevance != 0 || ranked[2].Relevance != 0 {
		t.Fatal("unscored candidates must stay at 0 rather than be promoted")
	}
	if ranked[1].Chunk.ChildID != "1" {
		t.Fatalf("unscored candidates follow fusion order, got %s", ranked[1].Chunk.ChildID)
	}
}

func TestFallbackPreservesFusionOrderAndFlags(t *testing.T) {
	chunks := []retrieval.Chunk{testChunk("1", 0.03), testChunk("2", 0.02), testChunk("3", 0.01)}
	outcome := Fallback(chunks, "test/flash", 2)
	if !outcome.UsedFallback || outcome.ModelUsed != "test/flash" || len(outcome.Ranked) != 2 {
		t.Fatalf("unexpected fallback outcome %+v", outcome)
	}
	if outcome.Ranked[0].Chunk.ChildID != "1" || outcome.Ranked[1].Chunk.ChildID != "2" {
		t.Fatalf("fallback must keep fusion order")
	}
	for _, candidate := range outcome.Ranked {
		if candidate.Relevance != 0 {
			t.Fatal("fallback carries no relevance measurement")
		}
	}
	if got := outcome.Scale; got != ScaleZeroToTen {
		t.Fatalf("unexpected fallback scale %s", got)
	}
}

func TestPromptAndTruncationContract(t *testing.T) {
	chunks := []retrieval.Chunk{testChunk("1", 0.03), testChunk("2", 0.02)}
	message := BuildUserMessage("Quelle est la fonction du ventricule gauche ?", chunks)
	for _, fragment := range []string{"[c1]", "[c2]", "CANDIDATE PASSAGES (2)", "Cours", "Cardiologie"} {
		if !strings.Contains(message, fragment) {
			t.Fatalf("rerank prompt lost %q: %s", fragment, message)
		}
	}
	body := BuildRequestBody("test/flash", "hello")
	if body["stream"] != false || body["temperature"] != 0.0 {
		t.Fatal("rerank request must be deterministic and non-streaming")
	}
	long := "mot " + "éééééééééééééééééééééééééééééééééééééééé"
	cut := TruncateChars(long, 10)
	if utf8.RuneCountInString(cut) > 10 || !strings.Contains(cut, "…") {
		t.Fatalf("unexpected truncation %q", cut)
	}
}
