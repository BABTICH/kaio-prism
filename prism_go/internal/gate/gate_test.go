package gate

import (
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/rerank"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
)

func candidate(id string, relevance float32, fused float64) rerank.Candidate {
	return rerank.Candidate{
		Chunk:      retrieval.Chunk{ChildID: id, ParentID: "p-" + id, FusedScore: fused},
		Relevance:  relevance,
		RerankRank: 1,
	}
}

func TestGateZeroToTenThresholdAndScopedRescue(t *testing.T) {
	gate := Default()
	unscoped := retrieval.Scope{}

	passing := Decide(gate, []rerank.Candidate{candidate("a", 9, 0.03), candidate("b", 3, 0.02), candidate("c", 2, 0.01)}, unscoped, false, rerank.ScaleZeroToTen)
	if !passing.Passed || passing.Gate != GateRerank || len(passing.Chunks) != 2 {
		t.Fatalf("only candidates at or above 3.0 must pass: %+v", passing)
	}

	below := Decide(gate, []rerank.Candidate{candidate("a", 2, 0.03)}, unscoped, false, rerank.ScaleZeroToTen)
	if below.Passed || below.Gate != GateBelowThreshold {
		t.Fatalf("unscoped 2/10 must abstain: %+v", below)
	}

	rescue := Decide(gate, []rerank.Candidate{candidate("a", 2, 0.03), candidate("b", 2, 0.02)}, retrieval.ForDocument("d"), false, rerank.ScaleZeroToTen)
	if !rescue.Passed || len(rescue.Chunks) != 1 || rescue.Chunks[0].Chunk.ChildID != "a" {
		t.Fatalf("a scoped search rescues exactly the best hit: %+v", rescue)
	}

	tooLow := Decide(gate, []rerank.Candidate{candidate("a", 1, 0.03)}, retrieval.ForDocument("d"), false, rerank.ScaleZeroToTen)
	if tooLow.Passed || tooLow.Gate != GateBelowThreshold {
		t.Fatalf("1/10 is never enough: %+v", tooLow)
	}

	empty := Decide(gate, nil, unscoped, false, rerank.ScaleZeroToTen)
	if empty.Passed || empty.Gate != GateNoCandidates || empty.Message == "" {
		t.Fatalf("empty candidates must abstain with a reason: %+v", empty)
	}
}

func TestGateZeroToOneFloors(t *testing.T) {
	gate := Default()
	passing := Decide(gate, []rerank.Candidate{candidate("a", 0.79, 0.03), candidate("b", 0.34, 0.02), candidate("c", 0.0019, 0.01)}, retrieval.Scope{}, false, rerank.ScaleZeroToOne)
	if !passing.Passed || len(passing.Chunks) != 2 {
		t.Fatalf("0.79 and 0.34 must clear the 0.20 floor: %+v", passing)
	}
	noise := Decide(gate, []rerank.Candidate{candidate("a", 0.004, 0.03)}, retrieval.Scope{}, false, rerank.ScaleZeroToOne)
	if noise.Passed || noise.Gate != GateBelowThreshold {
		t.Fatalf("cross-encoder noise must abstain: %+v", noise)
	}
	scoped := Decide(gate, []rerank.Candidate{candidate("a", 0.15, 0.03)}, retrieval.ForDocument("d"), false, rerank.ScaleZeroToOne)
	if !scoped.Passed {
		t.Fatalf("0.15 must be rescued in a scoped search")
	}
	unscoped := Decide(gate, []rerank.Candidate{candidate("a", 0.15, 0.03)}, retrieval.Scope{}, false, rerank.ScaleZeroToOne)
	if unscoped.Passed {
		t.Fatalf("0.15 must not pass unscoped")
	}
}

func TestGateFallbackNeedsScopeAndFlagsItself(t *testing.T) {
	ranked := []rerank.Candidate{candidate("a", 0, 0.03), candidate("b", 0, 0.02)}
	scoped := Decide(Default(), ranked, retrieval.ForDocument("d"), true, rerank.ScaleZeroToTen)
	if !scoped.Passed || scoped.Gate != GateRerankFallback || len(scoped.Chunks) != 1 {
		t.Fatalf("scoped fallback must ground the top hit and flag itself: %+v", scoped)
	}
	unscoped := Decide(Default(), ranked, retrieval.Scope{}, true, rerank.ScaleZeroToTen)
	if unscoped.Passed || unscoped.Gate != GateRerankFallback {
		t.Fatalf("unscoped fallback must abstain: %+v", unscoped)
	}
	if AbstainDecision(GateEmbeddingError, "down").Gate != "embedding_error" {
		t.Fatal("pre-retrieval abstains must use the slug verbatim")
	}
}
