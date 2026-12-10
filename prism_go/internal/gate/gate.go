// Package gate owns the single "do we have enough evidence to answer?"
// decision. It reads the reranker's calibrated relevance, never raw cosine
// similarity, and always returns an explicit grounded or abstain outcome.
package gate

import (
	"fmt"

	"github.com/BABTICH/kaio-prism/prism_go/internal/rerank"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
)

// Stable gate slugs written to traces and returned over HTTP.
const (
	GateRerank         = "rerank"
	GateRerankFallback = "rerank_fallback"
	GateBelowThreshold = "below_threshold"
	GateNoCandidates   = "no_candidates"
	GateVaultFiltered  = "vault_filtered"
	GateEmbeddingError = "embedding_error"
)

// Default thresholds.
const (
	// DefaultMinRelevance is the 0-10 floor a passage must reach.
	DefaultMinRelevance = 3.0
	// DefaultRescueRelevance is the top-1 rescue floor when scoped.
	DefaultRescueRelevance = 2.0
	// DefaultMinScore01 is the 0-1 cross-encoder floor.
	DefaultMinScore01 = 0.20
	// DefaultRescueScore01 is the 0-1 top-1 rescue floor.
	DefaultRescueScore01 = 0.10
)

// Gate holds the tunable thresholds.
type Gate struct {
	MinRelevance        float32
	RescueRelevance     float32
	MinScore01          float32
	RescueScore01       float32
	RequireScopedRescue bool
}

// Default returns the documented production thresholds.
func Default() Gate {
	return Gate{
		MinRelevance:        DefaultMinRelevance,
		RescueRelevance:     DefaultRescueRelevance,
		MinScore01:          DefaultMinScore01,
		RescueScore01:       DefaultRescueScore01,
		RequireScopedRescue: true,
	}
}

// New builds a gate with custom 0-10 thresholds.
func New(minRelevance, rescueRelevance float32) Gate {
	gate := Default()
	gate.MinRelevance = minRelevance
	gate.RescueRelevance = rescueRelevance
	return gate
}

// AllowUnscopedRescue allows the top-1 rescue even for unscoped searches.
func (g Gate) AllowUnscopedRescue() Gate {
	g.RequireScopedRescue = false
	return g
}

// Decision is the gate outcome, carrying everything a caller needs to trace it.
type Decision struct {
	Passed   bool
	Gate     string
	Chunks   []rerank.Candidate
	TopScore float64
	Message  string
}

// AbstainDecision builds a named abstain decision for a pre-retrieval failure
// such as embedding_error or vault_filtered.
func AbstainDecision(slug, message string) Decision {
	return Decision{Passed: false, Gate: slug, Chunks: []rerank.Candidate{}, Message: message}
}

// Decide applies the rules in order: no candidates, calibrated threshold, one
// scoped rescue, then below_threshold.
func Decide(g Gate, ranked []rerank.Candidate, scope retrieval.Scope, usedFallback bool, scale rerank.Scale) Decision {
	if len(ranked) == 0 {
		return Decision{
			Gate:     GateNoCandidates,
			Chunks:   []rerank.Candidate{},
			Message:  "No passage in the corpus matches this search.",
			TopScore: 0,
		}
	}
	topScore := 0.0
	for _, candidate := range ranked {
		if float64(candidate.Relevance) > topScore {
			topScore = float64(candidate.Relevance)
		}
	}
	if usedFallback {
		return decideFallback(g, ranked, scope, topScore)
	}

	minRelevance, rescueRelevance, scaleLabel := thresholdsFor(scale, g)
	passing := make([]rerank.Candidate, 0, len(ranked))
	for _, candidate := range ranked {
		if candidate.Relevance >= minRelevance {
			passing = append(passing, candidate)
		}
	}
	if len(passing) > 0 {
		return Decision{Passed: true, Gate: GateRerank, Chunks: passing, TopScore: topScore}
	}

	scoped := scope.IsScoped() || !g.RequireScopedRescue
	best := ranked[0]
	if scoped && best.Relevance >= rescueRelevance {
		return Decision{Passed: true, Gate: GateRerank, Chunks: []rerank.Candidate{best}, TopScore: topScore}
	}
	return Decision{
		Gate:     GateBelowThreshold,
		Chunks:   []rerank.Candidate{},
		TopScore: topScore,
		Message: fmt.Sprintf("The passages found are not relevant enough to answer from "+
			"(best score %.2f, threshold %.2f on the %s scale).", topScore, minRelevance, scaleLabel),
	}
}

func decideFallback(g Gate, ranked []rerank.Candidate, scope retrieval.Scope, topScore float64) Decision {
	scoped := scope.IsScoped() || !g.RequireScopedRescue
	if scoped && ranked[0].Chunk.FusedScore > 0 {
		return Decision{Passed: true, Gate: GateRerankFallback, Chunks: []rerank.Candidate{ranked[0]}, TopScore: topScore}
	}
	return Decision{
		Gate:     GateRerankFallback,
		Chunks:   []rerank.Candidate{},
		TopScore: topScore,
		Message:  "Automatic reranking failed and the search was not scoped, so passage relevance cannot be guaranteed.",
	}
}

// ThresholdsForScore exposes the scale-specific floors for tests and docs.
func ThresholdsForScore(scale rerank.Scale, g Gate) (float32, float32, string) {
	return thresholdsFor(scale, g)
}

func thresholdsFor(scale rerank.Scale, g Gate) (float32, float32, string) {
	if scale == rerank.ScaleZeroToOne {
		return g.MinScore01, g.RescueScore01, "0-1"
	}
	return g.MinRelevance, g.RescueRelevance, "0-10"
}

// WithLimit truncates a grounded decision to at most maxChunks (0 = no limit).
func WithLimit(decision Decision, maxChunks int) Decision {
	if decision.Passed && maxChunks > 0 && len(decision.Chunks) > maxChunks {
		decision.Chunks = decision.Chunks[:maxChunks]
	}
	return decision
}
