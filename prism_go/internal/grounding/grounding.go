// Package grounding drives the zero-hallucination decision tree:
// generate, verify, exactly one repair and re-verify, then abstain if anything
// is still unsupported or uncited.
package grounding

import (
	"context"
	"strings"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/prompts"
	"github.com/BABTICH/kaio-prism/prism_go/internal/verify"
)

// Gate slugs for the grounding stage.
const (
	GateGrounded            = "grounded"
	GateRepaired            = "repaired"
	GateNoPassages          = "no_passages"
	GateGeneratorFailed     = "generator_failed"
	GateEmptyAnswer         = "empty_answer"
	GateVerificationFailed  = "verification_failed"
	GateVerifierUnavailable = "verifier_unavailable"
	GateCitationCheck       = "citation_check"
)

// Generator produces one non-streaming completion. The system prompt and the
// user message are supplied separately so the repair pass can reuse the
// grounded system contract.
type Generator func(ctx context.Context, systemPrompt, userMessage string) (string, error)

// Outcome is everything one grounding run produced.
type Outcome struct {
	Answer        string
	Abstained     bool
	Gate          string
	Reason        string
	CitedChunkIDs []string
	Sources       []models.SourceRef
	Report        *models.VerificationReport
	FirstReport   *models.VerificationReport
	Repaired      bool
	Removed       int
}

func abstain(gate, reason string) Outcome {
	return Outcome{Abstained: true, Gate: gate, Reason: reason}
}

// Ground runs the full decision tree.
func Ground(ctx context.Context, citationContext *models.CitationContext, query string, generator Generator, verifier verify.Verifier) Outcome {
	if citationContext == nil || citationContext.IsEmpty() {
		return abstain(GateNoPassages, "no citable passage was retrieved")
	}
	passages := citationContext.Passages()

	prompt := prompts.BuildGenerationPrompt(query, citationContext)
	answer, err := generator(ctx, prompt.SystemPrompt, prompt.UserMessage)
	if err != nil {
		return abstain(GateGeneratorFailed, err.Error())
	}
	answer = strings.TrimSpace(answer)
	if answer == "" {
		return abstain(GateEmptyAnswer, "the generator returned no answer")
	}
	if gate, reason := citationProblem(answer, citationContext); gate != "" {
		return abstain(gate, reason)
	}

	first, err := verifier.Verify(ctx, answer, passages)
	if err != nil {
		first = models.InconclusiveReport("verifier call failed: " + err.Error())
	}
	if first.Inconclusive {
		outcome := abstain(GateVerifierUnavailable, first.Reason)
		outcome.Report = &first
		return outcome
	}
	if first.Passed {
		sources := collectSources(citationContext, answer)
		return Outcome{
			Answer:        answer,
			Gate:          GateGrounded,
			CitedChunkIDs: citedChunkIDs(sources, citationContext),
			Sources:       sources,
			Report:        &first,
		}
	}

	// One repair pass, listing exactly what the verifier rejected.
	flagged := first.Flagged()
	repairMessage := prompts.BuildRepairPrompt(answer, flagged, citationContext)
	repaired, err := generator(ctx, prompt.SystemPrompt, repairMessage)
	if err != nil {
		outcome := abstain(GateVerificationFailed, err.Error())
		outcome.Report = &first
		outcome.FirstReport = &first
		return outcome
	}
	repaired = strings.TrimSpace(repaired)
	if repaired == "" {
		outcome := abstain(GateEmptyAnswer, "the repair pass returned no answer")
		outcome.Report = &first
		outcome.FirstReport = &first
		return outcome
	}

	_, removed := verify.StripUnsupportedSentences(answer, first)
	stripped, _ := verify.StripUnsupportedSentences(repaired, first)
	if strings.TrimSpace(stripped) == "" {
		outcome := abstain(GateVerificationFailed, "every repaired sentence was still flagged")
		outcome.Report = &first
		outcome.FirstReport = &first
		return outcome
	}
	if gate, reason := citationProblem(stripped, citationContext); gate != "" {
		outcome := abstain(gate, reason)
		outcome.Report = &first
		outcome.FirstReport = &first
		return outcome
	}

	second, err := verifier.Verify(ctx, stripped, passages)
	if err != nil {
		second = models.InconclusiveReport("verifier call failed: " + err.Error())
	}
	if second.Inconclusive {
		outcome := abstain(GateVerifierUnavailable, second.Reason)
		outcome.Report = &second
		outcome.FirstReport = &first
		return outcome
	}
	if !second.Passed {
		outcome := abstain(GateVerificationFailed, "unsupported or uncited claims survived the repair pass")
		outcome.Report = &second
		outcome.FirstReport = &first
		return outcome
	}

	sources := collectSources(citationContext, stripped)
	return Outcome{
		Answer:        stripped,
		Gate:          GateRepaired,
		CitedChunkIDs: citedChunkIDs(sources, citationContext),
		Sources:       sources,
		Report:        &second,
		FirstReport:   &first,
		Repaired:      true,
		Removed:       removed,
	}
}

// citationProblem enforces the answer-level citation contract: at least one
// marker, and every marker must refer to a supplied passage.
func citationProblem(answer string, citationContext *models.CitationContext) (string, string) {
	markers := prompts.ExtractCitationMarkers(answer)
	if len(markers) == 0 {
		return GateCitationCheck, "the answer carries no citation marker"
	}
	for _, marker := range markers {
		if !citationContext.Contains(marker) {
			return GateCitationCheck, "the answer cites unknown passage " + marker
		}
	}
	return "", ""
}

// collectSources returns only the citations the answer really uses, in order of
// first appearance.
func collectSources(citationContext *models.CitationContext, answer string) []models.SourceRef {
	sources := make([]models.SourceRef, 0, 4)
	for _, marker := range prompts.ExtractCitationMarkers(answer) {
		passage, ok := citationContext.PassageFor(marker)
		if !ok {
			continue
		}
		sources = append(sources, models.NewSourceRef(marker, passage))
	}
	return sources
}

func citedChunkIDs(sources []models.SourceRef, citationContext *models.CitationContext) []string {
	ids := make([]string, 0, len(sources))
	seen := make(map[string]bool)
	for _, source := range sources {
		passage, ok := citationContext.PassageFor(source.CitationID)
		if !ok || passage.ChunkID == "" || seen[passage.ChunkID] {
			continue
		}
		seen[passage.ChunkID] = true
		ids = append(ids, passage.ChunkID)
	}
	return ids
}
