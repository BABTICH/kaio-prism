package grounding

import (
	"context"
	"strings"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

type scriptedVerifier struct {
	reports []models.VerificationReport
	calls   int
}

func (s *scriptedVerifier) Verify(_ context.Context, _ string, _ []models.Passage) (models.VerificationReport, error) {
	s.calls++
	if len(s.reports) == 0 {
		return models.InconclusiveReport("script exhausted"), nil
	}
	report := s.reports[0]
	s.reports = s.reports[1:]
	return report, nil
}

func scriptedGenerator(answers ...string) Generator {
	index := 0
	return func(_ context.Context, _, _ string) (string, error) {
		if index >= len(answers) {
			return "", nil
		}
		answer := answers[index]
		index++
		return answer, nil
	}
}

func groundingContext() *models.CitationContext {
	return models.NewCitationContext([]models.Passage{{
		ChunkID:       "parent-1",
		DocumentID:    "doc-1",
		DocumentTitle: "Cours de cardiologie",
		SectionPath:   "Cardiologie > HTA",
		Text:          "L'HTA se traite par IEC.",
		Relevance:     8,
	}})
}

func supported(text string) models.Claim {
	return models.Claim{Text: text, Citation: "c1", Verdict: models.VerdictSupported}
}

func TestGroundRepairsOnceAndReturnsSources(t *testing.T) {
	verifier := &scriptedVerifier{reports: []models.VerificationReport{
		models.NewVerificationReport([]models.Claim{
			supported("L'HTA se traite par IEC."),
			{Text: "Le seuil est de 200 mmHg.", Citation: "c1", Verdict: models.VerdictUnsupported},
		}),
		models.NewVerificationReport([]models.Claim{supported("L'HTA se traite par IEC.")}),
	}}
	generator := scriptedGenerator(
		"L'HTA se traite par IEC [c1].\nLe seuil est de 200 mmHg [c1].",
		"L'HTA se traite par IEC [c1].",
	)
	outcome := Ground(context.Background(), groundingContext(), "traitement HTA", generator, verifier)
	if outcome.Abstained || !outcome.Repaired {
		t.Fatalf("expected a repaired answer, got %+v", outcome)
	}
	if outcome.Gate != GateRepaired || outcome.Removed != 1 {
		t.Fatalf("unexpected gate/removed: %+v", outcome)
	}
	if !strings.Contains(outcome.Answer, "IEC [c1]") || strings.Contains(outcome.Answer, "200 mmHg") {
		t.Fatalf("unexpected repaired answer %q", outcome.Answer)
	}
	if len(outcome.Sources) != 1 || outcome.Sources[0].CitationID != "c1" {
		t.Fatalf("sources must mirror the surviving citation: %+v", outcome.Sources)
	}
	if len(outcome.CitedChunkIDs) != 1 || outcome.CitedChunkIDs[0] != "parent-1" {
		t.Fatalf("unexpected cited chunk ids %+v", outcome.CitedChunkIDs)
	}
	if verifier.calls != 2 || outcome.Report == nil || outcome.FirstReport == nil {
		t.Fatalf("expected exactly two verification passes")
	}
}

func TestGroundAbstainsWhenRepairStillFails(t *testing.T) {
	bad := models.NewVerificationReport([]models.Claim{{Text: "Affirmation inventee.", Citation: "c1", Verdict: models.VerdictUnsupported}})
	verifier := &scriptedVerifier{reports: []models.VerificationReport{bad, bad}}
	outcome := Ground(context.Background(), groundingContext(), "q",
		scriptedGenerator("Affirmation inventee [c1].", "Affirmation inventee [c1]."), verifier)
	if !outcome.Abstained || outcome.Gate != GateVerificationFailed {
		t.Fatalf("unsupported claims must abstain, got %+v", outcome)
	}
	if outcome.Answer != "" || len(outcome.Sources) != 0 {
		t.Fatal("an abstention must drop the answer and its sources")
	}
	if outcome.Report == nil {
		t.Fatal("the final report must be attached for tracing")
	}
}

func TestGroundAbstainsOnMissingOrUnknownCitationsWithoutVerifying(t *testing.T) {
	cases := []string{
		"Phrase sans aucun marqueur.",
		"Phrase qui cite un passage inconnu [c9].",
	}
	for _, answer := range cases {
		verifier := &scriptedVerifier{}
		outcome := Ground(context.Background(), groundingContext(), "q", scriptedGenerator(answer), verifier)
		if !outcome.Abstained || outcome.Gate != GateCitationCheck {
			t.Fatalf("answer %q must abstain at the citation check, got %+v", answer, outcome)
		}
		if verifier.calls != 0 {
			t.Fatalf("citation failure must not reach the verifier")
		}
	}
}

func TestGroundAbstainsWhenVerifierIsInconclusive(t *testing.T) {
	verifier := &scriptedVerifier{reports: []models.VerificationReport{models.InconclusiveReport("timeout")}}
	outcome := Ground(context.Background(), groundingContext(), "q",
		scriptedGenerator("L'HTA se traite par IEC [c1]."), verifier)
	if !outcome.Abstained || outcome.Gate != GateVerifierUnavailable {
		t.Fatalf("an inconclusive verifier must abstain, got %+v", outcome)
	}
	if verifier.calls != 1 {
		t.Fatalf("no repair may run when the verifier gave no verdict")
	}
}

func TestGroundWithoutPassagesAbstainsBeforeAnyCall(t *testing.T) {
	outcome := Ground(context.Background(), models.NewCitationContext(nil), "q", scriptedGenerator("x"), &scriptedVerifier{})
	if !outcome.Abstained || outcome.Gate != GateNoPassages {
		t.Fatalf("unexpected outcome %+v", outcome)
	}
}
