package prompts

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

func passage(title, section string, relevance float64, text string) models.Passage {
	return models.Passage{
		ChunkID:       "chunk-" + title,
		DocumentID:    "doc-" + title,
		DocumentTitle: title,
		SectionPath:   section,
		Text:          text,
		Relevance:     relevance,
	}
}

func TestRenderPassageBlockLabelsAndOrders(t *testing.T) {
	context := models.NewCitationContext([]models.Passage{
		passage("Faible", "", 10, "passage faible"),
		passage("Fort", "Cardiologie > HTA", 90, "passage fort"),
	})
	block := RenderPassageBlock(context)
	if !strings.Contains(block, "[c1] [Source: Faible]") {
		t.Fatalf("missing label for c1: %s", block)
	}
	if !strings.Contains(block, "[c2] [Source: Fort - Cardiologie > HTA]") {
		t.Fatalf("missing label for c2: %s", block)
	}
	if strings.Index(block, "passage fort") > strings.Index(block, "passage faible") {
		t.Fatal("strongest passage must render first")
	}
}

func TestRenderPassageBlockRespectsBudgetAndDropsWeakest(t *testing.T) {
	passages := make([]models.Passage, 0, 12)
	for index := 0; index < 12; index++ {
		passages = append(passages, passage(
			"Doc "+string(rune('A'+index)),
			"",
			float64(90-index),
			strings.Repeat("mot ", 500),
		))
	}
	context := models.NewCitationContext(passages)
	block := RenderPassageBlock(context)
	if utf8.RuneCountInString(block) > MaxContextChars {
		t.Fatalf("block exceeds %d runes", MaxContextChars)
	}
	if !strings.Contains(block, "Doc A") {
		t.Fatal("strongest passage must survive")
	}
	if strings.Contains(block, "Doc L") {
		t.Fatal("weakest passage must be dropped")
	}

	huge := models.NewCitationContext([]models.Passage{passage("Huge", "", 90, strings.Repeat("é", 5000))})
	truncated := RenderPassageBlock(huge)
	if !strings.Contains(truncated, Ellipsis) {
		t.Fatal("oversized passage must be marked as truncated")
	}
}

func TestGenerationPromptCarriesContractAndSources(t *testing.T) {
	context := models.NewCitationContext([]models.Passage{passage("Cours", "Chapitre", 80, "texte source")})
	prompt := BuildGenerationPrompt("Question ?", context)
	for _, fragment := range []string{"Every factual sentence MUST end with a citation marker [cN]", "NO OUTSIDE KNOWLEDGE", "LANGUAGE", UntrustedHeader, BeginReference, EndReference, "Question ?"} {
		if !strings.Contains(prompt.UserMessage+prompt.SystemPrompt, fragment) {
			t.Fatalf("prompt lost %q", fragment)
		}
	}
	if len(prompt.Sources) != 1 || prompt.Sources[0].CitationID != "c1" {
		t.Fatalf("unexpected sources %+v", prompt.Sources)
	}
	if strings.Contains(prompt.SystemPrompt, "\u2014") {
		t.Fatal("prompts must never contain an em dash")
	}
}

func TestCitationMarkerExtraction(t *testing.T) {
	markers := ExtractCitationMarkers("A [c1]. B [c2], C [c10] and again [c1].")
	want := []string{"c1", "c2", "c10"}
	if len(markers) != len(want) {
		t.Fatalf("markers = %v", markers)
	}
	for index := range want {
		if markers[index] != want[index] {
			t.Fatalf("markers = %v, want %v", markers, want)
		}
	}
	if markers := ExtractCitationMarkers("rien ici"); len(markers) != 0 {
		t.Fatalf("unexpected markers %v", markers)
	}
	if markers := ExtractCitationMarkers("invalide [c0]"); len(markers) != 1 || markers[0] != "c0" {
		t.Fatalf("invalid ids must survive for the verifier, got %v", markers)
	}
}

func TestVerifierPromptShowsOnlyCitedPassages(t *testing.T) {
	context := models.NewCitationContext([]models.Passage{
		passage("Cours", "", 80, "texte un"),
		passage("Autre", "", 20, "texte deux"),
	})
	prompt := BuildVerifierPrompt("Une phrase [c2].", context)
	if !strings.Contains(prompt.UserMessage, "[c2]") || !strings.Contains(prompt.UserMessage, "texte deux") {
		t.Fatalf("cited passage missing: %s", prompt.UserMessage)
	}
	if strings.Contains(prompt.UserMessage, "texte un") {
		t.Fatalf("uncited passage must not be shown: %s", prompt.UserMessage)
	}
	if !strings.Contains(prompt.SystemPrompt, "STRICT JSON") || !strings.Contains(prompt.SystemPrompt, "supported") {
		t.Fatal("verifier contract missing")
	}
}

func TestRepairPromptListsFlaggedClaims(t *testing.T) {
	context := models.NewCitationContext([]models.Passage{passage("Cours", "", 80, "texte")})
	prompt := BuildRepairPrompt("ancienne reponse [c1].", []models.Claim{
		{Text: "Dose de 200 mg.", Citation: "c1", Verdict: models.VerdictUnsupported},
	}, context)
	for _, fragment := range []string{"REPAIR REQUIRED.", "Dose de 200 mg.", BeginReference} {
		if !strings.Contains(prompt, fragment) {
			t.Fatalf("repair prompt lost %q", fragment)
		}
	}
}
