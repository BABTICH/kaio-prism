package verify

import (
	"context"
	"strings"
	"testing"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

func TestParseVerificationJSONAndFailClosed(t *testing.T) {
	valid := []string{
		`{"claims":[{"text":"A.","citation":"c1","verdict":"supported"}]}`,
		"```json\n{\"claims\":[{\"text\":\"B.\",\"citation\":\"c2\",\"verdict\":\"uncited\"}]}\n```",
		`Sure! Verdict: {"claims":[{"text":"C.","citation":"c1","verdict":"unsupported"}]} Thanks.`,
		`[{"text":"D.","citation":"c3","verdict":"supported"}]`,
	}
	for _, raw := range valid {
		claims, err := ParseVerificationJSON(raw)
		if err != nil {
			t.Fatalf("ParseVerificationJSON(%q): %v", raw, err)
		}
		if len(claims) != 1 || claims[0].Text == "" {
			t.Fatalf("unexpected claims %+v", claims)
		}
	}

	invalid := []string{
		"",
		"   ",
		"{}",
		"not json at all",
		`{"claims": [ {`,
		`{"claims":[]}`,
		`{"claims":[{"text":"E.","verdict":"maybe"}]}`,
		`{"claims":[{"text":"","verdict":"supported"}]}`,
	}
	for _, raw := range invalid {
		if _, err := ParseVerificationJSON(raw); err == nil {
			t.Fatalf("ParseVerificationJSON(%q) must fail closed", raw)
		}
	}
}

func TestStripUnsupportedSentences(t *testing.T) {
	report := models.NewVerificationReport([]models.Claim{
		{Text: "Le seuil est de 200 mmHg.", Citation: "c1", Verdict: models.VerdictUnsupported},
		{Text: "Le traitement repose sur les IEC.", Citation: "c1", Verdict: models.VerdictSupported},
	})
	answer := "Le seuil est de 200 mmHg. Le traitement repose sur les IEC."
	kept, removed := StripUnsupportedSentences(answer, report)
	if removed != 1 || kept != "Le traitement repose sur les IEC." {
		t.Fatalf("unexpected strip result removed=%d kept=%q", removed, kept)
	}
	unchanged, count := StripUnsupportedSentences("ok.", models.NewVerificationReport([]models.Claim{
		{Text: "ok.", Verdict: models.VerdictSupported},
	}))
	if count != 0 || unchanged != "ok." {
		t.Fatalf("nothing flagged must be the identity, got %q", unchanged)
	}
}

func TestVerifyWithoutPassagesIsInconclusive(t *testing.T) {
	client := &Client{}
	report, err := client.Verify(context.Background(), "Une phrase [c1].", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !report.Inconclusive || report.Passed {
		t.Fatalf("no passages must fail closed: %+v", report)
	}
	if !strings.Contains(report.Reason, "no passages") {
		t.Fatalf("unexpected reason %q", report.Reason)
	}
}

func TestExtractMessageContentAcceptsStringAndParts(t *testing.T) {
	raw := `{"choices":[{"message":{"role":"assistant","content":"{\"claims\":[]}"}}]}`
	content, ok := ExtractMessageContent(raw)
	if !ok || content != `{"claims":[]}` {
		t.Fatalf("unexpected content %q ok=%v", content, ok)
	}
	parts := `{"choices":[{"message":{"content":[{"text":"a"},{"text":"b"}]}}]}`
	content, ok = ExtractMessageContent(parts)
	if !ok || content != "ab" {
		t.Fatalf("unexpected parts content %q", content)
	}
	if _, ok := ExtractMessageContent(`{"choices":[]}`); ok {
		t.Fatal("empty choices must not yield content")
	}
}
