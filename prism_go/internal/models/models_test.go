package models

import "testing"

func TestDetectFormatByLastExtension(t *testing.T) {
	cases := []struct {
		name   string
		format DocumentFormat
		ok     bool
	}{
		{"cours.PDF", FormatPDF, true},
		{"a/b/Cours 2024.pdf", FormatPDF, true},
		{"notes.md", FormatMarkdown, true},
		{"notes.MarkDown", FormatMarkdown, true},
		{"notes.txt", FormatPlainText, true},
		{"Notes.TXT", FormatPlainText, true},
		{"1.2.3 cours.pdf", FormatPDF, true},
		{"these.docx", 0, false},
		{"slides.pptx", 0, false},
		{"no_extension", 0, false},
		{"", 0, false},
		{".", 0, false},
	}
	for _, test := range cases {
		format, ok := DetectFormat(test.name)
		if ok != test.ok || (ok && format != test.format) {
			t.Fatalf("DetectFormat(%q) = (%v,%v), want (%v,%v)", test.name, format, ok, test.format, test.ok)
		}
	}
	if FormatPDF.ContentType() != "application/pdf" {
		t.Fatalf("unexpected PDF content type")
	}
	if FormatMarkdown.ContentType() != "text/markdown; charset=utf-8" {
		t.Fatalf("unexpected Markdown content type")
	}
	if FormatPlainText.Label() != "plain text" {
		t.Fatalf("unexpected plain text label %q", FormatPlainText.Label())
	}
}

func TestDisplayTitleStripsOrdinalAndExtension(t *testing.T) {
	cases := map[string]string{
		"01-cryogenic-logistics.md": "Cryogenic Logistics",
		"10_heart_failure.txt":      "Heart Failure",
		"Cardiologie":               "Cardiologie",
		"12.md":                     "12",
	}
	for input, want := range cases {
		if got := DisplayTitle("", input); got != want {
			t.Fatalf("DisplayTitle(%q) = %q, want %q", input, got, want)
		}
	}
	if got := DisplayTitle("Cours de cardiologie", "01-cardiologie.md"); got != "Cours de cardiologie" {
		t.Fatalf("explicit title must pass through, got %q", got)
	}
}

func TestCitationContextNumbersDenseAndDropsBlanks(t *testing.T) {
	context := NewCitationContext([]Passage{
		{Text: "   ", DocumentID: "empty"},
		{Text: "premier", DocumentID: "a"},
		{Text: "second", DocumentID: "b"},
	})
	if context.Len() != 2 {
		t.Fatalf("blank passage must not consume an id, got %d passages", context.Len())
	}
	if context.Blocks()[0].CitationID != "c1" || context.Blocks()[1].CitationID != "c2" {
		t.Fatalf("unexpected labels: %+v", context.Blocks())
	}
	if _, ok := context.PassageFor("c2"); !ok {
		t.Fatal("c2 must resolve")
	}
	if context.Contains("c0") {
		t.Fatal("c0 must not exist")
	}
}
