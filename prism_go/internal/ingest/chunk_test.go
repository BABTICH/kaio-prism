package ingest

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

func TestChunkMarkdownSectionPathsAreInheritedAndDeterministic(t *testing.T) {
	text := `# Cardiologie

Introduction generale.

## Insuffisance cardiaque

Le ventricule gauche ejecte le sang dans l'aorte.

### Classification

La classification distingue plusieurs stades.
`
	parents, hash := ChunkDocument(text, models.FormatMarkdown, "doc-1")
	if len(parents) != 3 {
		t.Fatalf("expected 3 parents, got %d", len(parents))
	}
	if parents[0].SectionPath != "Cardiologie" {
		t.Fatalf("unexpected section path %q", parents[0].SectionPath)
	}
	if parents[1].SectionPath != "Cardiologie > Insuffisance cardiaque" {
		t.Fatalf("unexpected section path %q", parents[1].SectionPath)
	}
	if parents[2].SectionPath != "Cardiologie > Insuffisance cardiaque > Classification" {
		t.Fatalf("unexpected nested path %q", parents[2].SectionPath)
	}
	for _, parent := range parents {
		if len(parent.Children) == 0 {
			t.Fatalf("parent %d has no children", parent.ChunkIndex)
		}
		for _, child := range parent.Children {
			if child.SectionPath != parent.SectionPath {
				t.Fatalf("child path %q must inherit %q", child.SectionPath, parent.SectionPath)
			}
			if !strings.Contains(parent.Text, child.Text) {
				t.Fatalf("child is not a verbatim slice of its parent")
			}
		}
	}

	again, againHash := ChunkDocument(text, models.FormatMarkdown, "doc-1")
	if hash != againHash {
		t.Fatalf("content hash must be deterministic")
	}
	if again[0].ID != parents[0].ID || again[0].Children[0].ID != parents[0].Children[0].ID {
		t.Fatalf("chunk ids must be deterministic for a seed")
	}
	if hash != models.ContentHash(NormalizeText(text)) {
		t.Fatalf("hash does not match models.ContentHash")
	}
}

func TestChunkChildrenAreBoundedVerbatimAndOverlapping(t *testing.T) {
	paragraph := "Le ventricule gauche possede une paroi epaisse et ejecte le sang dans l'aorte. " +
		"La pression systolique y est plus elevee que dans le ventricule droit. "
	var builder strings.Builder
	builder.WriteString("# Anatomie\n\n")
	for index := 0; index < 40; index++ {
		builder.WriteString(paragraph)
		builder.WriteString("\n\n")
	}

	parents, _ := ChunkDocument(builder.String(), models.FormatMarkdown, "doc-2")
	if len(parents) != 1 {
		t.Fatalf("expected one section, got %d", len(parents))
	}
	children := parents[0].Children
	if len(children) < 3 {
		t.Fatalf("expected several children, got %d", len(children))
	}
	for _, child := range children {
		length := utf8.RuneCountInString(child.Text)
		if length == 0 || length > ChildTargetRunes {
			t.Fatalf("child rune length %d outside 1..%d", length, ChildTargetRunes)
		}
		if !strings.Contains(parents[0].Text, child.Text) {
			t.Fatal("child must be a verbatim slice of the parent")
		}
	}
	for index := 1; index < len(children); index++ {
		if overlap := suffixPrefixOverlap(children[index-1].Text, children[index].Text); overlap < ChildOverlapRunes {
			t.Fatalf("children %d and %d overlap %d runes, want at least %d", index-1, index, overlap, ChildOverlapRunes)
		}
	}
}

func TestChunkKeepsCodeTableAndPlainParagraphs(t *testing.T) {
	text := "# Reference\n\n| Dose | Frequency |\n|---|---|\n| 2 mg | daily |\n\n```go\nfunc main() {}\n```\n\nPlain closing paragraph.\n"
	parents, _ := ChunkDocument(text, models.FormatMarkdown, "doc-3")
	if len(parents) != 1 {
		t.Fatalf("expected one parent, got %d", len(parents))
	}
	joined := ""
	for _, child := range parents[0].Children {
		joined += child.Text
	}
	for _, fragment := range []string{"| Dose | Frequency |", "func main() {}", "Plain closing paragraph."} {
		if !strings.Contains(parents[0].Text, fragment) {
			t.Fatalf("parent lost fragment %q", fragment)
		}
		if !strings.Contains(joined, fragment) {
			t.Fatalf("children lost fragment %q", fragment)
		}
	}

	plain, _ := ChunkDocument("Premier paragraphe.\n\nDeuxieme paragraphe.", models.FormatPlainText, "doc-4")
	if len(plain) != 1 || plain[0].SectionPath != "" {
		t.Fatalf("plain text must produce one document-level section")
	}
	if len(plain[0].Children) != 1 {
		t.Fatalf("short plain text must be one child, got %d", len(plain[0].Children))
	}
}

func TestExtractTextRejectsBinaryAndNormalisesCRLF(t *testing.T) {
	text, err := ExtractText([]byte("a\r\nb\r\n"), models.FormatPlainText)
	if err != nil {
		t.Fatal(err)
	}
	if text != "a\nb\n" {
		t.Fatalf("unexpected normalisation %q", text)
	}
	if _, err := ExtractText([]byte{'a', 0, 'b'}, models.FormatMarkdown); err == nil {
		t.Fatal("binary payload renamed to markdown must be rejected")
	}
}

func suffixPrefixOverlap(a, b string) int {
	left := []rune(a)
	right := []rune(b)
	max := len(left)
	if len(right) < max {
		max = len(right)
	}
	for size := max; size > 0; size-- {
		if string(left[len(left)-size:]) == string(right[:size]) {
			return size
		}
	}
	return 0
}
