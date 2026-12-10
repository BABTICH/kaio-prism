// Package models holds the domain and wire types shared by every Kaio Prism
// package. It is a leaf package: it imports nothing from the rest of the
// project, so prompts, retrieval, grounding and the HTTP layer can all depend
// on it without creating cycles.
package models

import (
	"crypto/sha256"
	"encoding/hex"
	"path/filepath"
	"strings"
	"time"

	"github.com/google/uuid"
)

// Document format constants.
const (
	FormatPDF DocumentFormat = iota
	FormatMarkdown
	FormatPlainText
)

// SupportedExtensions lists the extensions accepted by ingestion, in the order
// they appear in user-facing error messages.
var SupportedExtensions = []string{"pdf", "md", "markdown", "txt"}

// DocumentFormat is the source format of an ingested document.
type DocumentFormat int

// DetectFormat resolves a supported format from a filename's last extension.
//
// Detection is case-insensitive and deliberately ignores directory prefixes so
// an object key such as "courses/2026/cardio.PDF" is still a PDF.
func DetectFormat(filename string) (DocumentFormat, bool) {
	base := filename
	if index := strings.LastIndexAny(base, `/\`); index >= 0 {
		base = base[index+1:]
	}
	dot := strings.LastIndex(base, ".")
	if dot < 0 || dot == len(base)-1 {
		return 0, false
	}
	switch strings.ToLower(strings.TrimSpace(base[dot+1:])) {
	case "pdf":
		return FormatPDF, true
	case "md", "markdown":
		return FormatMarkdown, true
	case "txt":
		return FormatPlainText, true
	default:
		return 0, false
	}
}

// ContentType is the media type stored next to the object.
func (f DocumentFormat) ContentType() string {
	switch f {
	case FormatPDF:
		return "application/pdf"
	case FormatMarkdown:
		return "text/markdown; charset=utf-8"
	default:
		return "text/plain; charset=utf-8"
	}
}

// Label is the human-readable name used in errors and traces.
func (f DocumentFormat) Label() string {
	switch f {
	case FormatPDF:
		return "PDF"
	case FormatMarkdown:
		return "Markdown"
	default:
		return "plain text"
	}
}

// String implements fmt.Stringer with the stable slug used in traces.
func (f DocumentFormat) String() string {
	switch f {
	case FormatPDF:
		return "pdf"
	case FormatMarkdown:
		return "markdown"
	default:
		return "plain_text"
	}
}

// Document lifecycle statuses.
const (
	StatusProcessing = "processing"
	StatusReady      = "ready"
	StatusFailed     = "failed"
)

// Document is one ingested RAG document.
type Document struct {
	ID            string    `json:"id"`
	Title         string    `json:"title"`
	Filename      string    `json:"filename"`
	R2Key         string    `json:"r2_key,omitempty"`
	ModuleID      string    `json:"module_id,omitempty"`
	RagModuleID   string    `json:"rag_module_id,omitempty"`
	SemesterID    string    `json:"semester_id,omitempty"`
	Language      string    `json:"language"`
	DocKind       string    `json:"doc_kind"`
	Status        string    `json:"status"`
	FailureReason string    `json:"failure_reason,omitempty"`
	PageCount     int       `json:"page_count,omitempty"`
	ChunkCount    int       `json:"chunk_count"`
	ContentHash   string    `json:"content_hash,omitempty"`
	CreatedAt     time.Time `json:"created_at"`
	UpdatedAt     time.Time `json:"updated_at"`
}

// ParentChunk is a coherent section of a document: the unit the model reads
// and a citation points at.
type ParentChunk struct {
	ID          string       `json:"id"`
	DocumentID  string       `json:"document_id"`
	ChunkIndex  int          `json:"chunk_index"`
	SectionPath string       `json:"section_path,omitempty"`
	Text        string       `json:"text_content"`
	Children    []ChildChunk `json:"-"`
}

// ChildChunk is the unit that is embedded and searched. Its text is a verbatim
// slice of the parent.
type ChildChunk struct {
	ID          string    `json:"id"`
	DocumentID  string    `json:"document_id"`
	ParentID    string    `json:"parent_chunk_id"`
	ChunkIndex  int       `json:"chunk_index"`
	SectionPath string    `json:"section_path,omitempty"`
	Text        string    `json:"text_content"`
	Embedding   []float32 `json:"-"`
}

// IndexedChunk is the denormalised row the retriever searches. It carries the
// document scope ids so a retriever can filter without a second lookup.
type IndexedChunk struct {
	ChildID          string
	ParentID         string
	DocumentID       string
	DocumentTitle    string
	DocumentFilename string
	ModuleID         string
	RagModuleID      string
	SectionPath      string
	ParentText       string
	ChildText        string
	Embedding        []float32
}

// Passage is a retrieved passage hydrated with the metadata a citation needs.
type Passage struct {
	ChunkID       string
	DocumentID    string
	DocumentTitle string
	SectionPath   string
	Text          string
	Relevance     float64
}

// CitationBlock binds a stable citation label to a passage index.
type CitationBlock struct {
	CitationID   string
	PassageIndex int
}

// CitationContext holds the passages the model may cite plus their labels.
// Labels are assigned in input order and are never renumbered.
type CitationContext struct {
	blocks   []CitationBlock
	passages []Passage
}

// NewCitationContext normalises the passages, drops blank ones, then numbers
// the survivors c1..cN.
func NewCitationContext(passages []Passage) *CitationContext {
	normalised := make([]Passage, 0, len(passages))
	for _, passage := range passages {
		passage.DocumentTitle = strings.TrimSpace(passage.DocumentTitle)
		passage.SectionPath = strings.TrimSpace(passage.SectionPath)
		passage.Text = strings.TrimSpace(passage.Text)
		if passage.Text == "" {
			continue
		}
		if passage.Relevance < 0 {
			passage.Relevance = 0
		}
		if passage.Relevance > 100 {
			passage.Relevance = 100
		}
		normalised = append(normalised, passage)
	}
	blocks := make([]CitationBlock, len(normalised))
	for index := range normalised {
		blocks[index] = CitationBlock{CitationID: CitationID(index + 1), PassageIndex: index}
	}
	return &CitationContext{blocks: blocks, passages: normalised}
}

// Len is the number of citable passages.
func (c *CitationContext) Len() int { return len(c.passages) }

// IsEmpty reports whether there is nothing to cite.
func (c *CitationContext) IsEmpty() bool { return len(c.passages) == 0 }

// Blocks returns the citation blocks in input order.
func (c *CitationContext) Blocks() []CitationBlock { return c.blocks }

// Passages returns the hydrated passages in input order.
func (c *CitationContext) Passages() []Passage { return c.passages }

// PassageFor resolves a citation label to its passage.
func (c *CitationContext) PassageFor(citationID string) (Passage, bool) {
	for _, block := range c.blocks {
		if block.CitationID == citationID {
			return c.passages[block.PassageIndex], true
		}
	}
	return Passage{}, false
}

// Contains reports whether a label exists in this context.
func (c *CitationContext) Contains(citationID string) bool {
	_, ok := c.PassageFor(citationID)
	return ok
}

// CitationID formats the label for the n-th passage (1-based).
func CitationID(n int) string {
	return "c" + itoa(n)
}

// ValidCitationID reports whether a label is exactly c followed by a positive
// integer.
func ValidCitationID(value string) bool {
	if !strings.HasPrefix(value, "c") || value == "c" {
		return false
	}
	digits := value[1:]
	if len(digits) > 6 || digits[0] == '0' {
		return false
	}
	for _, r := range digits {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// SourceRef is one item of the sources payload. The JSON tags are the exact
// wire contract used by POST /api/v1/rag/search.
type SourceRef struct {
	CitationID    string  `json:"citation_id"`
	DocumentID    string  `json:"document_id"`
	DocumentTitle string  `json:"document_title"`
	SectionPath   *string `json:"section_path"`
	Snippet       string  `json:"snippet"`
}

// NewSourceRef builds a source reference from a labelled passage.
func NewSourceRef(citationID string, passage Passage) SourceRef {
	source := SourceRef{
		CitationID:    citationID,
		DocumentID:    passage.DocumentID,
		DocumentTitle: passage.DocumentTitle,
		Snippet:       passage.Text,
	}
	if passage.SectionPath != "" {
		section := passage.SectionPath
		source.SectionPath = &section
	}
	return source
}

// ClaimVerdictKind is the verifier's decision about one claim.
type ClaimVerdictKind string

// The only verdicts the contract accepts.
const (
	VerdictSupported   ClaimVerdictKind = "supported"
	VerdictUnsupported ClaimVerdictKind = "unsupported"
	VerdictUncited     ClaimVerdictKind = "uncited"
)

// ParseVerdict parses the wire value. An unknown value returns false so the
// caller can fail closed.
func ParseVerdict(raw string) (ClaimVerdictKind, bool) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "supported":
		return VerdictSupported, true
	case "unsupported":
		return VerdictUnsupported, true
	case "uncited":
		return VerdictUncited, true
	default:
		return "", false
	}
}

// IsSupported reports whether the claim passed.
func (k ClaimVerdictKind) IsSupported() bool { return k == VerdictSupported }

// Claim is one checkable claim produced by the verifier.
type Claim struct {
	Text     string           `json:"text"`
	Citation string           `json:"citation,omitempty"`
	Verdict  ClaimVerdictKind `json:"verdict"`
}

// VerificationReport is the derived outcome of one verification pass. Only
// Passed is trusted by the state machine, and it is computed, never hand set.
type VerificationReport struct {
	Claims       []Claim `json:"claims"`
	Supported    int     `json:"supported"`
	Unsupported  int     `json:"unsupported"`
	Uncited      int     `json:"uncited"`
	Passed       bool    `json:"passed"`
	Inconclusive bool    `json:"inconclusive"`
	Reason       string  `json:"reason,omitempty"`
}

// NewVerificationReport derives the counters from the claims. An empty claims
// list is inconclusive: nothing checked must never pass as everything checked
// out.
func NewVerificationReport(claims []Claim) VerificationReport {
	report := VerificationReport{Claims: claims, Inconclusive: len(claims) == 0}
	for _, claim := range claims {
		switch claim.Verdict {
		case VerdictSupported:
			report.Supported++
		case VerdictUnsupported:
			report.Unsupported++
		case VerdictUncited:
			report.Uncited++
		default:
			report.Inconclusive = true
		}
	}
	report.Passed = !report.Inconclusive && report.Unsupported == 0 && report.Uncited == 0
	return report
}

// InconclusiveReport is the fail-closed report used for timeouts, HTTP errors
// and unparsable output.
func InconclusiveReport(reason string) VerificationReport {
	report := VerificationReport{
		Claims:       []Claim{{Text: reason, Verdict: VerdictUncited}},
		Uncited:      1,
		Inconclusive: true,
		Reason:       reason,
	}
	return report
}

// Flagged returns the claims a repair pass must drop or ground.
func (r VerificationReport) Flagged() []Claim {
	flagged := make([]Claim, 0, r.Unsupported+r.Uncited)
	for _, claim := range r.Claims {
		if !claim.Verdict.IsSupported() {
			flagged = append(flagged, claim)
		}
	}
	return flagged
}

// Trace is one answer trace row. Exactly one is written per pipeline run.
type Trace struct {
	ID            string    `json:"id"`
	Query         string    `json:"query"`
	Outcome       string    `json:"outcome"`
	Gate          string    `json:"gate,omitempty"`
	CitedChunkIDs []string  `json:"cited_chunk_ids"`
	TopScore      *float64  `json:"top_score,omitempty"`
	LatencyMs     int64     `json:"latency_ms"`
	CreatedAt     time.Time `json:"created_at"`
}

// SearchRequest is the body of POST /api/v1/rag/search.
type SearchRequest struct {
	Query       string `json:"query"`
	ModuleID    string `json:"module_id,omitempty"`
	RagModuleID string `json:"rag_module_id,omitempty"`
	DocumentID  string `json:"document_id,omitempty"`
	Limit       *int   `json:"limit,omitempty"`
}

// SearchResponse is the exact body of POST /api/v1/rag/search.
type SearchResponse struct {
	Answer    *string     `json:"answer"`
	Sources   []SourceRef `json:"sources"`
	Abstained bool        `json:"abstained"`
	Gate      string      `json:"gate"`
	LatencyMs int64       `json:"latency_ms"`
}

// IngestRequest is the JSON body accepted by the ingest endpoint.
type IngestRequest struct {
	Title       string `json:"title"`
	Filename    string `json:"filename"`
	Content     string `json:"content"`
	ModuleID    string `json:"module_id,omitempty"`
	RagModuleID string `json:"rag_module_id,omitempty"`
	SemesterID  string `json:"semester_id,omitempty"`
}

// IngestResponse is returned by the ingest endpoint.
type IngestResponse struct {
	DocumentID string `json:"document_id"`
	Status     string `json:"status"`
	Message    string `json:"message"`
}

// DocumentStatus is the body of GET /api/v1/rag/documents/{id}/status.
type DocumentStatus struct {
	DocumentID    string `json:"document_id"`
	Status        string `json:"status"`
	FailureReason string `json:"failure_reason,omitempty"`
	ChunkCount    int    `json:"chunk_count"`
}

// DisplayTitle is the label a citation shows for a document.
//
// An explicit human title passes through untouched. When the stored title is
// merely the file name (the upload default) the extension, a leading ordinal
// and the separators are stripped, and the remaining words are title-cased:
// "01-cryogenic-logistics.md" becomes "Cryogenic Logistics".
func DisplayTitle(title, filename string) string {
	title = strings.TrimSpace(title)
	filename = strings.TrimSpace(filename)
	if title != "" && title != filename {
		return title
	}
	stem := filename
	if dot := strings.LastIndex(stem, "."); dot > 0 {
		stem = stem[:dot]
	}
	rawStem := strings.TrimSpace(stem)
	stem = strings.TrimLeft(stem, "0123456789")
	stem = strings.TrimLeft(stem, "-_ ")

	words := make([]string, 0, 4)
	for _, word := range strings.FieldsFunc(stem, func(r rune) bool { return r == '-' || r == '_' }) {
		if word == "" {
			continue
		}
		runes := []rune(word)
		words = append(words, strings.ToUpper(string(runes[0]))+string(runes[1:]))
	}
	if len(words) == 0 {
		fallback := rawStem
		if fallback != "" && strings.IndexFunc(fallback, func(r rune) bool {
			return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
		}) >= 0 {
			return fallback
		}
		return "Document"
	}
	return strings.Join(words, " ")
}

// BaseName returns the file name without any directory prefix.
func BaseName(filename string) string {
	return filepath.Base(strings.ReplaceAll(filename, `\`, "/"))
}

// ContentHash is the SHA-256 of the extracted text, hex encoded.
func ContentHash(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// DeterministicID derives a stable UUID from the supplied parts. Chunk ids and
// any other id that must survive re-ingestion use this so chunking stays
// deterministic.
func DeterministicID(parts ...string) string {
	return uuid.NewSHA1(uuid.NameSpaceURL, []byte(strings.Join(parts, "\x00"))).String()
}

// NewID returns a fresh random UUID.
func NewID() string { return uuid.NewString() }

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var digits [20]byte
	index := len(digits)
	for n > 0 {
		index--
		digits[index] = byte('0' + n%10)
		n /= 10
	}
	return string(digits[index:])
}
