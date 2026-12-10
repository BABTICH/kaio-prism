// Package ingest turns a document's text into structure-aware parent and child
// chunks.
//
// Markdown is parsed on its ATX headings; PDF text and plain text are split on
// paragraphs. A heading stack is joined with " > " to form the section path,
// parents are coherent sections, and children are 900-rune verbatim slices with
// a 150-rune overlap. Everything here is deterministic: the same input and seed
// always produce the same ids and the same cuts.
package ingest

import (
	"bytes"
	"strconv"
	"strings"

	"github.com/ledongthuc/pdf"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

// Chunking parameters.
const (
	// ChildTargetRunes is the size a child chunk aims for.
	ChildTargetRunes = 900
	// ChildOverlapRunes is how much adjacent children share.
	ChildOverlapRunes = 150
	// minCutRunes prevents a paragraph-boundary snap from producing a tiny
	// child.
	minCutRunes = 300
)

// SectionSeparator joins the heading stack into a section path.
const SectionSeparator = " > "

// NormalizeText strips a UTF-8 BOM and rewrites CRLF/CR to LF.
func NormalizeText(text string) string {
	text = strings.TrimPrefix(text, "\ufeff")
	text = strings.ReplaceAll(text, "\r\n", "\n")
	return strings.ReplaceAll(text, "\r", "\n")
}

// ExtractText converts uploaded bytes into normalised text.
//
// Markdown and plain text must be UTF-8. A binary payload renamed to .md or
// .txt is rejected rather than embedded as garbage. PDFs are parsed with a
// pure-Go extractor.
func ExtractText(data []byte, format models.DocumentFormat) (string, error) {
	switch format {
	case models.FormatPDF:
		if len(data) == 0 {
			return "", models.BadRequest("PDF is empty")
		}
		text, err := extractPDFText(data)
		if err != nil {
			return "", models.Internal("PDF text extraction failed", err)
		}
		return NormalizeText(text), nil
	case models.FormatMarkdown, models.FormatPlainText:
		limit := len(data)
		if limit > 8192 {
			limit = 8192
		}
		if bytes.IndexByte(data[:limit], 0) >= 0 {
			return "", models.BadRequest("unsupported binary file: expected UTF-8 Markdown or text")
		}
		text := strings.ToValidUTF8(string(data), "\uFFFD")
		return NormalizeText(text), nil
	default:
		return "", models.Unsupported("unsupported document format")
	}
}

func extractPDFText(data []byte) (string, error) {
	reader, err := pdf.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", err
	}
	var out strings.Builder
	for page := 1; page <= reader.NumPage(); page++ {
		text, err := reader.Page(page).GetPlainText(nil)
		if err != nil {
			// A single malformed page should not discard the rest of the
			// document; a fully unreadable PDF still returns an empty string
			// and is rejected by the caller.
			continue
		}
		out.WriteString(text)
		out.WriteString("\n")
	}
	return out.String(), nil
}

// ChunkDocument splits text into parent and child chunks.
//
// Seed is normally the document id; it makes ids stable across re-ingestion of
// the same document. The returned hash is the SHA-256 of the normalised text.
// A blank document returns no parents.
func ChunkDocument(text string, format models.DocumentFormat, seed string) ([]models.ParentChunk, string) {
	normalised := NormalizeText(text)
	hash := models.ContentHash(normalised)
	if strings.TrimSpace(normalised) == "" {
		return nil, hash
	}

	sections := parsePlain(normalised)
	if format == models.FormatMarkdown {
		sections = parseMarkdown(normalised)
	}

	parents := make([]models.ParentChunk, 0, len(sections))
	childIndex := 0
	for _, section := range sections {
		body := sectionText(section)
		if strings.TrimSpace(body) == "" {
			continue
		}
		path := strings.Join(section.path, SectionSeparator)
		parentIndex := len(parents)
		parentID := models.DeterministicID(seed, hash, "parent", strconv.Itoa(parentIndex))

		slices := splitChildren(body, ChildTargetRunes, ChildOverlapRunes)
		children := make([]models.ChildChunk, 0, len(slices))
		for _, slice := range slices {
			if strings.TrimSpace(slice) == "" {
				continue
			}
			children = append(children, models.ChildChunk{
				ID:          models.DeterministicID(parentID, "child", strconv.Itoa(childIndex)),
				DocumentID:  seed,
				ParentID:    parentID,
				ChunkIndex:  childIndex,
				SectionPath: path,
				Text:        slice,
			})
			childIndex++
		}
		if len(children) == 0 {
			continue
		}
		parents = append(parents, models.ParentChunk{
			ID:          parentID,
			DocumentID:  seed,
			ChunkIndex:  parentIndex,
			SectionPath: path,
			Text:        body,
			Children:    children,
		})
	}
	return parents, hash
}

// blockKind is the structural kind of a run of lines.
type blockKind int

const (
	blockParagraph blockKind = iota
	blockHeading
	blockCode
	blockTable
	blockList
)

type block struct {
	kind blockKind
	text string
}

type section struct {
	path   []string
	blocks []block
}

type heading struct {
	level int
	title string
}

// parseMarkdown splits Markdown on ATX headings while keeping fenced code,
// tables and lists as single blocks.
func parseMarkdown(text string) []section {
	lines := strings.Split(text, "\n")
	sections := make([]section, 0, 8)
	stack := make([]heading, 0, 4)
	current := section{}

	flushSection := func() {
		if len(current.blocks) > 0 {
			sections = append(sections, current)
		}
		current = section{}
	}

	var paragraph []string
	flushParagraph := func() {
		if len(paragraph) == 0 {
			return
		}
		current.blocks = append(current.blocks, block{kind: blockParagraph, text: strings.Join(paragraph, "\n")})
		paragraph = paragraph[:0]
	}

	inFence := false
	var fence []string
	for index := 0; index < len(lines); index++ {
		line := strings.TrimRight(lines[index], " \t")

		if inFence {
			fence = append(fence, line)
			if isFence(line) {
				current.blocks = append(current.blocks, block{kind: blockCode, text: strings.Join(fence, "\n")})
				fence = fence[:0]
				inFence = false
			}
			continue
		}
		if isFence(line) {
			flushParagraph()
			inFence = true
			fence = append(fence, line)
			continue
		}
		if level, title, ok := parseHeading(line); ok {
			flushParagraph()
			flushSection()
			for len(stack) > 0 && stack[len(stack)-1].level >= level {
				stack = stack[:len(stack)-1]
			}
			stack = append(stack, heading{level: level, title: title})
			path := make([]string, len(stack))
			for i, item := range stack {
				path[i] = item.title
			}
			current.path = path
			current.blocks = append(current.blocks, block{kind: blockHeading, text: strings.TrimSpace(line)})
			continue
		}
		if isTableRow(line) {
			flushParagraph()
			rows := []string{line}
			for index+1 < len(lines) && isTableRow(lines[index+1]) {
				index++
				rows = append(rows, strings.TrimRight(lines[index], " \t"))
			}
			current.blocks = append(current.blocks, block{kind: blockTable, text: strings.Join(rows, "\n")})
			continue
		}
		if isListItem(line) {
			flushParagraph()
			items := []string{line}
			for index+1 < len(lines) {
				next := lines[index+1]
				if isListItem(next) {
					index++
					items = append(items, strings.TrimRight(next, " \t"))
					continue
				}
				if strings.TrimSpace(next) != "" && (strings.HasPrefix(next, " ") || strings.HasPrefix(next, "\t")) {
					index++
					items = append(items, strings.TrimRight(next, " \t"))
					continue
				}
				break
			}
			current.blocks = append(current.blocks, block{kind: blockList, text: strings.Join(items, "\n")})
			continue
		}
		if strings.TrimSpace(line) == "" {
			flushParagraph()
			continue
		}
		paragraph = append(paragraph, line)
	}
	if inFence && len(fence) > 0 {
		current.blocks = append(current.blocks, block{kind: blockCode, text: strings.Join(fence, "\n")})
	}
	flushParagraph()
	flushSection()

	// Heading-only sections carry no retrievable text; the heading already
	// travels in the path of its children. Keep only sections with body blocks.
	kept := sections[:0]
	for _, item := range sections {
		hasBody := false
		for _, block := range item.blocks {
			if block.kind != blockHeading {
				hasBody = true
				break
			}
		}
		if hasBody {
			kept = append(kept, item)
		}
	}
	return kept
}

// parsePlain splits plain or extracted PDF text on blank lines. Plain text has
// no heading markers, so every paragraph lives under one document-level
// section.
func parsePlain(text string) []section {
	lines := strings.Split(text, "\n")
	blocks := make([]block, 0, 8)
	var paragraph []string
	flush := func() {
		if len(paragraph) == 0 {
			return
		}
		blocks = append(blocks, block{kind: blockParagraph, text: strings.Join(paragraph, "\n")})
		paragraph = paragraph[:0]
	}
	for _, line := range lines {
		if strings.TrimSpace(line) == "" {
			flush()
			continue
		}
		paragraph = append(paragraph, strings.TrimRight(line, " \t"))
	}
	flush()
	if len(blocks) == 0 {
		return nil
	}
	return []section{{blocks: blocks}}
}

func sectionText(section section) string {
	parts := make([]string, 0, len(section.blocks))
	for _, block := range section.blocks {
		text := strings.TrimSpace(block.text)
		if text == "" {
			continue
		}
		parts = append(parts, text)
	}
	return strings.Join(parts, "\n\n")
}

// splitChildren cuts text into verbatim rune slices.
//
// Each child is at most target runes. When a cut would land inside a paragraph
// it is moved back to the nearest blank-line boundary, so tables and code
// blocks stay whole whenever they fit. Adjacent children share at least
// overlap runes.
func splitChildren(text string, target, overlap int) []string {
	runes := []rune(text)
	total := len(runes)
	if total == 0 {
		return nil
	}
	if target <= overlap {
		overlap = target / 5
	}
	children := make([]string, 0, total/target+1)
	start := 0
	for start < total {
		end := start + target
		if end > total {
			end = total
		}
		if end < total {
			boundary := -1
			for index := end - 2; index > start+minCutRunes && index > 0; index-- {
				if runes[index] == '\n' && runes[index+1] == '\n' {
					boundary = index
					break
				}
			}
			if boundary > start {
				end = boundary
			}
		}
		child := string(runes[start:end])
		if strings.TrimSpace(child) != "" {
			children = append(children, child)
		}
		if end >= total {
			break
		}
		next := end - overlap
		if next <= start {
			next = end
		}
		start = next
	}
	return children
}

func parseHeading(line string) (int, string, bool) {
	trimmed := strings.TrimLeft(line, " ")
	if len(line)-len(trimmed) > 3 {
		return 0, "", false
	}
	level := 0
	for level < len(trimmed) && trimmed[level] == '#' {
		level++
	}
	if level == 0 || level > 6 {
		return 0, "", false
	}
	if len(trimmed) <= level || (trimmed[level] != ' ' && trimmed[level] != '\t') {
		return 0, "", false
	}
	title := strings.TrimSpace(trimmed[level:])
	title = strings.TrimSpace(strings.TrimRight(title, "#"))
	if title == "" {
		return 0, "", false
	}
	return level, title, true
}

func isFence(line string) bool {
	trimmed := strings.TrimLeft(line, " ")
	if len(line)-len(trimmed) > 3 {
		return false
	}
	count := 0
	for count < len(trimmed) && (trimmed[count] == '`' || trimmed[count] == '~') {
		count++
	}
	return count >= 3
}

func isTableRow(line string) bool {
	trimmed := strings.TrimSpace(line)
	return len(trimmed) > 2 && strings.HasPrefix(trimmed, "|") && strings.HasSuffix(trimmed, "|")
}

func isListItem(line string) bool {
	trimmed := strings.TrimLeft(line, " ")
	if len(line)-len(trimmed) > 3 {
		return false
	}
	if strings.HasPrefix(trimmed, "- ") || strings.HasPrefix(trimmed, "* ") || strings.HasPrefix(trimmed, "+ ") {
		return true
	}
	// Ordered item: 1. or 1)
	digits := 0
	for digits < len(trimmed) && digits < 3 && trimmed[digits] >= '0' && trimmed[digits] <= '9' {
		digits++
	}
	if digits == 0 || digits >= len(trimmed)-1 {
		return false
	}
	if (trimmed[digits] == '.' || trimmed[digits] == ')') && trimmed[digits+1] == ' ' {
		return true
	}
	return false
}

// SplitVerbatim is exposed for tests that assert children are exact slices.
func SplitVerbatim(text string, target, overlap int) []string {
	return splitChildren(text, target, overlap)
}
