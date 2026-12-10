// Package rerank turns fused retrieval candidates into a calibrated relevance
// ordering. It prefers a dedicated cross-encoder endpoint when RERANK_MODEL is
// set and otherwise judges candidates with a chat completion that must answer
// with strict JSON. Any unusable reply falls back to the fusion order, flagged.
package rerank

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/retrieval"
)

// Budgets and limits.
const (
	RerankTimeout          = 8 * time.Second
	DedicatedRerankTimeout = 6 * time.Second
	MaxCandidates          = 40
	MaxDedicatedCandidates = 30
	MaxPassageChars        = 1200
	MaxRelevance           = 10.0
	RerankMaxTokens        = 2048
)

// RerankSystemPrompt is the strict relevance-judging contract.
const RerankSystemPrompt = "You are a strict medical relevance judge for a study assistant. You will be given a student question and numbered candidate passages from course documents. For EACH candidate, rate how much the passage supports answering THAT question on an integer scale from 0 to 10: 0 = unrelated or a different topic entirely; 1-2 = shares vocabulary with the question but does not answer it; 3-4 = partially relevant background, or one detail of the answer; 5-6 = relevant, most of what is needed is present; 7-8 = directly answers the question; 9-10 = directly and completely answers it, quotable as the source. Judge semantics, not wording. Do not reward a passage for repeating the question words if it does not address the question. Be calibrated: most passages that merely mention the topic score 2 or 3, not 7. Reply with STRICT JSON ONLY, no prose and no markdown, in exactly this shape: {\"scores\":[{\"id\":\"c1\",\"relevance\":7,\"why\":\"short justification\"}]}. Include every candidate id exactly once. \"why\" must be at most 15 words."

// StrictRetryReminder is appended to the user message on the single retry.
const StrictRetryReminder = "Your previous reply was not valid JSON. Reply with ONLY the JSON object, no markdown fences and no commentary, exactly: {\"scores\":[{\"id\":\"c1\",\"relevance\":0-10 integer,\"why\":\"...\"}, ...]}. Include every candidate id from the list exactly once."

// Scale is the range a relevance score is expressed on.
type Scale string

// The two supported scales.
const (
	ScaleZeroToTen Scale = "0-10"
	ScaleZeroToOne Scale = "0-1"

	// Short aliases kept for callers that prefer the bare enum spelling.
	ZeroToTen = ScaleZeroToTen
	ZeroToOne = ScaleZeroToOne
)

// Label returns the wire label of the scale.
func (s Scale) Label() string { return string(s) }

// Candidate is one judged passage.
type Candidate struct {
	Chunk      retrieval.Chunk
	Relevance  float32
	Why        string
	RerankRank int
}

// Outcome is the result of one rerank attempt.
type Outcome struct {
	Ranked       []Candidate
	UsedFallback bool
	ModelUsed    string
	Scale        Scale
}

// ScoredID is one parsed score entry.
type ScoredID struct {
	Number    int
	Relevance float32
	Why       string
}

// Reranker is the rerank stage interface.
type Reranker interface {
	Rerank(ctx context.Context, query string, candidates []retrieval.Chunk, keep int) (Outcome, error)
}

// ParseCandidateNumber parses c7, C7, [c7], #12 or 7 into 7. Zero is rejected.
func ParseCandidateNumber(raw string) (int, bool) {
	trimmed := strings.TrimSpace(raw)
	trimmed = strings.Trim(trimmed, "[]")
	if strings.HasPrefix(trimmed, "c") || strings.HasPrefix(trimmed, "C") {
		trimmed = trimmed[1:]
	} else if strings.HasPrefix(trimmed, "#") {
		trimmed = trimmed[1:]
	}
	trimmed = strings.TrimSpace(trimmed)
	number, err := strconv.Atoi(trimmed)
	if err != nil || number <= 0 {
		return 0, false
	}
	return number, true
}

// ClampRelevance clamps a 0-10 chat judgement and rounds to the nearest int.
func ClampRelevance(raw float32) float32 {
	if math.IsNaN(float64(raw)) || math.IsInf(float64(raw), 0) {
		return 0
	}
	return float32(math.Max(0, math.Min(MaxRelevance, math.Round(float64(raw)))))
}

func clampUnit(raw float64) float32 {
	if math.IsNaN(raw) || math.IsInf(raw, 0) {
		return 0
	}
	return float32(math.Max(0, math.Min(1, raw)))
}

// ParseScores extracts score entries from arbitrary model output.
func ParseScores(raw string) ([]ScoredID, error) {
	objects := JSONObjects(raw)
	if len(objects) == 0 {
		return nil, errors.New("no JSON object in reply")
	}
	var lastErr error
	for _, object := range objects {
		scores, err := parseScoresPayload(object)
		if err == nil {
			return scores, nil
		}
		lastErr = err
	}
	if lastErr == nil {
		lastErr = errors.New("reply contained no usable score entries")
	}
	return nil, lastErr
}

func parseScoresPayload(text string) ([]ScoredID, error) {
	var value any
	if err := json.Unmarshal([]byte(text), &value); err != nil {
		if err := json.Unmarshal([]byte(TolerateTrailingCommas(text)), &value); err != nil {
			return nil, fmt.Errorf("invalid JSON: %w", err)
		}
	}
	var items []any
	switch typed := value.(type) {
	case map[string]any:
		array, ok := typed["scores"].([]any)
		if !ok {
			return nil, errors.New("reply has no scores array")
		}
		items = array
	case []any:
		items = typed
	default:
		return nil, errors.New("reply has no scores array")
	}

	scores := make([]ScoredID, 0, len(items))
	for _, item := range items {
		entry, ok := item.(map[string]any)
		if !ok {
			continue
		}
		id, ok := identifier(entry["id"])
		if !ok {
			continue
		}
		number, ok := ParseCandidateNumber(id)
		if !ok {
			continue
		}
		value, ok := numberField(entry["relevance"])
		if !ok {
			value, ok = numberField(entry["score"])
		}
		if !ok {
			continue
		}
		why, _ := entry["why"].(string)
		if why == "" {
			why, _ = entry["reason"].(string)
		}
		scores = append(scores, ScoredID{
			Number:    number,
			Relevance: ClampRelevance(float32(value)),
			Why:       strings.TrimSpace(why),
		})
	}
	if len(scores) == 0 {
		return nil, errors.New("reply contained no usable score entries")
	}
	return scores, nil
}

func identifier(value any) (string, bool) {
	switch typed := value.(type) {
	case string:
		return typed, true
	case float64:
		return strconv.Itoa(int(typed)), true
	case json.Number:
		return typed.String(), true
	default:
		return "", false
	}
}

func numberField(value any) (float64, bool) {
	switch typed := value.(type) {
	case float64:
		return typed, true
	case json.Number:
		parsed, err := typed.Float64()
		return parsed, err == nil
	default:
		return 0, false
	}
}

// StripMarkdownFences removes code fences and their language tags.
func StripMarkdownFences(raw string) string {
	text := strings.ReplaceAll(raw, "```json", "```")
	text = strings.ReplaceAll(text, "```JSON", "```")
	if first := strings.Index(text, "```"); first >= 0 {
		after := text[first+3:]
		if close := strings.LastIndex(after, "```"); close >= 0 {
			text = after[:close]
		} else {
			text = after
		}
	}
	return text
}

// JSONObjects returns every brace-balanced object, string-escaping aware.
func JSONObjects(raw string) []string {
	unfenced := []rune(StripMarkdownFences(raw))
	objects := make([]string, 0, 2)
	index := 0
	for index < len(unfenced) {
		if unfenced[index] != '{' {
			index++
			continue
		}
		start := index
		depth := 0
		inString := false
		escaped := false
		end := -1
		for index < len(unfenced) {
			char := unfenced[index]
			if inString {
				if escaped {
					escaped = false
				} else if char == '\\' {
					escaped = true
				} else if char == '"' {
					inString = false
				}
				index++
				continue
			}
			switch char {
			case '"':
				inString = true
			case '{':
				depth++
			case '}':
				depth--
				if depth == 0 {
					end = index + 1
				}
			}
			if end >= 0 {
				break
			}
			index++
		}
		if end < 0 {
			break
		}
		objects = append(objects, string(unfenced[start:end]))
		index = end
	}
	return objects
}

// TolerateTrailingCommas drops a comma before a closing brace or bracket.
func TolerateTrailingCommas(text string) string {
	runes := []rune(text)
	var out strings.Builder
	out.Grow(len(text))
	inString := false
	escaped := false
	for index := 0; index < len(runes); index++ {
		char := runes[index]
		if inString {
			out.WriteRune(char)
			if escaped {
				escaped = false
			} else if char == '\\' {
				escaped = true
			} else if char == '"' {
				inString = false
			}
			continue
		}
		if char == '"' {
			inString = true
			out.WriteRune(char)
			continue
		}
		if char == ',' {
			next := index + 1
			for next < len(runes) && (runes[next] == ' ' || runes[next] == '\t' || runes[next] == '\n' || runes[next] == '\r') {
				next++
			}
			if next < len(runes) && (runes[next] == '}' || runes[next] == ']') {
				continue
			}
		}
		out.WriteRune(char)
	}
	return out.String()
}

// ApplyScores maps parsed scores back onto the supplied candidates.
func ApplyScores(chunks []retrieval.Chunk, scores []ScoredID) []Candidate {
	relevance := make([]float32, len(chunks))
	why := make([]string, len(chunks))
	seen := make([]bool, len(chunks))
	for _, score := range scores {
		index := score.Number - 1
		if index < 0 || index >= len(chunks) || seen[index] {
			continue
		}
		seen[index] = true
		relevance[index] = score.Relevance
		why[index] = score.Why
	}

	ranked := make([]Candidate, len(chunks))
	for index, chunk := range chunks {
		ranked[index] = Candidate{Chunk: chunk, Relevance: relevance[index], Why: why[index]}
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].Relevance != ranked[j].Relevance {
			return ranked[i].Relevance > ranked[j].Relevance
		}
		if ranked[i].Chunk.FusedScore != ranked[j].Chunk.FusedScore {
			return ranked[i].Chunk.FusedScore > ranked[j].Chunk.FusedScore
		}
		return ranked[i].Chunk.ChildID < ranked[j].Chunk.ChildID
	})
	for index := range ranked {
		ranked[index].RerankRank = index + 1
	}
	return ranked
}

// Fallback preserves the fusion order, carries no relevance signal, and flags
// itself so the gate can take the degraded path.
func Fallback(chunks []retrieval.Chunk, model string, topN int) Outcome {
	return FallbackWithScale(chunks, model, topN, ScaleZeroToTen)
}

// FallbackWithScale is Fallback with an explicit scale, so a dedicated rerank
// outage still reports the scale its scores would have used.
func FallbackWithScale(chunks []retrieval.Chunk, model string, topN int, scale Scale) Outcome {
	ranked := make([]Candidate, 0, len(chunks))
	for index, chunk := range chunks {
		ranked = append(ranked, Candidate{Chunk: chunk, Relevance: 0, RerankRank: index + 1})
	}
	if topN > 0 && len(ranked) > topN {
		ranked = ranked[:topN]
	}
	return Outcome{Ranked: ranked, UsedFallback: true, ModelUsed: model, Scale: scale}
}

// FormatPassage renders one candidate for the judge prompt.
func FormatPassage(number int, chunk retrieval.Chunk) string {
	section := chunk.SectionPath
	if section == "" {
		section = "(no section)"
	}
	body := TruncateChars(chunk.ChildText, MaxPassageChars)
	return fmt.Sprintf("[c%d] (document: %s | section: %s) %s", number, chunk.DocumentTitle, section, body)
}

// BuildUserMessage numbers the candidates and asks for the JSON object.
func BuildUserMessage(query string, chunks []retrieval.Chunk) string {
	var builder strings.Builder
	builder.WriteString("QUESTION (french or english): ")
	builder.WriteString(strings.TrimSpace(query))
	builder.WriteString("\n\nCANDIDATE PASSAGES (")
	builder.WriteString(strconv.Itoa(len(chunks)))
	builder.WriteString("):\n")
	for index, chunk := range chunks {
		builder.WriteString(FormatPassage(index+1, chunk))
		builder.WriteString("\n\n")
	}
	builder.WriteString("Return the JSON object now.")
	return builder.String()
}

// BuildRequestBody builds the non-streaming JSON-mode chat request.
func BuildRequestBody(model, userMessage string) map[string]any {
	return map[string]any{
		"model":           model,
		"stream":          false,
		"temperature":     0.0,
		"max_tokens":      RerankMaxTokens,
		"response_format": map[string]any{"type": "json_object"},
		"messages": []map[string]string{
			{"role": "system", "content": RerankSystemPrompt},
			{"role": "user", "content": userMessage},
		},
	}
}

// TruncateChars truncates on rune boundaries and marks the cut.
func TruncateChars(text string, maxChars int) string {
	trimmed := strings.TrimSpace(text)
	if utf8.RuneCountInString(trimmed) <= maxChars {
		return trimmed
	}
	if maxChars <= 0 {
		return ""
	}
	runes := []rune(trimmed)
	head := string(runes[:maxChars-1])
	if cut := strings.LastIndexFunc(head, func(r rune) bool { return r == ' ' || r == '\n' || r == '\t' }); cut > 0 {
		head = strings.TrimSpace(head[:cut])
	}
	return head + "\u2026"
}

// Client is the production reranker.
type Client struct {
	cfg  config.Config
	http *http.Client
}

// NewClient builds a reranker.
func NewClient(cfg config.Config) *Client {
	return &Client{cfg: cfg, http: &http.Client{Timeout: RerankTimeout}}
}

// Rerank implements Reranker.
func (c *Client) Rerank(ctx context.Context, query string, candidates []retrieval.Chunk, keep int) (Outcome, error) {
	if len(candidates) == 0 {
		return Outcome{Ranked: []Candidate{}, Scale: ScaleZeroToTen}, nil
	}
	if model := strings.TrimSpace(c.cfg.RerankModel); model != "" {
		outcome, err := c.rerankDedicated(ctx, model, query, candidates, keep)
		if err == nil && !outcome.UsedFallback {
			return outcome, nil
		}
		return FallbackWithScale(candidates, model, keep, ScaleZeroToOne), nil
	}
	return c.rerankChat(ctx, strings.TrimSpace(c.cfg.LLMFlashModel), query, candidates, keep), nil
}

func (c *Client) rerankDedicated(ctx context.Context, model, query string, candidates []retrieval.Chunk, keep int) (Outcome, error) {
	considered := candidates
	if len(considered) > MaxDedicatedCandidates {
		considered = considered[:MaxDedicatedCandidates]
	}
	documents := make([]string, len(considered))
	for index, chunk := range considered {
		text := chunk.ChildText
		if chunk.SectionPath != "" {
			text = chunk.SectionPath + "\n" + text
		}
		documents[index] = TruncateChars(text, MaxPassageChars)
	}
	body := map[string]any{"model": model, "query": query, "documents": documents, "top_n": len(considered)}

	timeoutCtx, cancel := context.WithTimeout(ctx, DedicatedRerankTimeout)
	defer cancel()
	payload, err := c.postJSON(timeoutCtx, c.cfg.Endpoint("rerank"), body)
	if err != nil {
		return Outcome{}, err
	}
	var parsed struct {
		Results []struct {
			Index          int     `json:"index"`
			RelevanceScore float64 `json:"relevance_score"`
		} `json:"results"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return Outcome{}, fmt.Errorf("rerank response was not JSON: %w", err)
	}
	if len(parsed.Results) == 0 {
		return FallbackWithScale(considered, model, keep, ScaleZeroToOne), nil
	}
	scores := make([]ScoredID, 0, len(parsed.Results))
	for _, result := range parsed.Results {
		if result.Index < 0 || result.Index >= len(considered) {
			continue
		}
		scores = append(scores, ScoredID{Number: result.Index + 1, Relevance: clampUnit(result.RelevanceScore)})
	}
	if len(scores) == 0 {
		return FallbackWithScale(considered, model, keep, ScaleZeroToOne), nil
	}
	ranked := ApplyScores(considered, scores)
	if keep > 0 && len(ranked) > keep {
		ranked = ranked[:keep]
	}
	return Outcome{Ranked: ranked, ModelUsed: model, Scale: ScaleZeroToOne}, nil
}

func (c *Client) rerankChat(ctx context.Context, model, query string, candidates []retrieval.Chunk, keep int) Outcome {
	if model == "" {
		return Fallback(candidates, "", keep)
	}
	considered := candidates
	if len(considered) > MaxCandidates {
		considered = considered[:MaxCandidates]
	}
	userMessage := BuildUserMessage(query, considered)
	for attempt := 0; attempt < 2; attempt++ {
		content, err := c.callChat(ctx, model, userMessage)
		if err != nil {
			// A transport or HTTP failure is not repaired by a stricter
			// reminder; fall back immediately.
			return Fallback(candidates, model, keep)
		}
		scores, err := ParseScores(content)
		if err == nil {
			ranked := ApplyScores(considered, scores)
			if keep > 0 && len(ranked) > keep {
				ranked = ranked[:keep]
			}
			return Outcome{Ranked: ranked, ModelUsed: model, Scale: ScaleZeroToTen}
		}
		if attempt == 0 {
			userMessage = userMessage + "\n\n" + StrictRetryReminder
		}
	}
	return Fallback(candidates, model, keep)
}

func (c *Client) callChat(ctx context.Context, model, userMessage string) (string, error) {
	timeoutCtx, cancel := context.WithTimeout(ctx, RerankTimeout)
	defer cancel()
	payload, err := c.postJSON(timeoutCtx, c.cfg.Endpoint("chat/completions"), BuildRequestBody(model, userMessage))
	if err != nil {
		return "", err
	}
	var parsed struct {
		Choices []struct {
			Message struct {
				Content any `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return "", fmt.Errorf("rerank response was not chat-shaped: %w", err)
	}
	if len(parsed.Choices) == 0 {
		return "", errors.New("rerank response had no choices")
	}
	content := messageContent(parsed.Choices[0].Message.Content)
	if strings.TrimSpace(content) == "" {
		return "", errors.New("rerank response had no message content")
	}
	return content, nil
}

func messageContent(value any) string {
	switch typed := value.(type) {
	case string:
		return typed
	case []any:
		var builder strings.Builder
		for _, part := range typed {
			if entry, ok := part.(map[string]any); ok {
				if text, ok := entry["text"].(string); ok {
					builder.WriteString(text)
				}
			}
		}
		return builder.String()
	default:
		return ""
	}
}

func (c *Client) postJSON(ctx context.Context, endpoint string, body any) ([]byte, error) {
	encoded, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(encoded))
	if err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Authorization", "Bearer "+c.cfg.OpenRouterAPIKey)
	if c.cfg.FrontendURL != "" {
		request.Header.Set("HTTP-Referer", c.cfg.FrontendURL)
	}
	request.Header.Set("X-Title", "Kaio Prism Rerank")

	response, err := c.http.Do(request)
	if err != nil {
		return nil, err
	}
	defer response.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(response.Body, 16<<20))
	if err != nil {
		return nil, err
	}
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return nil, models.Internalf("rerank provider returned %d: %s", response.StatusCode, truncate(string(payload), 400))
	}
	return payload, nil
}

func truncate(text string, max int) string {
	if len(text) <= max {
		return text
	}
	return text[:max] + "..."
}
