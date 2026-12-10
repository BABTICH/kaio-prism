// Package verify implements the independent claim verifier.
//
// Failure policy: every failure mode that does not produce a clean, conclusive
// verdict (timeout, HTTP error, malformed JSON, empty output, unknown verdict)
// yields an inconclusive report with Passed false. The grounding layer turns
// that into an abstention; nothing here may make a broken verification look
// like a passing one.
package verify

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/prompts"
)

// Verification budgets.
const (
	VerifyTimeout     = 30 * time.Second
	VerifyMaxTokens   = 8000
	VerifyTemperature = 0.0
)

// Verifier asks a model whether every claim is supported by its cited passage.
type Verifier interface {
	Verify(ctx context.Context, answer string, passages []models.Passage) (models.VerificationReport, error)
}

// Client is the production verifier. It must run on a model separate from the
// generator so a model is never trusted to police itself.
type Client struct {
	http     *http.Client
	endpoint string
	apiKey   string
	frontend string
	model    string
}

// NewClient builds a verifier from configuration. An empty model falls back to
// LLM_VERIFIER_MODEL and then to the flash model.
func NewClient(cfg config.Config) *Client {
	model := strings.TrimSpace(cfg.LLMVerifierModel)
	if model == "" {
		model = strings.TrimSpace(cfg.LLMFlashModel)
	}
	return &Client{
		http:     &http.Client{Timeout: VerifyTimeout},
		endpoint: cfg.Endpoint("chat/completions"),
		apiKey:   cfg.OpenRouterAPIKey,
		frontend: cfg.FrontendURL,
		model:    model,
	}
}

// Model returns the model id the verifier asks.
func (c *Client) Model() string { return c.model }

// Verify implements Verifier.
func (c *Client) Verify(ctx context.Context, answer string, passages []models.Passage) (models.VerificationReport, error) {
	if len(passages) == 0 {
		return models.InconclusiveReport("no passages to verify against"), nil
	}
	context := models.NewCitationContext(passages)
	request := prompts.BuildVerifierPrompt(answer, context)

	report, err := c.request(ctx, request)
	if err != nil {
		var failure *verifierFailure
		if errors.As(err, &failure) && failure.timeout {
			return models.InconclusiveReport(fmt.Sprintf("verifier timed out after %s", VerifyTimeout)), nil
		}
		// Retry once for a 5xx, a malformed reply or a dropped connection.
		report, err = c.request(ctx, request)
		if err != nil {
			return models.InconclusiveReport("verifier unavailable: " + err.Error()), nil
		}
	}
	return normaliseReport(report, context), nil
}

// normaliseReport makes an unknown or missing citation fail closed.
func normaliseReport(report models.VerificationReport, context *models.CitationContext) models.VerificationReport {
	claims := make([]models.Claim, 0, len(report.Claims))
	for _, claim := range report.Claims {
		if claim.Verdict.IsSupported() && claim.Citation == "" {
			claim.Verdict = models.VerdictUncited
		}
		if claim.Citation != "" && !context.Contains(claim.Citation) {
			claim.Verdict = models.VerdictUncited
		}
		claims = append(claims, claim)
	}
	return models.NewVerificationReport(claims)
}

type verifierFailure struct {
	timeout bool
	kind    string
	detail  string
}

func (e *verifierFailure) Error() string {
	return e.kind + ": " + e.detail
}

func (c *Client) request(ctx context.Context, request prompts.VerifierPrompt) (models.VerificationReport, error) {
	body := map[string]any{
		"model":       c.model,
		"stream":      false,
		"temperature": VerifyTemperature,
		"max_tokens":  VerifyMaxTokens,
		"messages": []map[string]string{
			{"role": "system", "content": request.SystemPrompt},
			{"role": "user", "content": request.UserMessage},
		},
	}
	encoded, err := json.Marshal(body)
	if err != nil {
		return models.VerificationReport{}, &verifierFailure{kind: "malformed", detail: err.Error()}
	}

	timeoutCtx, cancel := context.WithTimeout(ctx, VerifyTimeout)
	defer cancel()
	httpRequest, err := http.NewRequestWithContext(timeoutCtx, http.MethodPost, c.endpoint, bytes.NewReader(encoded))
	if err != nil {
		return models.VerificationReport{}, &verifierFailure{kind: "transport", detail: err.Error()}
	}
	httpRequest.Header.Set("Content-Type", "application/json")
	httpRequest.Header.Set("Authorization", "Bearer "+c.apiKey)
	httpRequest.Header.Set("X-Title", "Kaio Prism Verifier")
	if c.frontend != "" {
		httpRequest.Header.Set("HTTP-Referer", c.frontend)
	}

	response, err := c.http.Do(httpRequest)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(timeoutCtx.Err(), context.DeadlineExceeded) {
			return models.VerificationReport{}, &verifierFailure{timeout: true, kind: "timeout", detail: err.Error()}
		}
		return models.VerificationReport{}, &verifierFailure{kind: "transport", detail: err.Error()}
	}
	defer response.Body.Close()
	payload, err := io.ReadAll(io.LimitReader(response.Body, 16<<20))
	if err != nil {
		return models.VerificationReport{}, &verifierFailure{kind: "transport", detail: err.Error()}
	}
	if response.StatusCode < 200 || response.StatusCode > 299 {
		return models.VerificationReport{}, &verifierFailure{kind: "upstream", detail: fmt.Sprintf("HTTP %d: %s", response.StatusCode, truncate(string(payload), 400))}
	}
	content, ok := ExtractMessageContent(string(payload))
	if !ok {
		return models.VerificationReport{}, &verifierFailure{kind: "malformed", detail: "no assistant content"}
	}
	claims, err := ParseVerificationJSON(content)
	if err != nil {
		return models.VerificationReport{}, &verifierFailure{kind: "malformed", detail: err.Error()}
	}
	return models.NewVerificationReport(claims), nil
}

// ExtractMessageContent pulls choices[0].message.content out of a chat
// completion, accepting both a string and an array of text parts.
func ExtractMessageContent(raw string) (string, bool) {
	var parsed struct {
		Choices []struct {
			Message struct {
				Content any `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal([]byte(raw), &parsed); err != nil || len(parsed.Choices) == 0 {
		return "", false
	}
	switch content := parsed.Choices[0].Message.Content.(type) {
	case string:
		if strings.TrimSpace(content) == "" {
			return "", false
		}
		return content, true
	case []any:
		var builder strings.Builder
		for _, part := range content {
			if entry, ok := part.(map[string]any); ok {
				if text, ok := entry["text"].(string); ok {
					builder.WriteString(text)
				}
			}
		}
		if strings.TrimSpace(builder.String()) == "" {
			return "", false
		}
		return builder.String(), true
	default:
		return "", false
	}
}

// ParseVerificationJSON parses the verifier payload into claim verdicts.
//
// It tolerates fences and prose around the object, but any claim with an
// unknown verdict, empty text, or a payload with no claims at all is an error:
// the caller must fail closed rather than approve a partially understood reply.
func ParseVerificationJSON(raw string) ([]models.Claim, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, errors.New("empty verifier output")
	}
	for _, candidate := range jsonCandidates(raw) {
		if claims, err := parseClaimsPayload(candidate); err == nil {
			return claims, nil
		}
	}
	return nil, errors.New("unparsable verification payload")
}

func parseClaimsPayload(text string) ([]models.Claim, error) {
	var value any
	if err := json.Unmarshal([]byte(text), &value); err != nil {
		return nil, err
	}

	var items []any
	switch typed := value.(type) {
	case map[string]any:
		array, ok := typed["claims"].([]any)
		if !ok {
			return nil, errors.New("payload has no claims array")
		}
		items = array
	case []any:
		items = typed
	default:
		return nil, errors.New("payload has no claims array")
	}
	if len(items) == 0 {
		return nil, errors.New("empty claims array")
	}

	claims := make([]models.Claim, 0, len(items))
	for _, item := range items {
		entry, ok := item.(map[string]any)
		if !ok {
			return nil, errors.New("claim entry is not an object")
		}
		text, _ := entry["text"].(string)
		text = strings.TrimSpace(text)
		if text == "" {
			return nil, errors.New("claim has no text")
		}
		rawVerdict, _ := entry["verdict"].(string)
		verdict, ok := models.ParseVerdict(rawVerdict)
		if !ok {
			return nil, fmt.Errorf("unknown verdict %q", rawVerdict)
		}
		citation, _ := entry["citation"].(string)
		citation = normaliseCitation(citation)
		claims = append(claims, models.Claim{Text: text, Citation: citation, Verdict: verdict})
	}
	return claims, nil
}

func normaliseCitation(value string) string {
	trimmed := strings.TrimSpace(value)
	trimmed = strings.TrimPrefix(trimmed, "[")
	trimmed = strings.TrimSuffix(trimmed, "]")
	return strings.ToLower(strings.TrimSpace(trimmed))
}

func jsonCandidates(raw string) []string {
	candidates := make([]string, 0, 2)
	unfenced := stripFences(raw)
	if start := strings.Index(unfenced, "{"); start >= 0 {
		if end := strings.LastIndex(unfenced, "}"); end > start {
			candidates = append(candidates, unfenced[start:end+1])
		}
	}
	if start := strings.Index(unfenced, "["); start >= 0 {
		if end := strings.LastIndex(unfenced, "]"); end > start {
			candidates = append(candidates, unfenced[start:end+1])
		}
	}
	trimmed := strings.TrimSpace(unfenced)
	if trimmed != "" {
		candidates = append(candidates, trimmed)
	}
	return candidates
}

func stripFences(raw string) string {
	var out strings.Builder
	inFence := false
	for _, line := range strings.Split(raw, "\n") {
		if strings.HasPrefix(strings.TrimSpace(line), "```") {
			inFence = !inFence
			continue
		}
		if inFence {
			out.WriteString(line)
			out.WriteString("\n")
		}
	}
	if strings.TrimSpace(out.String()) == "" {
		return raw
	}
	return out.String()
}

// StripUnsupportedSentences removes sentences judged unsupported or uncited.
//
// The authoritative check is always a fresh verification of whatever survives;
// this helper is the local safety net used on the repair path and for logging.
func StripUnsupportedSentences(answer string, report models.VerificationReport) (string, int) {
	flagged := make([]string, 0, len(report.Claims))
	for _, claim := range report.Claims {
		if claim.Verdict.IsSupported() {
			continue
		}
		key := normalizeSentence(claim.Text)
		if key != "" {
			flagged = append(flagged, key)
		}
	}
	if len(flagged) == 0 {
		return answer, 0
	}
	sort.SliceStable(flagged, func(i, j int) bool { return len(flagged[i]) > len(flagged[j]) })

	var kept strings.Builder
	removed := 0
	for _, sentence := range splitSentences(answer) {
		key := normalizeSentence(sentence)
		hit := false
		for _, flaggedKey := range flagged {
			if key != "" && strings.Contains(key, flaggedKey) {
				hit = true
				break
			}
		}
		if hit {
			removed++
			continue
		}
		kept.WriteString(sentence)
	}
	return strings.TrimSpace(kept.String()), removed
}

func splitSentences(answer string) []string {
	sentences := make([]string, 0, 8)
	var current strings.Builder
	for _, r := range answer {
		current.WriteRune(r)
		if r == '.' || r == '!' || r == '?' || r == '\n' {
			sentences = append(sentences, current.String())
			current.Reset()
		}
	}
	if strings.TrimSpace(current.String()) != "" {
		sentences = append(sentences, current.String())
	}
	return sentences
}

func normalizeSentence(text string) string {
	withoutMarkers := removeCitationMarkers(text)
	joined := strings.Join(strings.Fields(withoutMarkers), " ")
	return collapseSpaceBeforePunctuation(joined)
}

// removeCitationMarkers drops inline [cN] markers so a verifier quote without
// the marker still matches the answer sentence.
func removeCitationMarkers(text string) string {
	var out strings.Builder
	for index := 0; index < len(text); {
		if text[index] == '[' && index+2 < len(text) && (text[index+1] == 'c' || text[index+1] == 'C') {
			cursor := index + 2
			for cursor < len(text) && text[cursor] >= '0' && text[cursor] <= '9' {
				cursor++
			}
			if cursor > index+2 && cursor < len(text) && text[cursor] == ']' {
				index = cursor + 1
				continue
			}
		}
		out.WriteByte(text[index])
		index++
	}
	return out.String()
}

func collapseSpaceBeforePunctuation(text string) string {
	var out strings.Builder
	pendingSpace := false
	for _, char := range text {
		if char == ' ' || char == '\t' || char == '\n' {
			pendingSpace = true
			continue
		}
		if pendingSpace && !strings.ContainsRune(".,;:!?)]", char) {
			out.WriteByte(' ')
		}
		pendingSpace = false
		out.WriteRune(char)
	}
	return out.String()
}

func truncate(text string, max int) string {
	if len(text) <= max {
		return text
	}
	return text[:max] + "..."
}
