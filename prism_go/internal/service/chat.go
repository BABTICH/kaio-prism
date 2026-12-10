package service

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/grounding"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/verify"
)

// GenerateMaxTokens bounds one grounded answer.
const GenerateMaxTokens = 1500

// NewChatGenerator builds the production grounded generator. It is a plain
// non-streaming chat completion so grounding sees the whole answer before
// verification.
func NewChatGenerator(cfg config.Config) grounding.Generator {
	client := &http.Client{Timeout: cfg.RequestTimeout}
	endpoint := cfg.Endpoint("chat/completions")
	model := strings.TrimSpace(cfg.LLMFlashModel)

	return func(ctx context.Context, systemPrompt, userMessage string) (string, error) {
		if strings.TrimSpace(cfg.OpenRouterAPIKey) == "" {
			return "", models.Internalf("generator: OPENROUTER_API_KEY is missing")
		}
		body := map[string]any{
			"model":       model,
			"stream":      false,
			"temperature": 0.1,
			"max_tokens":  GenerateMaxTokens,
			"messages": []map[string]string{
				{"role": "system", "content": systemPrompt},
				{"role": "user", "content": userMessage},
			},
		}
		encoded, err := json.Marshal(body)
		if err != nil {
			return "", models.Internal("generator: encode request", err)
		}
		request, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(encoded))
		if err != nil {
			return "", models.Internal("generator: build request", err)
		}
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("Authorization", "Bearer "+cfg.OpenRouterAPIKey)
		request.Header.Set("X-Title", "Kaio Prism Generator")
		if cfg.FrontendURL != "" {
			request.Header.Set("HTTP-Referer", cfg.FrontendURL)
		}

		response, err := client.Do(request)
		if err != nil {
			return "", models.Internal("generator: request failed", err)
		}
		defer response.Body.Close()
		payload, err := io.ReadAll(io.LimitReader(response.Body, 32<<20))
		if err != nil {
			return "", models.Internal("generator: read response", err)
		}
		if response.StatusCode < 200 || response.StatusCode > 299 {
			return "", models.Internalf("generator: provider returned %d: %s", response.StatusCode, truncate(string(payload), 400))
		}
		content, ok := verify.ExtractMessageContent(string(payload))
		if !ok {
			return "", models.Internal("generator: response had no assistant content", nil)
		}
		return content, nil
	}
}

func truncate(text string, max int) string {
	if len(text) <= max {
		return text
	}
	return text[:max] + "..."
}
