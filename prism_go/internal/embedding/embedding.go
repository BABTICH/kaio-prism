// Package embedding provides the production OpenAI-compatible embedding client
// and a deterministic local hash embedder for tests and offline runs.
package embedding

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"net/http"
	"sort"
	"strings"
	"time"
	"unicode"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

// Retry policy.
const (
	// Attempts is the total number of tries, first one included.
	Attempts = 3
	// RetryBase is the first backoff delay; it doubles on every retry.
	RetryBase = 400 * time.Millisecond
	// Timeout bounds a single request.
	Timeout = 30 * time.Second
)

// ErrMissingAPIKey is returned when production mode has no provider key.
var ErrMissingAPIKey = errors.New("embedding: OPENROUTER_API_KEY is missing")

// ErrEmptyModel is returned when no embedding model is configured.
var ErrEmptyModel = errors.New("embedding: EMBEDDING_MODEL is empty")

// Embedder is the interface every pipeline stage uses.
type Embedder interface {
	// EmbedDocuments embeds document-side text verbatim.
	EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error)
	// EmbedQuery embeds a query with the optional instruction prefix.
	EmbedQuery(ctx context.Context, query string) ([]float32, error)
	// Dims is the vector width.
	Dims() int
}

// FormatQueryText renders the query side of the document/query asymmetry.
//
// Instruction-aware models expect "Instruct: <task>\nQuery: <query>" for
// queries; an empty instruction disables the wrapper entirely.
func FormatQueryText(instruction, query string) string {
	instruction = strings.TrimSpace(instruction)
	if instruction == "" {
		return query
	}
	return "Instruct: " + instruction + "\nQuery: " + query
}

// FormatPgVector renders a float slice as a pgvector literal: [0.1,-0.2,...].
func FormatPgVector(vector []float32) string {
	var builder strings.Builder
	builder.Grow(len(vector)*10 + 2)
	builder.WriteByte('[')
	for index, value := range vector {
		if index > 0 {
			builder.WriteByte(',')
		}
		builder.WriteString(strconvFormat(value))
	}
	builder.WriteByte(']')
	return builder.String()
}

func strconvFormat(value float32) string {
	// %v on float32 gives the shortest representation that round-trips, which
	// is what Postgres needs and what the Rust formatter emits.
	return fmt.Sprintf("%v", value)
}

// IsRetryableStatus reports whether an HTTP status is worth retrying.
func IsRetryableStatus(status int) bool {
	return status == http.StatusTooManyRequests || (status >= 500 && status <= 599)
}

// BackoffDelay returns the delay before attempt (0-based): 400ms, 800ms, ...
func BackoffDelay(attempt int) time.Duration {
	if attempt < 0 {
		attempt = 0
	}
	if attempt > 5 {
		attempt = 5
	}
	return RetryBase * time.Duration(1<<uint(attempt))
}

// Client is an OpenAI-compatible /embeddings client.
type Client struct {
	http        *http.Client
	endpoint    string
	apiKey      string
	model       string
	dims        int
	instruction string
}

// NewClient builds the production embedder. A missing key or model is a typed
// configuration error, not a deferred request failure.
func NewClient(cfg config.Config) (*Client, error) {
	if strings.TrimSpace(cfg.OpenRouterAPIKey) == "" {
		return nil, fmt.Errorf("%w: set OPENROUTER_API_KEY or EMBEDDING_MODE=%s", ErrMissingAPIKey, config.EmbeddingModeHash)
	}
	if strings.TrimSpace(cfg.EmbeddingModel) == "" {
		return nil, ErrEmptyModel
	}
	dims := cfg.EmbeddingDims
	if dims <= 0 {
		dims = config.DefaultEmbeddingDims
	}
	return &Client{
		http:        &http.Client{Timeout: Timeout},
		endpoint:    cfg.Endpoint("embeddings"),
		apiKey:      cfg.OpenRouterAPIKey,
		model:       strings.TrimSpace(cfg.EmbeddingModel),
		dims:        dims,
		instruction: cfg.EmbeddingQueryInstruction,
	}, nil
}

// Dims implements Embedder.
func (c *Client) Dims() int { return c.dims }

type embeddingRequest struct {
	Model      string   `json:"model"`
	Input      []string `json:"input"`
	Dimensions int      `json:"dimensions"`
}

type embeddingItem struct {
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

type embeddingResponse struct {
	Data []embeddingItem `json:"data"`
}

// EmbedDocuments embeds document-side text verbatim, in a single batch.
func (c *Client) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	if strings.TrimSpace(c.apiKey) == "" {
		return nil, ErrMissingAPIKey
	}
	if strings.TrimSpace(c.model) == "" {
		return nil, ErrEmptyModel
	}

	body, err := json.Marshal(embeddingRequest{Model: c.model, Input: texts, Dimensions: c.dims})
	if err != nil {
		return nil, models.Internal("embedding: encode request", err)
	}

	var lastErr error
	for attempt := 0; attempt < Attempts; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, models.Internal("embedding: request cancelled", ctx.Err())
			case <-time.After(BackoffDelay(attempt - 1)):
			}
		}

		request, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(body))
		if err != nil {
			return nil, models.Internal("embedding: build request", err)
		}
		request.Header.Set("Content-Type", "application/json")
		request.Header.Set("Authorization", "Bearer "+c.apiKey)

		response, err := c.http.Do(request)
		if err != nil {
			lastErr = models.Internal("embedding: transport error", err)
			continue
		}
		payload, readErr := io.ReadAll(io.LimitReader(response.Body, 32<<20))
		response.Body.Close()
		if readErr != nil {
			lastErr = models.Internal("embedding: read response", readErr)
			continue
		}
		if response.StatusCode < 200 || response.StatusCode > 299 {
			if IsRetryableStatus(response.StatusCode) {
				lastErr = models.Internalf("embedding: provider returned %d: %s", response.StatusCode, truncate(string(payload), 400))
				continue
			}
			return nil, models.Internalf("embedding: provider returned %d: %s", response.StatusCode, truncate(string(payload), 400))
		}

		var parsed embeddingResponse
		if err := json.Unmarshal(payload, &parsed); err != nil {
			return nil, models.Internal("embedding: parse provider response", err)
		}
		return collectVectors(parsed.Data, len(texts), c.dims, c.model)
	}
	if lastErr == nil {
		lastErr = errors.New("embedding failed after every retry")
	}
	return nil, models.Internal("embedding: all attempts failed", lastErr)
}

// EmbedQuery embeds a single query with the instruction prefix applied.
func (c *Client) EmbedQuery(ctx context.Context, query string) ([]float32, error) {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return nil, models.BadRequest("cannot embed an empty query")
	}
	vectors, err := c.EmbedDocuments(ctx, []string{FormatQueryText(c.instruction, trimmed)})
	if err != nil {
		return nil, err
	}
	if len(vectors) == 0 {
		return nil, models.Internal("embedding: no vector returned for query", nil)
	}
	return vectors[0], nil
}

// collectVectors validates and orders a provider response.
func collectVectors(items []embeddingItem, expected, dims int, model string) ([][]float32, error) {
	sort.SliceStable(items, func(i, j int) bool { return items[i].Index < items[j].Index })
	if len(items) != expected {
		return nil, models.Internalf("embedding: %s returned %d vectors for %d inputs", model, len(items), expected)
	}
	vectors := make([][]float32, 0, len(items))
	for _, item := range items {
		if len(item.Embedding) != dims {
			return nil, models.Internalf("embedding: %s returned %d dims, expected %d (check EMBEDDING_DIMS)", model, len(item.Embedding), dims)
		}
		for _, value := range item.Embedding {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, models.Internalf("embedding: %s returned a non-finite component", model)
			}
		}
		vectors = append(vectors, item.Embedding)
	}
	return vectors, nil
}

// HashEmbedder is a deterministic local embedder. It is intended for tests and
// offline demos, never for production retrieval quality.
type HashEmbedder struct {
	dims        int
	instruction string
}

// NewHashEmbedder builds a deterministic embedder of the given width.
func NewHashEmbedder(dims int, instruction string) *HashEmbedder {
	if dims <= 0 {
		dims = config.DefaultEmbeddingDims
	}
	return &HashEmbedder{dims: dims, instruction: instruction}
}

// Dims implements Embedder.
func (h *HashEmbedder) Dims() int { return h.dims }

// EmbedDocuments implements Embedder.
func (h *HashEmbedder) EmbedDocuments(_ context.Context, texts []string) ([][]float32, error) {
	vectors := make([][]float32, len(texts))
	for index, text := range texts {
		vectors[index] = h.vector(text)
	}
	return vectors, nil
}

// EmbedQuery implements Embedder.
func (h *HashEmbedder) EmbedQuery(_ context.Context, query string) ([]float32, error) {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return nil, models.BadRequest("cannot embed an empty query")
	}
	return h.vector(FormatQueryText(h.instruction, trimmed)), nil
}

func (h *HashEmbedder) vector(text string) []float32 {
	vector := make([]float32, h.dims)
	tokens := Tokenize(text)
	if len(tokens) == 0 {
		tokens = []string{strings.ToLower(strings.TrimSpace(text))}
	}
	for _, token := range tokens {
		if token == "" {
			continue
		}
		index, sign := hashToken(token, h.dims)
		vector[index] += float32(sign)
	}
	normalize(vector)
	return vector
}

func hashToken(token string, dims int) (int, float64) {
	hasher := fnv.New64a()
	_, _ = hasher.Write([]byte(token))
	sum := hasher.Sum64()
	index := int(sum % uint64(dims))
	if (sum>>63)&1 == 0 {
		return index, 1
	}
	return index, -1
}

func normalize(vector []float32) {
	var norm float64
	for _, value := range vector {
		norm += float64(value) * float64(value)
	}
	if norm == 0 {
		return
	}
	norm = math.Sqrt(norm)
	for index := range vector {
		vector[index] = float32(float64(vector[index]) / norm)
	}
}

// Tokenize lowercases and splits text on anything that is not a letter or a
// digit. It is shared by the hash embedder and the in-memory lexical arm.
func Tokenize(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}

// New returns the embedder selected by configuration.
func New(cfg config.Config) (Embedder, error) {
	if cfg.UsesHashEmbedder() {
		return NewHashEmbedder(cfg.EmbeddingDims, cfg.EmbeddingQueryInstruction), nil
	}
	return NewClient(cfg)
}

func truncate(text string, max int) string {
	if len(text) <= max {
		return text
	}
	return text[:max] + "..."
}
