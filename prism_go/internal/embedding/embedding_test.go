package embedding

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
)

func TestFormatQueryTextAndPgVector(t *testing.T) {
	if got := FormatQueryText("retrieve medical passages", "anatomie"); got != "Instruct: retrieve medical passages\nQuery: anatomie" {
		t.Fatalf("unexpected query formatting %q", got)
	}
	if got := FormatQueryText("   ", "anatomie"); got != "anatomie" {
		t.Fatalf("blank instruction must not wrap the query, got %q", got)
	}
	if got := FormatPgVector([]float32{0.5, -1, 2.25}); got != "[0.5,-1,2.25]" {
		t.Fatalf("unexpected pgvector literal %q", got)
	}
}

func TestHashEmbedderIsDeterministic(t *testing.T) {
	embedder := NewHashEmbedder(64, "")
	first, err := embedder.EmbedDocuments(context.Background(), []string{"ventricule gauche"})
	if err != nil {
		t.Fatal(err)
	}
	second, _ := embedder.EmbedDocuments(context.Background(), []string{"ventricule gauche"})
	if len(first) != 1 || len(first[0]) != 64 {
		t.Fatalf("unexpected shape %d", len(first))
	}
	var norm float64
	for index := range first[0] {
		if first[0][index] != second[0][index] {
			t.Fatal("hash embedder is not deterministic")
		}
		norm += float64(first[0][index]) * float64(first[0][index])
	}
	if math.Abs(math.Sqrt(norm)-1) > 1e-5 {
		t.Fatalf("vector must be normalised, norm=%f", math.Sqrt(norm))
	}
	query, err := embedder.EmbedQuery(context.Background(), "  ")
	if err == nil {
		t.Fatalf("blank query must be rejected, got %v", query)
	}
}

func TestMissingAPIKeyIsTypedInProductionMode(t *testing.T) {
	cfg := config.Config{
		OpenRouterAPIKey: "",
		EmbeddingModel:   "qwen/qwen3-embedding-8b",
		EmbeddingDims:    1024,
		EmbeddingMode:    config.EmbeddingModeAPI,
		OpenRouterAPIURL: "https://openrouter.ai/api/v1",
	}
	if _, err := NewClient(cfg); !errors.Is(err, ErrMissingAPIKey) {
		t.Fatalf("expected ErrMissingAPIKey, got %v", err)
	}
	cfg.EmbeddingMode = config.EmbeddingModeHash
	embedder, err := New(cfg)
	if err != nil {
		t.Fatalf("hash mode must not need a key: %v", err)
	}
	if embedder.Dims() != 1024 {
		t.Fatalf("unexpected dims %d", embedder.Dims())
	}
}

func TestRetryPolicyAndBackoff(t *testing.T) {
	if !IsRetryableStatus(429) || !IsRetryableStatus(503) || IsRetryableStatus(400) || IsRetryableStatus(401) {
		t.Fatal("retry policy must cover 429 and 5xx only")
	}
	if BackoffDelay(0) != 400*time.Millisecond || BackoffDelay(1) != 800*time.Millisecond || BackoffDelay(2) != 1600*time.Millisecond {
		t.Fatal("unexpected backoff progression")
	}
	if BackoffDelay(64) > 12800*time.Millisecond {
		t.Fatal("backoff must saturate")
	}
}
