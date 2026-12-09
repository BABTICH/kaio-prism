package config

import (
	"strings"
	"testing"
)

func TestLoadDefaultsAndPrismAliases(t *testing.T) {
	t.Setenv("EMBEDDING_DIMS", "")
	t.Setenv("PRISM_EMBEDDING_DIMS", "")
	cfg := Load()
	if cfg.EmbeddingDims != 1024 {
		t.Fatalf("default dims = %d, want 1024", cfg.EmbeddingDims)
	}
	if cfg.OpenRouterAPIURL != DefaultOpenRouterURL {
		t.Fatalf("default url = %q", cfg.OpenRouterAPIURL)
	}

	t.Setenv("EMBEDDING_DIMS", "2048")
	t.Setenv("PRISM_EMBEDDING_DIMS", "512")
	cfg = Load()
	if cfg.EmbeddingDims != 512 {
		t.Fatalf("PRISM_ alias must win, got %d", cfg.EmbeddingDims)
	}

	t.Setenv("EMBEDDING_MODEL", "")
	t.Setenv("PRISM_EMBEDDING_MODEL", "custom/model")
	if cfg := Load(); cfg.EmbeddingModel != "custom/model" {
		t.Fatalf("prefixed model alias not honoured: %q", cfg.EmbeddingModel)
	}
}

func TestEndpointAndValidation(t *testing.T) {
	cfg := Config{OpenRouterAPIURL: "https://openrouter.ai/api/v1/", OpenRouterAPIKey: "", EmbeddingMode: EmbeddingModeAPI, EmbeddingModel: "m"}
	if got := cfg.Endpoint("embeddings"); got != "https://openrouter.ai/api/v1/embeddings" {
		t.Fatalf("unexpected endpoint %q", got)
	}
	if err := cfg.ValidateProduction(); err == nil || !strings.Contains(err.Error(), "OPENROUTER_API_KEY") {
		t.Fatalf("missing key must be a configuration error, got %v", err)
	}
	cfg.EmbeddingMode = EmbeddingModeHash
	if err := cfg.ValidateProduction(); err != nil {
		t.Fatalf("hash mode must be valid offline: %v", err)
	}
	if cfg.UsesHashEmbedder() != true {
		t.Fatal("UsesHashEmbedder must report hash mode")
	}
}
