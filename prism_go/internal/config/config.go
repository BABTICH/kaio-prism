// Package config loads the Kaio Prism configuration from the environment.
//
// Every variable keeps the name used by the original Medosa backend so an
// existing .env file keeps working. A PRISM_ prefixed alias wins when both are
// present, which makes it possible to run the Go port next to the Rust service
// in the same shell.
package config

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

// Embedding modes understood by the pipeline.
const (
	// EmbeddingModeAPI calls an OpenAI-compatible /embeddings endpoint.
	EmbeddingModeAPI = "api"
	// EmbeddingModeHash uses the deterministic local hash embedder. It exists
	// for tests and offline demos and must never be used in production.
	EmbeddingModeHash = "hash"
)

// Defaults that are part of the public contract.
const (
	DefaultEmbeddingDims     = 1024
	DefaultEmbeddingModel    = "qwen/qwen3-embedding-8b"
	DefaultOpenRouterURL     = "https://openrouter.ai/api/v1"
	DefaultPort              = "8080"
	DefaultRerankCandidates  = 28
	DefaultGroundingPassages = 6
	DefaultSnippetChars      = 480
	DefaultSearchLimit       = 5
	DefaultMaxSearchLimit    = 20
	DefaultEmbeddingBatch    = 40
	DefaultRequestTimeout    = 90 * time.Second
	DefaultStorageRoot       = "./data/documents"
)

// Config is the fully resolved process configuration.
type Config struct {
	// Postgres connection string. Empty selects the in-memory store.
	DatabaseURL string

	// OpenRouter-compatible provider.
	OpenRouterAPIKey string
	OpenRouterAPIURL string

	// Embeddings.
	EmbeddingModel            string
	EmbeddingDims             int
	EmbeddingQueryInstruction string
	EmbeddingMode             string
	EmbeddingBatchSize        int

	// Reranking. An empty RerankModel selects the chat judgment path.
	RerankModel    string
	RerankMinScore float64

	// Generation and verification models.
	LLMFlashModel    string
	LLMProModel      string
	LLMVerifierModel string
	FrontendURL      string

	// HTTP server.
	Port           string
	RequestTimeout time.Duration

	// Orchestration policy.
	RerankCandidates  int
	GroundingPassages int
	SnippetChars      int

	// Blob storage. R2 is used only when every credential is present.
	StorageRoot       string
	R2AccountID       string
	R2AccessKeyID     string
	R2SecretAccessKey string
	R2BucketName      string
	R2PublicURL       string
}

// Load reads the configuration from the environment and applies defaults.
func Load() Config {
	cfg := Config{
		DatabaseURL:               get("DATABASE_URL"),
		OpenRouterAPIKey:          get("OPENROUTER_API_KEY"),
		OpenRouterAPIURL:          normalizeBaseURL(getDefault("OPENROUTER_API_URL", DefaultOpenRouterURL)),
		EmbeddingModel:            getDefault("EMBEDDING_MODEL", DefaultEmbeddingModel),
		EmbeddingDims:             getInt("EMBEDDING_DIMS", DefaultEmbeddingDims),
		EmbeddingQueryInstruction: get("EMBEDDING_QUERY_INSTRUCTION"),
		EmbeddingMode:             strings.ToLower(getDefault("EMBEDDING_MODE", EmbeddingModeAPI)),
		EmbeddingBatchSize:        getInt("EMBEDDING_BATCH_SIZE", DefaultEmbeddingBatch),
		RerankModel:               get("RERANK_MODEL"),
		RerankMinScore:            getFloat("RERANK_MIN_SCORE", 0.35),
		LLMFlashModel:             getDefault("LLM_FLASH_MODEL", "deepseek/deepseek-v4.1-flash"),
		LLMProModel:               getDefault("LLM_PRO_MODEL", "anthropic/claude-haiku-4.5"),
		LLMVerifierModel:          getDefault("LLM_VERIFIER_MODEL", "openai/gpt-4.1-mini"),
		FrontendURL:               getDefault("FRONTEND_URL", "http://localhost:5173"),
		Port:                      getDefault("PORT", DefaultPort),
		RequestTimeout:            time.Duration(getInt("REQUEST_TIMEOUT_SECONDS", int(DefaultRequestTimeout.Seconds()))) * time.Second,
		RerankCandidates:          getInt("RERANK_CANDIDATES", DefaultRerankCandidates),
		GroundingPassages:         getInt("GROUNDING_PASSAGES", DefaultGroundingPassages),
		SnippetChars:              getInt("SNIPPET_CHARS", DefaultSnippetChars),
		StorageRoot:               getDefault("STORAGE_ROOT", DefaultStorageRoot),
		R2AccountID:               get("R2_ACCOUNT_ID"),
		R2AccessKeyID:             get("R2_ACCESS_KEY_ID"),
		R2SecretAccessKey:         get("R2_SECRET_ACCESS_KEY"),
		R2BucketName:              get("R2_BUCKET_NAME"),
		R2PublicURL:               strings.TrimRight(get("R2_PUBLIC_URL"), "/"),
	}
	if cfg.EmbeddingDims <= 0 {
		cfg.EmbeddingDims = DefaultEmbeddingDims
	}
	if cfg.EmbeddingBatchSize <= 0 {
		cfg.EmbeddingBatchSize = DefaultEmbeddingBatch
	}
	if cfg.RequestTimeout <= 0 {
		cfg.RequestTimeout = DefaultRequestTimeout
	}
	return cfg
}

// UsesHashEmbedder reports whether the deterministic embedder is selected.
func (c Config) UsesHashEmbedder() bool {
	return c.EmbeddingMode == EmbeddingModeHash
}

// R2Configured reports whether all credentials for R2 are present.
func (c Config) R2Configured() bool {
	return c.R2AccountID != "" && c.R2AccessKeyID != "" && c.R2SecretAccessKey != "" && c.R2BucketName != ""
}

// Endpoint joins a provider path onto the configured API base URL.
func (c Config) Endpoint(path string) string {
	return normalizeBaseURL(c.OpenRouterAPIURL) + "/" + strings.TrimLeft(path, "/")
}

// Redacted returns a copy safe to log. The API key is never included.
func (c Config) Redacted() Config {
	c.OpenRouterAPIKey = redact(c.OpenRouterAPIKey)
	c.R2SecretAccessKey = redact(c.R2SecretAccessKey)
	return c
}

// ValidateProduction rejects configurations that cannot work outside tests.
func (c Config) ValidateProduction() error {
	switch c.EmbeddingMode {
	case EmbeddingModeHash:
		return nil
	case EmbeddingModeAPI:
		if strings.TrimSpace(c.OpenRouterAPIKey) == "" {
			return fmt.Errorf("config: OPENROUTER_API_KEY is required when EMBEDDING_MODE=%s", EmbeddingModeAPI)
		}
		if strings.TrimSpace(c.EmbeddingModel) == "" {
			return fmt.Errorf("config: EMBEDDING_MODEL must not be empty")
		}
		return nil
	default:
		return fmt.Errorf("config: unknown EMBEDDING_MODE %q (want %q or %q)", c.EmbeddingMode, EmbeddingModeAPI, EmbeddingModeHash)
	}
}

func normalizeBaseURL(value string) string {
	return strings.TrimRight(strings.TrimSpace(value), "/")
}

func redact(value string) string {
	if value == "" {
		return ""
	}
	if len(value) <= 6 {
		return "***"
	}
	return value[:3] + "..." + value[len(value)-3:]
}

// get resolves an environment variable, preferring the PRISM_ alias.
func get(name string) string {
	if value, ok := os.LookupEnv("PRISM_" + name); ok {
		return value
	}
	return os.Getenv(name)
}

func getDefault(name, fallback string) string {
	if value := get(name); strings.TrimSpace(value) != "" {
		return value
	}
	return fallback
}

func getInt(name string, fallback int) int {
	value := strings.TrimSpace(get(name))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return fallback
	}
	return parsed
}

func getFloat(name string, fallback float64) float64 {
	value := strings.TrimSpace(get(name))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fallback
	}
	return parsed
}
