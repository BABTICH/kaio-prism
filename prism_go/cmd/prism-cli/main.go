// Command prism-cli ingests documents and queries the RAG pipeline.
//
// Usage:
//
//	prism-cli ingest <path> --title "Cardiology"
//	prism-cli query "What does the left ventricle do?"
//	prism-cli documents
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/service"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cfg := config.Load()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	pipeline, backing, err := service.FromConfig(ctx, cfg)
	if err != nil {
		fail(err)
	}
	defer backing.Close()

	switch os.Args[1] {
	case "ingest":
		runIngest(ctx, pipeline, os.Args[2:])
	case "query":
		runQuery(ctx, pipeline, os.Args[2:])
	case "documents":
		runDocuments(ctx, pipeline)
	case "help", "-h", "--help":
		usage()
	default:
		fail(fmt.Errorf("unknown command %q", os.Args[1]))
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage:")
	fmt.Fprintln(os.Stderr, "  prism-cli ingest <path> --title <title>")
	fmt.Fprintln(os.Stderr, "  prism-cli query \"<question>\" [--limit 5]")
	fmt.Fprintln(os.Stderr, "  prism-cli documents")
}

func runIngest(ctx context.Context, pipeline *service.Service, args []string) {
	flags := flag.NewFlagSet("ingest", flag.ExitOnError)
	title := flags.String("title", "", "human-readable document title")
	filename := flags.String("filename", "", "override the stored file name")
	moduleID := flags.String("module-id", "", "catalog module id")
	ragModuleID := flags.String("rag-module-id", "", "RAG Studio module id")
	path := firstPositional(args, flags)
	if err := flags.Parse(positionalTail(args)); err != nil {
		fail(err)
	}
	if path == "" {
		fail(fmt.Errorf("ingest requires a path"))
	}
	content, err := os.ReadFile(path)
	if err != nil {
		fail(err)
	}
	storedName := *filename
	if storedName == "" {
		storedName = models.BaseName(path)
	}
	document, err := pipeline.Ingest(ctx, service.IngestOptions{
		Title:       *title,
		Filename:    storedName,
		Content:     content,
		ModuleID:    *moduleID,
		RagModuleID: *ragModuleID,
	})
	if err != nil {
		fail(err)
	}
	printJSON(document)
}

func runQuery(ctx context.Context, pipeline *service.Service, args []string) {
	flags := flag.NewFlagSet("query", flag.ExitOnError)
	limit := flags.Int("limit", service.DefaultLimit, "number of sources (1..20)")
	moduleID := flags.String("module-id", "", "catalog module id")
	ragModuleID := flags.String("rag-module-id", "", "RAG Studio module id")
	documentID := flags.String("document-id", "", "restrict to one document")
	query := firstPositional(args, flags)
	if err := flags.Parse(positionalTail(args)); err != nil {
		fail(err)
	}
	if strings.TrimSpace(query) == "" {
		fail(fmt.Errorf("query requires a question"))
	}
	response, err := pipeline.Search(ctx, models.SearchRequest{
		Query:       query,
		ModuleID:    *moduleID,
		RagModuleID: *ragModuleID,
		DocumentID:  *documentID,
		Limit:       limit,
	})
	if err != nil {
		fail(err)
	}
	printJSON(response)
}

func runDocuments(ctx context.Context, pipeline *service.Service) {
	documents, err := pipeline.ListDocuments(ctx)
	if err != nil {
		fail(err)
	}
	if documents == nil {
		documents = []models.Document{}
	}
	printJSON(documents)
}

// firstPositional returns args[0] when it is not a flag.
func firstPositional(args []string, _ *flag.FlagSet) string {
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		return args[0]
	}
	return ""
}

// positionalTail drops the leading positional argument so the remaining flags
// can be parsed by the standard flag package.
func positionalTail(args []string) []string {
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		return args[1:]
	}
	return args
}

func printJSON(value any) {
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetEscapeHTML(false)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(value); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "error:", err)
	os.Exit(1)
}
