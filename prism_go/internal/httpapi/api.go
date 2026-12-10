// Package httpapi exposes the RAG pipeline over net/http.
//
// The routes and wire shapes are the exact v2 contract:
//
//	POST /api/v1/rag/documents/ingest
//	GET  /api/v1/rag/documents
//	GET  /api/v1/rag/documents/{id}
//	GET  /api/v1/rag/documents/{id}/status
//	POST /api/v1/rag/documents/{id}/reindex
//	POST /api/v1/rag/search
package httpapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
	"github.com/BABTICH/kaio-prism/prism_go/internal/service"
)

// MaxBodyBytes bounds every request body.
const MaxBodyBytes = 64 << 20

type server struct {
	service *service.Service
}

// NewServer returns the HTTP handler for a service.
func NewServer(pipeline *service.Service) http.Handler {
	api := &server{service: pipeline}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/v1/rag/documents/ingest", api.ingest)
	mux.HandleFunc("GET /api/v1/rag/documents", api.listDocuments)
	mux.HandleFunc("GET /api/v1/rag/documents/{id}", api.getDocument)
	mux.HandleFunc("GET /api/v1/rag/documents/{id}/status", api.documentStatus)
	mux.HandleFunc("POST /api/v1/rag/documents/{id}/reindex", api.reindex)
	mux.HandleFunc("POST /api/v1/rag/search", api.search)
	mux.HandleFunc("GET /health", api.health)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, http.StatusNotFound, "route not found")
	})
	return mux
}

func (s *server) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *server) search(w http.ResponseWriter, r *http.Request) {
	var request models.SearchRequest
	if err := decodeJSON(r, &request); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	if strings.TrimSpace(request.Query) == "" {
		writeError(w, http.StatusBadRequest, "query must not be empty")
		return
	}
	response, err := s.service.Search(r.Context(), request)
	if err != nil {
		writeAppError(w, err)
		return
	}
	if response.Sources == nil {
		response.Sources = []models.SourceRef{}
	}
	writeJSON(w, http.StatusOK, response)
}

func (s *server) ingest(w http.ResponseWriter, r *http.Request) {
	options, err := parseIngest(r)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	document, err := s.service.Ingest(r.Context(), options)
	if err != nil {
		writeAppError(w, err)
		return
	}
	writeJSON(w, http.StatusCreated, models.IngestResponse{
		DocumentID: document.ID,
		Status:     document.Status,
		Message:    fmt.Sprintf("ingested %d chunks", document.ChunkCount),
	})
}

func parseIngest(r *http.Request) (service.IngestOptions, error) {
	contentType := r.Header.Get("Content-Type")
	if strings.HasPrefix(contentType, "multipart/form-data") {
		if err := r.ParseMultipartForm(MaxBodyBytes); err != nil {
			return service.IngestOptions{}, errors.New("invalid multipart body: " + err.Error())
		}
		file, header, err := r.FormFile("file")
		if err != nil {
			return service.IngestOptions{}, errors.New("multipart field \"file\" is required")
		}
		defer file.Close()
		content, err := io.ReadAll(io.LimitReader(file, MaxBodyBytes))
		if err != nil {
			return service.IngestOptions{}, errors.New("could not read uploaded file: " + err.Error())
		}
		filename := r.FormValue("filename")
		if filename == "" {
			filename = header.Filename
		}
		return service.IngestOptions{
			Title:       r.FormValue("title"),
			Filename:    filename,
			Content:     content,
			ModuleID:    r.FormValue("module_id"),
			RagModuleID: r.FormValue("rag_module_id"),
			SemesterID:  r.FormValue("semester_id"),
		}, nil
	}

	var request models.IngestRequest
	if err := decodeJSON(r, &request); err != nil {
		return service.IngestOptions{}, errors.New("invalid JSON body: " + err.Error())
	}
	return service.IngestOptions{
		Title:       request.Title,
		Filename:    request.Filename,
		Content:     []byte(request.Content),
		ModuleID:    request.ModuleID,
		RagModuleID: request.RagModuleID,
		SemesterID:  request.SemesterID,
	}, nil
}

func (s *server) listDocuments(w http.ResponseWriter, r *http.Request) {
	documents, err := s.service.ListDocuments(r.Context())
	if err != nil {
		writeAppError(w, err)
		return
	}
	if documents == nil {
		documents = []models.Document{}
	}
	writeJSON(w, http.StatusOK, documents)
}

func (s *server) getDocument(w http.ResponseWriter, r *http.Request) {
	document, err := s.service.GetDocument(r.Context(), r.PathValue("id"))
	if err != nil {
		writeAppError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, document)
}

func (s *server) documentStatus(w http.ResponseWriter, r *http.Request) {
	status, err := s.service.DocumentStatus(r.Context(), r.PathValue("id"))
	if err != nil {
		writeAppError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, status)
}

func (s *server) reindex(w http.ResponseWriter, r *http.Request) {
	document, err := s.service.Reindex(r.Context(), r.PathValue("id"))
	if err != nil {
		writeAppError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, models.IngestResponse{
		DocumentID: document.ID,
		Status:     document.Status,
		Message:    fmt.Sprintf("reindexed %d chunks", document.ChunkCount),
	})
}

func decodeJSON(r *http.Request, target any) error {
	if r.Body == nil {
		return errors.New("body is empty")
	}
	defer r.Body.Close()
	decoder := json.NewDecoder(io.LimitReader(r.Body, MaxBodyBytes))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		if errors.Is(err, io.EOF) {
			return errors.New("body is empty")
		}
		return err
	}
	return nil
}

func writeAppError(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	switch models.KindOf(err) {
	case models.KindBadRequest:
		status = http.StatusBadRequest
	case models.KindNotFound:
		status = http.StatusNotFound
	case models.KindUnsupported:
		status = http.StatusBadRequest
	case models.KindUnauthorized:
		status = http.StatusUnauthorized
	case models.KindUnavailable:
		status = http.StatusServiceUnavailable
	}
	writeError(w, status, err.Error())
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, map[string]string{"error": message})
}

func writeJSON(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(body)
}
