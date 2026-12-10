package store

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/minio/minio-go/v7"
	"github.com/minio/minio-go/v7/pkg/credentials"

	"github.com/BABTICH/kaio-prism/prism_go/internal/config"
	"github.com/BABTICH/kaio-prism/prism_go/internal/models"
)

// BlobStore stores the original uploaded bytes.
type BlobStore interface {
	Put(ctx context.Context, key string, data []byte, contentType string) error
	Get(ctx context.Context, key string) ([]byte, error)
	Delete(ctx context.Context, key string) error
}

// LocalBlobStore writes objects under a configurable root directory.
type LocalBlobStore struct {
	root string
}

// NewLocalBlobStore creates the root directory and returns a local store.
func NewLocalBlobStore(root string) (*LocalBlobStore, error) {
	if strings.TrimSpace(root) == "" {
		root = config.DefaultStorageRoot
	}
	absolute, err := filepath.Abs(root)
	if err != nil {
		return nil, models.Internal("blob: resolve storage root", err)
	}
	if err := os.MkdirAll(absolute, 0o755); err != nil {
		return nil, models.Internal("blob: create storage root", err)
	}
	return &LocalBlobStore{root: absolute}, nil
}

func (l *LocalBlobStore) path(key string) (string, error) {
	cleaned := filepath.Clean(filepath.FromSlash(strings.TrimLeft(key, "/")))
	if cleaned == "." || strings.HasPrefix(cleaned, "..") || filepath.IsAbs(cleaned) {
		return "", models.BadRequest("blob: invalid object key " + key)
	}
	path := filepath.Join(l.root, cleaned)
	if !strings.HasPrefix(path, l.root+string(os.PathSeparator)) && path != l.root {
		return "", models.BadRequest("blob: object key escapes storage root")
	}
	return path, nil
}

// Put implements BlobStore.
func (l *LocalBlobStore) Put(_ context.Context, key string, data []byte, _ string) error {
	path, err := l.path(key)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return models.Internal("blob: create object directory", err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return models.Internal("blob: write object", err)
	}
	return nil
}

// Get implements BlobStore.
func (l *LocalBlobStore) Get(_ context.Context, key string) ([]byte, error) {
	path, err := l.path(key)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, models.NotFound("blob " + key + " not found")
		}
		return nil, models.Internal("blob: read object", err)
	}
	return data, nil
}

// Delete implements BlobStore.
func (l *LocalBlobStore) Delete(_ context.Context, key string) error {
	path, err := l.path(key)
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return models.Internal("blob: delete object", err)
	}
	return nil
}

// S3BlobStore stores objects in an S3-compatible bucket (Cloudflare R2).
type S3BlobStore struct {
	client *minio.Client
	bucket string
}

// NewS3BlobStore builds a Cloudflare R2 client from configuration.
func NewS3BlobStore(cfg config.Config) (*S3BlobStore, error) {
	if !cfg.R2Configured() {
		return nil, models.BadRequest("R2 is not fully configured")
	}
	endpoint := cfg.R2AccountID + ".r2.cloudflarestorage.com"
	client, err := minio.New(endpoint, &minio.Options{
		Creds:  credentials.NewStaticV4(cfg.R2AccessKeyID, cfg.R2SecretAccessKey, ""),
		Secure: true,
		Region: "auto",
	})
	if err != nil {
		return nil, models.Internal("blob: build R2 client", err)
	}
	return &S3BlobStore{client: client, bucket: cfg.R2BucketName}, nil
}

// Put implements BlobStore.
func (s *S3BlobStore) Put(ctx context.Context, key string, data []byte, contentType string) error {
	if contentType == "" {
		contentType = "application/octet-stream"
	}
	_, err := s.client.PutObject(ctx, s.bucket, key, bytes.NewReader(data), int64(len(data)), minio.PutObjectOptions{ContentType: contentType})
	if err != nil {
		return models.Internal("blob: put R2 object", err)
	}
	return nil
}

// Get implements BlobStore.
func (s *S3BlobStore) Get(ctx context.Context, key string) ([]byte, error) {
	object, err := s.client.GetObject(ctx, s.bucket, key, minio.GetObjectOptions{})
	if err != nil {
		return nil, models.Internal("blob: get R2 object", err)
	}
	defer object.Close()
	data, err := io.ReadAll(object)
	if err != nil {
		return nil, models.Internal("blob: read R2 object", err)
	}
	return data, nil
}

// Delete implements BlobStore.
func (s *S3BlobStore) Delete(ctx context.Context, key string) error {
	if err := s.client.RemoveObject(ctx, s.bucket, key, minio.RemoveObjectOptions{}); err != nil {
		return models.Internal("blob: delete R2 object", err)
	}
	return nil
}

// NewBlobStore selects R2 when configured and a local directory otherwise.
func NewBlobStore(cfg config.Config) (BlobStore, error) {
	if cfg.R2Configured() {
		return NewS3BlobStore(cfg)
	}
	return NewLocalBlobStore(cfg.StorageRoot)
}
