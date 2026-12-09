package models

import (
	"errors"
	"fmt"
)

// ErrorKind classifies an application error so transports can map it to a
// status code without inspecting message text.
type ErrorKind int

// The supported error kinds.
const (
	KindInternal ErrorKind = iota
	KindBadRequest
	KindNotFound
	KindUnsupported
	KindUnauthorized
	KindUnavailable
)

// AppError is the typed error used across the pipeline.
type AppError struct {
	Kind    ErrorKind
	Message string
	Err     error
}

// Error implements the error interface.
func (e *AppError) Error() string {
	if e.Err != nil {
		return e.Message + ": " + e.Err.Error()
	}
	return e.Message
}

// Unwrap exposes the wrapped cause.
func (e *AppError) Unwrap() error { return e.Err }

// NewError builds a typed error.
func NewError(kind ErrorKind, message string, cause error) *AppError {
	return &AppError{Kind: kind, Message: message, Err: cause}
}

// BadRequest reports malformed or invalid input.
func BadRequest(message string) *AppError {
	return NewError(KindBadRequest, message, nil)
}

// BadRequestf reports malformed input with formatting.
func BadRequestf(format string, args ...any) *AppError {
	return NewError(KindBadRequest, fmt.Sprintf(format, args...), nil)
}

// NotFound reports a missing document or resource.
func NotFound(message string) *AppError {
	return NewError(KindNotFound, message, nil)
}

// Unsupported reports an unsupported format or feature.
func Unsupported(message string) *AppError {
	return NewError(KindUnsupported, message, nil)
}

// Internal reports a pipeline failure.
func Internal(message string, cause error) *AppError {
	return NewError(KindInternal, message, cause)
}

// Internalf reports an internal failure with formatting.
func Internalf(format string, args ...any) *AppError {
	return NewError(KindInternal, fmt.Sprintf(format, args...), nil)
}

// Unavailable reports a dependency that could not serve the request.
func Unavailable(message string, cause error) *AppError {
	return NewError(KindUnavailable, message, cause)
}

// KindOf extracts the kind from an error, defaulting to internal.
func KindOf(err error) ErrorKind {
	var app *AppError
	if errors.As(err, &app) {
		return app.Kind
	}
	return KindInternal
}

// IsKind reports whether err has the given kind.
func IsKind(err error, kind ErrorKind) bool {
	return KindOf(err) == kind
}
