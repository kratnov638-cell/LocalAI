package main

import (
	"strings"
	"testing"

	"localai/internal/gguf"
)

func TestEmbeddingTensorRejectsMissingTensor(t *testing.T) {
	_, err := embeddingTensor(&gguf.File{Tensors: map[string]gguf.Tensor{}})
	if err == nil || !strings.Contains(err.Error(), "token_embd.weight") {
		t.Fatalf("missing embedding tensor error = %v", err)
	}
}

func TestEmbeddingTensorRejectsInvalidRank(t *testing.T) {
	g := &gguf.File{Tensors: map[string]gguf.Tensor{
		"token_embd.weight": {Shape: []uint64{4096}},
	}}
	if _, err := embeddingTensor(g); err == nil {
		t.Fatal("expected invalid embedding rank to be rejected")
	}
}
