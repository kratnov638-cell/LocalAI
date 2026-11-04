package model

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

type testTensor struct {
	name   string
	shape  []uint64
	values []float32
}

func TestSamplerTopKTopPAndPenaltyExempt(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	got, err := sample([]float32{0, 1, 2, 100}, nil, 1, .95, 1, 1, nil, rng)
	if err != nil || got != 3 {
		t.Fatalf("top-k sample=%d err=%v", got, err)
	}
	got, err = sample([]float32{10, 0, -10}, nil, 1, .5, 1, 0, nil, rng)
	if err != nil || got != 0 {
		t.Fatalf("top-p sample=%d err=%v", got, err)
	}
	got, err = sample([]float32{1, 5}, []int{1}, 0, 1, 4, 0, map[int]bool{1: true}, rng)
	if err != nil || got != 1 {
		t.Fatalf("stop-token exemption sample=%d err=%v", got, err)
	}
}

func writeString(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}
func makeDenseFixture(t *testing.T) string {
	t.Helper()
	dim := 4
	eye := func(n int) []float32 {
		v := make([]float32, n*n)
		for i := 0; i < n; i++ {
			v[i*n+i] = 1
		}
		return v
	}
	ones := []float32{1, 1, 1, 1}
	tensors := []testTensor{
		{"token_embd.weight", []uint64{6, 4}, []float32{.1, .2, .3, .4, .4, .3, .2, .1, .2, .1, .4, .3, .3, .4, .1, .2, .5, .1, .2, .3, .2, .4, .3, .1}},
		{"blk.0.attn_norm.weight", []uint64{4}, ones},
		{"blk.0.attn_q.weight", []uint64{4, 4}, eye(dim)},
		{"blk.0.attn_k.weight", []uint64{2, 4}, []float32{1, 0, 0, 0, 0, 0, 1, 0}},
		{"blk.0.attn_v.weight", []uint64{2, 4}, []float32{0, 1, 0, 0, 0, 0, 0, 1}},
		{"blk.0.attn_output.weight", []uint64{4, 4}, eye(dim)},
		{"blk.0.ffn_norm.weight", []uint64{4}, ones},
		{"blk.0.ffn_gate.weight", []uint64{4, 4}, eye(dim)},
		{"blk.0.ffn_up.weight", []uint64{4, 4}, eye(dim)},
		{"blk.0.ffn_down.weight", []uint64{4, 4}, eye(dim)},
		{"output_norm.weight", []uint64{4}, ones},
		{"output.weight", []uint64{6, 4}, []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1, -1}},
		{"output.bias", []uint64{6}, []float32{0, 0, 20, 0, 0, 0}},
	}
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&b, binary.LittleEndian, uint64(10))
	meta := []struct {
		k   string
		typ uint32
		v   any
	}{
		{"general.alignment", 4, uint32(32)}, {"general.architecture", 8, "llama"}, {"llama.block_count", 4, uint32(1)}, {"llama.attention.head_count", 4, uint32(2)}, {"llama.attention.head_count_kv", 4, uint32(1)}, {"llama.embedding_length", 4, uint32(4)}, {"llama.feed_forward_length", 4, uint32(4)}, {"llama.attention.layer_norm_rms_epsilon", 6, float32(1e-5)}, {"llama.rope.dimension_count", 4, uint32(2)}, {"tokenizer.ggml.tokens", 9, []string{"a", "b", "<eos>", "c", "d", "e"}},
	}
	for _, m := range meta {
		writeString(&b, m.k)
		_ = binary.Write(&b, binary.LittleEndian, m.typ)
		switch v := m.v.(type) {
		case string:
			writeString(&b, v)
		case uint32:
			_ = binary.Write(&b, binary.LittleEndian, v)
		case float32:
			_ = binary.Write(&b, binary.LittleEndian, v)
		case []string:
			_ = binary.Write(&b, binary.LittleEndian, uint32(8))
			_ = binary.Write(&b, binary.LittleEndian, uint64(len(v)))
			for _, s := range v {
				writeString(&b, s)
			}
		}
	}
	data := bytes.Buffer{}
	offsets := make([]uint64, len(tensors))
	for i, ts := range tensors {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		offsets[i] = uint64(data.Len())
		for _, v := range ts.values {
			_ = binary.Write(&data, binary.LittleEndian, v)
		}
	}
	for i, ts := range tensors {
		writeString(&b, ts.name)
		_ = binary.Write(&b, binary.LittleEndian, uint32(len(ts.shape)))
		for j := len(ts.shape) - 1; j >= 0; j-- {
			_ = binary.Write(&b, binary.LittleEndian, ts.shape[j])
		}
		_ = binary.Write(&b, binary.LittleEndian, uint32(0))
		_ = binary.Write(&b, binary.LittleEndian, offsets[i])
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(data.Bytes())
	path := filepath.Join(t.TempDir(), "dense.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDenseForwardAndGreedyEOS(t *testing.T) {
	path := makeDenseFixture(t)
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	m, err := NewDense(g, 16)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := m.Forward(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(logits) != 6 {
		t.Fatalf("logit width=%d", len(logits))
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite logit %v", v)
		}
	}
	tok, err := tokenizer.New(map[string]any{"tokenizer.ggml.tokens": []any{"a", "b", "<eos>", "c", "d", "e"}, "tokenizer.ggml.eos_token_id": uint32(2)})
	if err != nil {
		t.Fatal(err)
	}
	var output string
	if err := m.Generate(context.Background(), []int{1}, tok, func(s string) { output += s }, 0, .95, 1, 0, 8); err != nil {
		t.Fatal(err)
	}
	if output != "" {
		t.Fatalf("expected immediate EOS, got %q", output)
	}
	if m.LastGenerated() != 0 {
		t.Fatalf("generated=%d, want 0", m.LastGenerated())
	}
}

func TestDenseBatchedPrefillMatchesTokenwise(t *testing.T) {
	path := makeDenseFixture(t)
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	m, err := NewDense(g, 16)
	if err != nil {
		t.Fatal(err)
	}
	ids := []int{1, 3, 4, 1}
	batched, err := m.ForwardSequence(ids, context.Background())
	if err != nil {
		t.Fatal(err)
	}
	m.Reset()
	var sequential []float32
	for pos, id := range ids {
		sequential, err = m.Forward(id, pos)
		if err != nil {
			t.Fatal(err)
		}
	}
	if len(batched) != len(sequential) {
		t.Fatalf("logit widths differ: %d vs %d", len(batched), len(sequential))
	}
	for i := range batched {
		if delta := math.Abs(float64(batched[i] - sequential[i])); delta > 1e-5 {
			t.Fatalf("logit %d differs: batched=%g sequential=%g delta=%g", i, batched[i], sequential[i], delta)
		}
	}
}
