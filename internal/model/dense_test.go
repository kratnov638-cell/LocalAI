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

func TestTopKSamplerMatchesFullVocabularyReference(t *testing.T) {
	// Reference the previous implementation, which computes every softmax
	// weight before selecting top-k. The optimized path must preserve seeded
	// sampling results and candidate ordering exactly.
	reference := func(logits []float32, topP float64, topK int, rng *rand.Rand) int {
		maxLogit := float32(math.Inf(-1))
		for _, value := range logits {
			if value > maxLogit {
				maxLogit = value
			}
		}
		weights := make([]float64, len(logits))
		for i, value := range logits {
			weights[i] = math.Exp(float64(value - maxLogit))
		}
		candidates := topCandidates(logits, min(topK, len(logits)))
		denominator := 0.0
		for _, candidate := range candidates {
			denominator += weights[candidate.index]
		}
		limit := len(candidates)
		if topP < 1 {
			var cumulative float64
			limit = 0
			for limit < len(candidates) {
				cumulative += weights[candidates[limit].index] / denominator
				limit++
				if cumulative >= topP {
					break
				}
			}
		}
		mass := 0.0
		for i := 0; i < limit; i++ {
			mass += weights[candidates[i].index]
		}
		target := rng.Float64() * mass
		for i := 0; i < limit; i++ {
			target -= weights[candidates[i].index]
			if target <= 0 {
				return candidates[i].index
			}
		}
		return candidates[limit-1].index
	}

	for _, size := range []int{8, 257, 4096} {
		logits := make([]float32, size)
		for i := range logits {
			logits[i] = float32(math.Sin(float64(i)*0.173)*9 + math.Cos(float64(i)*0.031)*2)
		}
		for _, topK := range []int{1, 5, 64, size + 10} {
			for _, topP := range []float64{1, 0.95, 0.5, 0.01} {
				wantRNG := rand.New(rand.NewSource(int64(size*1000 + topK*10 + int(topP*100))))
				gotRNG := rand.New(rand.NewSource(int64(size*1000 + topK*10 + int(topP*100))))
				want := reference(logits, topP, topK, wantRNG)
				got, err := sample(logits, nil, 1, topP, 1, topK, nil, gotRNG)
				if err != nil {
					t.Fatalf("size=%d topK=%d topP=%g: %v", size, topK, topP, err)
				}
				if got != want {
					t.Fatalf("size=%d topK=%d topP=%g: optimized=%d reference=%d", size, topK, topP, got, want)
				}
			}
		}
	}
}

func BenchmarkSampleTopKLargeVocabulary(b *testing.B) {
	logits := make([]float32, 248320)
	for i := range logits {
		logits[i] = float32(math.Sin(float64(i)*0.017)*8 + math.Cos(float64(i)*0.003))
	}
	rng := rand.New(rand.NewSource(17))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := sample(logits, nil, 0.8, 0.95, 1, 40, nil, rng); err != nil {
			b.Fatal(err)
		}
	}
}

func TestGreedySamplerRejectsNonFiniteLogits(t *testing.T) {
	for _, value := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		if _, err := sample([]float32{1, value, 0}, nil, 0, 1, 1, 0, nil, rand.New(rand.NewSource(1))); err == nil {
			t.Fatalf("greedy sampler accepted non-finite logit %v", value)
		}
	}
}

func TestGreedySamplerWithNeutralPenaltyIsReadOnly(t *testing.T) {
	logits := []float32{-2, 4, 4, 1}
	before := append([]float32(nil), logits...)
	got, err := sample(logits, []int{1, 3}, 0, 1, 1, 0, nil, rand.New(rand.NewSource(1)))
	if err != nil {
		t.Fatal(err)
	}
	if got != 1 {
		t.Fatalf("greedy argmax=%d, want first tied maximum at index 1", got)
	}
	for i := range logits {
		if math.Float32bits(logits[i]) != math.Float32bits(before[i]) {
			t.Fatalf("greedy sampler mutated logits[%d]: got %v want %v", i, logits[i], before[i])
		}
	}
}

func TestSamplerTinyTemperatureUnderflowFallsBackToGreedyArgmax(t *testing.T) {
	logits := []float32{-5, 12, 3, -1}
	rng := rand.New(rand.NewSource(42))
	for _, temp := range []float64{1e-45, 1e-40, 1e-38} {
		got, err := sample(logits, nil, temp, 0.95, 1, 0, nil, rng)
		if err != nil {
			t.Fatalf("temp=%g returned error: %v", temp, err)
		}
		if got != 1 {
			t.Fatalf("temp=%g chose token %d, want argmax 1", temp, got)
		}
	}
}

func TestSampleWithScratchZeroAllocs(t *testing.T) {
	logits := make([]float32, 1024)
	for i := range logits {
		logits[i] = float32(math.Sin(float64(i) * 0.13))
	}
	history := []int{1, 5, 9, 5, 12}
	exempt := map[int]bool{9: true}
	var scratch samplerScratch
	rng := rand.New(rand.NewSource(99))
	// Warm up scratch capacity once.
	if _, err := sampleWithScratch(logits, history, 0.8, 0.9, 1.15, 40, exempt, rng, &scratch); err != nil {
		t.Fatal(err)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := sampleWithScratch(logits, history, 0.8, 0.9, 1.15, 40, exempt, rng, &scratch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("sampleWithScratch topK AllocsPerRun=%v, want 0", allocs)
	}
	if _, err := sampleWithScratch(logits, history, 0.8, 0.9, 1.15, 0, exempt, rng, &scratch); err != nil {
		t.Fatal(err)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := sampleWithScratch(logits, history, 0.8, 0.9, 1.15, 0, exempt, rng, &scratch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("sampleWithScratch full-vocab AllocsPerRun=%v, want 0", allocs)
	}
}

func TestRMSInPlaceMatchesAllocatingReference(t *testing.T) {
	x := []float32{0.25, -2, 1.5, 3, -0.125, 0.75}
	w := []float32{1, 0.5, 2, -1, 1.25, 0.75}
	var sum float64
	for _, value := range x {
		sum += float64(value) * float64(value)
	}
	scale := 1 / math.Sqrt(sum/float64(len(x))+1e-5)
	want := make([]float32, len(x))
	for i := range x {
		want[i] = float32(float64(x[i]) * scale * float64(w[i]))
	}
	got := append([]float32(nil), x...)
	if err := rmsInPlace(got, w, 1e-5); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("RMS row %d: in-place=%v reference=%v", i, got[i], want[i])
		}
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
