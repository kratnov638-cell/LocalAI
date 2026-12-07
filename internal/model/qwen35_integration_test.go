package model

import (
	"math"
	"os"
	"strconv"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

func cloneQwenRows(rows [][]float32) [][]float32 {
	out := make([][]float32, len(rows))
	for i := range rows {
		out[i] = append([]float32(nil), rows[i]...)
	}
	return out
}

func assertQwenRowsEqual(t *testing.T, name string, got, want [][]float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s row count changed: got=%d want=%d", name, len(got), len(want))
	}
	for i := range want {
		if len(got[i]) != len(want[i]) {
			t.Fatalf("%s row %d width changed: got=%d want=%d", name, i, len(got[i]), len(want[i]))
		}
		for j := range want[i] {
			if math.Float32bits(got[i][j]) != math.Float32bits(want[i][j]) {
				t.Fatalf("%s row=%d col=%d changed after another scratch slot was used", name, i, j)
			}
		}
	}
}

// Set LOCALAI_TEST_QWEN_GGUF to a real Qwen3.5 GGUF to exercise the complete
// batched prefill path against tokenwise decode, including reusable MatMul scratch.
func TestQwen35RealPrefillMatchesTokenwise(t *testing.T) {
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF is not set")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 2 {
		t.Fatalf("integration prompt produced only %d tokens", len(ids))
	}
	if limit, err := strconv.Atoi(os.Getenv("LOCALAI_TEST_QWEN_TOKENS")); err == nil && limit > 0 && limit < len(ids) {
		ids = ids[:limit]
	}
	// Keep the complete prompt: four or more positions exercise the batched
	// MatMulInto path as well as the token-serial recurrent state updates.
	maxSeq := max(16, len(ids))
	sequential, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	// Use the original serial recurrent-head loop as the reference for the
	// batched prefill parity check below.
	sequential.ssmWorkers = 1
	var sequentialLogits []float32
	for position, id := range ids {
		sequentialLogits, err = sequential.Forward(id, position)
		if err != nil {
			t.Fatalf("tokenwise forward at position %d: %v", position, err)
		}
	}
	batched, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	batchedLogits, err := batched.ForwardSequence(ids)
	if err != nil {
		t.Fatal(err)
	}
	if len(sequentialLogits) != len(batchedLogits) {
		t.Fatalf("logit lengths differ: sequential=%d batched=%d", len(sequentialLogits), len(batchedLogits))
	}
	maxError := float64(0)
	sequentialArgmax, batchedArgmax := 0, 0
	for i := range sequentialLogits {
		if sequentialLogits[i] > sequentialLogits[sequentialArgmax] {
			sequentialArgmax = i
		}
		if batchedLogits[i] > batchedLogits[batchedArgmax] {
			batchedArgmax = i
		}
		if delta := math.Abs(float64(sequentialLogits[i] - batchedLogits[i])); delta > maxError {
			maxError = delta
		}
	}
	if sequentialArgmax != batchedArgmax || maxError > 1e-4 {
		t.Fatalf("Qwen3.5 prefill parity failed: max_abs_logit_error=%g sequential_argmax=%d batched_argmax=%d", maxError, sequentialArgmax, batchedArgmax)
	}
	for layer := range sequential.recurrent {
		assertFloat32BitsEqual(t, "prefill recurrent state", sequential.recurrent[layer], batched.recurrent[layer])
		assertFloat32BitsEqual(t, "prefill convolution state", sequential.convState[layer], batched.convState[layer])
	}
	t.Logf("Qwen3.5 real prefill parity: tokens=%d vocab=%d max_abs_logit_error=%g argmax=%d", len(ids), len(batchedLogits), maxError, batchedArgmax)
}

func TestQwen35RealMatMulIntoMatchesMatMul(t *testing.T) {
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF is not set")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(ids) < 4 {
		t.Fatalf("integration prompt produced only %d tokens", len(ids))
	}
	m, err := NewQwen35(g, max(16, len(ids)))
	if err != nil {
		t.Fatal(err)
	}
	vectors := make([][]float32, len(ids))
	for i, id := range ids {
		vectors[i], err = m.row("token_embd.weight", id)
		if err != nil {
			t.Fatalf("embedding row %d: %v", id, err)
		}
	}
	for _, name := range []string{"blk.0.attn_qkv.weight", "blk.0.ffn_gate.weight", "blk.3.attn_q.weight"} {
		tensor, ok := g.Tensors[name]
		if !ok || len(tensor.Shape) != 2 {
			t.Fatalf("required integration tensor %s is missing or not a matrix", name)
		}
		legacy, err := g.MatMul(name, vectors, 0)
		if err != nil {
			t.Fatalf("legacy MatMul %s: %v", name, err)
		}
		rows, cols := int(tensor.Shape[0]), int(tensor.Shape[1])
		inputScratch := make([]float32, len(vectors)*cols)
		nativeScratch := make([]float32, len(vectors)*rows)
		dst := make([]float32, len(vectors)*rows)
		if err := g.MatMulInto(name, vectors, 0, inputScratch, nativeScratch, dst); err != nil {
			t.Fatalf("MatMulInto %s: %v", name, err)
		}
		for token := range vectors {
			for row := 0; row < rows; row++ {
				want := legacy[token][row]
				got := dst[token*rows+row]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%s token=%d row=%d MatMulInto=%g MatMul=%g", name, token, row, got, want)
				}
			}
		}
	}
}

func TestQwen35RealBatchScratchSlotsDoNotClobberLiveProjections(t *testing.T) {
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF is not set")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	m, err := NewQwen35(g, max(16, len(ids)))
	if err != nil {
		t.Fatal(err)
	}
	vectors := make([][]float32, len(ids))
	for i, id := range ids {
		vectors[i], err = m.row("token_embd.weight", id)
		if err != nil {
			t.Fatalf("embedding row %d: %v", id, err)
		}
	}
	scratch := &qwen35SequenceScratch{}
	compare := func(name string, slot int, input [][]float32) [][]float32 {
		t.Helper()
		inputSnapshot := cloneQwenRows(input)
		got, err := m.matBatch(name, input, scratch, slot)
		if err != nil {
			t.Fatalf("scratch matBatch %s: %v", name, err)
		}
		if len(got) != len(input) {
			t.Fatalf("%s batch row count got=%d want=%d", name, len(got), len(input))
		}
		for token := range inputSnapshot {
			// End-to-end prefill must also agree with the tokenwise MatVec path;
			// comparing two batched APIs alone cannot detect GEMM-specific drift.
			rowWise, err := g.MatVec(name, inputSnapshot[token], 0)
			if err != nil {
				t.Fatalf("MatVec reference %s token=%d: %v", name, token, err)
			}
			for row := range rowWise {
				if delta := math.Abs(float64(got[token][row] - rowWise[row])); delta > 1e-4 {
					t.Fatalf("%s token=%d row=%d batched-vs-MatVec abs error=%g batched=%g matvec=%g", name, token, row, delta, got[token][row], rowWise[row])
				}
			}
		}
		return got
	}
	qkv := compare("blk.0.attn_qkv.weight", 0, vectors)
	qkvSnapshot := cloneQwenRows(qkv)
	z := compare("blk.0.attn_gate.weight", 1, vectors)
	zSnapshot := cloneQwenRows(z)
	beta := compare("blk.0.ssm_beta.weight", 2, vectors)
	betaSnapshot := cloneQwenRows(beta)
	alpha := compare("blk.0.ssm_alpha.weight", 3, vectors)
	alphaSnapshot := cloneQwenRows(alpha)
	// Writes to other slots must not invalidate any still-live projection.
	assertQwenRowsEqual(t, "qkv", qkv, qkvSnapshot)
	assertQwenRowsEqual(t, "z", z, zSnapshot)
	assertQwenRowsEqual(t, "beta", beta, betaSnapshot)
	assertQwenRowsEqual(t, "alpha", alpha, alphaSnapshot)
	q := compare("blk.3.attn_q.weight", 0, vectors)
	qSnapshot := cloneQwenRows(q)
	k := compare("blk.3.attn_k.weight", 1, vectors)
	kSnapshot := cloneQwenRows(k)
	v := compare("blk.3.attn_v.weight", 2, vectors)
	vSnapshot := cloneQwenRows(v)
	assertQwenRowsEqual(t, "q", q, qSnapshot)
	assertQwenRowsEqual(t, "k", k, kSnapshot)
	assertQwenRowsEqual(t, "v", v, vSnapshot)
	gate := compare("blk.0.ffn_gate.weight", 0, vectors)
	up := compare("blk.0.ffn_up.weight", 1, vectors)
	upSnapshot := cloneQwenRows(up)
	for token := range gate {
		for i := range gate[token] {
			gate[token][i] = silu32(gate[token][i]) * up[token][i]
		}
	}
	_ = compare("blk.0.ffn_down.weight", 0, gate)
	assertQwenRowsEqual(t, "ffn_up", up, upSnapshot)
}
