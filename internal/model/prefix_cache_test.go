package model

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

func makeQwen35DiskFixture(t *testing.T) (*gguf.File, *tokenizer.Tokenizer) {
	t.Helper()
	// 8-token vocabulary including "<think>", "</think>", "<|im_end|>".
	tokens := []string{"a", "b", "c", "d", "e", "<think>", "</think>", "<|im_end|>"}
	fill := func(n int, seed float64) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i+1)*seed)*0.25 + math.Cos(float64(i)*0.17)*0.1)
		}
		return out
	}
	ones := func(n int, base float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = base + float32(i)*0.05
		}
		return out
	}
	tensors := []testTensor{
		{"token_embd.weight", []uint64{8, 4}, fill(32, 0.31)},
		{"output_norm.weight", []uint64{4}, ones(4, 1.0)},
		// Prefer non-<|im_end|> tokens for deterministic multi-token decode.
		{"output.weight", []uint64{8, 4}, []float32{
			0.2, -0.1, 0.3, 0.1,
			0.4, 0.5, -0.2, 0.3,
			0.7, 0.2, 0.4, -0.1,
			-0.3, 0.6, 0.5, 0.2,
			0.5, -0.4, 0.6, 0.4,
			-2.0, -2.0, -2.0, -2.0,
			-2.0, -2.0, -2.0, -2.0,
			-3.0, -3.0, -3.0, -3.0,
		}},
		// Layer 0: Gated DeltaNet SSM (keyWidth=2, valueWidth=4, convWidth=8, kernel=2).
		{"blk.0.attn_norm.weight", []uint64{4}, ones(4, 0.9)},
		{"blk.0.post_attention_norm.weight", []uint64{4}, ones(4, 1.1)},
		{"blk.0.attn_qkv.weight", []uint64{8, 4}, fill(32, 0.43)},
		{"blk.0.attn_gate.weight", []uint64{4, 4}, fill(16, 0.53)},
		{"blk.0.ssm_beta.weight", []uint64{2, 4}, fill(8, 0.61)},
		{"blk.0.ssm_alpha.weight", []uint64{2, 4}, fill(8, 0.71)},
		{"blk.0.ssm_conv1d.weight", []uint64{8, 2}, fill(16, 0.29)},
		{"blk.0.ssm_a", []uint64{2}, []float32{-0.35, -0.55}},
		{"blk.0.ssm_dt.bias", []uint64{2}, []float32{0.15, 0.25}},
		{"blk.0.ssm_norm.weight", []uint64{2}, ones(2, 1.0)},
		{"blk.0.ssm_out.weight", []uint64{4, 4}, fill(16, 0.37)},
		{"blk.0.ffn_gate.weight", []uint64{8, 4}, fill(32, 0.19)},
		{"blk.0.ffn_up.weight", []uint64{8, 4}, fill(32, 0.23)},
		{"blk.0.ffn_down.weight", []uint64{4, 8}, fill(32, 0.41)},
		// Layer 1: Full GQA Attention (Heads=2, KVHeads=1, HeadDim=2).
		{"blk.1.attn_norm.weight", []uint64{4}, ones(4, 0.95)},
		{"blk.1.post_attention_norm.weight", []uint64{4}, ones(4, 1.05)},
		{"blk.1.attn_q.weight", []uint64{8, 4}, fill(32, 0.47)},
		{"blk.1.attn_k.weight", []uint64{2, 4}, fill(8, 0.59)},
		{"blk.1.attn_v.weight", []uint64{2, 4}, fill(8, 0.67)},
		{"blk.1.attn_output.weight", []uint64{4, 4}, fill(16, 0.73)},
		{"blk.1.attn_q_norm.weight", []uint64{2}, ones(2, 1.0)},
		{"blk.1.attn_k_norm.weight", []uint64{2}, ones(2, 1.0)},
		{"blk.1.ffn_gate.weight", []uint64{8, 4}, fill(32, 0.79)},
		{"blk.1.ffn_up.weight", []uint64{8, 4}, fill(32, 0.83)},
		{"blk.1.ffn_down.weight", []uint64{4, 8}, fill(32, 0.89)},
	}
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(tensors)))
	meta := []struct {
		k   string
		typ uint32
		v   any
	}{
		{"general.alignment", 4, uint32(32)},
		{"general.architecture", 8, "qwen35"},
		{"qwen35.block_count", 4, uint32(2)},
		{"qwen35.embedding_length", 4, uint32(4)},
		{"qwen35.feed_forward_length", 4, uint32(8)},
		{"qwen35.attention.head_count", 4, uint32(2)},
		{"qwen35.attention.head_count_kv", 4, uint32(1)},
		{"qwen35.attention.key_length", 4, uint32(2)},
		{"qwen35.rope.dimension_count", 4, uint32(2)},
		{"qwen35.rope.freq_base", 6, float32(10_000_000)},
		{"qwen35.attention.layer_norm_rms_epsilon", 6, float32(1e-6)},
		{"qwen35.ssm.conv_kernel", 4, uint32(2)},
		{"qwen35.ssm.group_count", 4, uint32(1)},
		{"qwen35.ssm.state_size", 4, uint32(2)},
		{"qwen35.ssm.inner_size", 4, uint32(4)},
		{"qwen35.full_attention_interval", 4, uint32(2)},
		{"tokenizer.ggml.tokens", 9, tokens},
		{"tokenizer.ggml.eos_token_id", 4, uint32(7)},
	}
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(meta)))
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
	var data bytes.Buffer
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
	path := filepath.Join(t.TempDir(), "qwen35_prefix.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = g.Close() })
	tok, err := tokenizer.New(g.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	return g, tok
}

func TestDenseMultiTurnPrefixCacheMatchesColdPrefillBitwise(t *testing.T) {
	path := makeDenseFixture(t)
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	// Make token 5 the stop token so tokens 0..4 generate multi-token turns.
	tok, err := tokenizer.New(map[string]any{
		"tokenizer.ggml.tokens":       []any{"a", "b", "c", "d", "e", "<eos>"},
		"tokenizer.ggml.eos_token_id": uint32(5),
	})
	if err != nil {
		t.Fatal(err)
	}
	cached, err := NewDense(g, 32)
	if err != nil {
		t.Fatal(err)
	}
	cold, err := NewDense(g, 32)
	if err != nil {
		t.Fatal(err)
	}

	turns := [][]int{
		{0, 1, 3, 4},
		{0, 1, 3, 4, 2, 2, 1, 0, 3},
		{0, 1, 3, 4, 2, 2, 1, 0, 3, 2, 2, 4, 1, 3, 0},
	}
	for turnIdx, prompt := range turns {
		var gotOut, wantOut string
		if err := cached.Generate(context.Background(), prompt, tok, func(s string) { gotOut += s }, 0, 1, 1, 0, 3); err != nil {
			t.Fatalf("cached turn %d: %v", turnIdx, err)
		}
		cold.Reset()
		if err := cold.Generate(context.Background(), prompt, tok, func(s string) { wantOut += s }, 0, 1, 1, 0, 3); err != nil {
			t.Fatalf("cold turn %d: %v", turnIdx, err)
		}
		if gotOut != wantOut {
			t.Fatalf("turn %d output mismatch: cached=%q cold=%q", turnIdx, gotOut, wantOut)
		}
		kvEnd := (len(prompt) + cached.LastGenerated() - 1) * cached.KVHeads * cached.HeadDim
		for layer := 0; layer < cached.Layers; layer++ {
			for i := 0; i < kvEnd; i++ {
				if math.Float32bits(cached.kCache[layer][i]) != math.Float32bits(cold.kCache[layer][i]) {
					t.Fatalf("turn %d layer %d kCache[%d] mismatch", turnIdx, layer, i)
				}
				if math.Float32bits(cached.vCache[layer][i]) != math.Float32bits(cold.vCache[layer][i]) {
					t.Fatalf("turn %d layer %d vCache[%d] mismatch", turnIdx, layer, i)
				}
			}
		}
	}
}

func TestQwen35MultiTurnPrefixCacheWithThinkStrippingBitwise(t *testing.T) {
	g, tok := makeQwen35DiskFixture(t)
	cached, err := NewQwen35(g, 64)
	if err != nil {
		t.Fatal(err)
	}
	cold, err := NewQwen35(g, 64)
	if err != nil {
		t.Fatal(err)
	}

	// Token 5 is "<think>", token 6 is "</think>".
	// Simulate Qwen3.5/3.8 multi-turn chat where each turn's prompt ends with
	// [<think>, 0, </think>, 1], and the next turn strips [<think>..</think>]
	// from the historical assistant turn before appending the reply & new user msg.
	turn1 := []int{0, 1, 2, 3, 5, 0, 6, 1}
	turn2 := []int{0, 1, 2, 3, 2, 4, 3, 1, 0, 5, 0, 6, 1}
	turn3 := []int{0, 1, 2, 3, 2, 4, 3, 1, 0, 4, 2, 1, 3, 0, 2, 5, 0, 6, 1}

	for turnIdx, prompt := range [][]int{turn1, turn2, turn3} {
		var gotOut, wantOut string
		if err := cached.Generate(context.Background(), prompt, tok, func(s string) { gotOut += s }, 0, 1, 1, 0, 3); err != nil {
			t.Fatalf("cached turn %d: %v", turnIdx, err)
		}
		cold.Reset()
		if err := cold.Generate(context.Background(), prompt, tok, func(s string) { wantOut += s }, 0, 1, 1, 0, 3); err != nil {
			t.Fatalf("cold turn %d: %v", turnIdx, err)
		}
		if gotOut != wantOut {
			t.Fatalf("turn %d output mismatch: cached=%q cold=%q", turnIdx, gotOut, wantOut)
		}
		for layer := range cold.convState {
			for i := range cold.convState[layer] {
				if math.Float32bits(cached.convState[layer][i]) != math.Float32bits(cold.convState[layer][i]) {
					t.Fatalf("turn %d convState[%d][%d] differs: cached=%g cold=%g", turnIdx, layer, i, cached.convState[layer][i], cold.convState[layer][i])
				}
			}
			for i := range cold.recurrent[layer] {
				if math.Float32bits(cached.recurrent[layer][i]) != math.Float32bits(cold.recurrent[layer][i]) {
					t.Fatalf("turn %d recurrent[%d][%d] differs: cached=%g cold=%g", turnIdx, layer, i, cached.recurrent[layer][i], cold.recurrent[layer][i])
				}
			}
		}
	}

	// Verify mid-prefill cancellation wipes recurrent state instead of leaving partial layer mutations.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _ = cached.ForwardSequenceContext([]int{0, 1, 2, 3}, ctx)
	if len(cached.cachedIDs) != 0 || len(cached.ckptIDs) != 0 {
		t.Fatalf("cancelled prefill left stale prefix cache: cached=%d ckpt=%d", len(cached.cachedIDs), len(cached.ckptIDs))
	}
}
