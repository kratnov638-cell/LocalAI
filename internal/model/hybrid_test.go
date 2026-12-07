package model

import (
	"context"
	"math"
	"testing"

	"localai/internal/gguf"
)

func tensor(shape ...uint64) gguf.Tensor { return gguf.Tensor{Shape: shape, Type: 0} }

func qwen35Fixture() *gguf.File {
	m := map[string]any{
		"general.architecture": "qwen35", "qwen35.block_count": uint32(2),
		"qwen35.embedding_length": uint32(4), "qwen35.feed_forward_length": uint32(8),
		"qwen35.attention.head_count": uint32(2), "qwen35.attention.head_count_kv": []any{uint32(0), uint32(1)},
		"qwen35.attention.key_length": uint32(2), "qwen35.rope.dimension_count": uint32(2),
		"qwen35.rope.freq_base": float32(10_000_000), "qwen35.attention.layer_norm_rms_epsilon": float32(1e-6),
		"qwen35.ssm.conv_kernel": uint32(2), "qwen35.ssm.group_count": uint32(1),
		"qwen35.ssm.state_size": uint32(2), "qwen35.ssm.inner_size": uint32(4),
		"qwen35.full_attention_interval": uint32(2), "tokenizer.ggml.tokens": []any{"a", "b", "c"},
	}
	t := map[string]gguf.Tensor{"token_embd.weight": tensor(3, 4), "output_norm.weight": tensor(4)}
	common := func(layer int) {
		p := "blk." + itoa(layer) + "."
		t[p+"attn_norm.weight"] = tensor(4)
		t[p+"post_attention_norm.weight"] = tensor(4)
		t[p+"ffn_gate.weight"] = tensor(8, 4)
		t[p+"ffn_up.weight"] = tensor(8, 4)
		t[p+"ffn_down.weight"] = tensor(4, 8)
	}
	common(0)
	common(1)
	// Layer 0: Gated DeltaNet (key width 2, value width 4).
	p := "blk.0."
	t[p+"attn_qkv.weight"] = tensor(8, 4)
	t[p+"attn_gate.weight"] = tensor(4, 4)
	t[p+"ssm_beta.weight"] = tensor(2, 4)
	t[p+"ssm_alpha.weight"] = tensor(2, 4)
	t[p+"ssm_conv1d.weight"] = tensor(8, 2)
	t[p+"ssm_a"] = tensor(2)
	t[p+"ssm_dt.bias"] = tensor(2)
	t[p+"ssm_norm.weight"] = tensor(2)
	t[p+"ssm_out.weight"] = tensor(4, 4)
	// Layer 1: full GQA attention.
	p = "blk.1."
	t[p+"attn_q.weight"] = tensor(8, 4)
	t[p+"attn_k.weight"] = tensor(2, 4)
	t[p+"attn_v.weight"] = tensor(2, 4)
	t[p+"attn_output.weight"] = tensor(4, 4)
	t[p+"attn_q_norm.weight"] = tensor(2)
	t[p+"attn_k_norm.weight"] = tensor(2)
	return &gguf.File{Metadata: m, Tensors: t}
}

func itoa(v int) string {
	if v == 0 {
		return "0"
	}
	return string(rune('0' + v))
}

func TestQwen35HybridLayoutAndStateAllocation(t *testing.T) {
	m, err := NewQwen35(qwen35Fixture(), 12)
	if err != nil {
		t.Fatal(err)
	}
	if m.full[0] || !m.full[1] {
		t.Fatalf("unexpected hybrid layout: %#v", m.full)
	}
	if m.KVHeads != 1 {
		t.Fatalf("KV heads from GGUF metadata array = %d, want 1", m.KVHeads)
	}
	if len(m.convState[0]) != 8 || len(m.recurrent[0]) != 8 || len(m.kCache[1]) != 12*2 {
		t.Fatalf("unexpected Qwen3.5 state allocation")
	}
	for i := range m.convState[0] {
		m.convState[0][i] = 1
	}
	for i := range m.recurrent[0] {
		m.recurrent[0][i] = 2
	}
	m.Reset()
	for _, v := range m.convState[0] {
		if v != 0 {
			t.Fatal("conv state was not reset")
		}
	}
	for _, v := range m.recurrent[0] {
		if v != 0 {
			t.Fatal("recurrent state was not reset")
		}
	}
}

func TestQwen35RejectsIncorrectHybridLayerPattern(t *testing.T) {
	g := qwen35Fixture()
	delete(g.Tensors, "blk.1.attn_q.weight")
	if _, err := NewQwen35(g, 8); err == nil {
		t.Fatal("expected invalid full-attention layer to be rejected")
	}
}

func qwen35NextnFixture() *gguf.File {
	g := qwen35Fixture()
	g.Metadata["qwen35.block_count"] = uint32(3)
	g.Metadata["qwen35.nextn_predict_layers"] = uint32(1)
	p := "blk.2."
	for name, shape := range map[string][]uint64{
		"attn_norm.weight": {4}, "post_attention_norm.weight": {4},
		"ffn_gate.weight": {8, 4}, "ffn_up.weight": {8, 4}, "ffn_down.weight": {4, 8},
		"attn_q.weight": {8, 4}, "attn_k.weight": {2, 4}, "attn_v.weight": {2, 4},
		"attn_output.weight": {4, 4}, "attn_q_norm.weight": {2}, "attn_k_norm.weight": {2},
		"nextn.eh_proj.weight": {4, 8}, "nextn.enorm.weight": {4},
		"nextn.hnorm.weight": {4}, "nextn.shared_head_norm.weight": {4},
	} {
		g.Tensors[p+name] = tensor(shape...)
	}
	return g
}

func TestQwen35ExcludesTrailingNextnPredictionBlock(t *testing.T) {
	g := qwen35NextnFixture()
	m, err := NewQwen35(g, 12)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers != 2 || len(m.layerPrefixes) != 2 {
		t.Fatalf("decoder layers=%d prefixes=%d, want 2 (excluding MTP block)", m.Layers, len(m.layerPrefixes))
	}
	if !m.full[1] || m.full[2] || len(m.kCache) != 1 || len(m.convState) != 1 {
		t.Fatalf("auxiliary nextn block leaked into decoder state: full=%v kv=%d ssm=%d", m.full, len(m.kCache), len(m.convState))
	}
}

func TestQwen35ExcludesAllTrailingNextnDecoderBlocks(t *testing.T) {
	g := qwen35NextnFixture()
	g.Metadata["qwen35.block_count"] = uint32(4)
	g.Metadata["qwen35.nextn_predict_layers"] = uint32(2)
	p := "blk.3."
	for name, shape := range map[string][]uint64{
		"attn_norm.weight": {4}, "post_attention_norm.weight": {4},
		"ffn_gate.weight": {8, 4}, "ffn_up.weight": {8, 4}, "ffn_down.weight": {4, 8},
		"attn_q.weight": {8, 4}, "attn_k.weight": {2, 4}, "attn_v.weight": {2, 4},
		"attn_output.weight": {4, 4}, "attn_q_norm.weight": {2}, "attn_k_norm.weight": {2},
	} {
		g.Tensors[p+name] = tensor(shape...)
	}
	m, err := NewQwen35(g, 12)
	if err != nil {
		t.Fatal(err)
	}
	if m.Layers != 2 || len(m.layerPrefixes) != 2 {
		t.Fatalf("decoder layers=%d prefixes=%d, want 2 after excluding two MTP blocks", m.Layers, len(m.layerPrefixes))
	}
}

func TestQwen35RejectsIncompleteNextnPredictionBlock(t *testing.T) {
	g := qwen35NextnFixture()
	delete(g.Tensors, "blk.2.nextn.eh_proj.weight")
	if _, err := NewQwen35(g, 8); err == nil {
		t.Fatal("expected incomplete auxiliary nextn block to be rejected")
	}
}

func TestQwen35PrefillHonorsCancellationBeforeLoadingEmbeddings(t *testing.T) {
	m, err := NewQwen35(qwen35Fixture(), 12)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.ForwardSequenceContext([]int{0}, ctx); err != context.Canceled {
		t.Fatalf("cancelled prefill error = %v, want context.Canceled", err)
	}
}

func TestQwen35SequenceScratchRowsDoNotAlias(t *testing.T) {
	const tokens, width = 4, 7
	scratch := &qwen35SequenceScratch{
		mixed:     make([]float32, tokens*width),
		core:      make([]float32, tokens*width),
		attention: make([]float32, tokens*width),
	}
	coreRows := make([][]float32, tokens)
	attentionRows := make([][]float32, tokens)
	for token := 0; token < tokens; token++ {
		mixedRow := qwen35ScratchRow(scratch.mixed, token, width)
		coreRows[token] = scratch.core[token*width : (token+1)*width]
		attentionRows[token] = scratch.attention[token*width : (token+1)*width]
		for i := 0; i < width; i++ {
			mixedRow[i] = float32(token*30 + i)
			coreRows[token][i] = float32(token*10 + i)
			attentionRows[token][i] = float32(token*20 + i)
		}
	}
	for token := 0; token < tokens; token++ {
		mixedRow := qwen35ScratchRow(scratch.mixed, token, width)
		for i := 0; i < width; i++ {
			if got, want := mixedRow[i], float32(token*30+i); got != want {
				t.Fatalf("mixed row %d index %d = %g, want %g", token, i, got, want)
			}
			if got, want := coreRows[token][i], float32(token*10+i); got != want {
				t.Fatalf("core row %d index %d = %g, want %g", token, i, got, want)
			}
			if got, want := attentionRows[token][i], float32(token*20+i); got != want {
				t.Fatalf("attention row %d index %d = %g, want %g", token, i, got, want)
			}
		}
	}
}

func TestQwen35NormIntoMatchesAllocatingNorm(t *testing.T) {
	m := &Qwen35{Epsilon: 1e-6}
	x := []float32{0.125, -2.5, 3.75, 0.0625}
	w := []float32{1.5, 0.75, -0.25, 2}
	want, err := m.norm(x, w)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(x))
	if err := m.normInto(x, w, got); err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("normInto[%d]=%g (0x%08x), norm=%g (0x%08x)", i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

func TestZayaResidualScalingContract(t *testing.T) {
	z := &Zaya{}
	got, err := z.resScale([]float32{1, -2}, []float32{2, .5}, []float32{.25, -1})
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 2.5 || got[1] != -1.5 {
		t.Fatalf("residual scaling=%v", got)
	}
}
