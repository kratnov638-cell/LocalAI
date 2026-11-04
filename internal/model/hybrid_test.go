package model

import (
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
