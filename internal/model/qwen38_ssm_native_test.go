package model

import (
	"os"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

// TestQwen38NativeSSMMatchesScalarDecode validates the isolated v8 AVX2 SSM
// update against the unchanged scalar Go recurrence on real Qwen3.8 weights.
// It does not alter the default runtime path; enable it explicitly.
func TestQwen38NativeSSMMatchesScalarDecode(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_SSM_NATIVE_GATE") != "1" {
		t.Skip("set LOCALAI_QWEN38_SSM_NATIVE_GATE=1 to run the native SSM parity gate")
	}
	if os.Getenv("LOCALAI_QWEN38_SSM_NATIVE") != "1" {
		t.Fatal("LOCALAI_QWEN38_SSM_NATIVE=1 is required for the candidate model")
	}
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Fatal("LOCALAI_TEST_QWEN_GGUF must name the exact Qwen3.8 GGUF")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if arch, _ := g.Metadata["general.architecture"].(string); arch != "qwen35" {
		t.Fatalf("unexpected architecture %q", arch)
	}
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := tok.Encode("Explain how a processor executes instructions and updates its registers.", nil)
	if err != nil || len(prompt) < 4 {
		t.Fatalf("encode parity prompt: tokens=%d err=%v", len(prompt), err)
	}
	maxSeq := len(prompt) + 2
	serial, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	native, err := NewQwen35(g, maxSeq)
	if err != nil {
		t.Fatal(err)
	}
	serial.ssmNative = false
	serial.ssmWorkers = 1
	native.ssmNative = true
	if native.ssmWorkers > 1 {
		if native.ssmPool == nil || native.ssmPool.workers < 2 {
			t.Skip("native parity gate requested parallel SSM workers but the pool is unavailable")
		}
		native.ssmWorkers = min(8, native.ValueHeads, native.ssmPool.workers)
		native.ssmHeadScratch = make([]float32, native.ssmWorkers*2*native.ValueDim)
	} else {
		native.ssmWorkers = 1
	}
	native.ssmFactorScratch = make([]float32, native.ValueHeads)
	compareState := func(stage string) {
		for layer := range serial.recurrent {
			assertFloat32BitsEqual(t, stage+" recurrent state", serial.recurrent[layer], native.recurrent[layer])
			assertFloat32BitsEqual(t, stage+" convolution state", serial.convState[layer], native.convState[layer])
		}
		for layer := range serial.kCache {
			assertFloat32BitsEqual(t, stage+" K cache", serial.kCache[layer], native.kCache[layer])
			assertFloat32BitsEqual(t, stage+" V cache", serial.vCache[layer], native.vCache[layer])
		}
	}
	want, err := serial.ForwardSequence(prompt)
	if err != nil {
		t.Fatalf("scalar prefill: %v", err)
	}
	got, err := native.ForwardSequence(prompt)
	if err != nil {
		t.Fatalf("native prefill: %v", err)
	}
	assertFloat32BitsEqual(t, "prefill logits", want, got)
	compareState("prefill")
	next := qwen38Argmax(want)
	for step := 0; step < 2; step++ {
		position := len(prompt) + step
		want, err = serial.Forward(next, position)
		if err != nil {
			t.Fatalf("scalar decode step=%d: %v", step, err)
		}
		got, err = native.Forward(next, position)
		if err != nil {
			t.Fatalf("native decode step=%d: %v", step, err)
		}
		assertFloat32BitsEqual(t, "decode logits", want, got)
		compareState("decode")
		next = qwen38Argmax(want)
	}
	t.Logf("QWEN38_NATIVE_SSM_PARITY target=%q prompt_tokens=%d decode_steps=2 native_workers=%d bitwise_prefill_decode_logits_and_state=true", path, len(prompt), native.ssmWorkers)
}
