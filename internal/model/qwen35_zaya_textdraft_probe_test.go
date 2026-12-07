package model

import (
	"context"
	"os"
	"strings"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

// TestQwen35ZayaTextDraftAgreementProbe checks whether ZAYA can provide useful
// text-level greedy proposals after re-tokenizing its decoded text with the
// Qwen tokenizer. It does not claim token-ID or stochastic speculative parity.
func TestQwen35ZayaTextDraftAgreementProbe(t *testing.T) {
	qwenPath := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	zayaPath := os.Getenv("LOCALAI_TEST_ZAYA_GGUF")
	if qwenPath == "" || zayaPath == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF and LOCALAI_TEST_ZAYA_GGUF are required")
	}
	qwenFile, err := gguf.Open(qwenPath)
	if err != nil {
		t.Fatal(err)
	}
	defer qwenFile.Close()
	zayaFile, err := gguf.Open(zayaPath)
	if err != nil {
		t.Fatal(err)
	}
	defer zayaFile.Close()
	qwenTok, err := tokenizer.NewWithPath(qwenFile.Metadata, qwenFile.Path)
	if err != nil {
		t.Fatal(err)
	}
	zayaTok, err := tokenizer.NewWithPath(zayaFile.Metadata, zayaFile.Path)
	if err != nil {
		t.Fatal(err)
	}
	prompt := "Explain how a computer processor executes instructions, using clear steps and a short example."
	qwenPrompt, err := qwenTok.Encode(prompt, nil)
	if err != nil {
		t.Fatal(err)
	}
	zayaPrompt, err := zayaTok.Encode(prompt, nil)
	if err != nil {
		t.Fatal(err)
	}
	zaya, err := NewZaya(zayaFile, 128)
	if err != nil {
		t.Fatal(err)
	}
	var draft strings.Builder
	if err := zaya.Generate(context.Background(), zayaPrompt, zayaTok, func(s string) { draft.WriteString(s) }, 0, 1, 1, 0, 24); err != nil {
		t.Fatal(err)
	}
	draftText := draft.String()
	if draftText == "" {
		t.Fatalf("ZAYA produced no draft text (generated=%d)", zaya.LastGenerated())
	}
	candidates, err := qwenTok.Encode(draftText, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) == 0 {
		t.Fatalf("Qwen tokenizer produced no candidates from ZAYA text %q", draftText)
	}
	roundTrip := qwenTok.Decode(candidates)
	if roundTrip != draftText {
		t.Logf("text retokenization is not lossless: draft=%q roundtrip=%q", draftText, roundTrip)
	}
	qwen, err := NewQwen35(qwenFile, len(qwenPrompt)+len(candidates)+1)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := qwen.ForwardSequence(qwenPrompt)
	if err != nil {
		t.Fatal(err)
	}
	accepted := 0
	for i, candidate := range candidates {
		best := 0
		for j := 1; j < len(logits); j++ {
			if logits[j] > logits[best] {
				best = j
			}
		}
		if best != candidate {
			break
		}
		accepted++
		if qwenTok.StopIDs[candidate] {
			break
		}
		logits, _, err = qwen.forward(candidate, len(qwenPrompt)+i, false)
		if err != nil {
			t.Fatalf("Qwen target forward at candidate %d: %v", i, err)
		}
	}
	t.Logf("ZAYA text-draft probe: zaya_tokens=%d qwen_candidate_tokens=%d accepted_prefix=%d acceptance=%.1f%% roundtrip_exact=%v draft_text=%q",
		zaya.LastGenerated(), len(candidates), accepted, 100*float64(accepted)/float64(len(candidates)), roundTrip == draftText, draftText)
}
