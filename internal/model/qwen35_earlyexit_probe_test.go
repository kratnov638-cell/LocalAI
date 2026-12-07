package model

import (
	"os"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

// TestQwen35EarlyExitAgreementProbe measures whether an intermediate Qwen3.5
// layer can act as a useful same-tokenizer draft head. It is intentionally
// opt-in because each probe evaluates the full vocabulary output matrix.
func TestQwen35EarlyExitAgreementProbe(t *testing.T) {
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
	m, err := NewQwen35(g, len(ids)+1)
	if err != nil {
		t.Fatal(err)
	}
	outputNorm, err := m.weight("output_norm.weight")
	if err != nil {
		t.Fatal(err)
	}
	depths := []int{8, 16, 24}
	type score struct {
		positions int
		top1      int
		top5      int
	}
	results := make(map[int]score, len(depths))
	for _, depth := range depths {
		results[depth] = score{}
	}
	start := max(0, len(ids)-8)
	for position, id := range ids {
		finalLogits, trace, err := m.ForwardTrace(id, position)
		if err != nil {
			t.Fatalf("forward trace at position %d: %v", position, err)
		}
		if position < start {
			continue
		}
		finalTop := topCandidates(finalLogits, 5)
		finalBest := finalTop[0].index
		for _, depth := range depths {
			if depth > len(trace) {
				continue
			}
			normalized, err := m.norm(trace[depth-1], outputNorm)
			if err != nil {
				t.Fatalf("normalize early exit depth %d: %v", depth, err)
			}
			earlyLogits, err := m.matAlloc("output.weight", normalized)
			if err != nil {
				t.Fatalf("early output head depth %d: %v", depth, err)
			}
			earlyTop := topCandidates(earlyLogits, 5)
			stat := results[depth]
			stat.positions++
			if earlyTop[0].index == finalBest {
				stat.top1++
			}
			finalSet := make(map[int]struct{}, len(finalTop))
			for _, item := range finalTop {
				finalSet[item.index] = struct{}{}
			}
			for _, item := range earlyTop {
				if _, ok := finalSet[item.index]; ok {
					stat.top5++
				}
			}
			results[depth] = stat
		}
	}
	for _, depth := range depths {
		stat := results[depth]
		if stat.positions == 0 {
			continue
		}
		t.Logf("early_exit_depth=%d positions=%d top1_agreement=%.1f%% top5_overlap=%.1f%%", depth, stat.positions,
			100*float64(stat.top1)/float64(stat.positions), 100*float64(stat.top5)/float64(stat.positions*5))
	}
}
