package model

import (
	"slices"

	"localai/internal/tokenizer"
)

// commonPrefixLen returns the length of the shared token prefix between a and b.
func commonPrefixLen(a, b []int) int {
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// strictPrefixMatch reports whether prefix is non-empty, strictly shorter than
// full, and matches full[:len(prefix)] element-by-element. Requiring strict
// extension (len(prefix) < len(full)) ensures an identical single-turn prompt
// re-run executes a fresh prefill while multi-turn chat extensions hit cache.
func strictPrefixMatch(prefix, full []int) bool {
	return len(prefix) > 0 && len(prefix) < len(full) && slices.Equal(prefix, full[:len(prefix)])
}

// findTrailingThinkSplit locates a trailing "<think>" token near the end of a
// chat prompt (such as Qwen3/Qwen3.5/Qwen3.8/ZAYA's assistant turn header
// "<|im_start|>assistant\n<think>\n\n</think>\n\n"). Checkpointing recurrent
// SSM/CCA state immediately before "<think>" allows the next chat turn—whose
// template strips "<think>...</think>" from historical assistant turns—to
// resume from that exact token boundary with 0 ULP drift.
func findTrailingThinkSplit(ids []int, startPos int, tok *tokenizer.Tokenizer) int {
	if tok == nil || len(ids) <= startPos {
		return -1
	}
	lo := max(startPos, len(ids)-12)
	if lo < 1 {
		lo = 1
	}
	for i := len(ids) - 1; i >= lo; i-- {
		id := ids[i]
		if id >= 0 && id < len(tok.Tokens) && tok.Tokens[id] == "<think>" {
			return i
		}
	}
	return -1
}
