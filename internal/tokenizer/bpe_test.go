package tokenizer

import "testing"

func TestGemma4SentencePieceBPE(t *testing.T) {
	meta := map[string]any{"tokenizer.ggml.tokens": []any{"<pad>", "<bos>", "<eos>", "<unk>", "hello", "▁world", "!"}, "tokenizer.ggml.merges": []any{"h e", "he l", "hel l", "hell o", "▁ w", "▁w o", "▁wo r", "▁wor l", "▁worl d"}, "tokenizer.ggml.model": "gemma4", "tokenizer.ggml.bos_token_id": uint32(1), "tokenizer.ggml.eos_token_id": uint32(2)}
	tok, err := New(meta)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("hello world!", nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{4, 5, 6}
	if len(ids) != len(want) {
		t.Fatalf("ids=%v", ids)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids=%v want=%v", ids, want)
		}
	}
	if got := tok.Decode(ids); got != "hello world!" {
		t.Fatalf("decode=%q", got)
	}
}
func TestSpecialTokenAndStreamingUTF8(t *testing.T) {
	meta := map[string]any{"tokenizer.ggml.tokens": []any{"<eos>", "<|im_end|>", "Ã", "©"}, "tokenizer.ggml.merges": []any{}, "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.eos_token_id": uint32(0)}
	tok, err := New(meta)
	if err != nil {
		t.Fatal(err)
	}
	if len(tok.StopIDs) != 2 || !tok.StopIDs[1] {
		t.Fatalf("stop IDs=%v", tok.StopIDs)
	}
	// Token strings are GPT-2 byte-alphabet symbols for the two UTF-8 bytes.
	d := tok.NewDecoder()
	var got string
	got += tok.DecodeToken(2, d)
	got += tok.DecodeToken(3, d)
	got += d.Flush()
	if got != "é" {
		t.Fatalf("stream decode=%q", got)
	}
}

func TestQwenPretokenizerSplitsUnicodeAndDigits(t *testing.T) {
	tok, err := New(map[string]any{"tokenizer.ggml.tokens": []any{"x"}, "tokenizer.ggml.pre": "qwen2"})
	if err != nil {
		t.Fatal(err)
	}
	got := tok.pieces("Привет 123!")
	want := []string{"Привет", " ", "123", "!"}
	if len(got) != len(want) {
		t.Fatalf("pieces=%q want=%q", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("pieces=%q want=%q", got, want)
		}
	}
}

func TestLlamaSentencePieceUnigramEncodeDecode(t *testing.T) {
	meta := map[string]any{
		"tokenizer.ggml.tokens": []any{"<unk>", "<s>", "</s>", "<0x20>", "<0x41>", "<0x42>", "▁Hello", "▁world", "!"},
		"tokenizer.ggml.scores": []any{float64(-1000), float64(-1000), float64(-1000), float64(0), float64(0), float64(0), float64(-1), float64(-2), float64(-3)},
		"tokenizer.ggml.model":  "llama", "tokenizer.ggml.add_space_prefix": true,
		"tokenizer.ggml.add_bos_token": true, "tokenizer.ggml.bos_token_id": uint32(1), "tokenizer.ggml.eos_token_id": uint32(2),
	}
	tok, err := New(meta)
	if err != nil {
		t.Fatal(err)
	}
	if !tok.Unigram {
		t.Fatal("expected SentencePiece Unigram mode")
	}
	ids, err := tok.Encode("Hello world", nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{1, 6, 7}
	if len(ids) != len(want) {
		t.Fatalf("ids=%v want=%v", ids, want)
	}
	for i := range want {
		if ids[i] != want[i] {
			t.Fatalf("ids=%v want=%v", ids, want)
		}
	}
	if got := tok.Decode(ids[1:]); got != "Hello world" {
		t.Fatalf("decode=%q", got)
	}
}

func TestLlamaSentencePieceByteFallbackStreaming(t *testing.T) {
	meta := map[string]any{
		"tokenizer.ggml.tokens": []any{"<unk>", "<s>", "</s>", "<0xC3>", "<0xA9>"},
		"tokenizer.ggml.scores": []any{float64(-1000), float64(-1000), float64(-1000), float64(0), float64(0)},
		"tokenizer.ggml.model":  "llama",
	}
	tok, err := New(meta)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("é", nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := tok.Decode(ids); got != "é" {
		t.Fatalf("decode=%q ids=%v", got, ids)
	}
	d := tok.NewDecoder()
	got := tok.DecodeToken(ids[0], d) + tok.DecodeToken(ids[1], d) + d.Flush()
	if got != "é" {
		t.Fatalf("stream decode=%q ids=%v", got, ids)
	}
}

func TestSecondaryStopTokensAndNormalAngleBracketCodeTokens(t *testing.T) {
	// Token types: 1=NORMAL, 3=CONTROL. "<div>" and "<>" are NORMAL BPE tokens
	// and must not be hijacked as Special tokens; secondary EOS/EOT tokens must
	// all be registered in StopIDs.
	meta := map[string]any{
		"tokenizer.ggml.tokens": []any{
			"<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<eos>", "<div>", "Ġ<>",
		},
		"tokenizer.ggml.token_type": []any{
			int32(3), int32(3), int32(3), int32(3), int32(1), int32(1),
		},
		"tokenizer.ggml.merges":       []any{},
		"tokenizer.ggml.pre":          "qwen2",
		"tokenizer.ggml.eos_token_id": uint32(0),
	}
	tok, err := New(meta)
	if err != nil {
		t.Fatal(err)
	}
	for _, stopID := range []int{0, 1, 2, 3} {
		if !tok.StopIDs[stopID] {
			t.Fatalf("expected token %d (%q) in StopIDs, got %v", stopID, tok.Tokens[stopID], tok.StopIDs)
		}
	}
	if tok.isSpecial("<div>") || tok.isSpecial("Ġ<>") {
		t.Fatalf("normal code/HTML tokens were misclassified as special: %+v", tok.Special)
	}
	if got := tok.Decode([]int{4, 5}); got != "<div> <>" {
		t.Fatalf("Decode([<div>, Ġ<>]) = %q, want %q", got, "<div> <>")
	}
	dec := tok.NewDecoder()
	streamed := tok.DecodeToken(4, dec) + tok.DecodeToken(5, dec) + dec.Flush()
	if streamed != "<div> <>" {
		t.Fatalf("streamed DecodeToken = %q, want %q", streamed, "<div> <>")
	}
}
