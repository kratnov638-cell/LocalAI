// Package tokenizer is a project-owned GGUF BPE tokenizer. It deliberately
// avoids dependencies on third-party model/tokenizer runtimes.
package tokenizer

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

type pair struct{ a, b string }
type Special struct {
	Text string
	ID   int
}

type Tokenizer struct {
	Tokens      []string
	Vocab       map[string]int
	Ranks       map[pair]int
	BOS, EOS    int
	AddBOS      bool
	Pre, Model  string
	ByteEncoder map[byte]rune
	ByteDecoder map[rune]byte
	Special     []Special
	StopIDs     map[int]bool
	prePatterns []*regexp.Regexp
}

func New(metadata map[string]any) (*Tokenizer, error) {
	raw, ok := metadata["tokenizer.ggml.tokens"].([]any)
	if !ok || len(raw) == 0 {
		return nil, fmt.Errorf("GGUF has no tokenizer.ggml.tokens")
	}
	t := &Tokenizer{Vocab: map[string]int{}, Ranks: map[pair]int{}, BOS: 1, EOS: 2, Pre: "default", StopIDs: map[int]bool{}}
	for i, v := range raw {
		s, ok := v.(string)
		if !ok {
			return nil, fmt.Errorf("tokenizer token %d is not a string", i)
		}
		t.Tokens = append(t.Tokens, s)
		t.Vocab[s] = i
	}
	if v, ok := metadata["tokenizer.ggml.merges"].([]any); ok {
		for i, x := range v {
			if s, ok := x.(string); ok {
				if j := strings.IndexByte(s, ' '); j >= 0 {
					t.Ranks[pair{s[:j], s[j+1:]}] = i
				}
			}
		}
	}
	intMeta := func(key string, def int) int {
		if v, ok := metadata[key]; ok {
			switch n := v.(type) {
			case uint32:
				return int(n)
			case uint64:
				return int(n)
			case int32:
				return int(n)
			case int64:
				return int(n)
			case int:
				return n
			}
		}
		return def
	}
	boolMeta := func(key string) bool { v, _ := metadata[key].(bool); return v }
	t.BOS = intMeta("tokenizer.ggml.bos_token_id", 1)
	t.EOS = intMeta("tokenizer.ggml.eos_token_id", 2)
	t.AddBOS = boolMeta("tokenizer.ggml.add_bos_token")
	if v, ok := metadata["tokenizer.ggml.pre"].(string); ok {
		t.Pre = v
	}
	if v, ok := metadata["tokenizer.ggml.model"].(string); ok {
		t.Model = strings.ToLower(v)
	}
	t.initBytes()
	t.initSpecial()
	t.StopIDs[t.EOS] = true
	for _, k := range []string{"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"} {
		if _, ok := metadata[k]; ok {
			t.StopIDs[intMeta(k, 0)] = true
		}
	}
	for _, s := range t.Special {
		switch s.Text {
		case "<|eot_id|>", "<|im_end|>", "<|fim_suffix|>", "<|end_of_turn|>":
			t.StopIDs[s.ID] = true
		}
	}
	t.initPrePatterns()
	return t, nil
}

// NewWithPath preserves the legacy tokenizer.json fallback for GGUF files
// that do not embed tokenizer.ggml.tokens.
func NewWithPath(metadata map[string]any, modelPath string) (*Tokenizer, error) {
	if tokens, ok := metadata["tokenizer.ggml.tokens"].([]any); ok && len(tokens) > 0 {
		return New(metadata)
	}
	if modelPath == "" {
		return nil, fmt.Errorf("GGUF has no tokenizer.ggml.tokens; tokenizer.json path is unavailable")
	}
	path := modelPath
	if i := strings.LastIndexAny(path, `/\\`); i >= 0 {
		path = path[:i+1] + "tokenizer.json"
	} else {
		path = "tokenizer.json"
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("GGUF has no tokenizer.ggml.tokens and tokenizer.json could not be read: %w", err)
	}
	var doc struct {
		Model struct {
			Type   string         `json:"type"`
			Vocab  map[string]int `json:"vocab"`
			Merges []string       `json:"merges"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("invalid tokenizer.json: %w", err)
	}
	if len(doc.Model.Vocab) == 0 {
		return nil, fmt.Errorf("tokenizer.json has no model.vocab")
	}
	maxID := -1
	for _, id := range doc.Model.Vocab {
		if id < 0 {
			return nil, fmt.Errorf("tokenizer.json contains a negative token ID")
		}
		if id > maxID {
			maxID = id
		}
	}
	t := &Tokenizer{Tokens: make([]string, maxID+1), Vocab: map[string]int{}, Ranks: map[pair]int{}, BOS: 1, EOS: 2, Model: strings.ToLower(doc.Model.Type), Pre: "default", StopIDs: map[int]bool{2: true}}
	for token, id := range doc.Model.Vocab {
		t.Tokens[id] = token
		t.Vocab[token] = id
	}
	for i, m := range doc.Model.Merges {
		if j := strings.IndexByte(m, ' '); j >= 0 {
			t.Ranks[pair{m[:j], m[j+1:]}] = i
		}
	}
	t.initBytes()
	t.initSpecial()
	t.initPrePatterns()
	for _, s := range t.Special {
		switch s.Text {
		case "<|eot_id|>", "<|im_end|>", "<|fim_suffix|>", "<|end_of_turn|>":
			t.StopIDs[s.ID] = true
		}
	}
	return t, nil
}

func (t *Tokenizer) initBytes() {
	bs := make([]int, 0, 256)
	for i := int('!'); i <= int('~'); i++ {
		bs = append(bs, i)
	}
	for i := int('¡'); i <= int('¬'); i++ {
		bs = append(bs, i)
	}
	for i := int('®'); i <= int('ÿ'); i++ {
		bs = append(bs, i)
	}
	seen := map[int]bool{}
	for _, b := range bs {
		seen[b] = true
	}
	cs := make([]rune, len(bs))
	for i, b := range bs {
		cs[i] = rune(b)
	}
	extra := 0
	for b := 0; b < 256; b++ {
		if !seen[b] {
			bs = append(bs, b)
			cs = append(cs, rune(256+extra))
			extra++
		}
	}
	t.ByteEncoder = map[byte]rune{}
	t.ByteDecoder = map[rune]byte{}
	for i, b := range bs {
		t.ByteEncoder[byte(b)] = cs[i]
		t.ByteDecoder[cs[i]] = byte(b)
	}
}
func (t *Tokenizer) initSpecial() {
	for i, s := range t.Tokens {
		if strings.HasPrefix(s, "<") && strings.HasSuffix(s, ">") && s != "" {
			t.Special = append(t.Special, Special{s, i})
		}
	}
	sort.Slice(t.Special, func(i, j int) bool { return len(t.Special[i].Text) > len(t.Special[j].Text) })
}
func (t *Tokenizer) initPrePatterns() {
	con := `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
	letter := `[\p{L}\p{M}]+`
	digit := `\p{N}{1,3}`
	punct := ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
	space := `\s+`
	var p []string
	switch {
	case strings.HasPrefix(t.Pre, "llama-bpe") || strings.HasPrefix(t.Pre, "llama3"):
		p = []string{con, `(?:[^\r\n\p{L}\p{N}_]|_)?` + letter, digit, punct, `\s*[\r\n]+`, space}
	case strings.HasPrefix(t.Pre, "qwen2") || strings.HasPrefix(t.Pre, "qwen3") || strings.HasPrefix(t.Pre, "qwen35"):
		p = []string{con, ` ?` + letter, digit, punct, `\s*[\r\n]+`, space}
	default:
		p = []string{con, ` ?[\p{L}\p{M}\p{N}_]+`, ` ?[^\w\s]+`, space}
	}
	for _, s := range p {
		if r, e := regexp.Compile(s); e == nil {
			t.prePatterns = append(t.prePatterns, r)
		}
	}
}

func (t *Tokenizer) pieces(text string) []string {
	if text == "" {
		return nil
	}
	out := []string{}
	for len(text) > 0 {
		bestEnd := 0
		bestLen := 0
		for _, r := range t.prePatterns {
			loc := r.FindStringIndex(text)
			if loc != nil && loc[0] == 0 && loc[1] > bestEnd {
				bestEnd = loc[1]
				bestLen = loc[1]
			}
		}
		if bestLen == 0 {
			_, n := utf8.DecodeRuneInString(text)
			if n == 0 {
				break
			}
			bestEnd = n
		}
		out = append(out, text[:bestEnd])
		text = text[bestEnd:]
	}
	return out
}

func (t *Tokenizer) bpe(word string) []string {
	parts := []string{}
	for _, r := range word {
		parts = append(parts, string(r))
	}
	for len(parts) > 1 {
		best := int(^uint(0) >> 1)
		var selected pair
		found := false
		for i := 0; i < len(parts)-1; i++ {
			p := pair{parts[i], parts[i+1]}
			if rank, ok := t.Ranks[p]; ok && rank < best {
				best = rank
				selected = p
				found = true
			}
		}
		if !found {
			break
		}
		merged := make([]string, 0, len(parts))
		for i := 0; i < len(parts); {
			if i+1 < len(parts) && parts[i] == selected.a && parts[i+1] == selected.b {
				merged = append(merged, parts[i]+parts[i+1])
				i += 2
			} else {
				merged = append(merged, parts[i])
				i++
			}
		}
		parts = merged
	}
	return parts
}
func (t *Tokenizer) encodePlain(text string) ([]int, error) {
	out := []int{}
	if t.Model == "gemma4" {
		for _, s := range t.bpe(strings.ReplaceAll(text, " ", "▁")) {
			id, ok := t.Vocab[s]
			if !ok {
				return nil, fmt.Errorf("Gemma4 tokenizer vocabulary lacks token %q", s)
			}
			out = append(out, id)
		}
		return out, nil
	}
	for _, p := range t.pieces(text) {
		var encoded strings.Builder
		for _, b := range []byte(p) {
			encoded.WriteRune(t.ByteEncoder[b])
		}
		for _, s := range t.bpe(encoded.String()) {
			id, ok := t.Vocab[s]
			if !ok {
				return nil, fmt.Errorf("tokenizer vocabulary lacks token %q", s)
			}
			out = append(out, id)
		}
	}
	return out, nil
}
func (t *Tokenizer) Encode(text string, addBOS *bool) ([]int, error) {
	use := t.AddBOS
	if addBOS != nil {
		use = *addBOS
	}
	out := []int{}
	if use {
		out = append(out, t.BOS)
	}
	for len(text) > 0 {
		bestAt, best := len(text), Special{}
		found := false
		for _, s := range t.Special {
			if i := strings.Index(text, s.Text); i >= 0 && i < bestAt {
				bestAt = i
				best = s
				found = true
			}
		}
		if !found {
			ids, e := t.encodePlain(text)
			return append(out, ids...), e
		}
		if bestAt > 0 {
			ids, e := t.encodePlain(text[:bestAt])
			if e != nil {
				return nil, e
			}
			out = append(out, ids...)
		}
		out = append(out, best.ID)
		text = text[bestAt+len(best.Text):]
	}
	return out, nil
}

func (t *Tokenizer) Decode(ids []int) string {
	if t.Model == "gemma4" {
		var b strings.Builder
		for _, id := range ids {
			if id < 0 || id >= len(t.Tokens) {
				continue
			}
			s := t.Tokens[id]
			if s != "<bos>" && s != "<eos>" && s != "<pad>" && s != "<unk>" {
				b.WriteString(s)
			}
		}
		return strings.ReplaceAll(b.String(), "▁", " ")
	}
	var out strings.Builder
	raw := []byte{}
	flush := func() {
		if len(raw) > 0 {
			out.WriteString(strings.ToValidUTF8(string(raw), "�"))
			raw = raw[:0]
		}
	}
	for _, id := range ids {
		if id < 0 || id >= len(t.Tokens) {
			continue
		}
		s := t.Tokens[id]
		if t.isSpecial(s) {
			flush()
			out.WriteString(s)
		} else {
			for _, r := range s {
				if v, ok := t.ByteDecoder[r]; ok {
					raw = append(raw, v)
				}
			}
		}
	}
	flush()
	return out.String()
}
func (t *Tokenizer) isSpecial(s string) bool {
	for _, v := range t.Special {
		if v.Text == s {
			return true
		}
	}
	return false
}

// Decoder preserves incomplete UTF-8 sequences across generated token pieces.
type Decoder struct{ pending []byte }

func (t *Tokenizer) NewDecoder() *Decoder { return &Decoder{} }
func (t *Tokenizer) DecodeToken(id int, d *Decoder) string {
	if id < 0 || id >= len(t.Tokens) {
		return ""
	}
	s := t.Tokens[id]
	if t.Model == "gemma4" {
		if s == "<bos>" || s == "<eos>" || s == "<pad>" || s == "<unk>" {
			return ""
		}
		return strings.ReplaceAll(s, "▁", " ")
	}
	if t.isSpecial(s) {
		tail := strings.ToValidUTF8(string(d.pending), "�")
		d.pending = nil
		return tail + s
	}
	for _, r := range s {
		v, ok := t.ByteDecoder[r]
		if !ok {
			tail := strings.ToValidUTF8(string(d.pending), "�")
			d.pending = nil
			return tail + s
		}
		d.pending = append(d.pending, v)
	}
	if utf8.Valid(d.pending) {
		out := string(d.pending)
		d.pending = nil
		return out
	}
	n := 0
	for n < len(d.pending) {
		if !utf8.FullRune(d.pending[n:]) {
			break
		}
		_, size := utf8.DecodeRune(d.pending[n:])
		n += size
	}
	out := string(d.pending[:n])
	d.pending = append(d.pending[:0], d.pending[n:]...)
	return out
}
func (d *Decoder) Flush() string {
	out := strings.ToValidUTF8(string(d.pending), "�")
	d.pending = nil
	return out
}
