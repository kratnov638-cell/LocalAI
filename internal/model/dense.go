// Package model contains architecture-specific inference implementations.
package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"strings"
	"time"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

// Dense is a stateful, single-request decoder. Forward/Generate mutate KV
// caches and the projection scratch below; callers must serialize operations
// on one instance (the bridge owns one active generation per model session).
type Dense struct {
	GGUF                                                           *gguf.File
	Arch                                                           string
	Layers, Heads, KVHeads, Dim, FFN, Vocab, HeadDim, RopeDim      int
	Epsilon, RopeBase, RopeFactor, RopeOriginal, RopeLow, RopeHigh float64
	RopeScaling                                                    string
	SlidingWindow                                                  int
	MaxSeq                                                         int
	ropeCoefficients                                               *ropeTable
	attnScores                                                     []float64
	attnOutput                                                     []float32
	qScratch, kScratch, vScratch                                   []float32
	attnProjScratch, gateScratch, upScratch, downScratch           []float32
	residualScratch                                                []float32
	kCache, vCache                                                 [][]float32 // [layer][position][kv_head*head_dim]
	weights                                                        map[string][]float32
	lastPrefill                                                    time.Duration
	lastGenerated                                                  int
}

func number(v any, fallback float64) float64 {
	switch n := v.(type) {
	case float32:
		return float64(n)
	case float64:
		return n
	case uint32:
		return float64(n)
	case uint64:
		return float64(n)
	case int32:
		return float64(n)
	case int64:
		return float64(n)
	case int:
		return float64(n)
	}
	return fallback
}
func integer(v any, fallback int) int { return int(number(v, float64(fallback))) }

// integerMax handles GGUF metadata arrays used by some Qwen3.5 exporters for
// attention.head_count_kv. The runtime uses the largest per-layer KV head count.
func integerMax(v any, fallback int) int {
	values, ok := v.([]any)
	if !ok || len(values) == 0 {
		return integer(v, fallback)
	}
	maximum := 0
	for _, value := range values {
		n := integer(value, 0)
		if n > maximum {
			maximum = n
		}
	}
	if maximum == 0 {
		return fallback
	}
	return maximum
}

func NewDense(g *gguf.File, maxSeq int) (*Dense, error) {
	if maxSeq < 1 {
		return nil, errors.New("max context must be positive")
	}
	m := g.Metadata
	arch, _ := m["general.architecture"].(string)
	arch = strings.ToLower(arch)
	if arch != "llama" && arch != "mistral" && arch != "qwen2" && arch != "qwen3" {
		return nil, fmt.Errorf("dense Go decoder does not support architecture %q", arch)
	}
	meta := func(suffix string, def any) any {
		if v, ok := m[arch+"."+suffix]; ok {
			return v
		}
		if v, ok := m["llama."+suffix]; ok {
			return v
		}
		return def
	}
	d := &Dense{GGUF: g, Arch: arch, MaxSeq: maxSeq, weights: map[string][]float32{}}
	d.Layers = integer(meta("block_count", 0), 0)
	d.Heads = integer(meta("attention.head_count", 0), 0)
	d.KVHeads = integer(meta("attention.head_count_kv", d.Heads), d.Heads)
	d.Dim = integer(meta("embedding_length", 0), 0)
	d.FFN = integer(meta("feed_forward_length", 0), 0)
	d.Vocab = integer(meta("vocab_size", 0), 0)
	if d.Vocab == 0 {
		if a, ok := m["tokenizer.ggml.tokens"].([]any); ok {
			d.Vocab = len(a)
		}
	}
	d.Epsilon = number(meta("attention.layer_norm_rms_epsilon", 1e-5), 1e-5)
	defaultRope := 10000.0
	if arch == "qwen2" || arch == "qwen3" {
		defaultRope = 1_000_000
	}
	d.RopeBase = number(meta("rope.freq_base", defaultRope), defaultRope)
	d.RopeDim = integer(meta("rope.dimension_count", 0), 0)
	if d.RopeDim == 0 && d.Heads > 0 {
		d.RopeDim = d.Dim / d.Heads
	}
	d.RopeScaling, _ = meta("rope.scaling.type", "none").(string)
	d.RopeFactor = number(meta("rope.scaling.factor", 1), 1)
	d.RopeOriginal = number(meta("rope.scaling.original_context_length", 8192), 8192)
	d.RopeLow = number(meta("rope.scaling.low_freq_factor", 1), 1)
	d.RopeHigh = number(meta("rope.scaling.high_freq_factor", 4), 4)
	d.SlidingWindow = integer(meta("attention.sliding_window", 0), 0)
	if d.Layers < 1 || d.Heads < 1 || d.KVHeads < 1 || d.Dim < 1 || d.FFN < 1 || d.Vocab < 1 {
		return nil, fmt.Errorf("missing required %s GGUF dimensions", arch)
	}
	if d.Dim%d.Heads != 0 || d.Heads%d.KVHeads != 0 {
		return nil, errors.New("embedding/head or query/KV head dimensions are incompatible")
	}
	d.HeadDim = d.Dim / d.Heads
	if d.RopeDim < 1 || d.RopeDim > d.HeadDim {
		return nil, fmt.Errorf("invalid rotary dimension %d for head width %d", d.RopeDim, d.HeadDim)
	}
	if half := d.RopeDim / 2; half > 0 {
		inverse := make([]float64, half)
		for i := range inverse {
			inv := 1 / math.Pow(d.RopeBase, float64(i)/float64(half))
			if d.RopeScaling == "llama3" && d.RopeFactor > 1 {
				wl := 2 * math.Pi / math.Max(inv, 1e-12)
				low := d.RopeOriginal / math.Max(d.RopeLow, 1e-6)
				high := d.RopeOriginal / math.Max(d.RopeHigh, 1e-6)
				smooth := (d.RopeOriginal/math.Max(wl, 1e-12) - d.RopeLow) / math.Max(d.RopeHigh-d.RopeLow, 1e-6)
				interp := (1-smooth)*(inv/d.RopeFactor) + smooth*inv
				if wl > low {
					inv /= d.RopeFactor
				} else if wl >= high {
					inv = interp
				}
			}
			inverse[i] = inv
		}
		divisor := 1.0
		if d.RopeScaling == "linear" && d.RopeFactor > 1 {
			divisor = d.RopeFactor
		}
		d.ropeCoefficients = newRopeTable(d.MaxSeq, inverse, divisor)
	}
	if _, ok := g.Tensors["token_embd.weight"]; !ok {
		if _, ok := g.Tensors["tok_embeddings.weight"]; !ok {
			return nil, errors.New("missing token embedding tensor")
		}
	}
	if _, ok := g.Tensors["output_norm.weight"]; !ok {
		if _, ok := g.Tensors["norm.weight"]; !ok {
			return nil, errors.New("missing output norm tensor")
		}
	}
	d.kCache = make([][]float32, d.Layers)
	d.vCache = make([][]float32, d.Layers)
	d.attnScores = make([]float64, maxSeq)
	d.attnOutput = make([]float32, d.Dim)
	cacheWidth := d.KVHeads * d.HeadDim
	d.qScratch = make([]float32, d.Dim)
	d.kScratch = make([]float32, cacheWidth)
	d.vScratch = make([]float32, cacheWidth)
	d.attnProjScratch = make([]float32, d.Dim)
	d.gateScratch = make([]float32, d.FFN)
	d.upScratch = make([]float32, d.FFN)
	d.downScratch = make([]float32, d.Dim)
	d.residualScratch = make([]float32, d.Dim)
	for i := 0; i < d.Layers; i++ {
		d.kCache[i] = make([]float32, maxSeq*cacheWidth)
		d.vCache[i] = make([]float32, maxSeq*cacheWidth)
	}
	return d, nil
}

func (d *Dense) find(names ...string) (string, error) {
	for _, n := range names {
		if _, ok := d.GGUF.Tensors[n]; ok {
			return n, nil
		}
	}
	return "", fmt.Errorf("missing GGUF tensor (tried %s)", strings.Join(names, ", "))
}
func (d *Dense) weight(name string) ([]float32, error) {
	if w, ok := d.weights[name]; ok {
		return w, nil
	}
	t, ok := d.GGUF.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	raw, e := d.GGUF.ReadTensor(name)
	if e != nil {
		return nil, e
	}
	n := 1
	for _, x := range t.Shape {
		if x > uint64(math.MaxInt/n) {
			return nil, fmt.Errorf("tensor %s is too large", name)
		}
		n *= int(x)
	}
	w, e := gguf.Dequantize(raw, t.Type, n)
	if e != nil {
		return nil, e
	}
	d.weights[name] = w
	return w, nil
}
func (d *Dense) row(name string, row int) ([]float32, error) {
	t, ok := d.GGUF.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	if len(t.Shape) != 2 || row < 0 || uint64(row) >= t.Shape[0] {
		return nil, fmt.Errorf("%s: invalid embedding row %d", name, row)
	}
	block, bpb, e := gguf.BlockLayout(t.Type)
	if e != nil {
		return nil, e
	}
	cols := t.Shape[1]
	if cols%block != 0 {
		return nil, fmt.Errorf("%s: row width not block aligned", name)
	}
	n := cols / block * bpb
	raw := make([]byte, int(n))
	if e = d.GGUF.ReadAt(name, uint64(row)*n, raw); e != nil {
		return nil, e
	}
	return gguf.Dequantize(raw, t.Type, int(cols))
}
func (d *Dense) matvec(name string, x []float32) ([]float32, error) {
	t, ok := d.GGUF.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing matrix %q", name)
	}
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("%s: expected matrix", name)
	}
	y := make([]float32, int(t.Shape[0]))
	if err := d.matvecInto(name, x, y); err != nil {
		return nil, err
	}
	return y, nil
}

func (d *Dense) matvecInto(name string, x, dst []float32) error {
	t, ok := d.GGUF.Tensors[name]
	if !ok {
		return fmt.Errorf("missing matrix %q", name)
	}
	if len(t.Shape) != 2 {
		return fmt.Errorf("%s: expected matrix", name)
	}
	if len(dst) != int(t.Shape[0]) {
		return fmt.Errorf("%s: destination length %d, expected %d", name, len(dst), t.Shape[0])
	}
	if e := d.GGUF.MatVecInto(name, x, 0, dst); e != nil {
		return e
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := d.GGUF.Tensors[bias]; ok {
		b, e := d.weight(bias)
		if e != nil {
			return e
		}
		if len(b) != len(dst) {
			return fmt.Errorf("%s: bias size mismatch", bias)
		}
		for i := range dst {
			dst[i] += b[i]
		}
	}
	return nil
}
func rms(x, w []float32, eps float64) ([]float32, error) {
	out := append([]float32(nil), x...)
	if err := rmsInPlace(out, w, eps); err != nil {
		return nil, err
	}
	return out, nil
}

func rmsInPlace(x, w []float32, eps float64) error {
	if len(x) != len(w) || len(x) == 0 {
		return errors.New("RMSNorm shape mismatch")
	}
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	scale := 1 / math.Sqrt(sum/float64(len(x))+eps)
	for i := range x {
		x[i] = float32(float64(x[i]) * scale * float64(w[i]))
	}
	return nil
}
func sigmoid(x float32) float32 {
	if x > 80 {
		return 1
	}
	if x < -80 {
		return 0
	}
	return 1 / (1 + float32(math.Exp(float64(-x))))
}
func (d *Dense) applyRopeHead(x []float32, position int) {
	rot := d.RopeDim
	if rot > d.HeadDim {
		rot = d.HeadDim
	}
	rot -= rot % 2
	half := rot / 2
	for i := 0; i < half; i++ {
		var c, s float32
		if cachedCos, cachedSin, ok := d.ropeCoefficients.coefficients(position, i); ok {
			c, s = cachedCos, cachedSin
		} else {
			inv := 1 / math.Pow(d.RopeBase, float64(i)/float64(max(half, 1)))
			if d.RopeScaling == "llama3" && d.RopeFactor > 1 {
				wl := 2 * math.Pi / math.Max(inv, 1e-12)
				low := d.RopeOriginal / math.Max(d.RopeLow, 1e-6)
				high := d.RopeOriginal / math.Max(d.RopeHigh, 1e-6)
				smooth := (d.RopeOriginal/math.Max(wl, 1e-12) - d.RopeLow) / math.Max(d.RopeHigh-d.RopeLow, 1e-6)
				interp := (1-smooth)*(inv/d.RopeFactor) + smooth*inv
				if wl > low {
					inv /= d.RopeFactor
				} else if wl >= high {
					inv = interp
				}
			}
			angle := float64(position) * inv
			if d.RopeScaling == "linear" && d.RopeFactor > 1 {
				angle /= d.RopeFactor
			}
			c, s = float32(math.Cos(angle)), float32(math.Sin(angle))
		}
		if d.Arch == "llama" {
			a, b := x[2*i], x[2*i+1]
			x[2*i] = a*c - b*s
			x[2*i+1] = a*s + b*c
		} else {
			a, b := x[i], x[i+half]
			x[i] = a*c - b*s
			x[i+half] = a*s + b*c
		}
	}
}

func (d *Dense) Forward(token, position int) ([]float32, error) {
	if position < 0 || position >= d.MaxSeq {
		return nil, fmt.Errorf("position %d outside context [0,%d)", position, d.MaxSeq)
	}
	emb, e := d.find("token_embd.weight", "tok_embeddings.weight")
	if e != nil {
		return nil, e
	}
	x, e := d.row(emb, token)
	if e != nil {
		return nil, e
	}
	group := d.Heads / d.KVHeads
	kvWidth := d.KVHeads * d.HeadDim
	for layer := 0; layer < d.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		pre := d.residualScratch
		copy(pre, x)
		an, e := d.find(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		nw, e := d.weight(an)
		if e != nil {
			return nil, e
		}
		h := x
		if e = rmsInPlace(h, nw, d.Epsilon); e != nil {
			return nil, e
		}
		qn, e := d.find(p + "attn_q.weight")
		if e != nil {
			return nil, e
		}
		kn, e := d.find(p + "attn_k.weight")
		if e != nil {
			return nil, e
		}
		vn, e := d.find(p + "attn_v.weight")
		if e != nil {
			return nil, e
		}
		q := d.qScratch
		if e = d.matvecInto(qn, h, q); e != nil {
			return nil, e
		}
		k := d.kScratch
		if e = d.matvecInto(kn, h, k); e != nil {
			return nil, e
		}
		v := d.vScratch
		if e = d.matvecInto(vn, h, v); e != nil {
			return nil, e
		}
		if qnrm, ok := d.GGUF.Tensors[p+"attn_q_norm.weight"]; ok {
			_ = qnrm
			w, e := d.weight(p + "attn_q_norm.weight")
			if e != nil {
				return nil, e
			}
			for head := 0; head < d.Heads; head++ {
				start := head * d.HeadDim
				z, e := rms(q[start:start+d.HeadDim], w, d.Epsilon)
				if e != nil {
					return nil, e
				}
				copy(q[start:start+d.HeadDim], z)
			}
		}
		if _, ok := d.GGUF.Tensors[p+"attn_k_norm.weight"]; ok {
			w, e := d.weight(p + "attn_k_norm.weight")
			if e != nil {
				return nil, e
			}
			for head := 0; head < d.KVHeads; head++ {
				start := head * d.HeadDim
				z, e := rms(k[start:start+d.HeadDim], w, d.Epsilon)
				if e != nil {
					return nil, e
				}
				copy(k[start:start+d.HeadDim], z)
			}
		}
		for head := 0; head < d.Heads; head++ {
			d.applyRopeHead(q[head*d.HeadDim:(head+1)*d.HeadDim], position)
		}
		for head := 0; head < d.KVHeads; head++ {
			d.applyRopeHead(k[head*d.HeadDim:(head+1)*d.HeadDim], position)
		}
		cacheOff := position * kvWidth
		copy(d.kCache[layer][cacheOff:cacheOff+kvWidth], k)
		copy(d.vCache[layer][cacheOff:cacheOff+kvWidth], v)
		start := 0
		if d.SlidingWindow > 0 && position+1 > d.SlidingWindow {
			start = position + 1 - d.SlidingWindow
		}
		att := d.attnOutput
		clear(att)
		for head := 0; head < d.Heads; head++ {
			kvh := head / group
			qhead := q[head*d.HeadDim : (head+1)*d.HeadDim]
			scores := d.attnScores[:position+1-start]
			maxScore := math.Inf(-1)
			for pos := start; pos <= position; pos++ {
				base := pos*kvWidth + kvh*d.HeadDim
				var dot float64
				for j := 0; j < d.HeadDim; j++ {
					dot += float64(qhead[j]) * float64(d.kCache[layer][base+j])
				}
				scores[pos-start] = dot / math.Sqrt(float64(d.HeadDim))
				if scores[pos-start] > maxScore {
					maxScore = scores[pos-start]
				}
			}
			var total float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - maxScore)
				total += scores[i]
			}
			for pos := start; pos <= position; pos++ {
				prob := float32(scores[pos-start] / total)
				base := pos*kvWidth + kvh*d.HeadDim
				for j := 0; j < d.HeadDim; j++ {
					att[head*d.HeadDim+j] += prob * d.vCache[layer][base+j]
				}
			}
		}
		on, e := d.find(p + "attn_output.weight")
		if e != nil {
			return nil, e
		}
		ao := d.attnProjScratch
		if e = d.matvecInto(on, att, ao); e != nil {
			return nil, e
		}
		for i := range x {
			x[i] = pre[i] + ao[i]
		}
		ffnName := "ffn_norm.weight"
		if d.Arch == "qwen3" {
			ffnName = "post_attention_norm.weight"
		}
		fn, e := d.find(p + ffnName)
		if e != nil {
			return nil, e
		}
		fw, e := d.weight(fn)
		if e != nil {
			return nil, e
		}
		copy(pre, x)
		if e = rmsInPlace(x, fw, d.Epsilon); e != nil {
			return nil, e
		}
		h = x
		gn, e := d.find(p + "ffn_gate.weight")
		if e != nil {
			return nil, e
		}
		un, e := d.find(p + "ffn_up.weight")
		if e != nil {
			return nil, e
		}
		dn, e := d.find(p + "ffn_down.weight")
		if e != nil {
			return nil, e
		}
		gate := d.gateScratch
		if e = d.matvecInto(gn, h, gate); e != nil {
			return nil, e
		}
		up := d.upScratch
		if e = d.matvecInto(un, h, up); e != nil {
			return nil, e
		}
		for i := range gate {
			gate[i] = gate[i] * sigmoid(gate[i]) * up[i]
		}
		down := d.downScratch
		if e = d.matvecInto(dn, gate, down); e != nil {
			return nil, e
		}
		for i := range x {
			x[i] = pre[i] + down[i]
		}
	}
	outName, e := d.find("output_norm.weight", "norm.weight")
	if e != nil {
		return nil, e
	}
	ow, e := d.weight(outName)
	if e != nil {
		return nil, e
	}
	if e = rmsInPlace(x, ow, d.Epsilon); e != nil {
		return nil, e
	}
	head, ok := d.GGUF.Tensors["output.weight"]
	if ok {
		_ = head
		return d.matvec("output.weight", x)
	}
	return d.GGUF.MatVec(emb, x, 0)
}

func (d *Dense) Reset() {
	// New tokens overwrite their slots before attention reads them. Do not
	// zero hundreds of MiB of KV cache on every chat turn.
}

type scoredIndex struct {
	index int
	score float32
}

// topCandidates uses a bounded min-heap instead of sorting the full 250k
// vocabulary for every generated token.
func topCandidates(x []float32, k int) []scoredIndex {
	if k > len(x) {
		k = len(x)
	}
	h := make([]scoredIndex, 0, k)
	less := func(a, b scoredIndex) bool { return a.score < b.score }
	for i, score := range x {
		item := scoredIndex{i, score}
		if len(h) < k {
			h = append(h, item)
			j := len(h) - 1
			for j > 0 {
				p := (j - 1) / 2
				if !less(h[j], h[p]) {
					break
				}
				h[j], h[p] = h[p], h[j]
				j = p
			}
			continue
		}
		if k == 0 || !less(h[0], item) {
			continue
		}
		h[0] = item
		for j := 0; ; {
			l := j*2 + 1
			r := l + 1
			small := j
			if l < len(h) && less(h[l], h[small]) {
				small = l
			}
			if r < len(h) && less(h[r], h[small]) {
				small = r
			}
			if small == j {
				break
			}
			h[j], h[small] = h[small], h[j]
			j = small
		}
	}
	sort.Slice(h, func(i, j int) bool { return h[i].score > h[j].score })
	return h
}

func sample(logits []float32, history []int, temperature, topP, repetition float64, topK int, exempt map[int]bool, rng *rand.Rand) (int, error) {
	if len(logits) == 0 {
		return 0, errors.New("empty logits")
	}
	if math.IsNaN(temperature) || math.IsInf(temperature, 0) || math.IsNaN(topP) || math.IsInf(topP, 0) || topP <= 0 || topP > 1 || repetition <= 0 || math.IsNaN(repetition) || math.IsInf(repetition, 0) || topK < 0 {
		return 0, errors.New("invalid sampling parameters")
	}
	// Greedy decoding with a neutral repetition penalty is a read-only argmax.
	// Avoid copying a potentially 250k-element vocabulary and allocating the
	// per-token history map; this path is shared by Dense, Qwen3.5 and ZAYA.
	if temperature <= 0 && repetition == 1 {
		best := -1
		for i, value := range logits {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return 0, errors.New("model produced non-finite logits")
			}
			if best < 0 || value > logits[best] {
				best = i
			}
		}
		return best, nil
	}
	x := append([]float32(nil), logits...)
	for _, value := range x {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, errors.New("model produced non-finite logits")
		}
	}
	seen := map[int]bool{}
	for _, id := range history {
		if seen[id] || exempt[id] {
			continue
		}
		seen[id] = true
		if id >= 0 && id < len(x) {
			if x[id] < 0 {
				x[id] *= float32(repetition)
			} else {
				x[id] /= float32(repetition)
			}
		}
	}
	if temperature <= 0 {
		best := 0
		for i := 1; i < len(x); i++ {
			if x[i] > x[best] {
				best = i
			}
		}
		return best, nil
	}
	for i := range x {
		x[i] /= float32(temperature)
	}
	maxLogit := float32(math.Inf(-1))
	for _, v := range x {
		if v > maxLogit {
			maxLogit = v
		}
	}
	// With topK enabled, only the selected candidates participate in the
	// denominator and draw. Avoid allocating/exp()'ing the entire vocabulary.
	// Keep the full-vocabulary path unchanged when topK is disabled: top-p
	// needs the total probability mass, and unrestricted sampling needs all
	// weights in vocabulary order.
	if topK == 0 {
		weights := make([]float64, len(x))
		var total float64
		for i, v := range x {
			weights[i] = math.Exp(float64(v - maxLogit))
			total += weights[i]
		}
		if topP >= 1 {
			target := rng.Float64() * total
			for i, w := range weights {
				target -= w
				if target <= 0 {
					return i, nil
				}
			}
			return len(weights) - 1, nil
		}
		k := 256
		if k > len(x) {
			k = len(x)
		}
		var candidates []scoredIndex
		for {
			candidates = topCandidates(x, k)
			var mass float64
			for _, c := range candidates {
				mass += weights[c.index]
			}
			if mass/total >= topP || k == len(x) {
				break
			}
			k *= 2
			if k > len(x) {
				k = len(x)
			}
		}
		limit := len(candidates)
		if topP < 1 {
			var cumulative float64
			limit = 0
			for limit < len(candidates) {
				cumulative += weights[candidates[limit].index] / total
				limit++
				if cumulative >= topP {
					break
				}
			}
		}
		var mass float64
		for i := 0; i < limit; i++ {
			mass += weights[candidates[i].index]
		}
		target := rng.Float64() * mass
		for i := 0; i < limit; i++ {
			target -= weights[candidates[i].index]
			if target <= 0 {
				return candidates[i].index, nil
			}
		}
		return candidates[limit-1].index, nil
	}

	k := topK
	if k > len(x) {
		k = len(x)
	}
	candidates := topCandidates(x, k)
	weights := make([]float64, len(candidates))
	var denominator float64
	for i, c := range candidates {
		weights[i] = math.Exp(float64(x[c.index] - maxLogit))
		denominator += weights[i]
	}
	limit := len(candidates)
	if topP < 1 {
		var cumulative float64
		limit = 0
		for limit < len(candidates) {
			cumulative += weights[limit] / denominator
			limit++
			if cumulative >= topP {
				break
			}
		}
	}
	var mass float64
	for i := 0; i < limit; i++ {
		mass += weights[i]
	}
	target := rng.Float64() * mass
	for i := 0; i < limit; i++ {
		target -= weights[i]
		if target <= 0 {
			return candidates[i].index, nil
		}
	}
	return candidates[limit-1].index, nil
}

func (d *Dense) Generate(ctx context.Context, prompt []int, tok *tokenizer.Tokenizer, emit func(string), temperature, topP, repetition float64, topK, maxNew int) error {
	if tok == nil || emit == nil {
		return errors.New("tokenizer and emit callback are required")
	}
	if maxNew < 0 {
		return errors.New("max_new cannot be negative")
	}
	d.Reset()
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{tok.BOS}
	}
	if len(ids) > d.MaxSeq {
		ids = ids[len(ids)-d.MaxSeq:]
	}
	started := time.Now()
	var logits []float32
	var err error
	if d.Arch == "llama" && (d.RopeScaling == "none" || d.RopeScaling == "") && d.RopeFactor <= 1 {
		logits, err = d.ForwardSequence(ids, ctx)
		if err != nil {
			if errors.Is(err, context.Canceled) {
				return nil
			}
			return err
		}
	} else {
		for pos, id := range ids {
			select {
			case <-ctx.Done():
				return nil
			default:
			}
			logits, err = d.Forward(id, pos)
			if err != nil {
				return err
			}
		}
	}
	d.lastPrefill = time.Since(started)
	d.lastGenerated = 0
	decoder := tok.NewDecoder()
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	for i := 0; i < maxNew; i++ {
		select {
		case <-ctx.Done():
			tail := decoder.Flush()
			if tail != "" {
				emit(tail)
			}
			return nil
		default:
		}
		if len(ids) >= d.MaxSeq {
			return nil
		}
		next, e := sample(logits, ids, temperature, topP, repetition, topK, tok.StopIDs, rng)
		if e != nil {
			return e
		}
		if tok.StopIDs[next] {
			tail := decoder.Flush()
			if tail != "" {
				emit(tail)
			}
			return nil
		}
		ids = append(ids, next)
		d.lastGenerated++
		piece := tok.DecodeToken(next, decoder)
		if piece != "" {
			emit(piece)
		}
		if i+1 >= maxNew {
			tail := decoder.Flush()
			if tail != "" {
				emit(tail)
			}
			return nil
		}
		logits, err = d.Forward(next, len(ids)-1)
		if err != nil {
			return err
		}
	}
	tail := decoder.Flush()
	if tail != "" {
		emit(tail)
	}
	return nil
}

func (d *Dense) LastPrefill() time.Duration { return d.lastPrefill }
func (d *Dense) LastGenerated() int         { return d.lastGenerated }
