// Package model contains architecture-specific inference implementations.
package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"slices"
	"strings"
	"time"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

type denseLayerNames struct {
	prefix                           string
	attnNorm, attnQ, attnK, attnV    string
	attnQNorm, attnKNorm             string
	attnOut                          string
	ffnNorm, ffnGate, ffnUp, ffnDown string
}

type samplerScratch struct {
	x       []float32
	weights []float64
	heap    []scoredIndex
	seen    []uint32
	seenGen uint32
}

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
	xScratch                                                       []float32
	qScratch, kScratch, vScratch                                   []float32
	attnProjScratch, gateScratch, upScratch, downScratch           []float32
	residualScratch                                                []float32
	logitsScratch                                                  []float32
	embeddingRaw                                                   []byte
	embeddingDataTried                                             bool
	embeddingPacked                                                []byte
	embName, outNormName                                           string
	hasOutputWeight                                                bool
	layerNames                                                     []denseLayerNames
	biasNames                                                      map[string]string
	seqScratch                                                     denseSequenceScratch
	sampleScratch                                                  samplerScratch
	cachedIDs                                                      []int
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
	if _, ok := g.Tensors["token_embd.weight"]; ok {
		d.embName = "token_embd.weight"
	} else if _, ok := g.Tensors["tok_embeddings.weight"]; ok {
		d.embName = "tok_embeddings.weight"
	} else {
		return nil, errors.New("missing token embedding tensor")
	}
	if _, ok := g.Tensors["output_norm.weight"]; ok {
		d.outNormName = "output_norm.weight"
	} else if _, ok := g.Tensors["norm.weight"]; ok {
		d.outNormName = "norm.weight"
	} else {
		return nil, errors.New("missing output norm tensor")
	}
	_, d.hasOutputWeight = g.Tensors["output.weight"]
	logitsRows := d.Vocab
	if d.hasOutputWeight {
		if t := g.Tensors["output.weight"]; len(t.Shape) == 2 && t.Shape[0] > 0 && t.Shape[0] <= uint64(math.MaxInt) {
			logitsRows = int(t.Shape[0])
		}
	} else if t := g.Tensors[d.embName]; len(t.Shape) == 2 && t.Shape[0] > 0 && t.Shape[0] <= uint64(math.MaxInt) {
		logitsRows = int(t.Shape[0])
	}
	d.biasNames = make(map[string]string)
	for name := range g.Tensors {
		if strings.HasSuffix(name, "weight") {
			bias := strings.TrimSuffix(name, "weight") + "bias"
			if _, ok := g.Tensors[bias]; ok {
				d.biasNames[name] = bias
			}
		}
	}
	ffnNormSuffix := "ffn_norm.weight"
	if d.Arch == "qwen3" {
		ffnNormSuffix = "post_attention_norm.weight"
	}
	d.layerNames = make([]denseLayerNames, d.Layers)
	for i := 0; i < d.Layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		ln := denseLayerNames{
			prefix:   p,
			attnNorm: p + "attn_norm.weight",
			attnQ:    p + "attn_q.weight",
			attnK:    p + "attn_k.weight",
			attnV:    p + "attn_v.weight",
			attnOut:  p + "attn_output.weight",
			ffnNorm:  p + ffnNormSuffix,
			ffnGate:  p + "ffn_gate.weight",
			ffnUp:    p + "ffn_up.weight",
			ffnDown:  p + "ffn_down.weight",
		}
		if _, ok := g.Tensors[p+"attn_q_norm.weight"]; ok {
			ln.attnQNorm = p + "attn_q_norm.weight"
		}
		if _, ok := g.Tensors[p+"attn_k_norm.weight"]; ok {
			ln.attnKNorm = p + "attn_k_norm.weight"
		}
		d.layerNames[i] = ln
	}
	d.kCache = make([][]float32, d.Layers)
	d.vCache = make([][]float32, d.Layers)
	d.attnScores = make([]float64, maxSeq)
	d.attnOutput = make([]float32, d.Dim)
	cacheWidth := d.KVHeads * d.HeadDim
	d.xScratch = make([]float32, d.Dim)
	d.qScratch = make([]float32, d.Dim)
	d.kScratch = make([]float32, cacheWidth)
	d.vScratch = make([]float32, cacheWidth)
	d.attnProjScratch = make([]float32, d.Dim)
	d.gateScratch = make([]float32, d.FFN)
	d.upScratch = make([]float32, d.FFN)
	d.downScratch = make([]float32, d.Dim)
	d.residualScratch = make([]float32, d.Dim)
	d.logitsScratch = make([]float32, logitsRows)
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
func (d *Dense) embeddingRowBytes(name string, row int) ([]byte, uint32, int, error) {
	t, ok := d.GGUF.Tensors[name]
	if !ok {
		return nil, 0, 0, fmt.Errorf("missing tensor %q", name)
	}
	if len(t.Shape) != 2 || row < 0 || uint64(row) >= t.Shape[0] {
		return nil, 0, 0, fmt.Errorf("%s: invalid embedding row %d", name, row)
	}
	block, bpb, e := gguf.BlockLayout(t.Type)
	if e != nil {
		return nil, 0, 0, e
	}
	cols := t.Shape[1]
	if cols%block != 0 || cols > uint64(math.MaxInt) {
		return nil, 0, 0, fmt.Errorf("%s: row width not block aligned", name)
	}
	rowBytes := cols / block * bpb
	if !d.embeddingDataTried && name == d.embName {
		raw, err := d.GGUF.TensorData(name)
		if err != nil {
			return nil, 0, 0, err
		}
		d.embeddingRaw = raw
		d.embeddingDataTried = true
	}
	start := uint64(row) * rowBytes
	if start > t.Bytes || rowBytes > t.Bytes-start || rowBytes > uint64(math.MaxInt) {
		return nil, 0, 0, fmt.Errorf("%s: invalid embedding row %d", name, row)
	}
	if name == d.embName && len(d.embeddingRaw) > 0 {
		if start > uint64(len(d.embeddingRaw)) || rowBytes > uint64(len(d.embeddingRaw))-start {
			return nil, 0, 0, fmt.Errorf("%s: mapped embedding row %d out of range", name, row)
		}
		return d.embeddingRaw[int(start) : int(start)+int(rowBytes)], t.Type, int(cols), nil
	}
	if cap(d.embeddingPacked) < int(rowBytes) {
		d.embeddingPacked = make([]byte, int(rowBytes))
	}
	raw := d.embeddingPacked[:int(rowBytes)]
	if e = d.GGUF.ReadAt(name, start, raw); e != nil {
		return nil, 0, 0, e
	}
	return raw, t.Type, int(cols), nil
}

func (d *Dense) row(name string, row int) ([]float32, error) {
	raw, typ, cols, err := d.embeddingRowBytes(name, row)
	if err != nil {
		return nil, err
	}
	return gguf.Dequantize(raw, typ, cols)
}

func (d *Dense) rowInto(name string, row int, dst []float32) error {
	raw, typ, cols, err := d.embeddingRowBytes(name, row)
	if err != nil {
		return err
	}
	if len(dst) != cols {
		return fmt.Errorf("%s: destination width %d, expected %d", name, len(dst), cols)
	}
	return gguf.DequantizeInto(raw, typ, dst)
}

func (d *Dense) biasName(name string) string {
	if d.biasNames != nil {
		return d.biasNames[name]
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := d.GGUF.Tensors[bias]; ok {
		return bias
	}
	return ""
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
	if bias := d.biasName(name); bias != "" {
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

func rmsInto(x, w []float32, eps float64, dst []float32) error {
	if len(x) != len(w) || len(x) == 0 || len(dst) != len(x) {
		return errors.New("RMSNorm shape mismatch")
	}
	var sum float64
	for _, v := range x {
		sum += float64(v) * float64(v)
	}
	scale := 1 / math.Sqrt(sum/float64(len(x))+eps)
	for i := range x {
		dst[i] = float32(float64(x[i]) * scale * float64(w[i]))
	}
	return nil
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
	logits, err := d.forward(token, position, true)
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), logits...), nil
}

func (d *Dense) forward(token, position int, computeLogits bool) ([]float32, error) {
	if position < 0 || position >= d.MaxSeq {
		return nil, fmt.Errorf("position %d outside context [0,%d)", position, d.MaxSeq)
	}
	if position == 0 && len(d.cachedIDs) > 0 {
		d.cachedIDs = d.cachedIDs[:0]
	}
	prevLen := len(d.cachedIDs)
	wasSequential := position == prevLen
	d.cachedIDs = d.cachedIDs[:0]
	emb := d.embName
	if emb == "" {
		var e error
		emb, e = d.find("token_embd.weight", "tok_embeddings.weight")
		if e != nil {
			return nil, e
		}
	}
	x := d.xScratch
	if len(x) != d.Dim {
		x = make([]float32, d.Dim)
		d.xScratch = x
	}
	if e := d.rowInto(emb, token, x); e != nil {
		return nil, e
	}
	group := d.Heads / d.KVHeads
	kvWidth := d.KVHeads * d.HeadDim
	invSqrtHead := 1 / math.Sqrt(float64(d.HeadDim))
	for layer := 0; layer < d.Layers; layer++ {
		ln := d.layerNames[layer]
		pre := d.residualScratch
		copy(pre, x)
		nw, e := d.weight(ln.attnNorm)
		if e != nil {
			return nil, e
		}
		h := x
		if e = rmsInPlace(h, nw, d.Epsilon); e != nil {
			return nil, e
		}
		q := d.qScratch
		if e = d.matvecInto(ln.attnQ, h, q); e != nil {
			return nil, e
		}
		k := d.kScratch
		if e = d.matvecInto(ln.attnK, h, k); e != nil {
			return nil, e
		}
		v := d.vScratch
		if e = d.matvecInto(ln.attnV, h, v); e != nil {
			return nil, e
		}
		if ln.attnQNorm != "" {
			w, e := d.weight(ln.attnQNorm)
			if e != nil {
				return nil, e
			}
			for head := 0; head < d.Heads; head++ {
				start := head * d.HeadDim
				if e := rmsInPlace(q[start:start+d.HeadDim], w, d.Epsilon); e != nil {
					return nil, e
				}
			}
		}
		if ln.attnKNorm != "" {
			w, e := d.weight(ln.attnKNorm)
			if e != nil {
				return nil, e
			}
			for head := 0; head < d.KVHeads; head++ {
				start := head * d.HeadDim
				if e := rmsInPlace(k[start:start+d.HeadDim], w, d.Epsilon); e != nil {
					return nil, e
				}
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
		if !computeLogits && layer == d.Layers-1 {
			if wasSequential {
				d.cachedIDs = append(d.cachedIDs[:prevLen], token)
			}
			return nil, nil
		}
		start := 0
		if d.SlidingWindow > 0 && position+1 > d.SlidingWindow {
			start = position + 1 - d.SlidingWindow
		}
		att := d.attnOutput
		clear(att)
		kLayer := d.kCache[layer]
		vLayer := d.vCache[layer]
		for head := 0; head < d.Heads; head++ {
			kvh := head / group
			qhead := q[head*d.HeadDim : (head+1)*d.HeadDim]
			scores := d.attnScores[:position+1-start]
			maxScore := math.Inf(-1)
			for pos := start; pos <= position; pos++ {
				base := pos*kvWidth + kvh*d.HeadDim
				var dot float64
				for j := 0; j < d.HeadDim; j++ {
					dot += float64(qhead[j]) * float64(kLayer[base+j])
				}
				s := dot * invSqrtHead
				scores[pos-start] = s
				if s > maxScore {
					maxScore = s
				}
			}
			var total float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - maxScore)
				total += scores[i]
			}
			attHead := att[head*d.HeadDim : (head+1)*d.HeadDim]
			for pos := start; pos <= position; pos++ {
				prob := float32(scores[pos-start] / total)
				base := pos*kvWidth + kvh*d.HeadDim
				for j := 0; j < d.HeadDim; j++ {
					attHead[j] += prob * vLayer[base+j]
				}
			}
		}
		ao := d.attnProjScratch
		if e := d.matvecInto(ln.attnOut, att, ao); e != nil {
			return nil, e
		}
		for i := range x {
			x[i] = pre[i] + ao[i]
		}
		fw, e := d.weight(ln.ffnNorm)
		if e != nil {
			return nil, e
		}
		copy(pre, x)
		if e = rmsInPlace(x, fw, d.Epsilon); e != nil {
			return nil, e
		}
		h = x
		gate := d.gateScratch
		if e = d.matvecInto(ln.ffnGate, h, gate); e != nil {
			return nil, e
		}
		up := d.upScratch
		if e = d.matvecInto(ln.ffnUp, h, up); e != nil {
			return nil, e
		}
		for i := range gate {
			gate[i] = gate[i] * sigmoid(gate[i]) * up[i]
		}
		down := d.downScratch
		if e = d.matvecInto(ln.ffnDown, gate, down); e != nil {
			return nil, e
		}
		for i := range x {
			x[i] = pre[i] + down[i]
		}
	}
	ow, e := d.weight(d.outNormName)
	if e != nil {
		return nil, e
	}
	if e = rmsInPlace(x, ow, d.Epsilon); e != nil {
		return nil, e
	}
	outName := emb
	if d.hasOutputWeight {
		outName = "output.weight"
	}
	t := d.GGUF.Tensors[outName]
	rows := int(t.Shape[0])
	if cap(d.logitsScratch) < rows {
		d.logitsScratch = make([]float32, rows)
	}
	dst := d.logitsScratch[:rows]
	if d.hasOutputWeight {
		if err := d.matvecInto("output.weight", x, dst); err != nil {
			return nil, err
		}
		if wasSequential {
			d.cachedIDs = append(d.cachedIDs[:prevLen], token)
		}
		return dst, nil
	}
	if err := d.GGUF.MatVecInto(emb, x, 0, dst); err != nil {
		return nil, err
	}
	if wasSequential {
		d.cachedIDs = append(d.cachedIDs[:prevLen], token)
	}
	return dst, nil
}

func (d *Dense) Reset() {
	// New tokens overwrite their slots before attention reads them. Do not
	// zero hundreds of MiB of KV cache on every chat turn; dropping cachedIDs
	// is sufficient to force fresh KV writes from position 0.
	d.lastPrefill = 0
	d.lastGenerated = 0
	d.cachedIDs = d.cachedIDs[:0]
}

type scoredIndex struct {
	index int
	score float32
}

// topCandidates uses a bounded min-heap instead of sorting the full 250k
// vocabulary for every generated token.
func topCandidates(x []float32, k int) []scoredIndex {
	return topCandidatesInto(x, k, nil)
}

func topCandidatesInto(x []float32, k int, buf []scoredIndex) []scoredIndex {
	if k > len(x) {
		k = len(x)
	}
	var h []scoredIndex
	if cap(buf) >= k {
		h = buf[:0]
	} else {
		h = make([]scoredIndex, 0, k)
	}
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
	slices.SortFunc(h, func(a, b scoredIndex) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		return 0
	})
	return h
}

func sample(logits []float32, history []int, temperature, topP, repetition float64, topK int, exempt map[int]bool, rng *rand.Rand) (int, error) {
	return sampleWithScratch(logits, history, temperature, topP, repetition, topK, exempt, rng, nil)
}

func sampleWithScratch(logits []float32, history []int, temperature, topP, repetition float64, topK int, exempt map[int]bool, rng *rand.Rand, scratch *samplerScratch) (int, error) {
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
	var x []float32
	if scratch != nil {
		if cap(scratch.x) < len(logits) {
			scratch.x = make([]float32, len(logits))
		}
		x = scratch.x[:len(logits)]
		copy(x, logits)
	} else {
		x = append([]float32(nil), logits...)
	}
	for _, value := range x {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			return 0, errors.New("model produced non-finite logits")
		}
	}
	if repetition != 1 && len(history) > 0 {
		var seen []uint32
		var gen uint32
		if scratch != nil {
			if cap(scratch.seen) < len(x) {
				scratch.seen = make([]uint32, len(x))
				scratch.seenGen = 0
			}
			seen = scratch.seen[:len(x)]
			scratch.seenGen++
			if scratch.seenGen == 0 {
				clear(seen)
				scratch.seenGen = 1
			}
			gen = scratch.seenGen
		} else {
			seen = make([]uint32, len(x))
			gen = 1
		}
		rep32 := float32(repetition)
		for _, id := range history {
			if id < 0 || id >= len(x) || seen[id] == gen || exempt[id] {
				continue
			}
			seen[id] = gen
			if x[id] < 0 {
				x[id] *= rep32
			} else {
				x[id] /= rep32
			}
		}
	}
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	if temperature <= 0 {
		return best, nil
	}
	temp32 := float32(temperature)
	overflow := temp32 <= 0 || math.IsNaN(float64(temp32)) || math.IsInf(float64(temp32), 0)
	maxLogit := float32(math.Inf(-1))
	if !overflow {
		for i := range x {
			v := x[i] / temp32
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				overflow = true
				break
			}
			x[i] = v
			if v > maxLogit {
				maxLogit = v
			}
		}
	}
	if overflow {
		return best, nil
	}
	// With topK enabled, only the selected candidates participate in the
	// denominator and draw. Avoid allocating/exp()'ing the entire vocabulary.
	// Keep the full-vocabulary path unchanged when topK is disabled: top-p
	// needs the total probability mass, and unrestricted sampling needs all
	// weights in vocabulary order.
	if topK == 0 {
		var weights []float64
		if scratch != nil {
			if cap(scratch.weights) < len(x) {
				scratch.weights = make([]float64, len(x))
			}
			weights = scratch.weights[:len(x)]
		} else {
			weights = make([]float64, len(x))
		}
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
			var buf []scoredIndex
			if scratch != nil {
				if cap(scratch.heap) < k {
					scratch.heap = make([]scoredIndex, k)
				}
				buf = scratch.heap[:0]
			}
			candidates = topCandidatesInto(x, k, buf)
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
	var heapBuf []scoredIndex
	if scratch != nil {
		if cap(scratch.heap) < k {
			scratch.heap = make([]scoredIndex, k)
		}
		heapBuf = scratch.heap[:0]
	}
	candidates := topCandidatesInto(x, k, heapBuf)
	var weights []float64
	if scratch != nil {
		if cap(scratch.weights) < len(candidates) {
			scratch.weights = make([]float64, len(candidates))
		}
		weights = scratch.weights[:len(candidates)]
	} else {
		weights = make([]float64, len(candidates))
	}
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
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{tok.BOS}
	}
	trimmed := false
	if len(ids) > d.MaxSeq {
		ids = ids[len(ids)-d.MaxSeq:]
		trimmed = true
	}
	startPos := 0
	if !trimmed && os.Getenv("LOCALAI_DISABLE_PREFIX_CACHE") != "1" {
		if prefix := commonPrefixLen(d.cachedIDs, ids); prefix > 0 && prefix < len(ids) {
			d.cachedIDs = d.cachedIDs[:prefix]
			startPos = prefix
		}
	}
	if startPos == 0 {
		d.Reset()
	}
	started := time.Now()
	var logits []float32
	var err error
	suffix := ids[startPos:]
	if len(suffix) > 1 {
		logits, err = d.forwardSequenceAt(suffix, startPos, ctx)
		if err != nil {
			d.Reset()
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
	} else {
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		logits, err = d.forward(suffix[0], startPos, true)
		if err != nil {
			d.Reset()
			return err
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
			tail := decoder.Flush()
			if tail != "" {
				emit(tail)
			}
			return nil
		}
		next, e := sampleWithScratch(logits, ids, temperature, topP, repetition, topK, tok.StopIDs, rng, &d.sampleScratch)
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
		logits, err = d.forward(next, len(ids)-1, true)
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
