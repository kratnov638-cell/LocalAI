package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"strings"
	"time"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

// Qwen35 is the text-only Qwen3.5 hybrid decoder. Vision tensors are ignored;
// the text stack uses full attention every fullAttentionInterval layers and
// Gated DeltaNet in the remaining layers.
type Qwen35 struct {
	GGUF                                               *gguf.File
	Layers, Dim, FFN, Heads, KVHeads, HeadDim, RopeDim int
	KeyHeads, KeyDim, ValueHeads, ValueDim, ConvKernel int
	Epsilon, RopeBase                                  float64
	MaxSeq, cacheLen                                   int
	lastPrefill                                        time.Duration
	lastGenerated                                      int
	full                                               map[int]bool
	kCache, vCache                                     map[int][]float32
	convState                                          map[int][]float32 // [kernel-1][qkv_width]
	recurrent                                          map[int][]float32 // [value_head][key_dim][value_dim]
	weights                                            map[string][]float32
}

func NewQwen35(g *gguf.File, maxSeq int) (*Qwen35, error) {
	if maxSeq < 1 {
		return nil, errors.New("max context must be positive")
	}
	m := g.Metadata
	arch, _ := m["general.architecture"].(string)
	if arch != "qwen35" && arch != "qwen3.5" {
		return nil, fmt.Errorf("Qwen35 requires qwen35 architecture, got %q", arch)
	}
	prefix := "qwen35."
	for k := range m {
		if strings.HasPrefix(k, "qwen3.5.") {
			prefix = "qwen3.5."
			break
		}
	}
	meta := func(k string, d float64) float64 { return number(m[prefix+k], d) }
	d := &Qwen35{GGUF: g, MaxSeq: maxSeq, weights: map[string][]float32{}, full: map[int]bool{}, kCache: map[int][]float32{}, vCache: map[int][]float32{}, convState: map[int][]float32{}, recurrent: map[int][]float32{}}
	d.Layers = int(meta("block_count", 0))
	d.Dim = int(meta("embedding_length", 0))
	d.FFN = int(meta("feed_forward_length", 0))
	d.Heads = int(meta("attention.head_count", 0))
	d.KVHeads = integerMax(m[prefix+"attention.head_count_kv"], int(meta("attention.head_count", 0)))
	d.HeadDim = int(meta("attention.key_length", 0))
	d.RopeDim = int(meta("rope.dimension_count", float64(d.HeadDim)))
	d.RopeBase = meta("rope.freq_base", 10_000_000)
	d.Epsilon = meta("attention.layer_norm_rms_epsilon", 1e-6)
	d.ConvKernel = int(meta("ssm.conv_kernel", 4))
	d.KeyHeads = int(meta("ssm.group_count", 16))
	d.KeyDim = int(meta("ssm.state_size", 128))
	inner := int(meta("ssm.inner_size", 4096))
	d.ValueDim = d.KeyDim
	if d.ValueDim <= 0 || inner%d.ValueDim != 0 {
		return nil, errors.New("Qwen3.5 invalid SSM inner_size/state_size")
	}
	d.ValueHeads = inner / d.ValueDim
	if d.Layers <= 0 || d.Dim <= 0 || d.FFN <= 0 || d.Heads <= 0 || d.KVHeads <= 0 || d.HeadDim <= 0 || d.Heads*d.HeadDim != d.Dim || d.Heads%d.KVHeads != 0 || d.ConvKernel < 2 || d.KeyHeads <= 0 || d.KeyDim <= 0 || d.ValueHeads%d.KeyHeads != 0 {
		return nil, errors.New("Qwen3.5 invalid or incompatible model dimensions")
	}
	if d.RopeDim <= 0 || d.RopeDim > d.HeadDim {
		return nil, errors.New("Qwen3.5 invalid rotary dimension")
	}
	interval := int(meta("full_attention_interval", 0))
	if interval <= 0 {
		return nil, errors.New("Qwen3.5 missing full_attention_interval")
	}
	if _, ok := m["tokenizer.ggml.tokens"].([]any); !ok {
		return nil, errors.New("Qwen3.5 missing tokenizer vocabulary")
	}
	for layer := 0; layer < d.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		valueWidth := d.ValueHeads * d.ValueDim
		shape := func(name string, want ...uint64) error {
			t, ok := g.Tensors[p+name]
			if !ok {
				return fmt.Errorf("missing %s%s", p, name)
			}
			if len(t.Shape) != len(want) {
				return fmt.Errorf("%s%s rank mismatch: got %v want %v", p, name, t.Shape, want)
			}
			for i := range want {
				if t.Shape[i] != want[i] {
					return fmt.Errorf("%s%s shape mismatch: got %v want %v", p, name, t.Shape, want)
				}
			}
			return nil
		}
		_, hasQ := g.Tensors[p+"attn_q.weight"]
		_, hasQKV := g.Tensors[p+"attn_qkv.weight"]
		isFull := hasQ
		isLinear := hasQKV
		if isFull == isLinear || isFull != ((layer+1)%interval == 0) {
			return nil, fmt.Errorf("Qwen3.5 layer %d has incomplete or unexpected attention layout", layer)
		}
		if isFull {
			d.full[layer] = true
			for _, name := range []string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight"} {
				if _, ok := g.Tensors[p+name]; !ok {
					return nil, fmt.Errorf("missing %s%s", p, name)
				}
			}
			for _, spec := range []struct {
				name string
				dims []uint64
			}{
				{"attn_q.weight", []uint64{uint64(2 * d.Heads * d.HeadDim), uint64(d.Dim)}},
				{"attn_k.weight", []uint64{uint64(d.KVHeads * d.HeadDim), uint64(d.Dim)}},
				{"attn_v.weight", []uint64{uint64(d.KVHeads * d.HeadDim), uint64(d.Dim)}},
				{"attn_output.weight", []uint64{uint64(d.Dim), uint64(d.Dim)}},
				{"attn_q_norm.weight", []uint64{uint64(d.HeadDim)}}, {"attn_k_norm.weight", []uint64{uint64(d.HeadDim)}},
			} {
				if err := shape(spec.name, spec.dims...); err != nil {
					return nil, err
				}
			}
			width := maxSeq * d.KVHeads * d.HeadDim
			d.kCache[layer] = make([]float32, width)
			d.vCache[layer] = make([]float32, width)
		} else {
			for _, name := range []string{"attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight", "ssm_conv1d.weight", "ssm_a", "ssm_norm.weight", "ssm_out.weight"} {
				if _, ok := g.Tensors[p+name]; !ok {
					return nil, fmt.Errorf("missing %s%s", p, name)
				}
			}
			if _, ok := g.Tensors[p+"ssm_dt.bias"]; !ok {
				if _, ok = g.Tensors[p+"ssm_dt"]; !ok {
					return nil, fmt.Errorf("missing %sssm_dt.bias (or ssm_dt)", p)
				}
			}
			qkvWidth := 2*d.KeyHeads*d.KeyDim + d.ValueHeads*d.ValueDim
			if int(g.Tensors[p+"attn_qkv.weight"].Shape[0]) != qkvWidth {
				return nil, fmt.Errorf("%sattn_qkv output width mismatch", p)
			}
			if len(g.Tensors[p+"ssm_conv1d.weight"].Shape) != 2 || int(g.Tensors[p+"ssm_conv1d.weight"].Shape[0]) != qkvWidth || int(g.Tensors[p+"ssm_conv1d.weight"].Shape[1]) != d.ConvKernel {
				return nil, fmt.Errorf("%sssm_conv1d shape mismatch", p)
			}
			for _, spec := range []struct {
				name string
				dims []uint64
			}{
				{"attn_qkv.weight", []uint64{uint64(qkvWidth), uint64(d.Dim)}},
				{"attn_gate.weight", []uint64{uint64(valueWidth), uint64(d.Dim)}},
				{"ssm_beta.weight", []uint64{uint64(d.ValueHeads), uint64(d.Dim)}},
				{"ssm_alpha.weight", []uint64{uint64(d.ValueHeads), uint64(d.Dim)}},
				{"ssm_norm.weight", []uint64{uint64(d.ValueDim)}},
				{"ssm_out.weight", []uint64{uint64(d.Dim), uint64(valueWidth)}},
				{"ssm_a", []uint64{uint64(d.ValueHeads)}},
			} {
				if err := shape(spec.name, spec.dims...); err != nil {
					return nil, err
				}
			}
			d.convState[layer] = make([]float32, (d.ConvKernel-1)*qkvWidth)
			d.recurrent[layer] = make([]float32, d.ValueHeads*d.KeyDim*d.ValueDim)
		}
		for _, name := range []string{"attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"} {
			if _, ok := g.Tensors[p+name]; !ok {
				return nil, fmt.Errorf("missing %s%s", p, name)
			}
		}
		for _, spec := range []struct {
			name string
			dims []uint64
		}{
			{"attn_norm.weight", []uint64{uint64(d.Dim)}}, {"post_attention_norm.weight", []uint64{uint64(d.Dim)}},
			{"ffn_gate.weight", []uint64{uint64(d.FFN), uint64(d.Dim)}}, {"ffn_up.weight", []uint64{uint64(d.FFN), uint64(d.Dim)}},
			{"ffn_down.weight", []uint64{uint64(d.Dim), uint64(d.FFN)}},
		} {
			if err := shape(spec.name, spec.dims...); err != nil {
				return nil, err
			}
		}
	}
	for _, name := range []string{"token_embd.weight", "output_norm.weight"} {
		if _, ok := g.Tensors[name]; !ok {
			return nil, fmt.Errorf("missing %s", name)
		}
	}
	return d, nil
}

func (d *Qwen35) weight(name string) ([]float32, error) {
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
	for _, v := range t.Shape {
		if v > uint64(math.MaxInt/n) {
			return nil, fmt.Errorf("%s too large", name)
		}
		n *= int(v)
	}
	w, e := gguf.Dequantize(raw, t.Type, n)
	if e != nil {
		return nil, e
	}
	d.weights[name] = w
	return w, nil
}

func (d *Qwen35) row(name string, row int) ([]float32, error) {
	t, ok := d.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 2 || row < 0 || uint64(row) >= t.Shape[0] {
		return nil, fmt.Errorf("%s: invalid embedding row %d", name, row)
	}
	block, bpb, err := gguf.BlockLayout(t.Type)
	if err != nil {
		return nil, err
	}
	cols := t.Shape[1]
	if cols%block != 0 {
		return nil, fmt.Errorf("%s: embedding row is not quantization-block aligned", name)
	}
	rowBytes := cols / block * bpb
	raw := make([]byte, int(rowBytes))
	if err := d.GGUF.ReadAt(name, uint64(row)*rowBytes, raw); err != nil {
		return nil, err
	}
	return gguf.Dequantize(raw, t.Type, int(cols))
}

func (d *Qwen35) mat(name string, x []float32) ([]float32, error) {
	y, e := d.GGUF.MatVec(name, x, 0)
	if e != nil {
		return nil, e
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := d.GGUF.Tensors[bias]; ok {
		b, e := d.weight(bias)
		if e != nil {
			return nil, e
		}
		if len(b) != len(y) {
			return nil, fmt.Errorf("%s bias mismatch", bias)
		}
		for i := range y {
			y[i] += b[i]
		}
	}
	return y, nil
}

// matBatch applies one GGUF matrix to a prompt batch. Short batches deliberately
// stay on MatVec: measurements on the target CPU show native GEMM overhead wins
// only once enough prompt positions share the packed weight read.
func (d *Qwen35) matBatch(name string, xs [][]float32) ([][]float32, error) {
	if len(xs) == 0 {
		return nil, errors.New("empty Qwen3.5 projection batch")
	}
	var out [][]float32
	var err error
	if len(xs) >= 4 {
		out, err = d.GGUF.MatMul(name, xs, 0)
	} else {
		out = make([][]float32, len(xs))
		for i := range xs {
			out[i], err = d.mat(name, xs[i])
			if err != nil {
				return nil, err
			}
		}
	}
	if err != nil {
		return nil, err
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := d.GGUF.Tensors[bias]; ok {
		b, e := d.weight(bias)
		if e != nil {
			return nil, e
		}
		for i := range out {
			if len(out[i]) != len(b) {
				return nil, fmt.Errorf("%s bias mismatch", bias)
			}
			for j := range b {
				out[i][j] += b[j]
			}
		}
	}
	return out, nil
}

func (d *Qwen35) normBatch(xs [][]float32, w []float32) ([][]float32, error) {
	out := make([][]float32, len(xs))
	for i := range xs {
		v, err := d.norm(xs[i], w)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (d *Qwen35) linearAttentionSequence(xs [][]float32, layer int) ([][]float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	qkvAll, err := d.matBatch(p+"attn_qkv.weight", xs)
	if err != nil {
		return nil, err
	}
	zAll, err := d.matBatch(p+"attn_gate.weight", xs)
	if err != nil {
		return nil, err
	}
	betaAll, err := d.matBatch(p+"ssm_beta.weight", xs)
	if err != nil {
		return nil, err
	}
	alphaAll, err := d.matBatch(p+"ssm_alpha.weight", xs)
	if err != nil {
		return nil, err
	}
	keyWidth, valueWidth := d.KeyHeads*d.KeyDim, d.ValueHeads*d.ValueDim
	convWidth := 2*keyWidth + valueWidth
	convW, err := d.weight(p + "ssm_conv1d.weight")
	if err != nil {
		return nil, err
	}
	if len(convW) != convWidth*d.ConvKernel {
		return nil, fmt.Errorf("%sssm_conv1d shape mismatch", p)
	}
	state := d.convState[layer]
	mixed := make([][]float32, len(xs))
	for token := range xs {
		if len(qkvAll[token]) != convWidth || len(zAll[token]) != valueWidth || len(betaAll[token]) != d.ValueHeads || len(alphaAll[token]) != d.ValueHeads {
			return nil, fmt.Errorf("%sprojection widths do not match Gated DeltaNet metadata", p)
		}
		mixed[token] = make([]float32, convWidth)
		for c := 0; c < convWidth; c++ {
			var sum float32
			for k := 0; k < d.ConvKernel-1; k++ {
				sum += state[k*convWidth+c] * convW[c*d.ConvKernel+k]
			}
			sum += qkvAll[token][c] * convW[c*d.ConvKernel+d.ConvKernel-1]
			mixed[token][c] = silu32(sum)
		}
		copy(state, state[convWidth:])
		copy(state[(d.ConvKernel-2)*convWidth:], qkvAll[token])
	}
	a, err := d.weight(p + "ssm_a")
	if err != nil {
		return nil, err
	}
	dt, err := d.weight(p + "ssm_dt.bias")
	if err != nil {
		dt, err = d.weight(p + "ssm_dt")
		if err != nil {
			return nil, err
		}
	}
	normW, err := d.weight(p + "ssm_norm.weight")
	if err != nil {
		return nil, err
	}
	reordered := true
	if b, ok := d.GGUF.Metadata["qwen35.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	if b, ok := d.GGUF.Metadata["qwen3.5.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	recurrent := d.recurrent[layer]
	coreAll := make([][]float32, len(xs))
	for token := range xs {
		q, k, v := mixed[token][:keyWidth], mixed[token][keyWidth:2*keyWidth], mixed[token][2*keyWidth:]
		qv, kv := make([]float32, valueWidth), make([]float32, valueWidth)
		for h := 0; h < d.ValueHeads; h++ {
			kh := h % d.KeyHeads
			if !reordered {
				kh = h / (d.ValueHeads / d.KeyHeads)
			}
			qb, kb := q[kh*d.KeyDim:(kh+1)*d.KeyDim], k[kh*d.KeyDim:(kh+1)*d.KeyDim]
			var qn, kn float32
			for j := 0; j < d.KeyDim; j++ {
				qn += qb[j] * qb[j]
				kn += kb[j] * kb[j]
			}
			qnorm, knorm := float32(math.Sqrt(float64(qn))), float32(math.Sqrt(float64(kn)))
			if qnorm < 1e-6 {
				qnorm = 1e-6
			}
			if knorm < 1e-6 {
				knorm = 1e-6
			}
			for j := 0; j < d.KeyDim; j++ {
				qv[h*d.KeyDim+j] = (qb[j] / qnorm) / float32(math.Sqrt(float64(d.KeyDim)))
				kv[h*d.KeyDim+j] = kb[j] / knorm
			}
		}
		beta, decay := make([]float32, d.ValueHeads), make([]float32, d.ValueHeads)
		for h := 0; h < d.ValueHeads; h++ {
			beta[h] = 1 / (1 + float32(math.Exp(float64(-betaAll[token][h]))))
			decay[h] = a[h] * softplus32(alphaAll[token][h]+dt[h])
		}
		core := make([]float32, valueWidth)
		for h := 0; h < d.ValueHeads; h++ {
			base := h * d.KeyDim * d.ValueDim
			factor := float32(math.Exp(float64(decay[h])))
			for i := 0; i < d.KeyDim; i++ {
				off := base + i*d.ValueDim
				for j := 0; j < d.ValueDim; j++ {
					recurrent[off+j] *= factor
				}
			}
			predicted := make([]float32, d.ValueDim)
			for i := 0; i < d.KeyDim; i++ {
				off := base + i*d.ValueDim
				kval := kv[h*d.KeyDim+i]
				for j := 0; j < d.ValueDim; j++ {
					predicted[j] += recurrent[off+j] * kval
				}
			}
			delta := make([]float32, d.ValueDim)
			for j := 0; j < d.ValueDim; j++ {
				delta[j] = (v[h*d.ValueDim+j] - predicted[j]) * beta[h]
			}
			for i := 0; i < d.KeyDim; i++ {
				off := base + i*d.ValueDim
				kval, qval := kv[h*d.KeyDim+i], qv[h*d.KeyDim+i]
				for j := 0; j < d.ValueDim; j++ {
					recurrent[off+j] += kval * delta[j]
					core[h*d.ValueDim+j] += recurrent[off+j] * qval
				}
			}
		}
		for h := 0; h < d.ValueHeads; h++ {
			start := h * d.ValueDim
			segment, e := d.norm(core[start:start+d.ValueDim], normW)
			if e != nil {
				return nil, e
			}
			for j := 0; j < d.ValueDim; j++ {
				core[start+j] = segment[j] * silu32(zAll[token][start+j])
			}
		}
		coreAll[token] = core
	}
	return d.matBatch(p+"ssm_out.weight", coreAll)
}

func (d *Qwen35) fullAttentionSequence(xs [][]float32, layer int) ([][]float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	qgAll, err := d.matBatch(p+"attn_q.weight", xs)
	if err != nil {
		return nil, err
	}
	kAll, err := d.matBatch(p+"attn_k.weight", xs)
	if err != nil {
		return nil, err
	}
	vAll, err := d.matBatch(p+"attn_v.weight", xs)
	if err != nil {
		return nil, err
	}
	qNorm, err := d.weight(p + "attn_q_norm.weight")
	if err != nil {
		return nil, err
	}
	kNorm, err := d.weight(p + "attn_k_norm.weight")
	if err != nil {
		return nil, err
	}
	attAll := make([][]float32, len(xs))
	width, group := d.KVHeads*d.HeadDim, d.Heads/d.KVHeads
	for token := range xs {
		q, gate := make([]float32, d.Dim), make([]float32, d.Dim)
		for h := 0; h < d.Heads; h++ {
			base := h * d.HeadDim * 2
			n, e := d.norm(qgAll[token][base:base+d.HeadDim], qNorm)
			if e != nil {
				return nil, e
			}
			copy(q[h*d.HeadDim:], n)
			copy(gate[h*d.HeadDim:], qgAll[token][base+d.HeadDim:base+2*d.HeadDim])
			d.rope(q[h*d.HeadDim:(h+1)*d.HeadDim], token)
		}
		k := append([]float32(nil), kAll[token]...)
		for h := 0; h < d.KVHeads; h++ {
			seg := k[h*d.HeadDim : (h+1)*d.HeadDim]
			n, e := d.norm(seg, kNorm)
			if e != nil {
				return nil, e
			}
			copy(seg, n)
			d.rope(seg, token)
		}
		copy(d.kCache[layer][token*width:(token+1)*width], k)
		copy(d.vCache[layer][token*width:(token+1)*width], vAll[token])
		att := make([]float32, d.Dim)
		for h := 0; h < d.Heads; h++ {
			kvh := h / group
			qh := q[h*d.HeadDim : (h+1)*d.HeadDim]
			scores := make([]float64, token+1)
			mx := math.Inf(-1)
			for pos := 0; pos <= token; pos++ {
				base := pos*width + kvh*d.HeadDim
				var dot float64
				for j := 0; j < d.HeadDim; j++ {
					dot += float64(qh[j]) * float64(d.kCache[layer][base+j])
				}
				scores[pos] = dot / math.Sqrt(float64(d.HeadDim))
				if scores[pos] > mx {
					mx = scores[pos]
				}
			}
			var total float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - mx)
				total += scores[i]
			}
			for pos := 0; pos <= token; pos++ {
				prob := float32(scores[pos] / total)
				base := pos*width + kvh*d.HeadDim
				for j := 0; j < d.HeadDim; j++ {
					att[h*d.HeadDim+j] += prob * d.vCache[layer][base+j]
				}
			}
		}
		for i := range att {
			att[i] *= 1 / (1 + float32(math.Exp(float64(-gate[i]))))
		}
		attAll[token] = att
	}
	return d.matBatch(p+"attn_output.weight", attAll)
}

// ForwardSequence performs causal Qwen3.5 prefill. Dense projections use the
// native batched GEMM; only convolution and DeltaNet recurrent state updates
// remain token-serial, as required by the architecture.
func (d *Qwen35) ForwardSequence(tokens []int) ([]float32, error) {
	return d.ForwardSequenceContext(tokens, context.Background())
}

func (d *Qwen35) ForwardSequenceContext(tokens []int, ctx context.Context) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, errors.New("Qwen3.5 prefill requires at least one token")
	}
	if len(tokens) > d.MaxSeq {
		tokens = tokens[len(tokens)-d.MaxSeq:]
	}
	emb := d.GGUF.Tensors["token_embd.weight"]
	x := make([][]float32, len(tokens))
	for i, id := range tokens {
		if id < 0 || uint64(id) >= emb.Shape[0] {
			return nil, fmt.Errorf("token ID %d outside vocabulary", id)
		}
		row, e := d.row("token_embd.weight", id)
		if e != nil {
			return nil, e
		}
		x[i] = row
	}
	for layer := 0; layer < d.Layers; layer++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		p := fmt.Sprintf("blk.%d.", layer)
		aw, e := d.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		h, e := d.normBatch(x, aw)
		if e != nil {
			return nil, e
		}
		var branch [][]float32
		if d.full[layer] {
			branch, e = d.fullAttentionSequence(h, layer)
		} else {
			branch, e = d.linearAttentionSequence(h, layer)
		}
		if e != nil {
			return nil, e
		}
		residual := make([][]float32, len(x))
		for i := range x {
			residual[i] = make([]float32, d.Dim)
			for j := range residual[i] {
				residual[i][j] = x[i][j] + branch[i][j]
			}
		}
		fn, e := d.weight(p + "post_attention_norm.weight")
		if e != nil {
			return nil, e
		}
		h, e = d.normBatch(residual, fn)
		if e != nil {
			return nil, e
		}
		gate, e := d.matBatch(p+"ffn_gate.weight", h)
		if e != nil {
			return nil, e
		}
		up, e := d.matBatch(p+"ffn_up.weight", h)
		if e != nil {
			return nil, e
		}
		for i := range gate {
			for j := range gate[i] {
				gate[i][j] = silu32(gate[i][j]) * up[i][j]
			}
		}
		down, e := d.matBatch(p+"ffn_down.weight", gate)
		if e != nil {
			return nil, e
		}
		x = make([][]float32, len(tokens))
		for i := range x {
			x[i] = make([]float32, d.Dim)
			for j := range x[i] {
				x[i][j] = residual[i][j] + down[i][j]
			}
		}
	}
	d.cacheLen = len(tokens)
	ow, e := d.weight("output_norm.weight")
	if e != nil {
		return nil, e
	}
	last, e := d.norm(x[len(x)-1], ow)
	if e != nil {
		return nil, e
	}
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		return d.mat("output.weight", last)
	}
	return d.GGUF.MatVec("token_embd.weight", last, 0)
}

func (d *Qwen35) norm(x, w []float32) ([]float32, error) {
	if len(x) == 0 || len(x) != len(w) {
		return nil, errors.New("Qwen3.5 RMSNorm shape mismatch")
	}
	// Match NumPy's float32 operation order instead of the generic float64
	// accumulator; small recurrent differences otherwise compound by layer.
	var sum float32
	for _, v := range x {
		sum += v * v
	}
	mean := sum / float32(len(x))
	inv := float32(1 / math.Sqrt(float64(mean+float32(d.Epsilon))))
	out := make([]float32, len(x))
	for i := range x {
		out[i] = (x[i] * inv) * w[i]
	}
	return out, nil
}

func (d *Qwen35) rope(x []float32, position int) {
	half := d.RopeDim / 2
	for i := 0; i < half; i++ {
		inv := math.Pow(d.RopeBase, -float64(i)/float64(max(half, 1)))
		a := float64(position) * inv
		c, s := float32(math.Cos(a)), float32(math.Sin(a))
		l, r := x[i], x[i+half]
		x[i] = l*c - r*s
		x[i+half] = l*s + r*c
	}
}

func silu32(x float32) float32 {
	if x > 80 {
		return x
	}
	if x < -80 {
		return 0
	}
	return x / (1 + float32(math.Exp(float64(-x))))
}
func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func (d *Qwen35) linearAttention(x []float32, layer int) ([]float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	qkv, e := d.mat(p+"attn_qkv.weight", x)
	if e != nil {
		return nil, e
	}
	z, e := d.mat(p+"attn_gate.weight", x)
	if e != nil {
		return nil, e
	}
	betaLogits, e := d.mat(p+"ssm_beta.weight", x)
	if e != nil {
		return nil, e
	}
	alphaLogits, e := d.mat(p+"ssm_alpha.weight", x)
	if e != nil {
		return nil, e
	}
	keyWidth := d.KeyHeads * d.KeyDim
	valueWidth := d.ValueHeads * d.ValueDim
	if len(qkv) != 2*keyWidth+valueWidth || len(betaLogits) != d.ValueHeads || len(alphaLogits) != d.ValueHeads || len(z) != valueWidth {
		return nil, fmt.Errorf("%sprojection widths do not match Gated DeltaNet metadata", p)
	}
	convW, e := d.weight(p + "ssm_conv1d.weight")
	if e != nil {
		return nil, e
	}
	convState := d.convState[layer]
	convWidth := len(qkv)
	mixed := make([]float32, convWidth)
	for c := 0; c < convWidth; c++ {
		var sum float32
		for k := 0; k < d.ConvKernel-1; k++ {
			sum += convState[k*convWidth+c] * convW[c*d.ConvKernel+k]
		}
		sum += qkv[c] * convW[c*d.ConvKernel+d.ConvKernel-1]
		mixed[c] = silu32(sum)
	}
	copy(convState, convState[convWidth:])
	copy(convState[(d.ConvKernel-2)*convWidth:], qkv)
	q := mixed[:keyWidth]
	k := mixed[keyWidth : 2*keyWidth]
	v := mixed[2*keyWidth:]
	// Normalize each key head, then map the shared key heads to value heads.
	qv := make([]float32, valueWidth)
	kv := make([]float32, valueWidth)
	reordered := true
	if b, ok := d.GGUF.Metadata["qwen35.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	if b, ok := d.GGUF.Metadata["qwen3.5.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	for h := 0; h < d.ValueHeads; h++ {
		kh := h % d.KeyHeads
		if !reordered {
			kh = h / (d.ValueHeads / d.KeyHeads)
		}
		qb := q[kh*d.KeyDim : (kh+1)*d.KeyDim]
		kb := k[kh*d.KeyDim : (kh+1)*d.KeyDim]
		var qn, kn float32
		for j := 0; j < d.KeyDim; j++ {
			qn += qb[j] * qb[j]
			kn += kb[j] * kb[j]
		}
		qnorm := float32(math.Sqrt(float64(qn)))
		if qnorm < 1e-6 {
			qnorm = 1e-6
		}
		knorm := float32(math.Sqrt(float64(kn)))
		if knorm < 1e-6 {
			knorm = 1e-6
		}
		for j := 0; j < d.KeyDim; j++ {
			qv[h*d.KeyDim+j] = (qb[j] / qnorm) / float32(math.Sqrt(float64(d.KeyDim)))
			kv[h*d.KeyDim+j] = kb[j] / knorm
		}
	}
	a, e := d.weight(p + "ssm_a")
	if e != nil {
		return nil, e
	}
	dt, e := d.weight(p + "ssm_dt.bias")
	if e != nil {
		dt, e = d.weight(p + "ssm_dt")
		if e != nil {
			return nil, e
		}
	}
	beta := make([]float32, d.ValueHeads)
	decay := make([]float32, d.ValueHeads)
	for h := 0; h < d.ValueHeads; h++ {
		if h >= len(a) || h >= len(dt) {
			return nil, errors.New("Qwen3.5 SSM head parameter mismatch")
		}
		beta[h] = 1 / (1 + float32(math.Exp(float64(-betaLogits[h]))))
		decay[h] = a[h] * softplus32(alphaLogits[h]+dt[h])
	}
	state := d.recurrent[layer]
	core := make([]float32, valueWidth)
	for h := 0; h < d.ValueHeads; h++ {
		base := h * d.KeyDim * d.ValueDim
		var factor = float32(math.Exp(float64(decay[h])))
		for i := 0; i < d.KeyDim; i++ {
			off := base + i*d.ValueDim
			kval := kv[h*d.KeyDim+i]
			for j := 0; j < d.ValueDim; j++ {
				state[off+j] *= factor
			}
			_ = kval
		}
		predicted := make([]float32, d.ValueDim)
		for i := 0; i < d.KeyDim; i++ {
			off := base + i*d.ValueDim
			kval := kv[h*d.KeyDim+i]
			for j := 0; j < d.ValueDim; j++ {
				predicted[j] += state[off+j] * kval
			}
		}
		delta := make([]float32, d.ValueDim)
		for j := 0; j < d.ValueDim; j++ {
			delta[j] = (v[h*d.ValueDim+j] - predicted[j]) * beta[h]
		}
		for i := 0; i < d.KeyDim; i++ {
			off := base + i*d.ValueDim
			kval := kv[h*d.KeyDim+i]
			qval := qv[h*d.KeyDim+i]
			for j := 0; j < d.ValueDim; j++ {
				state[off+j] += kval * delta[j]
				core[h*d.ValueDim+j] += state[off+j] * qval
			}
		}
	}
	nw, e := d.weight(p + "ssm_norm.weight")
	if e != nil {
		return nil, e
	}
	for h := 0; h < d.ValueHeads; h++ {
		start := h * d.ValueDim
		zhead := z[start : start+d.ValueDim]
		segment := core[start : start+d.ValueDim]
		normed, e := d.norm(segment, nw)
		if e != nil {
			return nil, e
		}
		for j := 0; j < d.ValueDim; j++ {
			segment[j] = normed[j] * silu32(zhead[j])
		}
	}
	return d.mat(p+"ssm_out.weight", core)
}

func (d *Qwen35) fullAttention(x []float32, layer, position int) ([]float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	qg, e := d.mat(p+"attn_q.weight", x)
	if e != nil {
		return nil, e
	}
	k, e := d.mat(p+"attn_k.weight", x)
	if e != nil {
		return nil, e
	}
	v, e := d.mat(p+"attn_v.weight", x)
	if e != nil {
		return nil, e
	}
	if len(qg) != d.Dim*2 || len(k) != d.KVHeads*d.HeadDim || len(v) != len(k) {
		return nil, fmt.Errorf("%sattention projection width mismatch", p)
	}
	qw, e := d.weight(p + "attn_q_norm.weight")
	if e != nil {
		return nil, e
	}
	kw, e := d.weight(p + "attn_k_norm.weight")
	if e != nil {
		return nil, e
	}
	q := make([]float32, d.Dim)
	gate := make([]float32, d.Dim)
	for h := 0; h < d.Heads; h++ {
		base := h * d.HeadDim * 2
		seg := qg[base : base+d.HeadDim]
		copy(gate[h*d.HeadDim:(h+1)*d.HeadDim], qg[base+d.HeadDim:base+2*d.HeadDim])
		n, e := d.norm(seg, qw)
		if e != nil {
			return nil, e
		}
		copy(q[h*d.HeadDim:], n)
		d.rope(q[h*d.HeadDim:(h+1)*d.HeadDim], position)
	}
	for h := 0; h < d.KVHeads; h++ {
		seg := k[h*d.HeadDim : (h+1)*d.HeadDim]
		n, e := d.norm(seg, kw)
		if e != nil {
			return nil, e
		}
		copy(seg, n)
		d.rope(seg, position)
	}
	width := d.KVHeads * d.HeadDim
	off := position * width
	copy(d.kCache[layer][off:off+width], k)
	copy(d.vCache[layer][off:off+width], v)
	att := make([]float32, d.Dim)
	group := d.Heads / d.KVHeads
	for h := 0; h < d.Heads; h++ {
		kvh := h / group
		qh := q[h*d.HeadDim : (h+1)*d.HeadDim]
		scores := make([]float64, position+1)
		mx := math.Inf(-1)
		for pos := 0; pos <= position; pos++ {
			base := pos*width + kvh*d.HeadDim
			var dot float64
			for j := 0; j < d.HeadDim; j++ {
				dot += float64(qh[j]) * float64(d.kCache[layer][base+j])
			}
			scores[pos] = dot / math.Sqrt(float64(d.HeadDim))
			if scores[pos] > mx {
				mx = scores[pos]
			}
		}
		var total float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			total += scores[i]
		}
		for pos := 0; pos <= position; pos++ {
			prob := float32(scores[pos] / total)
			base := pos*width + kvh*d.HeadDim
			for j := 0; j < d.HeadDim; j++ {
				att[h*d.HeadDim+j] += prob * d.vCache[layer][base+j]
			}
		}
	}
	for i := range att {
		att[i] *= 1 / (1 + float32(math.Exp(float64(-gate[i]))))
	}
	return d.mat(p+"attn_output.weight", att)
}

func (d *Qwen35) Forward(token, position int) ([]float32, error) {
	logits, _, err := d.forward(token, position, false)
	return logits, err
}

// ForwardTrace is also used by the parity harness to locate the first layer
// where the Go port diverges from the established Python reference.
func (d *Qwen35) ForwardTrace(token, position int) ([]float32, [][]float32, error) {
	return d.forward(token, position, true)
}

func (d *Qwen35) forward(token, position int, collectTrace bool) ([]float32, [][]float32, error) {
	if token < 0 || position < 0 || position >= d.MaxSeq {
		return nil, nil, errors.New("Qwen3.5 token or position outside configured range")
	}
	emb := d.GGUF.Tensors["token_embd.weight"]
	if uint64(token) >= emb.Shape[0] {
		return nil, nil, errors.New("token ID outside vocabulary")
	}
	block, bpb, e := gguf.BlockLayout(emb.Type)
	if e != nil {
		return nil, nil, e
	}
	rowBytes := emb.Shape[1] / block * bpb
	raw := make([]byte, int(rowBytes))
	if e = d.GGUF.ReadAt(emb.Name, uint64(token)*rowBytes, raw); e != nil {
		return nil, nil, e
	}
	x, e := gguf.Dequantize(raw, emb.Type, int(emb.Shape[1]))
	if e != nil {
		return nil, nil, e
	}
	var trace [][]float32
	if collectTrace {
		trace = make([][]float32, 0, d.Layers)
	}
	for layer := 0; layer < d.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		residual := x
		aw, e := d.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, nil, e
		}
		h, e := d.norm(x, aw)
		if e != nil {
			return nil, nil, e
		}
		var branch []float32
		if d.full[layer] {
			branch, e = d.fullAttention(h, layer, position)
		} else {
			branch, e = d.linearAttention(h, layer)
		}
		if e != nil {
			return nil, nil, e
		}
		x = make([]float32, d.Dim)
		for i := range x {
			x[i] = residual[i] + branch[i]
		}
		residual = x
		fn, e := d.weight(p + "post_attention_norm.weight")
		if e != nil {
			return nil, nil, e
		}
		h, e = d.norm(x, fn)
		if e != nil {
			return nil, nil, e
		}
		gate, e := d.mat(p+"ffn_gate.weight", h)
		if e != nil {
			return nil, nil, e
		}
		up, e := d.mat(p+"ffn_up.weight", h)
		if e != nil {
			return nil, nil, e
		}
		for i := range gate {
			gate[i] = silu32(gate[i]) * up[i]
		}
		down, e := d.mat(p+"ffn_down.weight", gate)
		if e != nil {
			return nil, nil, e
		}
		x = make([]float32, d.Dim)
		for i := range x {
			x[i] = residual[i] + down[i]
		}
		if collectTrace {
			trace = append(trace, append([]float32(nil), x...))
		}
	}
	d.cacheLen = position + 1
	ow, e := d.weight("output_norm.weight")
	if e != nil {
		return nil, nil, e
	}
	x, e = d.norm(x, ow)
	if e != nil {
		return nil, nil, e
	}
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		logits, err := d.mat("output.weight", x)
		return logits, trace, err
	}
	logits, err := d.GGUF.MatVec("token_embd.weight", x, 0)
	return logits, trace, err
}

func (d *Qwen35) Reset() {
	d.cacheLen = 0
	d.lastPrefill = 0
	d.lastGenerated = 0
	for _, s := range d.convState {
		clear(s)
	}
	for _, s := range d.recurrent {
		clear(s)
	}
}

func (d *Qwen35) Generate(ctx context.Context, prompt []int, tok *tokenizer.Tokenizer, emit func(string), temperature, topP, repetition float64, topK, maxNew int) error {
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
	select {
	case <-ctx.Done():
		return nil
	default:
	}
	logits, err := d.ForwardSequenceContext(ids, ctx)
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		return err
	}
	select {
	case <-ctx.Done():
		return nil
	default:
	}
	d.lastPrefill = time.Since(started)
	decoder := tok.NewDecoder()
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	flush := func() {
		if tail := decoder.Flush(); tail != "" {
			emit(tail)
		}
	}
	for i := 0; i < maxNew; i++ {
		select {
		case <-ctx.Done():
			flush()
			return nil
		default:
		}
		if len(ids) >= d.MaxSeq {
			flush()
			return nil
		}
		next, err := sample(logits, ids, temperature, topP, repetition, topK, tok.StopIDs, rng)
		if err != nil {
			return err
		}
		if tok.StopIDs[next] {
			flush()
			return nil
		}
		ids = append(ids, next)
		d.lastGenerated++
		if piece := tok.DecodeToken(next, decoder); piece != "" {
			emit(piece)
		}
		if i+1 >= maxNew {
			flush()
			return nil
		}
		logits, err = d.Forward(next, len(ids)-1)
		if err != nil {
			return err
		}
	}
	flush()
	return nil
}

func (d *Qwen35) LastPrefill() time.Duration { return d.lastPrefill }
func (d *Qwen35) LastGenerated() int         { return d.lastGenerated }
