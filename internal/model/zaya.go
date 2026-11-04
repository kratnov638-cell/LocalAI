package model

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"strings"
	"time"

	"localai/internal/gguf"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

// Zaya implements the legacy alternating 40-layer CCA / 40-layer sparse-MoE
// ZAYA1 GGUF layout. It deliberately does not share Dense's transformer block.
type Zaya struct {
	GGUF                                                              *gguf.File
	Dim, Layers, Heads, KVHeads, HeadDim, RopeDim, Experts, ExpertDim int
	Epsilon, RopeBase                                                 float64
	MaxSeq, cacheLen                                                  int
	lastPrefill                                                       time.Duration
	lastGenerated                                                     int
	kCache, vCache                                                    []float32 // [layer][position][kv_head][head_dim]
	convState, prevHidden                                             []float32 // [layer][2][1280], [layer][dim]
	weights                                                           map[string][]float32
	expertCache                                                       map[string]*list.Element
	expertLRU                                                         *list.List
	expertCacheLimit                                                  int
}

type expertWeights struct {
	name   string
	id     int
	values []float32
}

func NewZaya(g *gguf.File, maxSeq int) (*Zaya, error) {
	if maxSeq < 1 {
		return nil, errors.New("max context must be positive")
	}
	m := g.Metadata
	arch, _ := m["general.architecture"].(string)
	if strings.ToLower(arch) != "zaya" {
		return nil, fmt.Errorf("Zaya requires zaya architecture, got %q", arch)
	}
	meta := func(k string, d float64) float64 { return number(m["zaya."+k], d) }
	z := &Zaya{GGUF: g, MaxSeq: maxSeq, weights: map[string][]float32{}, expertCache: map[string]*list.Element{}, expertLRU: list.New(), expertCacheLimit: 4}
	z.Layers = int(meta("block_count", 0))
	z.Dim = int(meta("embedding_length", 0))
	z.Heads = int(meta("attention.head_count", 0))
	z.KVHeads = int(meta("attention.head_count_kv", 0))
	z.HeadDim = int(meta("attention.key_length", 128))
	z.RopeDim = int(meta("rope.dimension_count", 64))
	z.RopeBase = meta("rope.freq_base", 5_000_000)
	z.Epsilon = meta("attention.layer_norm_rms_epsilon", 1e-5)
	z.Experts = int(meta("expert_count", 0))
	z.ExpertDim = int(meta("expert_feed_forward_length", 0))
	if z.Layers != 80 || z.Dim != 2048 || z.Heads != 8 || z.KVHeads != 2 || z.HeadDim != 128 || z.RopeDim != 64 || z.Experts != 16 || z.ExpertDim != 256 {
		return nil, errors.New("unsupported ZAYA dimensions; expected legacy 80-entry ZAYA1 layout")
	}
	for _, name := range []string{"token_embd.weight", "output_norm.weight", "res_scale_hs.weight", "res_scale_hs.bias", "res_scale_res.weight", "res_scale_res.bias"} {
		if _, ok := g.Tensors[name]; !ok {
			return nil, fmt.Errorf("missing %s", name)
		}
	}
	z.kCache = make([]float32, z.Layers*maxSeq*z.KVHeads*z.HeadDim)
	z.vCache = make([]float32, len(z.kCache))
	z.convState = make([]float32, z.Layers*2*(z.Heads*z.HeadDim+z.KVHeads*z.HeadDim))
	z.prevHidden = make([]float32, z.Layers*z.Dim)
	for layer := 0; layer < z.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		var required []string
		if layer%2 == 0 {
			required = []string{"attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_output.weight", "cca_val_proj1.weight", "cca_val_proj2.weight", "cca_conv_grp.weight", "cca_conv_grp.bias", "cca_k_scale.weight", "ssm_conv1d.weight", "ssm_conv1d.bias", "res_scale_hs.weight", "res_scale_hs.bias"}
			if layer > 0 {
				required = append(required, "res_scale_res.weight", "res_scale_res.bias")
			}
		} else {
			required = []string{"attn_norm.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp.bias", "ffn_gate.weight", "ffn_gate.bias", "zaya_router_mlp2.weight", "zaya_router_mlp2.bias", "zaya_router_mlp4.weight", "ffn_gate_up_exps.weight", "ffn_down_exps.weight", "zaya_router_biases.weight", "res_scale_hs.weight", "res_scale_hs.bias", "res_scale_res.weight", "res_scale_res.bias"}
		}
		for _, n := range required {
			if _, ok := g.Tensors[p+n]; !ok {
				return nil, fmt.Errorf("missing %s%s", p, n)
			}
		}
		shape := func(name string, want ...uint64) error {
			t := g.Tensors[p+name]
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
		if layer%2 == 0 {
			for _, spec := range []struct {
				name  string
				shape []uint64
			}{
				{"attn_q.weight", []uint64{1024, 2048}}, {"attn_k.weight", []uint64{256, 2048}},
				{"attn_output.weight", []uint64{2048, 1024}}, {"cca_val_proj1.weight", []uint64{128, 2048}},
				{"cca_val_proj2.weight", []uint64{128, 2048}}, {"cca_conv_grp.weight", []uint64{1280, 128, 2}},
				{"ssm_conv1d.weight", []uint64{1280, 2}},
			} {
				if err := shape(spec.name, spec.shape...); err != nil {
					return nil, err
				}
			}
		} else {
			for _, spec := range []struct {
				name  string
				shape []uint64
			}{
				{"ffn_gate_inp.weight", []uint64{256, 2048}}, {"ffn_gate.weight", []uint64{256, 256}},
				{"zaya_router_mlp2.weight", []uint64{256, 256}}, {"zaya_router_mlp4.weight", []uint64{17, 256}},
				{"ffn_gate_up_exps.weight", []uint64{16, 4096, 2048}}, {"ffn_down_exps.weight", []uint64{16, 2048, 2048}},
				{"zaya_router_biases.weight", []uint64{17}},
			} {
				if err := shape(spec.name, spec.shape...); err != nil {
					return nil, err
				}
			}
		}
	}
	return z, nil
}

func (z *Zaya) weight(name string) ([]float32, error) {
	if w, ok := z.weights[name]; ok {
		return w, nil
	}
	t, ok := z.GGUF.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	raw, e := z.GGUF.ReadTensor(name)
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
	z.weights[name] = w
	return w, nil
}

func (z *Zaya) mat(name string, x []float32) ([]float32, error) {
	y, err := z.GGUF.MatVec(name, x, 0)
	if err != nil {
		return nil, err
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := z.GGUF.Tensors[bias]; ok {
		b, err := z.weight(bias)
		if err != nil {
			return nil, err
		}
		if len(b) != len(y) {
			return nil, fmt.Errorf("%s bias width mismatch", bias)
		}
		for i := range y {
			y[i] += b[i]
		}
	}
	return y, nil
}
func (z *Zaya) norm(x, w []float32) ([]float32, error) { return rms(x, w, z.Epsilon) }
func (z *Zaya) resScale(x, scale, bias []float32) ([]float32, error) {
	if len(x) != len(scale) || len(x) != len(bias) {
		return nil, errors.New("ZAYA residual scale shape mismatch")
	}
	out := make([]float32, len(x))
	for i := range x {
		out[i] = (x[i] + bias[i]) * scale[i]
	}
	return out, nil
}
func (z *Zaya) rope(x []float32, pos int) {
	half := z.RopeDim / 2
	for i := 0; i < half; i++ {
		a := float64(pos) / math.Pow(z.RopeBase, float64(i)/float64(half))
		c, s := float32(math.Cos(a)), float32(math.Sin(a))
		l, r := x[i], x[i+half]
		x[i] = l*c - r*s
		x[i+half] = l*s + r*c
	}
}

func (z *Zaya) cca(layer int, h []float32, pos int) ([]float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	qraw, e := z.mat(p+"attn_q.weight", h)
	if e != nil {
		return nil, e
	}
	kraw, e := z.mat(p+"attn_k.weight", h)
	if e != nil {
		return nil, e
	}
	raw := append(append([]float32{}, qraw...), kraw...)
	width := len(raw)
	state := z.convState[layer*2*width : (layer+1)*2*width]
	cw, e := z.weight(p + "ssm_conv1d.weight")
	if e != nil {
		return nil, e
	}
	cb, e := z.weight(p + "ssm_conv1d.bias")
	if e != nil {
		return nil, e
	}
	if len(cw) != width*2 || len(cb) != width {
		return nil, fmt.Errorf("%sCCA convolution shape mismatch", p)
	}
	prevDepth := make([]float32, width)
	curDepth := make([]float32, width)
	if pos > 0 {
		for i := 0; i < width; i++ {
			prevDepth[i] = state[i]*cw[i*2] + state[width+i]*cw[i*2+1] + cb[i]
		}
	}
	for i := 0; i < width; i++ {
		curDepth[i] = state[width+i]*cw[i*2] + raw[i]*cw[i*2+1] + cb[i]
	}
	copy(state, state[width:])
	copy(state[width:], raw)
	convW, e := z.weight(p + "cca_conv_grp.weight")
	if e != nil {
		return nil, e
	}
	convB, e := z.weight(p + "cca_conv_grp.bias")
	if e != nil {
		return nil, e
	}
	if len(convW) != 1280*128*2 || len(convB) != 1280 {
		return nil, fmt.Errorf("%sCCA grouped convolution shape mismatch", p)
	}
	grouped := make([]float32, 1280)
	for out := 0; out < 1280; out++ {
		base := out * 256
		var sum float32
		for c := 0; c < 128; c++ {
			sum += prevDepth[(out/128)*128+c] * convW[base+c*2]
			sum += curDepth[(out/128)*128+c] * convW[base+c*2+1]
		}
		grouped[out] = sum + convB[out]
	}
	qPre := qraw
	kPre := kraw
	qRes := make([]float32, 1024)
	kRes := make([]float32, 256)
	for kvh := 0; kvh < 2; kvh++ {
		for hq := 0; hq < 4; hq++ {
			head := kvh*4 + hq
			for j := 0; j < 128; j++ {
				qRes[head*128+j] = (qPre[head*128+j] + kPre[kvh*128+j]) * 0.5
				kRes[kvh*128+j] += qRes[head*128+j] * 0.25
			}
		}
	}
	q := make([]float32, 1024)
	k := make([]float32, 256)
	ks, e := z.weight(p + "cca_k_scale.weight")
	if e != nil {
		return nil, e
	}
	for head := 0; head < 8; head++ {
		var n float64
		for j := 0; j < 128; j++ {
			v := grouped[head*128+j] + qRes[head*128+j]
			q[head*128+j] = v
			n += float64(v * v)
		}
		scale := float32(math.Sqrt(128) / math.Max(math.Sqrt(n), 1e-12))
		for j := 0; j < 128; j++ {
			q[head*128+j] *= scale
		}
		z.rope(q[head*128:(head+1)*128], pos)
	}
	for head := 0; head < 2; head++ {
		var n float64
		for j := 0; j < 128; j++ {
			v := grouped[1024+head*128+j] + kRes[head*128+j]
			k[head*128+j] = v
			n += float64(v * v)
		}
		scale := float32(math.Sqrt(128)/math.Max(math.Sqrt(n), 1e-12)) * ks[head]
		for j := 0; j < 128; j++ {
			k[head*128+j] *= scale
		}
		z.rope(k[head*128:(head+1)*128], pos)
	}
	cacheWidth := 256
	off := (layer*z.MaxSeq + pos) * cacheWidth
	copy(z.kCache[off:off+cacheWidth], k)
	vcur, e := z.mat(p+"cca_val_proj1.weight", h)
	if e != nil {
		return nil, e
	}
	prev := z.prevHidden[layer*z.Dim : (layer+1)*z.Dim]
	vdel, e := z.mat(p+"cca_val_proj2.weight", prev)
	if e != nil {
		return nil, e
	}
	copy(prev, h)
	value := append(append([]float32{}, vcur...), vdel...)
	copy(z.vCache[off:off+cacheWidth], value)
	att := make([]float32, 1024)
	for head := 0; head < 8; head++ {
		kvh := head / 4
		scores := make([]float64, pos+1)
		mx := math.Inf(-1)
		for t := 0; t <= pos; t++ {
			base := (layer*z.MaxSeq+t)*cacheWidth + kvh*128
			var dot float64
			for j := 0; j < 128; j++ {
				dot += float64(q[head*128+j]) * float64(z.kCache[base+j])
			}
			scores[t] = dot / math.Sqrt(128)
			if scores[t] > mx {
				mx = scores[t]
			}
		}
		var total float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			total += scores[i]
		}
		for t := 0; t <= pos; t++ {
			prob := float32(scores[t] / total)
			base := (layer*z.MaxSeq+t)*cacheWidth + kvh*128
			for j := 0; j < 128; j++ {
				att[head*128+j] += prob * z.vCache[base+j]
			}
		}
	}
	return z.mat(p+"attn_output.weight", att)
}

func (z *Zaya) expertMatVec(name string, expert int, x []float32) ([]float32, error) {
	t, ok := z.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 3 || int(t.Shape[0]) != z.Experts {
		return nil, fmt.Errorf("%s: expected [experts,out,in] tensor", name)
	}
	rows, cols := int(t.Shape[1]), int(t.Shape[2])
	block, bpb, e := gguf.BlockLayout(t.Type)
	if e != nil {
		return nil, e
	}
	elements := uint64(rows) * uint64(cols)
	if elements%block != 0 {
		return nil, errors.New("ZAYA expert dimensions not block aligned")
	}
	bytes := elements / block * bpb
	raw := make([]byte, int(bytes))
	if e = z.GGUF.ReadAt(name, uint64(expert)*bytes, raw); e != nil {
		return nil, e
	}
	if y, ok, e := nativequant.MatVec(raw, x, rows, cols, t.Type, 0); e != nil {
		return nil, e
	} else if ok {
		return y, nil
	}
	key := fmt.Sprintf("%s#%d", name, expert)
	var w []float32
	if elem, exists := z.expertCache[key]; exists {
		z.expertLRU.MoveToFront(elem)
		w = elem.Value.(expertWeights).values
	} else {
		w, e = gguf.Dequantize(raw, t.Type, rows*cols)
		if e != nil {
			return nil, e
		}
		elem := z.expertLRU.PushFront(expertWeights{name: name, id: expert, values: w})
		z.expertCache[key] = elem
		if z.expertLRU.Len() > z.expertCacheLimit {
			old := z.expertLRU.Back()
			item := old.Value.(expertWeights)
			delete(z.expertCache, fmt.Sprintf("%s#%d", item.name, item.id))
			z.expertLRU.Remove(old)
		}
	}
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			sum += w[r*cols+c] * x[c]
		}
		out[r] = sum
	}
	return out, nil
}

func (z *Zaya) moe(layer int, h, prevRouter []float32) ([]float32, []float32, error) {
	p := fmt.Sprintf("blk.%d.", layer)
	router, e := z.mat(p+"ffn_gate_inp.weight", h)
	if e != nil {
		return nil, nil, e
	}
	eda := p + "zaya_router_eda.weight"
	if _, ok := z.GGUF.Tensors[eda]; ok && prevRouter != nil {
		w, e := z.weight(eda)
		if e != nil {
			return nil, nil, e
		}
		if len(w) != len(router) {
			return nil, nil, errors.New("ZAYA EDA router state mismatch")
		}
		for i := range router {
			router[i] += prevRouter[i] * w[i]
		}
	}
	routerState := append([]float32(nil), router...)
	fn, e := z.weight(p + "ffn_norm.weight")
	if e != nil {
		return nil, nil, e
	}
	router, e = z.norm(router, fn)
	if e != nil {
		return nil, nil, e
	}
	gate, e := z.mat(p+"ffn_gate.weight", router)
	if e != nil {
		return nil, nil, e
	}
	for i := range gate {
		gate[i] = float32(0.5 * float64(gate[i]) * (1 + math.Erf(float64(gate[i])/math.Sqrt2)))
	}
	router, e = z.mat(p+"zaya_router_mlp2.weight", gate)
	if e != nil {
		return nil, nil, e
	}
	for i := range router {
		router[i] = float32(0.5 * float64(router[i]) * (1 + math.Erf(float64(router[i])/math.Sqrt2)))
	}
	logits, e := z.mat(p+"zaya_router_mlp4.weight", router)
	if e != nil {
		return nil, nil, e
	}
	mx := float32(math.Inf(-1))
	for _, v := range logits {
		if v > mx {
			mx = v
		}
	}
	probs := make([]float32, len(logits))
	var total float64
	for i, v := range logits {
		probs[i] = float32(math.Exp(float64(v - mx)))
		total += float64(probs[i])
	}
	for i := range probs {
		probs[i] /= float32(total)
	}
	bias, e := z.weight(p + "zaya_router_biases.weight")
	if e != nil {
		return nil, nil, e
	}
	if len(bias) != len(probs) {
		return nil, nil, errors.New("ZAYA router bias width mismatch")
	}
	expert := 0
	best := float32(math.Inf(-1))
	for i := range probs {
		v := probs[i] + bias[i]
		if v > best {
			best = v
			expert = i
		}
	}
	if expert == z.Experts {
		out := make([]float32, z.Dim)
		for i := range out {
			out[i] = h[i] * probs[expert]
		}
		return out, routerState, nil
	}
	packed, e := z.expertMatVec(p+"ffn_gate_up_exps.weight", expert, h)
	if e != nil {
		return nil, nil, e
	}
	if len(packed) != 2*z.Dim {
		return nil, nil, fmt.Errorf("ZAYA gate-up output width %d unexpected", len(packed))
	}
	inner := make([]float32, len(packed)/2)
	for i := range inner {
		v := packed[i]
		inner[i] = v / (1 + float32(math.Exp(float64(-max(-80, min(80, v)))))) * packed[i+len(inner)]
	}
	down, e := z.expertMatVec(p+"ffn_down_exps.weight", expert, inner)
	if e != nil {
		return nil, nil, e
	}
	for i := range down {
		down[i] *= probs[expert]
	}
	return down, routerState, nil
}

func (z *Zaya) Forward(token, position int) ([]float32, error) {
	if token < 0 || position < 0 || position >= z.MaxSeq {
		return nil, errors.New("ZAYA token or position outside configured range")
	}
	emb := z.GGUF.Tensors["token_embd.weight"]
	if uint64(token) >= emb.Shape[0] {
		return nil, errors.New("ZAYA token ID outside vocabulary")
	}
	block, bpb, e := gguf.BlockLayout(emb.Type)
	if e != nil {
		return nil, e
	}
	row := make([]byte, int(emb.Shape[1]/block*bpb))
	if e = z.GGUF.ReadAt(emb.Name, uint64(token)*uint64(len(row)), row); e != nil {
		return nil, e
	}
	hidden, e := gguf.Dequantize(row, emb.Type, int(emb.Shape[1]))
	if e != nil {
		return nil, e
	}
	var residual []float32
	var prevRouter []float32
	for layer := 0; layer < z.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		hs, e := z.weight(p + "res_scale_hs.weight")
		if e != nil {
			return nil, e
		}
		hb, e := z.weight(p + "res_scale_hs.bias")
		if e != nil {
			return nil, e
		}
		hidden, e = z.resScale(hidden, hs, hb)
		if e != nil {
			return nil, e
		}
		if layer > 0 {
			rs, e := z.weight(p + "res_scale_res.weight")
			if e != nil {
				return nil, e
			}
			rb, e := z.weight(p + "res_scale_res.bias")
			if e != nil {
				return nil, e
			}
			residual, e = z.resScale(residual, rs, rb)
			if e != nil {
				return nil, e
			}
		}
		if residual == nil {
			residual = append([]float32(nil), hidden...)
		} else {
			for i := range residual {
				residual[i] += hidden[i]
			}
		}
		an, e := z.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		h, e := z.norm(residual, an)
		if e != nil {
			return nil, e
		}
		if layer%2 == 0 {
			hidden, e = z.cca(layer, h, position)
		} else {
			hidden, prevRouter, e = z.moe(layer, h, prevRouter)
		}
		if e != nil {
			return nil, e
		}
	}
	rs, e := z.weight("res_scale_res.weight")
	if e != nil {
		return nil, e
	}
	rb, e := z.weight("res_scale_res.bias")
	if e != nil {
		return nil, e
	}
	residual, e = z.resScale(residual, rs, rb)
	if e != nil {
		return nil, e
	}
	hs, e := z.weight("res_scale_hs.weight")
	if e != nil {
		return nil, e
	}
	hb, e := z.weight("res_scale_hs.bias")
	if e != nil {
		return nil, e
	}
	hidden, e = z.resScale(hidden, hs, hb)
	if e != nil {
		return nil, e
	}
	out := make([]float32, z.Dim)
	for i := range out {
		out[i] = residual[i] + hidden[i]
	}
	ow, e := z.weight("output_norm.weight")
	if e != nil {
		return nil, e
	}
	out, e = z.norm(out, ow)
	if e != nil {
		return nil, e
	}
	z.cacheLen = position + 1
	return z.GGUF.MatVec("token_embd.weight", out, 0)
}

func (z *Zaya) Reset() {
	z.cacheLen = 0
	z.lastPrefill = 0
	z.lastGenerated = 0
	clear(z.convState)
	clear(z.prevHidden)
}

func (z *Zaya) Generate(ctx context.Context, prompt []int, tok *tokenizer.Tokenizer, emit func(string), temperature, topP, repetition float64, topK, maxNew int) error {
	if tok == nil || emit == nil {
		return errors.New("tokenizer and emit callback are required")
	}
	if maxNew < 0 {
		return errors.New("max_new cannot be negative")
	}
	z.Reset()
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{tok.BOS}
	}
	if len(ids) > z.MaxSeq {
		ids = ids[len(ids)-z.MaxSeq:]
	}
	started := time.Now()
	var logits []float32
	for pos, id := range ids {
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		var err error
		logits, err = z.Forward(id, pos)
		if err != nil {
			return err
		}
	}
	z.lastPrefill = time.Since(started)
	decoder := tok.NewDecoder()
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	flush := func() {
		if s := decoder.Flush(); s != "" {
			emit(s)
		}
	}
	for i := 0; i < maxNew; i++ {
		select {
		case <-ctx.Done():
			flush()
			return nil
		default:
		}
		if len(ids) >= z.MaxSeq {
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
		z.lastGenerated++
		if piece := tok.DecodeToken(next, decoder); piece != "" {
			emit(piece)
		}
		if i+1 >= maxNew {
			flush()
			return nil
		}
		logits, err = z.Forward(next, len(ids)-1)
		if err != nil {
			return err
		}
	}
	flush()
	return nil
}

func (z *Zaya) LastPrefill() time.Duration { return z.lastPrefill }
func (z *Zaya) LastGenerated() int         { return z.lastGenerated }
