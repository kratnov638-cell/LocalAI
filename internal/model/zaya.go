package model

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"sync"
	"time"

	"localai/internal/gguf"
	"localai/internal/hwprofile"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

// Zaya implements the legacy alternating 40-layer CCA / 40-layer sparse-MoE
// ZAYA1 GGUF layout. It deliberately does not share Dense's transformer block.
type Zaya struct {
	GGUF                                                              *gguf.File
	Dim, Layers, Heads, KVHeads, HeadDim, RopeDim, Experts, ExpertDim int
	Epsilon, RopeBase                                                 float64
	MaxSeq                                                            int
	ropeCoefficients                                                  *ropeTable
	layerPrefixes                                                     []string
	biasNames                                                         map[string]string
	hasLayerEDA                                                       []bool
	embeddingRaw                                                      []byte
	embeddingDataTried                                                bool
	embeddingPacked                                                   []byte
	hiddenScratch, residualScratch, normScratch                       []float32
	attnScores                                                        []float64
	attnOutput                                                        []float32
	ccaRaw, ccaPrevDepth, ccaCurDepth, ccaGrouped                     []float32
	ccaQRes, ccaKRes, ccaQ, ccaK                                      []float32
	moeRouterScratch, moeGateScratch                                  []float32
	moeRouterState                                                    [2][]float32
	moeLogitsScratch, moeProbsScratch                                 []float32
	moeExpertGateUp, moeExpertInner                                   []float32
	logitsScratch                                                     []float32
	sampleScratch                                                     samplerScratch
	cachedIDs, ckptIDs                                                []int
	ckptConv, ckptPrevHidden                                          []float32
	lastPrefill                                                       time.Duration
	lastGenerated                                                     int
	kCache, vCache                                                    []float32 // [layer][position][kv_head][head_dim]
	convState, prevHidden                                             []float32 // [layer][2][1280], [layer][dim]
	weights                                                           map[string][]float32
	expertCache                                                       map[string]*list.Element
	expertLRU                                                         *list.List
	expertCacheLimitBytes                                             uint64
	expertCacheBytes                                                  uint64
}

type expertWeights struct {
	name   string
	id     int
	packed []byte
	values []float32
	bytes  uint64
}

func (z *Zaya) cacheExpert(key string, item expertWeights) {
	if item.bytes == 0 || item.bytes > z.expertCacheLimitBytes {
		return
	}
	for z.expertCacheBytes+item.bytes > z.expertCacheLimitBytes {
		old := z.expertLRU.Back()
		if old == nil {
			break
		}
		previous := old.Value.(expertWeights)
		delete(z.expertCache, fmt.Sprintf("%s#%d", previous.name, previous.id))
		z.expertCacheBytes -= previous.bytes
		z.expertLRU.Remove(old)
	}
	elem := z.expertLRU.PushFront(item)
	z.expertCache[key] = elem
	z.expertCacheBytes += item.bytes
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
	z := &Zaya{GGUF: g, MaxSeq: maxSeq, weights: map[string][]float32{}, expertCache: map[string]*list.Element{}, expertLRU: list.New(), expertCacheLimitBytes: hwprofile.RecommendedExpertCacheBytes()}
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
	if half := z.RopeDim / 2; half > 0 {
		inverse := make([]float64, half)
		for i := range inverse {
			inverse[i] = 1 / math.Pow(z.RopeBase, float64(i)/float64(half))
		}
		z.ropeCoefficients = newRopeTable(z.MaxSeq, inverse, 1)
	}
	for _, name := range []string{"token_embd.weight", "output_norm.weight", "res_scale_hs.weight", "res_scale_hs.bias", "res_scale_res.weight", "res_scale_res.bias"} {
		if _, ok := g.Tensors[name]; !ok {
			return nil, fmt.Errorf("missing %s", name)
		}
	}
	z.kCache = make([]float32, z.Layers*maxSeq*z.KVHeads*z.HeadDim)
	z.vCache = make([]float32, len(z.kCache))
	z.hiddenScratch = make([]float32, z.Dim)
	z.residualScratch = make([]float32, z.Dim)
	z.normScratch = make([]float32, z.Dim)
	z.attnScores = make([]float64, maxSeq)
	z.attnOutput = make([]float32, 1024)
	z.ccaRaw = make([]float32, 1280)
	z.ccaPrevDepth = make([]float32, 1280)
	z.ccaCurDepth = make([]float32, 1280)
	z.ccaGrouped = make([]float32, 1280)
	z.ccaQRes = make([]float32, 1024)
	z.ccaKRes = make([]float32, 256)
	z.ccaQ = make([]float32, 1024)
	z.ccaK = make([]float32, 256)
	z.moeRouterScratch = make([]float32, 256)
	z.moeGateScratch = make([]float32, 256)
	z.moeRouterState[0] = make([]float32, 256)
	z.moeRouterState[1] = make([]float32, 256)
	z.moeLogitsScratch = make([]float32, z.Experts+1)
	z.moeProbsScratch = make([]float32, z.Experts+1)
	z.moeExpertGateUp = make([]float32, 2*z.Dim)
	z.moeExpertInner = make([]float32, z.Dim)
	if emb := g.Tensors["token_embd.weight"]; len(emb.Shape) == 2 && emb.Shape[0] > 0 && emb.Shape[0] <= uint64(math.MaxInt) {
		z.logitsScratch = make([]float32, int(emb.Shape[0]))
	}
	z.convState = make([]float32, z.Layers*2*(z.Heads*z.HeadDim+z.KVHeads*z.HeadDim))
	z.prevHidden = make([]float32, z.Layers*z.Dim)
	z.layerPrefixes = make([]string, z.Layers)
	z.hasLayerEDA = make([]bool, z.Layers)
	z.biasNames = make(map[string]string)
	for name := range g.Tensors {
		if strings.HasSuffix(name, "weight") {
			bias := strings.TrimSuffix(name, "weight") + "bias"
			if _, ok := g.Tensors[bias]; ok {
				z.biasNames[name] = bias
			}
		}
	}
	for layer := 0; layer < z.Layers; layer++ {
		p := fmt.Sprintf("blk.%d.", layer)
		z.layerPrefixes[layer] = p
		_, z.hasLayerEDA[layer] = g.Tensors[p+"zaya_router_eda.weight"]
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

func (z *Zaya) biasName(name string) string {
	if z.biasNames != nil {
		return z.biasNames[name]
	}
	bias := strings.TrimSuffix(name, "weight") + "bias"
	if _, ok := z.GGUF.Tensors[bias]; ok {
		return bias
	}
	return ""
}

func (z *Zaya) mat(name string, x []float32) ([]float32, error) {
	t, ok := z.GGUF.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	if len(t.Shape) != 2 || t.Shape[0] > uint64(math.MaxInt) {
		return nil, fmt.Errorf("%s: expected 2-D matrix", name)
	}
	y := make([]float32, int(t.Shape[0]))
	if err := z.matInto(name, x, y); err != nil {
		return nil, err
	}
	return y, nil
}

func (z *Zaya) matInto(name string, x, dst []float32) error {
	t, ok := z.GGUF.Tensors[name]
	if !ok {
		return fmt.Errorf("missing tensor %q", name)
	}
	if len(t.Shape) != 2 || t.Shape[0] > uint64(math.MaxInt) {
		return fmt.Errorf("%s: expected 2-D matrix", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	if len(dst) != rows {
		return fmt.Errorf("%s: destination width %d, expected %d", name, len(dst), rows)
	}
	// ZAYA contains many small F32/F16 projection and router tensors. Sending
	// them through GGUF.MatVec re-reads and dequantizes 16-row chunks on every
	// token. Cache their decoded values once and reuse them for subsequent
	// tokens; large quantized matrices continue through the native/mmap path.
	if t.Type == 0 || t.Type == 1 {
		if len(x) != cols {
			return fmt.Errorf("%s: expected input width %d, got %d", name, cols, len(x))
		}
		weights, weightErr := z.weight(name)
		if weightErr != nil {
			return weightErr
		}
		for row := 0; row < rows; row++ {
			var sum float32
			wRow := weights[row*cols : (row+1)*cols : (row+1)*cols]
			for col, value := range x {
				sum += wRow[col] * value
			}
			dst[row] = sum
		}
	} else {
		if err := z.GGUF.MatVecInto(name, x, 0, dst); err != nil {
			return err
		}
	}
	if bias := z.biasName(name); bias != "" {
		b, err := z.weight(bias)
		if err != nil {
			return err
		}
		if len(b) != len(dst) {
			return fmt.Errorf("%s bias width mismatch", bias)
		}
		for i := range dst {
			dst[i] += b[i]
		}
	}
	return nil
}

func (z *Zaya) norm(x, w []float32) ([]float32, error) { return rms(x, w, z.Epsilon) }
func (z *Zaya) normInto(x, w, dst []float32) error     { return rmsInto(x, w, z.Epsilon, dst) }
func (z *Zaya) normInPlace(x, w []float32) error       { return rmsInPlace(x, w, z.Epsilon) }

func (z *Zaya) resScale(x, scale, bias []float32) ([]float32, error) {
	out := make([]float32, len(x))
	if err := z.resScaleInto(x, scale, bias, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (z *Zaya) resScaleInto(x, scale, bias, dst []float32) error {
	if len(x) != len(scale) || len(x) != len(bias) || len(dst) != len(x) {
		return errors.New("ZAYA residual scale shape mismatch")
	}
	for i := range x {
		dst[i] = (x[i] + bias[i]) * scale[i]
	}
	return nil
}

func (z *Zaya) resScaleInPlace(x, scale, bias []float32) error {
	return z.resScaleInto(x, scale, bias, x)
}
func (z *Zaya) rope(x []float32, pos int) {
	half := z.RopeDim / 2
	for i := 0; i < half; i++ {
		c, s, ok := z.ropeCoefficients.coefficients(pos, i)
		if !ok {
			a := float64(pos) / math.Pow(z.RopeBase, float64(i)/float64(half))
			c, s = float32(math.Cos(a)), float32(math.Sin(a))
		}
		l, r := x[i], x[i+half]
		x[i] = l*c - r*s
		x[i+half] = l*s + r*c
	}
}

func (z *Zaya) ccaInto(layer int, h []float32, pos int, dst []float32) error {
	p := z.layerPrefixes[layer]
	raw := z.ccaRaw
	qraw := raw[:1024:1024]
	kraw := raw[1024:1280:1280]
	if e := z.matInto(p+"attn_q.weight", h, qraw); e != nil {
		return e
	}
	if e := z.matInto(p+"attn_k.weight", h, kraw); e != nil {
		return e
	}
	width := len(raw)
	state := z.convState[layer*2*width : (layer+1)*2*width]
	cw, e := z.weight(p + "ssm_conv1d.weight")
	if e != nil {
		return e
	}
	cb, e := z.weight(p + "ssm_conv1d.bias")
	if e != nil {
		return e
	}
	if len(cw) != width*2 || len(cb) != width {
		return fmt.Errorf("%sCCA convolution shape mismatch", p)
	}
	prevDepth, curDepth := z.ccaPrevDepth, z.ccaCurDepth
	clear(prevDepth)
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
		return e
	}
	convB, e := z.weight(p + "cca_conv_grp.bias")
	if e != nil {
		return e
	}
	if len(convW) != 1280*128*2 || len(convB) != 1280 {
		return fmt.Errorf("%sCCA grouped convolution shape mismatch", p)
	}
	grouped := z.ccaGrouped
	for grp := 0; grp < 10; grp++ {
		gOff := grp * 128
		pPrev := prevDepth[gOff : gOff+128 : gOff+128]
		pCur := curDepth[gOff : gOff+128 : gOff+128]
		for ch := 0; ch < 128; ch++ {
			out := gOff + ch
			wRow := convW[out*256 : (out+1)*256 : (out+1)*256]
			var sum float32
			for c := 0; c < 128; c++ {
				sum += pPrev[c] * wRow[c*2]
				sum += pCur[c] * wRow[c*2+1]
			}
			grouped[out] = sum + convB[out]
		}
	}
	qPre := qraw
	kPre := kraw
	qRes, kRes := z.ccaQRes, z.ccaKRes
	clear(kRes)
	for kvh := 0; kvh < 2; kvh++ {
		for hq := 0; hq < 4; hq++ {
			head := kvh*4 + hq
			for j := 0; j < 128; j++ {
				qRes[head*128+j] = (qPre[head*128+j] + kPre[kvh*128+j]) * 0.5
				kRes[kvh*128+j] += qRes[head*128+j] * 0.25
			}
		}
	}
	q, k := z.ccaQ, z.ccaK
	ks, e := z.weight(p + "cca_k_scale.weight")
	if e != nil {
		return e
	}
	const sqrt128 = 11.313708498984761 // math.Sqrt(128)
	for head := 0; head < 8; head++ {
		var n float64
		for j := 0; j < 128; j++ {
			v := grouped[head*128+j] + qRes[head*128+j]
			q[head*128+j] = v
			n += float64(v * v)
		}
		scale := float32(sqrt128 / math.Max(math.Sqrt(n), 1e-12))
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
		scale := float32(sqrt128/math.Max(math.Sqrt(n), 1e-12)) * ks[head]
		for j := 0; j < 128; j++ {
			k[head*128+j] *= scale
		}
		z.rope(k[head*128:(head+1)*128], pos)
	}
	const cacheWidth = 256
	off := (layer*z.MaxSeq + pos) * cacheWidth
	copy(z.kCache[off:off+cacheWidth], k)
	if e := z.matInto(p+"cca_val_proj1.weight", h, z.vCache[off:off+128:off+128]); e != nil {
		return e
	}
	prev := z.prevHidden[layer*z.Dim : (layer+1)*z.Dim]
	if e := z.matInto(p+"cca_val_proj2.weight", prev, z.vCache[off+128:off+cacheWidth:off+cacheWidth]); e != nil {
		return e
	}
	copy(prev, h)
	att := z.attnOutput
	clear(att)
	const invSqrt128 = 1 / sqrt128
	layerBase := layer * z.MaxSeq * cacheWidth
	for head := 0; head < 8; head++ {
		kvh := head / 4
		qHead := q[head*128 : (head+1)*128 : (head+1)*128]
		scores := z.attnScores[:pos+1]
		mx := math.Inf(-1)
		for t := 0; t <= pos; t++ {
			base := layerBase + t*cacheWidth + kvh*128
			kVec := z.kCache[base : base+128 : base+128]
			var dot float64
			for j := 0; j < 128; j++ {
				dot += float64(qHead[j]) * float64(kVec[j])
			}
			s := dot * invSqrt128
			scores[t] = s
			if s > mx {
				mx = s
			}
		}
		var total float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			total += scores[i]
		}
		attHead := att[head*128 : (head+1)*128 : (head+1)*128]
		for t := 0; t <= pos; t++ {
			prob := float32(scores[t] / total)
			base := layerBase + t*cacheWidth + kvh*128
			vVec := z.vCache[base : base+128 : base+128]
			for j := 0; j < 128; j++ {
				attHead[j] += prob * vVec[j]
			}
		}
	}
	return z.matInto(p+"attn_output.weight", att, dst)
}

func (z *Zaya) expertMatVecInto(name string, expert int, x, dst []float32) error {
	t, ok := z.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 3 || int(t.Shape[0]) != z.Experts {
		return fmt.Errorf("%s: expected [experts,out,in] tensor", name)
	}
	rows, cols := int(t.Shape[1]), int(t.Shape[2])
	if len(dst) != rows {
		return fmt.Errorf("%s: destination length %d, expected %d", name, len(dst), rows)
	}
	block, bpb, e := gguf.BlockLayout(t.Type)
	if e != nil {
		return e
	}
	elements := uint64(rows) * uint64(cols)
	if elements%block != 0 {
		return errors.New("ZAYA expert dimensions not block aligned")
	}
	packedBytes := elements / block * bpb
	var w []float32
	if tensorData, dataErr := z.GGUF.TensorData(name); dataErr != nil {
		return dataErr
	} else if len(tensorData) > 0 {
		start := uint64(expert) * packedBytes
		end := start + packedBytes
		if end < start || end > uint64(len(tensorData)) {
			return errors.New("ZAYA expert packed range is outside tensor data")
		}
		packed := tensorData[int(start):int(end)]
		if used, nativeErr := nativequant.MatVecInto(packed, x, dst, rows, cols, t.Type, 0); nativeErr != nil {
			return nativeErr
		} else if used {
			// The mapped tensor is already a stable zero-copy view. Do not copy each
			// expert into the LRU: large MoE working sets otherwise churn gigabytes
			// of short-lived packed buffers between generated tokens.
			return nil
		}
		key := fmt.Sprintf("%s#%d", name, expert)
		if elem, exists := z.expertCache[key]; exists {
			z.expertLRU.MoveToFront(elem)
			item := elem.Value.(expertWeights)
			if len(item.values) > 0 {
				w = item.values
			} else {
				z.expertLRU.Remove(elem)
				delete(z.expertCache, key)
				z.expertCacheBytes -= item.bytes
			}
		}
		if w == nil {
			w, e = gguf.Dequantize(packed, t.Type, rows*cols)
			if e != nil {
				return e
			}
			weightBytes := uint64(len(w)) * 4
			z.cacheExpert(key, expertWeights{name: name, id: expert, values: w, bytes: weightBytes})
		}
	} else {
		key := fmt.Sprintf("%s#%d", name, expert)
		if elem, exists := z.expertCache[key]; exists {
			z.expertLRU.MoveToFront(elem)
			item := elem.Value.(expertWeights)
			if len(item.packed) > 0 {
				if used, nativeErr := nativequant.MatVecInto(item.packed, x, dst, rows, cols, t.Type, 0); nativeErr != nil {
					return nativeErr
				} else if used {
					return nil
				}
				w, e = gguf.Dequantize(item.packed, t.Type, rows*cols)
				if e != nil {
					return e
				}
				z.expertLRU.Remove(elem)
				delete(z.expertCache, key)
				z.expertCacheBytes -= item.bytes
				weightBytes := uint64(len(w)) * 4
				z.cacheExpert(key, expertWeights{name: name, id: expert, values: w, bytes: weightBytes})
			} else {
				w = item.values
			}
		} else {
			raw := make([]byte, int(packedBytes))
			if e = z.GGUF.ReadAt(name, uint64(expert)*packedBytes, raw); e != nil {
				return e
			}
			if used, nativeErr := nativequant.MatVecInto(raw, x, dst, rows, cols, t.Type, 0); nativeErr != nil {
				return nativeErr
			} else if used {
				z.cacheExpert(key, expertWeights{name: name, id: expert, packed: raw, bytes: uint64(len(raw))})
				return nil
			}
			w, e = gguf.Dequantize(raw, t.Type, rows*cols)
			if e != nil {
				return e
			}
			weightBytes := uint64(len(w)) * 4
			z.cacheExpert(key, expertWeights{name: name, id: expert, values: w, bytes: weightBytes})
		}
	}
	const rowsPerTask = 16
	workers := min(hwprofile.WorkerLimit(), (rows+rowsPerTask-1)/rowsPerTask)
	if workers <= 1 || rows < 64 {
		for r := 0; r < rows; r++ {
			var sum float32
			wRow := w[r*cols : (r+1)*cols : (r+1)*cols]
			for c := 0; c < cols; c++ {
				sum += wRow[c] * x[c]
			}
			dst[r] = sum
		}
		return nil
	}
	tasks := make(chan int, workers*2)
	var wg sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			defer hwprofile.PinWorker(worker)()
			for first := range tasks {
				last := min(first+rowsPerTask, rows)
				for r := first; r < last; r++ {
					var sum float32
					wRow := w[r*cols : (r+1)*cols : (r+1)*cols]
					for c := 0; c < cols; c++ {
						sum += wRow[c] * x[c]
					}
					dst[r] = sum
				}
			}
		}(worker)
	}
	for first := 0; first < rows; first += rowsPerTask {
		tasks <- first
	}
	close(tasks)
	wg.Wait()
	return nil
}

func (z *Zaya) moeInto(layer int, h, prevRouter, nextRouter, dst []float32) error {
	p := z.layerPrefixes[layer]
	router := z.moeRouterScratch
	if e := z.matInto(p+"ffn_gate_inp.weight", h, router); e != nil {
		return e
	}
	if z.hasLayerEDA[layer] && prevRouter != nil {
		w, e := z.weight(p + "zaya_router_eda.weight")
		if e != nil {
			return e
		}
		if len(w) != len(router) {
			return errors.New("ZAYA EDA router state mismatch")
		}
		for i := range router {
			router[i] += prevRouter[i] * w[i]
		}
	}
	copy(nextRouter, router)
	fn, e := z.weight(p + "ffn_norm.weight")
	if e != nil {
		return e
	}
	if e := z.normInPlace(router, fn); e != nil {
		return e
	}
	gate := z.moeGateScratch
	if e := z.matInto(p+"ffn_gate.weight", router, gate); e != nil {
		return e
	}
	for i := range gate {
		gate[i] = float32(0.5 * float64(gate[i]) * (1 + math.Erf(float64(gate[i])/math.Sqrt2)))
	}
	if e := z.matInto(p+"zaya_router_mlp2.weight", gate, router); e != nil {
		return e
	}
	for i := range router {
		router[i] = float32(0.5 * float64(router[i]) * (1 + math.Erf(float64(router[i])/math.Sqrt2)))
	}
	logits := z.moeLogitsScratch
	if e := z.matInto(p+"zaya_router_mlp4.weight", router, logits); e != nil {
		return e
	}
	mx := float32(math.Inf(-1))
	for _, v := range logits {
		if v > mx {
			mx = v
		}
	}
	probs := z.moeProbsScratch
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
		return e
	}
	if len(bias) != len(probs) {
		return errors.New("ZAYA router bias width mismatch")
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
		pExp := probs[expert]
		for i := range dst {
			dst[i] = h[i] * pExp
		}
		return nil
	}
	packed := z.moeExpertGateUp
	if e := z.expertMatVecInto(p+"ffn_gate_up_exps.weight", expert, h, packed); e != nil {
		return e
	}
	inner := z.moeExpertInner
	for i := range inner {
		v := packed[i]
		inner[i] = v / (1 + float32(math.Exp(float64(-max(-80, min(80, v)))))) * packed[i+len(inner)]
	}
	if e := z.expertMatVecInto(p+"ffn_down_exps.weight", expert, inner, dst); e != nil {
		return e
	}
	pExp := probs[expert]
	for i := range dst {
		dst[i] *= pExp
	}
	return nil
}

func (z *Zaya) rowInto(token int, dst []float32) error {
	emb := z.GGUF.Tensors["token_embd.weight"]
	if uint64(token) >= emb.Shape[0] {
		return errors.New("ZAYA token ID outside vocabulary")
	}
	block, bpb, e := gguf.BlockLayout(emb.Type)
	if e != nil {
		return e
	}
	cols := emb.Shape[1]
	rowBytes := cols / block * bpb
	if !z.embeddingDataTried {
		raw, err := z.GGUF.TensorData(emb.Name)
		if err != nil {
			return err
		}
		z.embeddingRaw = raw
		z.embeddingDataTried = true
	}
	start := uint64(token) * rowBytes
	var raw []byte
	if len(z.embeddingRaw) > 0 {
		if start > uint64(len(z.embeddingRaw)) || rowBytes > uint64(len(z.embeddingRaw))-start {
			return errors.New("ZAYA mapped embedding row out of range")
		}
		raw = z.embeddingRaw[int(start) : int(start)+int(rowBytes)]
	} else {
		if cap(z.embeddingPacked) < int(rowBytes) {
			z.embeddingPacked = make([]byte, int(rowBytes))
		}
		raw = z.embeddingPacked[:int(rowBytes)]
		if e = z.GGUF.ReadAt(emb.Name, start, raw); e != nil {
			return e
		}
	}
	return gguf.DequantizeInto(raw, emb.Type, dst)
}

func (z *Zaya) Forward(token, position int) ([]float32, error) {
	logits, err := z.forward(token, position, true)
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), logits...), nil
}

func (z *Zaya) forward(token, position int, computeLogits bool) ([]float32, error) {
	if token < 0 || position < 0 || position >= z.MaxSeq {
		return nil, errors.New("ZAYA token or position outside configured range")
	}
	if position == 0 && len(z.cachedIDs) > 0 {
		clear(z.convState)
		clear(z.prevHidden)
		z.cachedIDs = z.cachedIDs[:0]
	}
	prevLen := len(z.cachedIDs)
	wasSequential := position == prevLen
	z.cachedIDs = z.cachedIDs[:0]
	hidden := z.hiddenScratch
	if e := z.rowInto(token, hidden); e != nil {
		return nil, e
	}
	residual := z.residualScratch
	h := z.normScratch
	var prevRouter []float32
	routerSlot := 0
	for layer := 0; layer < z.Layers; layer++ {
		p := z.layerPrefixes[layer]
		hs, e := z.weight(p + "res_scale_hs.weight")
		if e != nil {
			return nil, e
		}
		hb, e := z.weight(p + "res_scale_hs.bias")
		if e != nil {
			return nil, e
		}
		if e := z.resScaleInPlace(hidden, hs, hb); e != nil {
			return nil, e
		}
		if layer == 0 {
			copy(residual, hidden)
		} else {
			rs, e := z.weight(p + "res_scale_res.weight")
			if e != nil {
				return nil, e
			}
			rb, e := z.weight(p + "res_scale_res.bias")
			if e != nil {
				return nil, e
			}
			if e := z.resScaleInPlace(residual, rs, rb); e != nil {
				return nil, e
			}
			for i := range residual {
				residual[i] += hidden[i]
			}
		}
		an, e := z.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		if e := z.normInto(residual, an, h); e != nil {
			return nil, e
		}
		if layer%2 == 0 {
			e = z.ccaInto(layer, h, position, hidden)
		} else {
			nextRouter := z.moeRouterState[routerSlot]
			e = z.moeInto(layer, h, prevRouter, nextRouter, hidden)
			prevRouter = nextRouter
			routerSlot ^= 1
		}
		if e != nil {
			return nil, e
		}
	}
	if !computeLogits {
		if wasSequential {
			z.cachedIDs = append(z.cachedIDs[:prevLen], token)
		}
		return nil, nil
	}
	rs, e := z.weight("res_scale_res.weight")
	if e != nil {
		return nil, e
	}
	rb, e := z.weight("res_scale_res.bias")
	if e != nil {
		return nil, e
	}
	if e := z.resScaleInPlace(residual, rs, rb); e != nil {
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
	if e := z.resScaleInPlace(hidden, hs, hb); e != nil {
		return nil, e
	}
	for i := range residual {
		residual[i] += hidden[i]
	}
	ow, e := z.weight("output_norm.weight")
	if e != nil {
		return nil, e
	}
	if e := z.normInto(residual, ow, h); e != nil {
		return nil, e
	}
	emb := z.GGUF.Tensors["token_embd.weight"]
	rows := int(emb.Shape[0])
	if cap(z.logitsScratch) < rows {
		z.logitsScratch = make([]float32, rows)
	}
	dst := z.logitsScratch[:rows]
	if err := z.GGUF.MatVecInto("token_embd.weight", h, 0, dst); err != nil {
		return nil, err
	}
	if wasSequential {
		z.cachedIDs = append(z.cachedIDs[:prevLen], token)
	}
	return dst, nil
}

func (z *Zaya) saveRecurrentCheckpoint(ids []int) {
	if len(z.ckptConv) != len(z.convState) {
		z.ckptConv = make([]float32, len(z.convState))
	}
	if len(z.ckptPrevHidden) != len(z.prevHidden) {
		z.ckptPrevHidden = make([]float32, len(z.prevHidden))
	}
	copy(z.ckptConv, z.convState)
	copy(z.ckptPrevHidden, z.prevHidden)
	z.ckptIDs = append(z.ckptIDs[:0], ids...)
}

func (z *Zaya) restoreRecurrentCheckpoint() {
	copy(z.convState, z.ckptConv)
	copy(z.prevHidden, z.ckptPrevHidden)
	z.cachedIDs = append(z.cachedIDs[:0], z.ckptIDs...)
}

func (z *Zaya) Reset() {
	z.lastPrefill = 0
	z.lastGenerated = 0
	z.cachedIDs = z.cachedIDs[:0]
	z.ckptIDs = z.ckptIDs[:0]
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
	ids := append([]int(nil), prompt...)
	if len(ids) == 0 {
		ids = []int{tok.BOS}
	}
	trimmed := false
	if len(ids) > z.MaxSeq {
		ids = ids[len(ids)-z.MaxSeq:]
		trimmed = true
	}
	startPos := 0
	if !trimmed && os.Getenv("LOCALAI_DISABLE_PREFIX_CACHE") != "1" {
		if strictPrefixMatch(z.cachedIDs, ids) {
			startPos = len(z.cachedIDs)
		} else if strictPrefixMatch(z.ckptIDs, ids) {
			z.restoreRecurrentCheckpoint()
			startPos = len(z.ckptIDs)
		}
	}
	if startPos == 0 {
		z.Reset()
	}
	z.lastGenerated = 0
	splitPos := findTrailingThinkSplit(ids, startPos, tok)
	started := time.Now()
	var logits []float32
	for pos := startPos; pos < len(ids); pos++ {
		if pos == splitPos {
			z.saveRecurrentCheckpoint(ids[:splitPos])
		}
		select {
		case <-ctx.Done():
			return nil
		default:
		}
		var err error
		logits, err = z.forward(ids[pos], pos, pos == len(ids)-1)
		if err != nil {
			z.Reset()
			return err
		}
	}
	if splitPos < 0 {
		z.saveRecurrentCheckpoint(ids)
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
		next, err := sampleWithScratch(logits, ids, temperature, topP, repetition, topK, tok.StopIDs, rng, &z.sampleScratch)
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
		logits, err = z.forward(next, len(ids)-1, true)
		if err != nil {
			return err
		}
	}
	flush()
	return nil
}

func (z *Zaya) LastPrefill() time.Duration { return z.lastPrefill }
func (z *Zaya) LastGenerated() int         { return z.lastGenerated }
