package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
	"sync"
	"time"

	"localai/internal/experimental/lowbitnative"
	"localai/internal/experimental/ssmnative"
	"localai/internal/gguf"
	"localai/internal/nativequant"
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
	MaxSeq                                             int
	ropeCoefficients                                   *ropeTable
	attnScores                                         []float64
	attnOutput                                         []float32
	ssmMixed                                           []float32
	ssmQ, ssmK                                         []float32
	ssmBeta, ssmDecay                                  []float32
	ssmCore, ssmPredicted, ssmDelta                    []float32
	fullQ, fullGate, fullK                             []float32
	normScratch                                        []float32
	lastPrefill                                        time.Duration
	lastGenerated                                      int
	full                                               map[int]bool
	kCache, vCache                                     map[int][]float32
	convState                                          map[int][]float32 // [kernel-1][qkv_width]
	recurrent                                          map[int][]float32 // [value_head][key_dim][value_dim]
	weights                                            map[string][]float32
	matScratch                                         map[string][]float32
	layerPrefixes                                      []string
	biasNames                                          map[string]string
	embeddingRaw                                       []byte
	embeddingDataTried                                 bool
	embeddingScratch                                   []float32
	embeddingPacked                                    []byte
	profileProjections                                 bool
	projectionStats                                    map[string]Qwen35ProjectionStat
	projectionObserver                                 func(string, []float32)                           // opt-in calibration hook; nil in normal inference
	projectionOverride                                 func(name string, x, dst []float32) (bool, error) // nil-default test-only decode hook
	tokenObserver                                      func(int)                                         // nil-default test-only sampled-token observer
	ssmWorkers                                         int
	ssmHeadScratch                                     []float32
	ssmFactorScratch                                   []float32
	ssmNative                                          bool // opt-in ABI v8 AVX2 path; requires LOCALAI_QWEN38_SSM_NATIVE=1 and an explicit candidate DLL
	ssmWait                                            sync.WaitGroup
	ssmPool                                            *qwen35SSMHeadPool
	attnWorkers                                        int
	attnScoreScratch                                   []float64
	sampleScratch                                      samplerScratch
	cachedIDs                                          []int
	ckptIDs                                            []int
	ckptConv                                           map[int][]float32
	ckptRecurrent                                      map[int][]float32
}

// Qwen35ProjectionStat is an opt-in decode diagnostic. It measures synchronous
// MatVec wall time per tensor and is populated only when
// LOCALAI_QWEN_PROJECTIONS=1; the normal inference path pays no timer cost.
type Qwen35ProjectionStat struct {
	Calls   int64   `json:"calls"`
	TotalMS float64 `json:"total_ms"`
}

// qwen35SequenceScratch is owned by one prefill invocation. It lets successive
// hybrid layers reuse large token-batch buffers without retaining another
// prompt-sized allocation per layer or sharing mutable scratch across requests.
type qwen35SequenceScratch struct {
	mixed, core, attention []float32
	normRows               [][]float32
	batchInput             []float32
	batchInputRows         [][]float32
	batchOutput            [4][]float32
	batchNativeOutput      [4][]float32
	batchRows              [4][][]float32
	attentionOutput        []float32
	scores                 []float64
	q, k                   []float32
	beta, decay            []float32
	predicted, delta       []float32
	fullQ, fullGate, fullK []float32
}

func qwen35ScratchRow(storage []float32, token, width int) []float32 {
	start := token * width
	return storage[start : start+width]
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
	d := &Qwen35{GGUF: g, MaxSeq: maxSeq, weights: map[string][]float32{}, matScratch: map[string][]float32{}, biasNames: map[string]string{}, full: map[int]bool{}, kCache: map[int][]float32{}, vCache: map[int][]float32{}, convState: map[int][]float32{}, recurrent: map[int][]float32{}, profileProjections: os.Getenv("LOCALAI_QWEN_PROJECTIONS") == "1", projectionStats: map[string]Qwen35ProjectionStat{}, ssmNative: os.Getenv("LOCALAI_QWEN38_SSM_NATIVE") == "1"}
	if d.ssmNative {
		if err := ssmnative.Status(); err != nil {
			return nil, fmt.Errorf("LOCALAI_QWEN38_SSM_NATIVE=1 but isolated native SSM candidate is unavailable: %w", err)
		}
	}
	// Qwen3.8 exports its optional MTP/next-token-prediction transformer
	// blocks in block_count, after the ordinary autoregressive decoder stack.
	// They live under blk.N just like decoder layers, but must not participate
	// in normal token-by-token inference. Older Qwen3.5 files omit this field.
	totalLayers := int(meta("block_count", 0))
	nextnLayers := int(meta("nextn_predict_layers", 0))
	if nextnLayers < 0 || nextnLayers >= totalLayers {
		return nil, fmt.Errorf("Qwen3.5 invalid nextn_predict_layers=%d for block_count=%d", nextnLayers, totalLayers)
	}
	d.Layers = totalLayers - nextnLayers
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
	d.layerPrefixes = make([]string, d.Layers)
	for layer := range d.layerPrefixes {
		d.layerPrefixes[layer] = fmt.Sprintf("blk.%d.", layer)
	}
	for name := range g.Tensors {
		if strings.HasSuffix(name, "weight") {
			bias := strings.TrimSuffix(name, "weight") + "bias"
			if _, ok := g.Tensors[bias]; ok {
				d.biasNames[name] = bias
			}
		}
	}
	if half := d.RopeDim / 2; half > 0 {
		inverse := make([]float64, half)
		for i := range inverse {
			inverse[i] = math.Pow(d.RopeBase, -float64(i)/float64(half))
		}
		d.ropeCoefficients = newRopeTable(d.MaxSeq, inverse, 1)
	}
	interval := int(meta("full_attention_interval", 0))
	if interval <= 0 {
		return nil, errors.New("Qwen3.5 missing full_attention_interval")
	}
	if _, ok := m["tokenizer.ggml.tokens"].([]any); !ok {
		return nil, errors.New("Qwen3.5 missing tokenizer vocabulary")
	}
	// The MTP input projection/norm tensors are attached to the first MTP
	// block. Additional MTP decoder blocks (when depth > 1) contain only the
	// ordinary transformer tensors and are still outside the base decoder.
	if nextnLayers > 0 {
		p := fmt.Sprintf("blk.%d.nextn.", d.Layers)
		for _, spec := range []struct {
			name  string
			shape []uint64
		}{
			{"eh_proj.weight", []uint64{uint64(d.Dim), uint64(2 * d.Dim)}},
			{"enorm.weight", []uint64{uint64(d.Dim)}},
			{"hnorm.weight", []uint64{uint64(d.Dim)}},
			{"shared_head_norm.weight", []uint64{uint64(d.Dim)}},
		} {
			t, ok := g.Tensors[p+spec.name]
			if !ok {
				return nil, fmt.Errorf("Qwen3.5 nextn block %d missing %s", d.Layers, spec.name)
			}
			if len(t.Shape) != len(spec.shape) {
				return nil, fmt.Errorf("Qwen3.5 nextn %s rank mismatch: got %v want %v", spec.name, t.Shape, spec.shape)
			}
			for i := range spec.shape {
				if t.Shape[i] != spec.shape[i] {
					return nil, fmt.Errorf("Qwen3.5 nextn %s shape mismatch: got %v want %v", spec.name, t.Shape, spec.shape)
				}
			}
		}
	}
	for layer := 0; layer < d.Layers; layer++ {
		p := d.layerPrefixes[layer]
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
	d.attnScores = make([]float64, maxSeq)
	d.attnOutput = make([]float32, d.Dim)
	keyWidth, valueWidth := d.KeyHeads*d.KeyDim, d.ValueHeads*d.ValueDim
	d.ssmMixed = make([]float32, 2*keyWidth+valueWidth)
	d.ssmQ = make([]float32, valueWidth)
	d.ssmK = make([]float32, valueWidth)
	d.ssmBeta = make([]float32, d.ValueHeads)
	d.ssmDecay = make([]float32, d.ValueHeads)
	d.ssmCore = make([]float32, valueWidth)
	d.ssmPredicted = make([]float32, d.ValueDim)
	d.ssmDelta = make([]float32, d.ValueDim)
	d.ssmWorkers = min(qwen35SSMWorkerLimit(), d.ValueHeads)
	if d.ssmNative {
		d.ssmFactorScratch = make([]float32, d.ValueHeads)
	}
	if d.ssmWorkers > 1 {
		d.ssmPool = qwen35SSMHeadPoolInstance()
		d.ssmWorkers = min(d.ssmWorkers, d.ssmPool.workers)
		d.ssmHeadScratch = make([]float32, d.ssmWorkers*2*d.ValueDim)
	}
	d.attnWorkers = qwen35AttentionWorkerLimit(d.ssmWorkers)
	if d.attnWorkers > 1 {
		d.attnScoreScratch = make([]float64, d.attnWorkers*maxSeq)
	}
	d.fullQ = make([]float32, d.Dim)
	d.fullGate = make([]float32, d.Dim)
	d.fullK = make([]float32, d.KVHeads*d.HeadDim)
	d.normScratch = make([]float32, d.Dim)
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
	if !d.embeddingDataTried {
		raw, err := d.GGUF.TensorData(name)
		if err != nil {
			return nil, err
		}
		d.embeddingRaw = raw
		d.embeddingDataTried = true
	}
	start := uint64(row) * rowBytes
	if start > t.Bytes || rowBytes > t.Bytes-start {
		return nil, fmt.Errorf("%s: embedding row byte range is invalid", name)
	}
	var raw []byte
	if len(d.embeddingRaw) > 0 {
		if start > uint64(len(d.embeddingRaw)) || rowBytes > uint64(len(d.embeddingRaw))-start {
			return nil, fmt.Errorf("%s: mapped embedding row is out of range", name)
		}
		raw = d.embeddingRaw[int(start):int(start+rowBytes)]
	} else {
		raw = make([]byte, int(rowBytes))
		if err := d.GGUF.ReadAt(name, start, raw); err != nil {
			return nil, err
		}
	}
	return gguf.Dequantize(raw, t.Type, int(cols))
}

// rowInto is the decode-only embedding path. A single forward consumes and
// mutates this row synchronously, so its storage can be reused on the next
// token. Prefill keeps using row(), because all prompt embeddings coexist.
func (d *Qwen35) rowInto(name string, row int) ([]float32, error) {
	t, ok := d.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 2 || row < 0 || uint64(row) >= t.Shape[0] {
		return nil, fmt.Errorf("%s: invalid embedding row %d", name, row)
	}
	block, bpb, err := gguf.BlockLayout(t.Type)
	if err != nil {
		return nil, err
	}
	cols := t.Shape[1]
	if cols%block != 0 || cols > uint64(math.MaxInt) {
		return nil, fmt.Errorf("%s: embedding row is not quantization-block aligned", name)
	}
	rowBytes := cols / block * bpb
	if !d.embeddingDataTried {
		raw, err := d.GGUF.TensorData(name)
		if err != nil {
			return nil, err
		}
		d.embeddingRaw = raw
		d.embeddingDataTried = true
	}
	start := uint64(row) * rowBytes
	if start > t.Bytes || rowBytes > t.Bytes-start || rowBytes > uint64(math.MaxInt) {
		return nil, fmt.Errorf("%s: embedding row byte range is invalid", name)
	}
	var raw []byte
	if len(d.embeddingRaw) > 0 {
		if start > uint64(len(d.embeddingRaw)) || rowBytes > uint64(len(d.embeddingRaw))-start {
			return nil, fmt.Errorf("%s: mapped embedding row is out of range", name)
		}
		raw = d.embeddingRaw[int(start):int(start+rowBytes)]
	} else {
		if cap(d.embeddingPacked) < int(rowBytes) {
			d.embeddingPacked = make([]byte, int(rowBytes))
		}
		raw = d.embeddingPacked[:int(rowBytes)]
		if err := d.GGUF.ReadAt(name, start, raw); err != nil {
			return nil, err
		}
	}
	if cap(d.embeddingScratch) < int(cols) {
		d.embeddingScratch = make([]float32, int(cols))
	}
	dst := d.embeddingScratch[:int(cols)]
	if err := gguf.DequantizeInto(raw, t.Type, dst); err != nil {
		return nil, err
	}
	return dst, nil
}

func (d *Qwen35) mat(name string, x []float32) ([]float32, error) {
	if d.projectionObserver != nil {
		d.projectionObserver(name, x)
	}
	t, ok := d.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 2 || t.Shape[0] > uint64(math.MaxInt) {
		return nil, fmt.Errorf("%s: invalid projection tensor", name)
	}
	y := d.matScratch[name]
	if len(y) != int(t.Shape[0]) {
		y = make([]float32, int(t.Shape[0]))
		d.matScratch[name] = y
	}
	var e error
	overridden := false
	if d.projectionOverride != nil {
		overridden, e = d.projectionOverride(name, x, y)
		if e != nil {
			return nil, e
		}
	}
	if overridden {
		// Experimental decode-only override; matBatch/prefill intentionally bypasses it.
	} else if d.profileProjections {
		started := time.Now()
		e = d.GGUF.MatVecInto(name, x, 0, y)
		stat := d.projectionStats[name]
		stat.Calls++
		stat.TotalMS += float64(time.Since(started).Nanoseconds()) / 1e6
		d.projectionStats[name] = stat
	} else {
		e = d.GGUF.MatVecInto(name, x, 0, y)
	}
	if e != nil {
		return nil, e
	}
	if bias := d.biasNames[name]; bias != "" {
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

// matAlloc preserves the public Forward result lifetime for logits. Internal
// projections use mat and model-owned buffers because their results are consumed
// before the next token is evaluated.
func (d *Qwen35) matAlloc(name string, x []float32) ([]float32, error) {
	y, e := d.GGUF.MatVec(name, x, 0)
	if e != nil {
		return nil, e
	}
	if bias := d.biasNames[name]; bias != "" {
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

// matBatch applies one GGUF matrix to a prompt batch. It snapshots input rows
// before reusing output slots because FFN down overwrites the gate slot.
func (d *Qwen35) matBatch(name string, xs [][]float32, scratch *qwen35SequenceScratch, slot int) ([][]float32, error) {
	if len(xs) == 0 {
		return nil, errors.New("empty Qwen3.5 projection batch")
	}
	var out [][]float32
	var err error
	if len(xs) >= 4 {
		if scratch == nil || slot < 0 || slot >= len(scratch.batchOutput) {
			return nil, errors.New("invalid Qwen3.5 batched projection scratch slot")
		}
		t, ok := d.GGUF.Tensors[name]
		if !ok || len(t.Shape) != 2 || t.Shape[0] > uint64(int(^uint(0)>>1)) || t.Shape[1] > uint64(int(^uint(0)>>1)) {
			return nil, fmt.Errorf("%s: invalid batched projection shape", name)
		}
		rows, cols := int(t.Shape[0]), int(t.Shape[1])
		maxInt := int(^uint(0) >> 1)
		if rows < 1 || cols < 1 || len(xs) > maxInt/rows || len(xs) > maxInt/cols {
			return nil, fmt.Errorf("%s: batched projection size overflows int", name)
		}
		inputCount := len(xs) * cols
		if cap(scratch.batchInput) < inputCount {
			scratch.batchInput = make([]float32, inputCount)
		} else {
			scratch.batchInput = scratch.batchInput[:inputCount]
		}
		// Snapshot all inputs before reusing this slot's output storage. The
		// FFN down projection reuses the gate slot, so xs may alias that storage.
		for token := range xs {
			if len(xs[token]) != cols {
				return nil, fmt.Errorf("%s: vector %d has width %d, expected %d", name, token, len(xs[token]), cols)
			}
			copy(scratch.batchInput[token*cols:], xs[token])
		}
		inputRows := scratch.batchInputRows
		if cap(inputRows) < len(xs) {
			inputRows = make([][]float32, len(xs))
		} else {
			inputRows = inputRows[:len(xs)]
		}
		for token := range inputRows {
			inputRows[token] = scratch.batchInput[token*cols : (token+1)*cols : (token+1)*cols]
		}
		scratch.batchInputRows = inputRows
		outputCount := len(xs) * rows
		if cap(scratch.batchOutput[slot]) < outputCount {
			scratch.batchOutput[slot] = make([]float32, outputCount)
		} else {
			scratch.batchOutput[slot] = scratch.batchOutput[slot][:outputCount]
		}
		out = scratch.batchRows[slot]
		if cap(out) < len(xs) {
			out = make([][]float32, len(xs))
		} else {
			out = out[:len(xs)]
		}
		for token := range out {
			start := token * rows
			out[token] = scratch.batchOutput[slot][start : start+rows : start+rows]
		}
		// The isolated ABI v8 candidate is opt-in and currently restricted to
		// the very large vocabulary projection. Its Q6_K/Q8_0 K=2 kernels have
		// bitwise parity with v7 MatVecMany; all other matrices retain v7.
		_, hasQwen38MTP := d.GGUF.Tensors["blk.32.nextn.eh_proj.weight"]
		if name == "output.weight" && hasQwen38MTP && os.Getenv("LOCALAI_QWEN38_V8_MATMUL_MANY") == "1" && (t.Type == 8 || t.Type == 14) {
			if err := lowbitnative.Status(); err != nil {
				return nil, fmt.Errorf("Qwen3.8 ABI v8 MatMulMany was explicitly enabled but is unavailable: %w", err)
			}
			raw, rawErr := d.GGUF.TensorData(name)
			if rawErr != nil {
				return nil, rawErr
			}
			nativeCount := len(xs) * rows
			if cap(scratch.batchNativeOutput[slot]) < nativeCount {
				scratch.batchNativeOutput[slot] = make([]float32, nativeCount)
			} else {
				scratch.batchNativeOutput[slot] = scratch.batchNativeOutput[slot][:nativeCount]
			}
			workers := gguf.NativeBatchWorkers(uint64(rows), t.Type, 0)
			// K=2 is the measured winner for Q8_0 and short Q6_K verify
			// batches. For larger Q6_K batches, full-K decodes each row once
			// and avoids repeating the unpack for every two-token tile.
			useK2 := t.Type == 8 || len(xs) <= 4
			if used, nativeErr := lowbitnative.MatMulManyInto(raw, scratch.batchInput, rows, cols, len(xs), t.Type, workers, useK2,
				scratch.batchNativeOutput[slot], scratch.batchOutput[slot]); nativeErr != nil {
				return nil, nativeErr
			} else if used {
				scratch.batchRows[slot] = out
				return out, nil
			}
		}
		// v7 batches independent MatVec calls behind one native pool dispatch.
		// It deliberately applies the original MatVec activation quantizer to
		// every prompt row; the GEMM kernel has different numerical semantics.
		if nativequant.NativeDLLVersion() == "v7" {
			raw, rawErr := d.GGUF.TensorData(name)
			if rawErr != nil {
				return nil, rawErr
			}
			if len(raw) > 0 {
				nativeCount := len(xs) * rows
				if cap(scratch.batchNativeOutput[slot]) < nativeCount {
					scratch.batchNativeOutput[slot] = make([]float32, nativeCount)
				} else {
					scratch.batchNativeOutput[slot] = scratch.batchNativeOutput[slot][:nativeCount]
				}
				workers := gguf.NativeBatchWorkers(uint64(rows), t.Type, 0)
				if used, nativeErr := nativequant.MatVecManyInto(raw, scratch.batchInput, rows, cols, len(xs), t.Type, workers,
					scratch.batchNativeOutput[slot], scratch.batchOutput[slot]); nativeErr != nil {
					return nil, nativeErr
				} else if used {
					scratch.batchRows[slot] = out
					return out, nil
				}
			}
		}
		// Native MatVec kernels use quantized activation transforms (Q4_0,
		// Q4_K, Q5_K and Q6_K). The native GEMM kernels instead decode weights
		// and multiply the original float activations. Those are not numerically
		// equivalent: the drift compounds through Qwen's 40+ hybrid layers and
		// changes prefill logits. Keep prefill on the exact same native MatVec
		// path as tokenwise decode until GEMM implements the same activation
		// quantization contract. The mapped weights remain cache-hot across rows.
		if nativequant.NativeDLLVersion() != "unavailable" {
			for token := range xs {
				input := scratch.batchInput[token*cols : (token+1)*cols]
				if err := d.GGUF.MatVecInto(name, input, 0, out[token]); err != nil {
					return nil, err
				}
			}
			scratch.batchRows[slot] = out
			return out, nil
		}
		if err = d.GGUF.MatMulInto(name, inputRows, 0, scratch.batchInput, nil, scratch.batchOutput[slot]); err != nil {
			return nil, err
		}
		for token := range out {
			start := token * rows
			out[token] = scratch.batchOutput[slot][start : start+rows : start+rows]
		}
		scratch.batchRows[slot] = out
	} else {
		out = make([][]float32, len(xs))
		for i := range xs {
			// A batch must own one output row per token; the single-token mat
			// path intentionally reuses its model-owned destination.
			out[i], err = d.matAlloc(name, xs[i])
			if err != nil {
				return nil, err
			}
		}
	}
	if err != nil {
		return nil, err
	}
	if bias := d.biasNames[name]; bias != "" {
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

func (d *Qwen35) normBatchInto(xs [][]float32, w []float32, dst [][]float32) error {
	if len(xs) == 0 || len(xs) != len(dst) {
		return errors.New("Qwen3.5 batched RMSNorm shape mismatch")
	}
	for i := range xs {
		if err := d.normInto(xs[i], w, dst[i]); err != nil {
			return err
		}
	}
	return nil
}

func (d *Qwen35) linearAttentionSequence(xs [][]float32, layer int, ctx context.Context, scratch *qwen35SequenceScratch) ([][]float32, error) {
	return d.linearAttentionSequenceMode(xs, layer, ctx, scratch, false, false)
}

func (d *Qwen35) linearAttentionSequenceMode(xs [][]float32, layer int, ctx context.Context, scratch *qwen35SequenceScratch, onlyLastOutput, stateOnly bool) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(xs) <= 1 && !stateOnly {
		onlyLastOutput = false
	}
	lastIdx := len(xs) - 1
	p := d.layerPrefixes[layer]
	qkvAll, err := d.matBatch(p+"attn_qkv.weight", xs, scratch, 0)
	if err != nil {
		return nil, err
	}
	var zAll [][]float32
	if !stateOnly {
		gateInputs := xs
		if onlyLastOutput {
			gateInputs = xs[lastIdx : lastIdx+1]
		}
		zAll, err = d.matBatch(p+"attn_gate.weight", gateInputs, scratch, 1)
		if err != nil {
			return nil, err
		}
	}
	betaAll, err := d.matBatch(p+"ssm_beta.weight", xs, scratch, 2)
	if err != nil {
		return nil, err
	}
	alphaAll, err := d.matBatch(p+"ssm_alpha.weight", xs, scratch, 3)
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
	for token := range xs {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		zCheck := valueWidth
		if !stateOnly {
			zCheck = len(zAll[0])
			if !onlyLastOutput {
				zCheck = len(zAll[token])
			}
		}
		if len(qkvAll[token]) != convWidth || zCheck != valueWidth || len(betaAll[token]) != d.ValueHeads || len(alphaAll[token]) != d.ValueHeads {
			return nil, fmt.Errorf("%sprojection widths do not match Gated DeltaNet metadata", p)
		}
		mixed := qwen35ScratchRow(scratch.mixed, token, convWidth)
		for c := 0; c < convWidth; c++ {
			var sum float32
			for k := 0; k < d.ConvKernel-1; k++ {
				sum += state[k*convWidth+c] * convW[c*d.ConvKernel+k]
			}
			sum += qkvAll[token][c] * convW[c*d.ConvKernel+d.ConvKernel-1]
			mixed[c] = silu32(sum)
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
	var normW []float32
	if !stateOnly {
		normW, err = d.weight(p + "ssm_norm.weight")
		if err != nil {
			return nil, err
		}
	}
	reordered := true
	if b, ok := d.GGUF.Metadata["qwen35.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	if b, ok := d.GGUF.Metadata["qwen3.5.ssm.v_head_reordered"].(bool); ok {
		reordered = b
	}
	recurrent := d.recurrent[layer]
	coreStorage := scratch.core
	var coreAll [][]float32
	if !stateOnly {
		outCount := len(xs)
		if onlyLastOutput {
			outCount = 1
		}
		coreAll = make([][]float32, outCount)
	}
	qv, kv := scratch.q, scratch.k
	beta, decay := scratch.beta, scratch.decay
	predicted, delta := scratch.predicted, scratch.delta
	for token := range xs {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		mixed := qwen35ScratchRow(scratch.mixed, token, convWidth)
		q, k, v := mixed[:keyWidth], mixed[keyWidth:2*keyWidth], mixed[2*keyWidth:]
		// Every element is overwritten for each token before it is consumed.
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
		for h := 0; h < d.ValueHeads; h++ {
			beta[h] = 1 / (1 + float32(math.Exp(float64(-betaAll[token][h]))))
			decay[h] = a[h] * softplus32(alphaAll[token][h]+dt[h])
		}
		core := coreStorage[token*valueWidth : (token+1)*valueWidth]
		clear(core)
		if d.ssmNative {
			for h := 0; h < d.ValueHeads; h++ {
				d.ssmFactorScratch[h] = float32(math.Exp(float64(decay[h])))
			}
			if err := ssmnative.UpdateRange(recurrent, qv, kv, v, beta, d.ssmFactorScratch, core,
				predicted, delta, d.ValueHeads, 0, d.ValueHeads, d.KeyDim, d.ValueDim); err != nil {
				return nil, fmt.Errorf("native SSM prefill layer %d token %d: %w", layer, token, err)
			}
		} else if d.ssmWorkers > 1 && d.ssmPool != nil {
			d.ssmPool.run(d, recurrent, qv, kv, v, beta, decay, core)
		} else {
			qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
				state: recurrent, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: core,
				predicted: predicted, delta: delta, factors: d.ssmFactorScratch,
				keyDim: d.KeyDim, valueDim: d.ValueDim, start: 0, end: d.ValueHeads,
			})
		}
		if stateOnly || (onlyLastOutput && token != lastIdx) {
			continue
		}
		zRow := zAll[0]
		if !onlyLastOutput {
			zRow = zAll[token]
		}
		for h := 0; h < d.ValueHeads; h++ {
			start := h * d.ValueDim
			segment := core[start : start+d.ValueDim]
			if e := d.normInPlace(segment, normW); e != nil {
				return nil, e
			}
			for j := 0; j < d.ValueDim; j++ {
				segment[j] *= silu32(zRow[start+j])
			}
		}
		if onlyLastOutput {
			coreAll[0] = core
		} else {
			coreAll[token] = core
		}
	}
	if stateOnly {
		return nil, nil
	}
	return d.matBatch(p+"ssm_out.weight", coreAll, scratch, 0)
}

func (d *Qwen35) fullAttentionSequence(xs [][]float32, layer int, ctx context.Context, scratch *qwen35SequenceScratch) ([][]float32, error) {
	return d.fullAttentionSequenceAtMode(xs, layer, ctx, scratch, 0, false, false)
}

func (d *Qwen35) fullAttentionSequenceAt(xs [][]float32, layer int, ctx context.Context, scratch *qwen35SequenceScratch, positionOffset int) ([][]float32, error) {
	return d.fullAttentionSequenceAtMode(xs, layer, ctx, scratch, positionOffset, false, false)
}

func (d *Qwen35) fullAttentionSequenceAtMode(xs [][]float32, layer int, ctx context.Context, scratch *qwen35SequenceScratch, positionOffset int, onlyLastOutput, stateOnly bool) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(xs) <= 1 && !stateOnly {
		onlyLastOutput = false
	}
	lastIdx := len(xs) - 1
	p := d.layerPrefixes[layer]
	var qgAll [][]float32
	var qNorm []float32
	if !stateOnly {
		qInputs := xs
		if onlyLastOutput {
			qInputs = xs[lastIdx : lastIdx+1]
		}
		var err error
		qgAll, err = d.matBatch(p+"attn_q.weight", qInputs, scratch, 0)
		if err != nil {
			return nil, err
		}
		qNorm, err = d.weight(p + "attn_q_norm.weight")
		if err != nil {
			return nil, err
		}
	}
	kAll, err := d.matBatch(p+"attn_k.weight", xs, scratch, 1)
	if err != nil {
		return nil, err
	}
	vAll, err := d.matBatch(p+"attn_v.weight", xs, scratch, 2)
	if err != nil {
		return nil, err
	}
	kNorm, err := d.weight(p + "attn_k_norm.weight")
	if err != nil {
		return nil, err
	}
	width, group := d.KVHeads*d.HeadDim, d.Heads/d.KVHeads
	for token := range xs {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		position := positionOffset + token
		k := scratch.fullK
		copy(k, kAll[token])
		for h := 0; h < d.KVHeads; h++ {
			seg := k[h*d.HeadDim : (h+1)*d.HeadDim]
			if e := d.normInPlace(seg, kNorm); e != nil {
				return nil, e
			}
			d.rope(seg, position)
		}
		copy(d.kCache[layer][position*width:(position+1)*width], k)
		copy(d.vCache[layer][position*width:(position+1)*width], vAll[token])
	}
	if stateOnly {
		return nil, nil
	}
	attStorage := scratch.attention
	attAll := make([][]float32, len(qgAll))
	invSqrtHead := 1 / math.Sqrt(float64(d.HeadDim))
	kLayer := d.kCache[layer]
	vLayer := d.vCache[layer]
	for qi := range qgAll {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		token := qi
		if onlyLastOutput {
			token = lastIdx
		}
		position := positionOffset + token
		q, gate := scratch.fullQ, scratch.fullGate
		for h := 0; h < d.Heads; h++ {
			base := h * d.HeadDim * 2
			qseg := q[h*d.HeadDim : (h+1)*d.HeadDim]
			copy(qseg, qgAll[qi][base:base+d.HeadDim])
			if e := d.normInPlace(qseg, qNorm); e != nil {
				return nil, e
			}
			copy(gate[h*d.HeadDim:], qgAll[qi][base+d.HeadDim:base+2*d.HeadDim])
			d.rope(qseg, position)
		}
		att := scratch.attentionOutput
		clear(att)
		for h := 0; h < d.Heads; h++ {
			kvh := h / group
			qh := q[h*d.HeadDim : (h+1)*d.HeadDim]
			scores := scratch.scores[:position+1]
			mx := math.Inf(-1)
			for pos := 0; pos <= position; pos++ {
				base := pos*width + kvh*d.HeadDim
				var dot float64
				for j := 0; j < d.HeadDim; j++ {
					dot += float64(qh[j]) * float64(kLayer[base+j])
				}
				s := dot * invSqrtHead
				scores[pos] = s
				if s > mx {
					mx = s
				}
			}
			var total float64
			for i := range scores {
				scores[i] = math.Exp(scores[i] - mx)
				total += scores[i]
			}
			attHead := att[h*d.HeadDim : (h+1)*d.HeadDim]
			for pos := 0; pos <= position; pos++ {
				prob := float32(scores[pos] / total)
				base := pos*width + kvh*d.HeadDim
				for j := 0; j < d.HeadDim; j++ {
					attHead[j] += prob * vLayer[base+j]
				}
			}
		}
		for i := range att {
			att[i] *= 1 / (1 + float32(math.Exp(float64(-gate[i]))))
		}
		row := attStorage[qi*d.Dim : (qi+1)*d.Dim]
		copy(row, att)
		attAll[qi] = row
	}
	return d.matBatch(p+"attn_output.weight", attAll, scratch, 0)
}

// ForwardSequence performs causal Qwen3.5 prefill. Dense projections use the
// native batched GEMM; only convolution and DeltaNet recurrent state updates
// remain token-serial, as required by the architecture.
func (d *Qwen35) ForwardSequence(tokens []int) ([]float32, error) {
	return d.ForwardSequenceContext(tokens, context.Background())
}

func (d *Qwen35) ForwardSequenceContext(tokens []int, ctx context.Context) ([]float32, error) {
	return d.forwardSequenceAtMode(tokens, 0, ctx, true)
}

func (d *Qwen35) forwardSequenceAtMode(tokens []int, startPos int, ctx context.Context, computeLogits bool) ([]float32, error) {
	completed := false
	defer func() {
		if !completed {
			d.Reset()
		}
	}()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, errors.New("Qwen3.5 prefill requires at least one token")
	}
	if startPos == 0 && len(tokens) > d.MaxSeq {
		tokens = tokens[len(tokens)-d.MaxSeq:]
	}
	if startPos < 0 || startPos > d.MaxSeq-len(tokens) {
		return nil, fmt.Errorf("Qwen3.5 prefill range [%d,%d) exceeds context %d", startPos, startPos+len(tokens), d.MaxSeq)
	}
	if startPos == 0 && len(d.cachedIDs) > 0 {
		d.clearRecurrentState()
		d.cachedIDs = d.cachedIDs[:0]
	}
	wasSequential := startPos == len(d.cachedIDs)
	d.cachedIDs = d.cachedIDs[:0]
	keyWidth, valueWidth := d.KeyHeads*d.KeyDim, d.ValueHeads*d.ValueDim
	convWidth := 2*keyWidth + valueWidth
	normFlat := make([]float32, len(tokens)*d.Dim)
	normRows := make([][]float32, len(tokens))
	for i := range normRows {
		normRows[i] = normFlat[i*d.Dim : (i+1)*d.Dim]
	}
	scratch := &qwen35SequenceScratch{
		mixed: make([]float32, len(tokens)*convWidth), core: make([]float32, len(tokens)*valueWidth),
		normRows:  normRows,
		attention: make([]float32, len(tokens)*d.Dim), attentionOutput: make([]float32, d.Dim),
		scores: make([]float64, startPos+len(tokens)), q: make([]float32, valueWidth), k: make([]float32, valueWidth),
		beta: make([]float32, d.ValueHeads), decay: make([]float32, d.ValueHeads),
		predicted: make([]float32, d.ValueDim), delta: make([]float32, d.ValueDim),
		fullQ: make([]float32, d.Dim), fullGate: make([]float32, d.Dim), fullK: make([]float32, d.KVHeads*d.HeadDim),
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
	lastIdx := len(x) - 1
	for layer := 0; layer < d.Layers; layer++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		p := d.layerPrefixes[layer]
		isLastLayer := layer == d.Layers-1
		stateOnly := isLastLayer && !computeLogits
		onlyLast := isLastLayer && computeLogits && len(x) > 1
		aw, e := d.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		h := scratch.normRows
		if e := d.normBatchInto(x, aw, h); e != nil {
			return nil, e
		}
		var branch [][]float32
		if d.full[layer] {
			branch, e = d.fullAttentionSequenceAtMode(h, layer, ctx, scratch, startPos, onlyLast, stateOnly)
		} else {
			branch, e = d.linearAttentionSequenceMode(h, layer, ctx, scratch, onlyLast, stateOnly)
		}
		if e != nil {
			return nil, e
		}
		if stateOnly {
			continue
		}
		xActive := x
		hActive := h
		if onlyLast {
			xActive = x[lastIdx : lastIdx+1]
			hActive = h[lastIdx : lastIdx+1]
		}
		for i := range xActive {
			for j := range xActive[i] {
				xActive[i][j] += branch[i][j]
			}
		}
		fn, e := d.weight(p + "post_attention_norm.weight")
		if e != nil {
			return nil, e
		}
		if e := d.normBatchInto(xActive, fn, hActive); e != nil {
			return nil, e
		}
		gate, e := d.matBatch(p+"ffn_gate.weight", hActive, scratch, 0)
		if e != nil {
			return nil, e
		}
		up, e := d.matBatch(p+"ffn_up.weight", hActive, scratch, 1)
		if e != nil {
			return nil, e
		}
		for i := range gate {
			for j := range gate[i] {
				gate[i][j] = silu32(gate[i][j]) * up[i][j]
			}
		}
		down, e := d.matBatch(p+"ffn_down.weight", gate, scratch, 0)
		if e != nil {
			return nil, e
		}
		for i := range xActive {
			for j := range xActive[i] {
				xActive[i][j] += down[i][j]
			}
		}
	}
	if !computeLogits {
		completed = true
		if wasSequential {
			d.cachedIDs = append(d.cachedIDs[:startPos], tokens...)
		}
		return nil, nil
	}
	ow, e := d.weight("output_norm.weight")
	if e != nil {
		return nil, e
	}
	last := scratch.normRows[0]
	if e := d.normInto(x[lastIdx], ow, last); e != nil {
		return nil, e
	}
	var logits []float32
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		logits, e = d.matAlloc("output.weight", last)
	} else {
		logits, e = d.GGUF.MatVec("token_embd.weight", last, 0)
	}
	if e != nil {
		return nil, e
	}
	completed = true
	if wasSequential {
		d.cachedIDs = append(d.cachedIDs[:startPos], tokens...)
	}
	return logits, nil
}

// forwardSequenceLogitsAt runs a causal token batch against the model's
// existing recurrent/KV state, starting at an absolute sequence position, and
// returns logits for every row. It is intended for experimental speculative
// verification; unlike ForwardSequenceContext it does not reset or trim the
// sequence and it mutates the current model state through the entire batch.
func (d *Qwen35) forwardSequenceLogitsAt(tokens []int, startPos int, ctx context.Context) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, errors.New("Qwen3.5 continuation batch requires at least one token")
	}
	if startPos < 0 || startPos > d.MaxSeq-len(tokens) {
		return nil, fmt.Errorf("Qwen3.5 continuation range [%d,%d) exceeds context %d", startPos, startPos+len(tokens), d.MaxSeq)
	}
	keyWidth, valueWidth := d.KeyHeads*d.KeyDim, d.ValueHeads*d.ValueDim
	convWidth := 2*keyWidth + valueWidth
	normFlat := make([]float32, len(tokens)*d.Dim)
	normRows := make([][]float32, len(tokens))
	for i := range normRows {
		normRows[i] = normFlat[i*d.Dim : (i+1)*d.Dim]
	}
	scratch := &qwen35SequenceScratch{
		mixed: make([]float32, len(tokens)*convWidth), core: make([]float32, len(tokens)*valueWidth),
		normRows: normRows, attention: make([]float32, len(tokens)*d.Dim), attentionOutput: make([]float32, d.Dim),
		scores: make([]float64, startPos+len(tokens)), q: make([]float32, valueWidth), k: make([]float32, valueWidth),
		beta: make([]float32, d.ValueHeads), decay: make([]float32, d.ValueHeads),
		predicted: make([]float32, d.ValueDim), delta: make([]float32, d.ValueDim),
		fullQ: make([]float32, d.Dim), fullGate: make([]float32, d.Dim), fullK: make([]float32, d.KVHeads*d.HeadDim),
	}
	emb := d.GGUF.Tensors["token_embd.weight"]
	x := make([][]float32, len(tokens))
	for i, id := range tokens {
		if id < 0 || uint64(id) >= emb.Shape[0] {
			return nil, fmt.Errorf("token ID %d outside vocabulary", id)
		}
		row, err := d.row("token_embd.weight", id)
		if err != nil {
			return nil, err
		}
		x[i] = row
	}
	for layer := 0; layer < d.Layers; layer++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		p := d.layerPrefixes[layer]
		aw, err := d.weight(p + "attn_norm.weight")
		if err != nil {
			return nil, err
		}
		if err := d.normBatchInto(x, aw, normRows); err != nil {
			return nil, err
		}
		var branch [][]float32
		if d.full[layer] {
			branch, err = d.fullAttentionSequenceAt(normRows, layer, ctx, scratch, startPos)
		} else {
			branch, err = d.linearAttentionSequence(normRows, layer, ctx, scratch)
		}
		if err != nil {
			return nil, err
		}
		for i := range x {
			for j := range x[i] {
				x[i][j] += branch[i][j]
			}
		}
		fn, err := d.weight(p + "post_attention_norm.weight")
		if err != nil {
			return nil, err
		}
		if err := d.normBatchInto(x, fn, normRows); err != nil {
			return nil, err
		}
		gate, err := d.matBatch(p+"ffn_gate.weight", normRows, scratch, 0)
		if err != nil {
			return nil, err
		}
		up, err := d.matBatch(p+"ffn_up.weight", normRows, scratch, 1)
		if err != nil {
			return nil, err
		}
		for i := range gate {
			for j := range gate[i] {
				gate[i][j] = silu32(gate[i][j]) * up[i][j]
			}
		}
		down, err := d.matBatch(p+"ffn_down.weight", gate, scratch, 0)
		if err != nil {
			return nil, err
		}
		for i := range x {
			for j := range x[i] {
				x[i][j] += down[i][j]
			}
		}
	}
	ow, err := d.weight("output_norm.weight")
	if err != nil {
		return nil, err
	}
	for i := range x {
		if err := d.normInto(x[i], ow, normRows[i]); err != nil {
			return nil, err
		}
	}
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		return d.matBatch("output.weight", normRows, scratch, 0)
	}
	logits := make([][]float32, len(tokens))
	for i := range normRows {
		logits[i], err = d.GGUF.MatVec("token_embd.weight", normRows[i], 0)
		if err != nil {
			return nil, err
		}
	}
	return logits, nil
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

// normInPlace preserves norm's float32 accumulation and operation order while
// avoiding a temporary output slice when the caller owns the input buffer.
func (d *Qwen35) normInPlace(x, w []float32) error {
	if len(x) == 0 || len(x) != len(w) {
		return errors.New("Qwen3.5 RMSNorm shape mismatch")
	}
	var sum float32
	for _, v := range x {
		sum += v * v
	}
	mean := sum / float32(len(x))
	inv := float32(1 / math.Sqrt(float64(mean+float32(d.Epsilon))))
	for i := range x {
		x[i] = (x[i] * inv) * w[i]
	}
	return nil
}

func (d *Qwen35) normInto(x, w, dst []float32) error {
	if len(x) == 0 || len(x) != len(w) || len(dst) != len(x) {
		return errors.New("Qwen3.5 RMSNorm shape mismatch")
	}
	var sum float32
	for _, v := range x {
		sum += v * v
	}
	mean := sum / float32(len(x))
	inv := float32(1 / math.Sqrt(float64(mean+float32(d.Epsilon))))
	for i := range x {
		dst[i] = (x[i] * inv) * w[i]
	}
	return nil
}

func (d *Qwen35) rope(x []float32, position int) {
	half := d.RopeDim / 2
	for i := 0; i < half; i++ {
		c, s, ok := d.ropeCoefficients.coefficients(position, i)
		if !ok {
			inv := math.Pow(d.RopeBase, -float64(i)/float64(max(half, 1)))
			a := float64(position) * inv
			c, s = float32(math.Cos(a)), float32(math.Sin(a))
		}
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
	p := d.layerPrefixes[layer]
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
	mixed := d.ssmMixed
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
	qv, kv := d.ssmQ, d.ssmK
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
	beta, decay := d.ssmBeta, d.ssmDecay
	for h := 0; h < d.ValueHeads; h++ {
		if h >= len(a) || h >= len(dt) {
			return nil, errors.New("Qwen3.5 SSM head parameter mismatch")
		}
		beta[h] = 1 / (1 + float32(math.Exp(float64(-betaLogits[h]))))
		decay[h] = a[h] * softplus32(alphaLogits[h]+dt[h])
	}
	state := d.recurrent[layer]
	core := d.ssmCore
	clear(core)
	if d.ssmWorkers > 1 && d.ssmPool != nil {
		d.ssmPool.run(d, state, qv, kv, v, beta, decay, core)
	} else {
		qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
			state: state, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: core,
			predicted: d.ssmPredicted, delta: d.ssmDelta, factors: d.ssmFactorScratch,
			keyDim: d.KeyDim, valueDim: d.ValueDim, start: 0, end: d.ValueHeads, native: d.ssmNative,
		})
	}
	nw, e := d.weight(p + "ssm_norm.weight")
	if e != nil {
		return nil, e
	}
	for h := 0; h < d.ValueHeads; h++ {
		start := h * d.ValueDim
		zhead := z[start : start+d.ValueDim]
		segment := core[start : start+d.ValueDim]
		if e := d.normInPlace(segment, nw); e != nil {
			return nil, e
		}
		for j := 0; j < d.ValueDim; j++ {
			segment[j] *= silu32(zhead[j])
		}
	}
	return d.mat(p+"ssm_out.weight", core)
}

func (d *Qwen35) fullAttention(x []float32, layer, position int) ([]float32, error) {
	p := d.layerPrefixes[layer]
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
	q, gate := d.fullQ, d.fullGate
	for h := 0; h < d.Heads; h++ {
		base := h * d.HeadDim * 2
		seg := qg[base : base+d.HeadDim]
		qseg := q[h*d.HeadDim : (h+1)*d.HeadDim]
		copy(qseg, seg)
		if e := d.normInPlace(qseg, qw); e != nil {
			return nil, e
		}
		copy(gate[h*d.HeadDim:(h+1)*d.HeadDim], qg[base+d.HeadDim:base+2*d.HeadDim])
		d.rope(qseg, position)
	}
	for h := 0; h < d.KVHeads; h++ {
		seg := k[h*d.HeadDim : (h+1)*d.HeadDim]
		if e := d.normInPlace(seg, kw); e != nil {
			return nil, e
		}
		d.rope(seg, position)
	}
	width := d.KVHeads * d.HeadDim
	off := position * width
	copy(d.kCache[layer][off:off+width], k)
	copy(d.vCache[layer][off:off+width], v)
	att := d.attnOutput
	clear(att)
	group := d.Heads / d.KVHeads
	if position+1 >= qwen35ParallelAttentionMinContext && d.attnWorkers > 1 {
		d.ssmPool.runAttention(d, q, d.kCache[layer], d.vCache[layer], att, position)
	} else {
		for h := 0; h < d.Heads; h++ {
			kvh := h / group
			qh := q[h*d.HeadDim : (h+1)*d.HeadDim]
			scores := d.attnScores[:position+1]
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
	}
	for i := range att {
		att[i] *= 1 / (1 + float32(math.Exp(float64(-gate[i]))))
	}
	return d.mat(p+"attn_output.weight", att)
}

func (d *Qwen35) Forward(token, position int) ([]float32, error) {
	logits, _, err := d.forward(token, position, false)
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), logits...), nil
}

// ForwardTrace is also used by the parity harness to locate the first layer
// where the Go port diverges from the established Python reference.
func (d *Qwen35) ForwardTrace(token, position int) ([]float32, [][]float32, error) {
	logits, trace, err := d.forward(token, position, true)
	if err != nil {
		return nil, trace, err
	}
	return append([]float32(nil), logits...), trace, nil
}

func (d *Qwen35) forward(token, position int, collectTrace bool) ([]float32, [][]float32, error) {
	if token < 0 || position < 0 || position >= d.MaxSeq {
		return nil, nil, errors.New("Qwen3.5 token or position outside configured range")
	}
	if position == 0 && len(d.cachedIDs) > 0 {
		d.clearRecurrentState()
		d.cachedIDs = d.cachedIDs[:0]
	}
	prevLen := len(d.cachedIDs)
	wasSequential := position == prevLen
	d.cachedIDs = d.cachedIDs[:0]
	x, e := d.rowInto("token_embd.weight", token)
	if e != nil {
		return nil, nil, e
	}
	var trace [][]float32
	if collectTrace {
		trace = make([][]float32, 0, d.Layers)
	}
	for layer := 0; layer < d.Layers; layer++ {
		p := d.layerPrefixes[layer]
		aw, e := d.weight(p + "attn_norm.weight")
		if e != nil {
			return nil, nil, e
		}
		if e = d.normInto(x, aw, d.normScratch); e != nil {
			return nil, nil, e
		}
		h := d.normScratch
		var branch []float32
		if d.full[layer] {
			branch, e = d.fullAttention(h, layer, position)
		} else {
			branch, e = d.linearAttention(h, layer)
		}
		if e != nil {
			return nil, nil, e
		}
		for i := range x {
			x[i] += branch[i]
		}
		fn, e := d.weight(p + "post_attention_norm.weight")
		if e != nil {
			return nil, nil, e
		}
		if e = d.normInto(x, fn, d.normScratch); e != nil {
			return nil, nil, e
		}
		h = d.normScratch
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
		for i := range x {
			x[i] += down[i]
		}
		if collectTrace {
			trace = append(trace, append([]float32(nil), x...))
		}
	}
	ow, e := d.weight("output_norm.weight")
	if e != nil {
		return nil, nil, e
	}
	if e = d.normInto(x, ow, d.normScratch); e != nil {
		return nil, nil, e
	}
	var logits []float32
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		logits, e = d.mat("output.weight", d.normScratch)
	} else {
		logits, e = d.mat("token_embd.weight", d.normScratch)
	}
	if e != nil {
		return nil, trace, e
	}
	if wasSequential {
		d.cachedIDs = append(d.cachedIDs[:prevLen], token)
	}
	return logits, trace, nil
}

func (d *Qwen35) clearRecurrentState() {
	for _, s := range d.convState {
		clear(s)
	}
	for _, s := range d.recurrent {
		clear(s)
	}
}

func (d *Qwen35) saveRecurrentCheckpoint(ids []int) {
	if d.ckptConv == nil {
		d.ckptConv = make(map[int][]float32, len(d.convState))
	}
	if d.ckptRecurrent == nil {
		d.ckptRecurrent = make(map[int][]float32, len(d.recurrent))
	}
	for layer, s := range d.convState {
		buf := d.ckptConv[layer]
		if len(buf) != len(s) {
			buf = make([]float32, len(s))
			d.ckptConv[layer] = buf
		}
		copy(buf, s)
	}
	for layer, s := range d.recurrent {
		buf := d.ckptRecurrent[layer]
		if len(buf) != len(s) {
			buf = make([]float32, len(s))
			d.ckptRecurrent[layer] = buf
		}
		copy(buf, s)
	}
	d.ckptIDs = append(d.ckptIDs[:0], ids...)
}

func (d *Qwen35) restoreRecurrentCheckpoint() {
	for layer, s := range d.convState {
		copy(s, d.ckptConv[layer])
	}
	for layer, s := range d.recurrent {
		copy(s, d.ckptRecurrent[layer])
	}
	d.cachedIDs = append(d.cachedIDs[:0], d.ckptIDs...)
}

func (d *Qwen35) Reset() {
	d.lastPrefill = 0
	d.lastGenerated = 0
	d.cachedIDs = d.cachedIDs[:0]
	d.ckptIDs = d.ckptIDs[:0]
	d.clearRecurrentState()
}

func (d *Qwen35) Generate(ctx context.Context, prompt []int, tok *tokenizer.Tokenizer, emit func(string), temperature, topP, repetition float64, topK, maxNew int) error {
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
		if strictPrefixMatch(d.cachedIDs, ids) {
			startPos = len(d.cachedIDs)
		} else if strictPrefixMatch(d.ckptIDs, ids) {
			d.restoreRecurrentCheckpoint()
			startPos = len(d.ckptIDs)
		}
	}
	if startPos == 0 {
		d.Reset()
	}
	started := time.Now()
	select {
	case <-ctx.Done():
		return nil
	default:
	}
	d.lastGenerated = 0
	var logits []float32
	var err error
	splitPos := findTrailingThinkSplit(ids, startPos, tok)
	if splitPos > startPos {
		if _, err = d.forwardSequenceAtMode(ids[startPos:splitPos], startPos, ctx, false); err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		d.saveRecurrentCheckpoint(ids[:splitPos])
		logits, err = d.forwardSequenceAtMode(ids[splitPos:], splitPos, ctx, true)
	} else if splitPos == startPos {
		d.saveRecurrentCheckpoint(ids[:startPos])
		logits, err = d.forwardSequenceAtMode(ids[startPos:], startPos, ctx, true)
	} else {
		logits, err = d.forwardSequenceAtMode(ids[startPos:], startPos, ctx, true)
		if err == nil {
			d.saveRecurrentCheckpoint(ids)
		}
	}
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		return err
	}
	if d.profileProjections {
		clear(d.projectionStats)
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
		next, err := sampleWithScratch(logits, ids, temperature, topP, repetition, topK, tok.StopIDs, rng, &d.sampleScratch)
		if err != nil {
			return err
		}
		if d.tokenObserver != nil {
			d.tokenObserver(next)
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
		logits, _, err = d.forward(next, len(ids)-1, false)
		if err != nil {
			return err
		}
	}
	flush()
	return nil
}

func (d *Qwen35) LastPrefill() time.Duration { return d.lastPrefill }
func (d *Qwen35) LastGenerated() int         { return d.lastGenerated }

// ProjectionStats returns the most recent Generate call's decode-only
// MatVec timings, excluding prefill. The returned map is an owned snapshot.
func (d *Qwen35) ProjectionStats() map[string]Qwen35ProjectionStat {
	out := make(map[string]Qwen35ProjectionStat, len(d.projectionStats))
	for name, stat := range d.projectionStats {
		out[name] = stat
	}
	return out
}
