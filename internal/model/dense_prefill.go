package model

import (
	"context"
	"errors"
	"fmt"
	"math"
)

func (d *Dense) matBatch(name string, xs [][]float32) ([][]float32, error) {
	if len(xs) == 0 {
		return nil, errors.New("empty dense projection batch")
	}
	var out [][]float32
	var err error
	if len(xs) >= 4 {
		out, err = d.GGUF.MatMul(name, xs, 0)
	} else {
		out = make([][]float32, len(xs))
		for i := range xs {
			out[i], err = d.matvec(name, xs[i])
			if err != nil {
				return nil, err
			}
		}
	}
	if err != nil {
		return nil, err
	}
	bias := name[:len(name)-len("weight")] + "bias"
	if _, ok := d.GGUF.Tensors[bias]; ok {
		b, e := d.weight(bias)
		if e != nil {
			return nil, e
		}
		for i := range out {
			if len(out[i]) != len(b) {
				return nil, fmt.Errorf("%s bias shape mismatch", bias)
			}
			for j := range b {
				out[i][j] += b[j]
			}
		}
	}
	return out, nil
}

func rmsBatch(xs [][]float32, w []float32, eps float64) ([][]float32, error) {
	out := make([][]float32, len(xs))
	for i := range xs {
		v, err := rms(xs[i], w, eps)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

// ForwardSequence is the batched causal prefill for the dense Llama family.
// It follows the same RoPE, Q/K normalization, GQA and sliding-window rules as
// Forward, but applies each large matrix to all prompt positions in one pass.
func (d *Dense) ForwardSequence(tokens []int, ctx context.Context) ([]float32, error) {
	if len(tokens) == 0 {
		return nil, errors.New("dense prefill requires at least one token")
	}
	if len(tokens) > d.MaxSeq {
		tokens = tokens[len(tokens)-d.MaxSeq:]
	}
	emb, err := d.find("token_embd.weight", "tok_embeddings.weight")
	if err != nil {
		return nil, err
	}
	x := make([][]float32, len(tokens))
	for i, id := range tokens {
		x[i], err = d.row(emb, id)
		if err != nil {
			return nil, err
		}
	}
	group, kvWidth := d.Heads/d.KVHeads, d.KVHeads*d.HeadDim
	for layer := 0; layer < d.Layers; layer++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		p := fmt.Sprintf("blk.%d.", layer)
		an, e := d.find(p + "attn_norm.weight")
		if e != nil {
			return nil, e
		}
		aw, e := d.weight(an)
		if e != nil {
			return nil, e
		}
		h, e := rmsBatch(x, aw, d.Epsilon)
		if e != nil {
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
		qAll, e := d.matBatch(qn, h)
		if e != nil {
			return nil, e
		}
		kAll, e := d.matBatch(kn, h)
		if e != nil {
			return nil, e
		}
		vAll, e := d.matBatch(vn, h)
		if e != nil {
			return nil, e
		}
		var qNorm, kNorm []float32
		if _, ok := d.GGUF.Tensors[p+"attn_q_norm.weight"]; ok {
			qNorm, e = d.weight(p + "attn_q_norm.weight")
			if e != nil {
				return nil, e
			}
		}
		if _, ok := d.GGUF.Tensors[p+"attn_k_norm.weight"]; ok {
			kNorm, e = d.weight(p + "attn_k_norm.weight")
			if e != nil {
				return nil, e
			}
		}
		for token := range tokens {
			q, k := qAll[token], kAll[token]
			if qNorm != nil {
				for head := 0; head < d.Heads; head++ {
					off := head * d.HeadDim
					n, e := rms(q[off:off+d.HeadDim], qNorm, d.Epsilon)
					if e != nil {
						return nil, e
					}
					copy(q[off:off+d.HeadDim], n)
				}
			}
			if kNorm != nil {
				for head := 0; head < d.KVHeads; head++ {
					off := head * d.HeadDim
					n, e := rms(k[off:off+d.HeadDim], kNorm, d.Epsilon)
					if e != nil {
						return nil, e
					}
					copy(k[off:off+d.HeadDim], n)
				}
			}
			for head := 0; head < d.Heads; head++ {
				d.applyRopeHead(q[head*d.HeadDim:(head+1)*d.HeadDim], token)
			}
			for head := 0; head < d.KVHeads; head++ {
				d.applyRopeHead(k[head*d.HeadDim:(head+1)*d.HeadDim], token)
			}
			off := token * kvWidth
			copy(d.kCache[layer][off:off+kvWidth], k)
			copy(d.vCache[layer][off:off+kvWidth], vAll[token])
		}
		attAll := make([][]float32, len(tokens))
		for token := range tokens {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
			start := 0
			if d.SlidingWindow > 0 && token+1 > d.SlidingWindow {
				start = token + 1 - d.SlidingWindow
			}
			att := make([]float32, d.Dim)
			for head := 0; head < d.Heads; head++ {
				kvh := head / group
				qh := qAll[token][head*d.HeadDim : (head+1)*d.HeadDim]
				scores := make([]float64, token+1-start)
				mx := math.Inf(-1)
				for pos := start; pos <= token; pos++ {
					base := pos*kvWidth + kvh*d.HeadDim
					var dot float64
					for j := 0; j < d.HeadDim; j++ {
						dot += float64(qh[j]) * float64(d.kCache[layer][base+j])
					}
					scores[pos-start] = dot / math.Sqrt(float64(d.HeadDim))
					if scores[pos-start] > mx {
						mx = scores[pos-start]
					}
				}
				var total float64
				for i := range scores {
					scores[i] = math.Exp(scores[i] - mx)
					total += scores[i]
				}
				for pos := start; pos <= token; pos++ {
					prob := float32(scores[pos-start] / total)
					base := pos*kvWidth + kvh*d.HeadDim
					for j := 0; j < d.HeadDim; j++ {
						att[head*d.HeadDim+j] += prob * d.vCache[layer][base+j]
					}
				}
			}
			attAll[token] = att
		}
		on, e := d.find(p + "attn_output.weight")
		if e != nil {
			return nil, e
		}
		ao, e := d.matBatch(on, attAll)
		if e != nil {
			return nil, e
		}
		residual := make([][]float32, len(tokens))
		for i := range x {
			residual[i] = make([]float32, d.Dim)
			for j := range residual[i] {
				residual[i][j] = x[i][j] + ao[i][j]
			}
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
		h, e = rmsBatch(residual, fw, d.Epsilon)
		if e != nil {
			return nil, e
		}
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
		gate, e := d.matBatch(gn, h)
		if e != nil {
			return nil, e
		}
		up, e := d.matBatch(un, h)
		if e != nil {
			return nil, e
		}
		for i := range gate {
			for j := range gate[i] {
				gate[i][j] *= sigmoid(gate[i][j]) * up[i][j]
			}
		}
		down, e := d.matBatch(dn, gate)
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
	outName, e := d.find("output_norm.weight", "norm.weight")
	if e != nil {
		return nil, e
	}
	ow, e := d.weight(outName)
	if e != nil {
		return nil, e
	}
	last, e := rms(x[len(x)-1], ow, d.Epsilon)
	if e != nil {
		return nil, e
	}
	if _, ok := d.GGUF.Tensors["output.weight"]; ok {
		return d.matvec("output.weight", last)
	}
	return d.GGUF.MatVec(emb, last, 0)
}
