package model

import (
	"context"
	"errors"
	"fmt"
	"math"
)

type denseSequenceScratch struct {
	xFlat             []float32
	xRows             [][]float32
	normFlat          []float32
	normRows          [][]float32
	attStorage        []float32
	attRows           [][]float32
	scores            []float64
	attOutput         []float32
	batchInput        []float32
	batchInputRows    [][]float32
	batchOutput       [3][]float32
	batchNativeOutput [3][]float32
	batchRows         [3][][]float32
}

func (d *Dense) matBatch(name string, xs [][]float32, scratch *denseSequenceScratch, slot int, forceMatMul bool) ([][]float32, error) {
	if len(xs) == 0 {
		return nil, errors.New("empty dense projection batch")
	}
	t, ok := d.GGUF.Tensors[name]
	if !ok || len(t.Shape) != 2 || t.Shape[0] > uint64(math.MaxInt) || t.Shape[1] > uint64(math.MaxInt) {
		return nil, fmt.Errorf("missing or invalid matrix %q", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	maxInt := int(^uint(0) >> 1)
	if rows < 1 || cols < 1 || len(xs) > maxInt/rows || len(xs) > maxInt/cols {
		return nil, fmt.Errorf("%s: batched projection size overflows int", name)
	}
	outputCount := len(xs) * rows
	if cap(scratch.batchOutput[slot]) < outputCount {
		scratch.batchOutput[slot] = make([]float32, outputCount)
	} else {
		scratch.batchOutput[slot] = scratch.batchOutput[slot][:outputCount]
	}
	out := scratch.batchRows[slot]
	if cap(out) < len(xs) {
		out = make([][]float32, len(xs))
	} else {
		out = out[:len(xs)]
	}
	for token := range out {
		start := token * rows
		out[token] = scratch.batchOutput[slot][start : start+rows : start+rows]
	}
	scratch.batchRows[slot] = out

	if len(xs) >= 4 || forceMatMul {
		inputCount := len(xs) * cols
		if cap(scratch.batchInput) < inputCount {
			scratch.batchInput = make([]float32, inputCount)
		} else {
			scratch.batchInput = scratch.batchInput[:inputCount]
		}
		if cap(scratch.batchNativeOutput[slot]) < outputCount {
			scratch.batchNativeOutput[slot] = make([]float32, outputCount)
		} else {
			scratch.batchNativeOutput[slot] = scratch.batchNativeOutput[slot][:outputCount]
		}
		if err := d.GGUF.MatMulInto(name, xs, 0, scratch.batchInput, scratch.batchNativeOutput[slot], scratch.batchOutput[slot]); err != nil {
			return nil, err
		}
		if bias := d.biasName(name); bias != "" {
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

	for i := range xs {
		if err := d.matvecInto(name, xs[i], out[i]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func rmsBatchInto(xs [][]float32, w []float32, eps float64, dst [][]float32) error {
	if len(xs) != len(dst) {
		return errors.New("RMSNorm batch length mismatch")
	}
	for i := range xs {
		if err := rmsInto(xs[i], w, eps, dst[i]); err != nil {
			return err
		}
	}
	return nil
}

// ForwardSequence is the batched causal prefill for the dense decoder family
// (Llama, Mistral, Qwen2, Qwen3). It follows the same RoPE, Q/K normalization,
// GQA and sliding-window rules as Forward, while reusing scratch buffers and
// skipping dead last-layer projections on prompt positions 0..T-2.
func (d *Dense) ForwardSequence(tokens []int, ctx context.Context) ([]float32, error) {
	logits, err := d.forwardSequenceAt(tokens, 0, ctx)
	if err != nil {
		return nil, err
	}
	return append([]float32(nil), logits...), nil
}

func (d *Dense) forwardSequenceAt(tokens []int, startPos int, ctx context.Context) ([]float32, error) {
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
		return nil, errors.New("dense prefill requires at least one token")
	}
	if startPos == 0 && len(tokens) > d.MaxSeq {
		tokens = tokens[len(tokens)-d.MaxSeq:]
	}
	if startPos < 0 || startPos > d.MaxSeq-len(tokens) {
		return nil, fmt.Errorf("dense prefill range [%d,%d) outside context %d", startPos, startPos+len(tokens), d.MaxSeq)
	}
	if startPos == 0 && len(d.cachedIDs) > 0 {
		d.cachedIDs = d.cachedIDs[:0]
	}
	wasSequential := startPos == len(d.cachedIDs)
	d.cachedIDs = d.cachedIDs[:0]
	emb := d.embName
	if emb == "" {
		var err error
		emb, err = d.find("token_embd.weight", "tok_embeddings.weight")
		if err != nil {
			return nil, err
		}
	}
	nTok := len(tokens)
	scratch := &d.seqScratch
	totalDim := nTok * d.Dim
	if cap(scratch.xFlat) < totalDim {
		scratch.xFlat = make([]float32, totalDim)
	} else {
		scratch.xFlat = scratch.xFlat[:totalDim]
	}
	if cap(scratch.xRows) < nTok {
		scratch.xRows = make([][]float32, nTok)
	} else {
		scratch.xRows = scratch.xRows[:nTok]
	}
	if cap(scratch.normFlat) < totalDim {
		scratch.normFlat = make([]float32, totalDim)
	} else {
		scratch.normFlat = scratch.normFlat[:totalDim]
	}
	if cap(scratch.normRows) < nTok {
		scratch.normRows = make([][]float32, nTok)
	} else {
		scratch.normRows = scratch.normRows[:nTok]
	}
	if cap(scratch.attStorage) < totalDim {
		scratch.attStorage = make([]float32, totalDim)
	} else {
		scratch.attStorage = scratch.attStorage[:totalDim]
	}
	if cap(scratch.attRows) < nTok {
		scratch.attRows = make([][]float32, nTok)
	} else {
		scratch.attRows = scratch.attRows[:nTok]
	}
	if cap(scratch.scores) < d.MaxSeq {
		scratch.scores = make([]float64, d.MaxSeq)
	}
	if cap(scratch.attOutput) < d.Dim {
		scratch.attOutput = make([]float32, d.Dim)
	} else {
		scratch.attOutput = scratch.attOutput[:d.Dim]
	}

	x := scratch.xRows
	hAll := scratch.normRows
	for i, id := range tokens {
		row := scratch.xFlat[i*d.Dim : (i+1)*d.Dim : (i+1)*d.Dim]
		if err := d.rowInto(emb, id, row); err != nil {
			return nil, err
		}
		x[i] = row
		hAll[i] = scratch.normFlat[i*d.Dim : (i+1)*d.Dim : (i+1)*d.Dim]
	}

	group, kvWidth := d.Heads/d.KVHeads, d.KVHeads*d.HeadDim
	invSqrtHead := 1 / math.Sqrt(float64(d.HeadDim))
	useBatchGEMM := nTok >= 4
	lastIdx := nTok - 1

	for layer := 0; layer < d.Layers; layer++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		ln := d.layerNames[layer]
		onlyLast := layer == d.Layers-1 && nTok > 1
		aw, e := d.weight(ln.attnNorm)
		if e != nil {
			return nil, e
		}
		if e := rmsBatchInto(x, aw, d.Epsilon, hAll); e != nil {
			return nil, e
		}
		qInputs := hAll
		if onlyLast {
			qInputs = hAll[lastIdx : lastIdx+1]
		}
		qAll, e := d.matBatch(ln.attnQ, qInputs, scratch, 0, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		kAll, e := d.matBatch(ln.attnK, hAll, scratch, 1, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		vAll, e := d.matBatch(ln.attnV, hAll, scratch, 2, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		var qNorm, kNorm []float32
		if ln.attnQNorm != "" {
			qNorm, e = d.weight(ln.attnQNorm)
			if e != nil {
				return nil, e
			}
		}
		if ln.attnKNorm != "" {
			kNorm, e = d.weight(ln.attnKNorm)
			if e != nil {
				return nil, e
			}
		}
		for token := range tokens {
			position := startPos + token
			k := kAll[token]
			if kNorm != nil {
				for head := 0; head < d.KVHeads; head++ {
					off := head * d.HeadDim
					if e := rmsInPlace(k[off:off+d.HeadDim], kNorm, d.Epsilon); e != nil {
						return nil, e
					}
				}
			}
			for head := 0; head < d.KVHeads; head++ {
				d.applyRopeHead(k[head*d.HeadDim:(head+1)*d.HeadDim], position)
			}
			off := position * kvWidth
			copy(d.kCache[layer][off:off+kvWidth], k)
			copy(d.vCache[layer][off:off+kvWidth], vAll[token])
		}
		for qi := range qAll {
			token := qi
			if onlyLast {
				token = lastIdx
			}
			position := startPos + token
			q := qAll[qi]
			if qNorm != nil {
				for head := 0; head < d.Heads; head++ {
					off := head * d.HeadDim
					if e := rmsInPlace(q[off:off+d.HeadDim], qNorm, d.Epsilon); e != nil {
						return nil, e
					}
				}
			}
			for head := 0; head < d.Heads; head++ {
				d.applyRopeHead(q[head*d.HeadDim:(head+1)*d.HeadDim], position)
			}
		}

		attRows := scratch.attRows[:len(qAll)]
		kLayer := d.kCache[layer]
		vLayer := d.vCache[layer]
		for qi := range qAll {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
			token := qi
			if onlyLast {
				token = lastIdx
			}
			position := startPos + token
			start := 0
			if d.SlidingWindow > 0 && position+1 > d.SlidingWindow {
				start = position + 1 - d.SlidingWindow
			}
			att := scratch.attOutput
			clear(att)
			for head := 0; head < d.Heads; head++ {
				kvh := head / group
				qh := qAll[qi][head*d.HeadDim : (head+1)*d.HeadDim]
				scores := scratch.scores[:position+1-start]
				mx := math.Inf(-1)
				for pos := start; pos <= position; pos++ {
					base := pos*kvWidth + kvh*d.HeadDim
					var dot float64
					for j := 0; j < d.HeadDim; j++ {
						dot += float64(qh[j]) * float64(kLayer[base+j])
					}
					s := dot * invSqrtHead
					scores[pos-start] = s
					if s > mx {
						mx = s
					}
				}
				var total float64
				for i := range scores {
					scores[i] = math.Exp(scores[i] - mx)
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
			row := scratch.attStorage[qi*d.Dim : (qi+1)*d.Dim : (qi+1)*d.Dim]
			copy(row, att)
			attRows[qi] = row
		}
		ao, e := d.matBatch(ln.attnOut, attRows, scratch, 0, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		xActive := x
		hActive := hAll
		if onlyLast {
			xActive = x[lastIdx : lastIdx+1]
			hActive = hAll[lastIdx : lastIdx+1]
		}
		for i := range xActive {
			for j := range xActive[i] {
				xActive[i][j] += ao[i][j]
			}
		}
		fw, e := d.weight(ln.ffnNorm)
		if e != nil {
			return nil, e
		}
		if e := rmsBatchInto(xActive, fw, d.Epsilon, hActive); e != nil {
			return nil, e
		}
		gate, e := d.matBatch(ln.ffnGate, hActive, scratch, 0, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		up, e := d.matBatch(ln.ffnUp, hActive, scratch, 1, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		for i := range gate {
			for j := range gate[i] {
				gate[i][j] *= sigmoid(gate[i][j]) * up[i][j]
			}
		}
		down, e := d.matBatch(ln.ffnDown, gate, scratch, 2, useBatchGEMM)
		if e != nil {
			return nil, e
		}
		for i := range xActive {
			for j := range xActive[i] {
				xActive[i][j] += down[i][j]
			}
		}
	}
	ow, e := d.weight(d.outNormName)
	if e != nil {
		return nil, e
	}
	lastNorm := hAll[lastIdx]
	if e := rmsInto(x[lastIdx], ow, d.Epsilon, lastNorm); e != nil {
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
		if err := d.matvecInto("output.weight", lastNorm, dst); err != nil {
			return nil, err
		}
		completed = true
		if wasSequential {
			d.cachedIDs = append(d.cachedIDs[:startPos], tokens...)
		}
		return dst, nil
	}
	if err := d.GGUF.MatVecInto(emb, lastNorm, 0, dst); err != nil {
		return nil, err
	}
	completed = true
	if wasSequential {
		d.cachedIDs = append(d.cachedIDs[:startPos], tokens...)
	}
	return dst, nil
}
