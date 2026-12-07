package model

import (
	"fmt"
	"math"
	"os"
	"sync"
	"testing"

	"localai/internal/gguf"
	"localai/internal/tokenizer"
)

func TestQwen35SSMHeadPoolMatchesSerialBitwise(t *testing.T) {
	const heads, keyDim, valueDim = 32, 128, 128
	stateSize := heads * keyDim * valueDim
	baseState := make([]float32, stateSize)
	qv := make([]float32, heads*keyDim)
	kv := make([]float32, heads*keyDim)
	v := make([]float32, heads*valueDim)
	beta := make([]float32, heads)
	decay := make([]float32, heads)
	for i := range baseState {
		baseState[i] = float32((i*37)%101-50) / 200
	}
	for i := range qv {
		qv[i] = float32((i*13)%79-39) / 100
		kv[i] = float32((i*17)%83-41) / 100
	}
	for i := range v {
		v[i] = float32((i*19)%89-44) / 100
	}
	for h := 0; h < heads; h++ {
		beta[h] = float32(h+1) / 64
		decay[h] = -float32(h+1) / 1000
	}
	serialState := append([]float32(nil), baseState...)
	parallelState := append([]float32(nil), baseState...)
	serialCore := make([]float32, heads*valueDim)
	parallelCore := make([]float32, heads*valueDim)
	serialPredicted := make([]float32, valueDim)
	serialDelta := make([]float32, valueDim)
	pool := qwen35SSMHeadPoolInstance()
	workers := min(32, pool.workers)
	if workers < 2 {
		t.Skip("fewer than two Qwen SSM workers are available")
	}
	d := &Qwen35{
		KeyDim: keyDim, ValueDim: valueDim, ValueHeads: heads,
		ssmWorkers: workers, ssmHeadScratch: make([]float32, workers*2*valueDim), ssmPool: pool,
	}
	for step := 0; step < 3; step++ {
		clear(serialCore)
		clear(parallelCore)
		qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
			state: serialState, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: serialCore,
			predicted: serialPredicted, delta: serialDelta,
			keyDim: keyDim, valueDim: valueDim, start: 0, end: heads,
		})
		d.ssmPool.run(d, parallelState, qv, kv, v, beta, decay, parallelCore)
		assertFloat32BitsEqual(t, "recurrent state", serialState, parallelState)
		assertFloat32BitsEqual(t, "SSM core", serialCore, parallelCore)
	}
}

func TestQwen35SSMFusedDecayPredictMatchesThreePassReferenceBitwise(t *testing.T) {
	const heads, keyDim, valueDim = 3, 5, 7
	baseState := make([]float32, heads*keyDim*valueDim)
	qv := make([]float32, heads*keyDim)
	kv := make([]float32, heads*keyDim)
	v := make([]float32, heads*valueDim)
	beta := make([]float32, heads)
	decay := make([]float32, heads)
	for i := range baseState {
		baseState[i] = float32((i*37)%101-50) / 200
	}
	for i := range qv {
		qv[i] = float32((i*13)%79-39) / 100
		kv[i] = float32((i*17)%83-41) / 100
	}
	for i := range v {
		v[i] = float32((i*19)%89-44) / 100
	}
	for h := 0; h < heads; h++ {
		beta[h] = float32(h+1) / 64
		decay[h] = -float32(h+1) / 1000
	}

	wantState := append([]float32(nil), baseState...)
	wantCore := make([]float32, heads*valueDim)
	wantPredicted := make([]float32, valueDim)
	wantDelta := make([]float32, valueDim)
	for h := 0; h < heads; h++ {
		base := h * keyDim * valueDim
		factor := float32(math.Exp(float64(decay[h])))
		for i := 0; i < keyDim; i++ {
			off := base + i*valueDim
			for j := 0; j < valueDim; j++ {
				wantState[off+j] *= factor
			}
		}
		clear(wantPredicted)
		for i := 0; i < keyDim; i++ {
			off := base + i*valueDim
			kval := kv[h*keyDim+i]
			for j := 0; j < valueDim; j++ {
				wantPredicted[j] += wantState[off+j] * kval
			}
		}
		for j := 0; j < valueDim; j++ {
			wantDelta[j] = (v[h*valueDim+j] - wantPredicted[j]) * beta[h]
		}
		for i := 0; i < keyDim; i++ {
			off := base + i*valueDim
			kval := kv[h*keyDim+i]
			qval := qv[h*keyDim+i]
			for j := 0; j < valueDim; j++ {
				wantState[off+j] += kval * wantDelta[j]
				wantCore[h*valueDim+j] += wantState[off+j] * qval
			}
		}
	}

	gotState := append([]float32(nil), baseState...)
	gotCore := make([]float32, heads*valueDim)
	gotPredicted := make([]float32, valueDim)
	gotDelta := make([]float32, valueDim)
	qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
		state: gotState, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: gotCore,
		predicted: gotPredicted, delta: gotDelta,
		keyDim: keyDim, valueDim: valueDim, start: 0, end: heads,
	})
	assertFloat32BitsEqual(t, "fused recurrent state", wantState, gotState)
	assertFloat32BitsEqual(t, "fused SSM core", wantCore, gotCore)
	assertFloat32BitsEqual(t, "fused predicted", wantPredicted, gotPredicted)
	assertFloat32BitsEqual(t, "fused delta", wantDelta, gotDelta)
}

func TestQwen35SSMHeadPoolConcurrentModelIsolation(t *testing.T) {
	const heads, keyDim, valueDim = 32, 128, 128
	pool := qwen35SSMHeadPoolInstance()
	workers := min(32, pool.workers)
	if workers < 2 {
		t.Skip("fewer than two Qwen SSM workers are available")
	}
	type fixture struct {
		model                               *Qwen35
		state, qv, kv, v, beta, decay, core []float32
		wantState, wantCore                 []float32
	}
	makeFixture := func(seed int) fixture {
		state := make([]float32, heads*keyDim*valueDim)
		qv := make([]float32, heads*keyDim)
		kv := make([]float32, heads*keyDim)
		v := make([]float32, heads*valueDim)
		beta := make([]float32, heads)
		decay := make([]float32, heads)
		for i := range state {
			state[i] = float32((i*37+seed*11)%101-50) / 200
		}
		for i := range qv {
			qv[i] = float32((i*13+seed*7)%79-39) / 100
			kv[i] = float32((i*17+seed*5)%83-41) / 100
		}
		for i := range v {
			v[i] = float32((i*19+seed*3)%89-44) / 100
		}
		for h := 0; h < heads; h++ {
			beta[h] = float32(h+seed+1) / 64
			decay[h] = -float32(h+seed+1) / 1000
		}
		wantState := append([]float32(nil), state...)
		wantCore := make([]float32, heads*valueDim)
		qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
			state: wantState, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: wantCore,
			predicted: make([]float32, valueDim), delta: make([]float32, valueDim),
			keyDim: keyDim, valueDim: valueDim, start: 0, end: heads,
		})
		model := &Qwen35{
			KeyDim: keyDim, ValueDim: valueDim, ValueHeads: heads,
			ssmWorkers: workers, ssmHeadScratch: make([]float32, workers*2*valueDim), ssmPool: pool,
		}
		return fixture{model: model, state: state, qv: qv, kv: kv, v: v, beta: beta, decay: decay,
			core: make([]float32, heads*valueDim), wantState: wantState, wantCore: wantCore}
	}
	a, b := makeFixture(1), makeFixture(2)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		pool.run(a.model, a.state, a.qv, a.kv, a.v, a.beta, a.decay, a.core)
	}()
	go func() {
		defer wg.Done()
		pool.run(b.model, b.state, b.qv, b.kv, b.v, b.beta, b.decay, b.core)
	}()
	wg.Wait()
	assertFloat32BitsEqual(t, "concurrent model A state", a.wantState, a.state)
	assertFloat32BitsEqual(t, "concurrent model A core", a.wantCore, a.core)
	assertFloat32BitsEqual(t, "concurrent model B state", b.wantState, b.state)
	assertFloat32BitsEqual(t, "concurrent model B core", b.wantCore, b.core)
}

func TestQwen35AttentionHeadPoolMatchesSerialBitwise(t *testing.T) {
	const heads, kvHeads, headDim, maxSeq = 32, 8, 128, 2049
	pool := qwen35SSMHeadPoolInstance()
	workers := min(32, pool.workers, heads)
	if workers < 2 {
		t.Skip("fewer than two Qwen attention workers are available")
	}
	q := make([]float32, heads*headDim)
	kCache := make([]float32, maxSeq*kvHeads*headDim)
	vCache := make([]float32, maxSeq*kvHeads*headDim)
	for i := range q {
		q[i] = float32((i*13)%79-39) / 100
	}
	for i := range kCache {
		kCache[i] = float32((i*17)%83-41) / 100
		vCache[i] = float32((i*19)%89-44) / 100
	}
	serial := make([]float32, heads*headDim)
	parallel := make([]float32, heads*headDim)
	serialScores := make([]float64, maxSeq)
	d := &Qwen35{
		Heads: heads, KVHeads: kvHeads, HeadDim: headDim, MaxSeq: maxSeq,
		attnWorkers: workers, attnScoreScratch: make([]float64, workers*maxSeq),
		ssmPool: pool,
	}
	for _, position := range []int{62, 63, 126, 127, 510, 511, 2047, 2048} {
		clear(serial)
		clear(parallel)
		qwen35AttentionHeadRange(qwen35AttentionHeadTask{
			q: q, kCache: kCache, vCache: vCache, output: serial, scores: serialScores,
			heads: heads, kvHeads: kvHeads, headDim: headDim, position: position, start: 0, end: heads,
		})
		d.ssmPool.runAttention(d, q, kCache, vCache, parallel, position)
		assertFloat32BitsEqual(t, fmt.Sprintf("full attention output at position %d", position), serial, parallel)
	}
}

func TestQwen35HeadPoolMixedTaskConcurrency(t *testing.T) {
	const heads, keyDim, valueDim = 32, 128, 128
	const kvHeads, headDim, maxSeq, position = 8, 128, 129, 128
	pool := qwen35SSMHeadPoolInstance()
	workers := min(32, pool.workers)
	if workers < 2 {
		t.Skip("fewer than two Qwen head workers are available")
	}
	state := make([]float32, heads*keyDim*valueDim)
	qv := make([]float32, heads*keyDim)
	kv := make([]float32, heads*keyDim)
	v := make([]float32, heads*valueDim)
	beta := make([]float32, heads)
	decay := make([]float32, heads)
	for i := range state {
		state[i] = float32((i*37)%101-50) / 200
	}
	for i := range qv {
		qv[i] = float32((i*13)%79-39) / 100
		kv[i] = float32((i*17)%83-41) / 100
	}
	for i := range v {
		v[i] = float32((i*19)%89-44) / 100
	}
	for h := 0; h < heads; h++ {
		beta[h] = float32(h+1) / 64
		decay[h] = -float32(h+1) / 1000
	}
	wantState := append([]float32(nil), state...)
	wantCore := make([]float32, heads*valueDim)
	qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
		state: wantState, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: wantCore,
		predicted: make([]float32, valueDim), delta: make([]float32, valueDim),
		keyDim: keyDim, valueDim: valueDim, start: 0, end: heads,
	})
	ssmModel := &Qwen35{
		KeyDim: keyDim, ValueDim: valueDim, ValueHeads: heads,
		ssmWorkers: workers, ssmHeadScratch: make([]float32, workers*2*valueDim), ssmPool: pool,
	}
	q := make([]float32, heads*headDim)
	kCache := make([]float32, maxSeq*kvHeads*headDim)
	vCache := make([]float32, maxSeq*kvHeads*headDim)
	for i := range q {
		q[i] = float32((i*13)%79-39) / 100
	}
	for i := range kCache {
		kCache[i] = float32((i*17)%83-41) / 100
		vCache[i] = float32((i*19)%89-44) / 100
	}
	wantAttention := make([]float32, heads*headDim)
	qwen35AttentionHeadRange(qwen35AttentionHeadTask{
		q: q, kCache: kCache, vCache: vCache, output: wantAttention, scores: make([]float64, maxSeq),
		heads: heads, kvHeads: kvHeads, headDim: headDim, position: position, start: 0, end: heads,
	})
	attention := make([]float32, heads*headDim)
	attnModel := &Qwen35{
		Heads: heads, KVHeads: kvHeads, HeadDim: headDim, MaxSeq: maxSeq,
		attnWorkers: workers, attnScoreScratch: make([]float64, workers*maxSeq), ssmPool: pool,
	}
	core := make([]float32, heads*valueDim)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		pool.run(ssmModel, state, qv, kv, v, beta, decay, core)
	}()
	go func() {
		defer wg.Done()
		pool.runAttention(attnModel, q, kCache, vCache, attention, position)
	}()
	wg.Wait()
	assertFloat32BitsEqual(t, "mixed SSM state", wantState, state)
	assertFloat32BitsEqual(t, "mixed SSM core", wantCore, core)
	assertFloat32BitsEqual(t, "mixed attention output", wantAttention, attention)
}

func TestQwen35SSMParallelDecodeMatchesSerial(t *testing.T) {
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF is not set")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	serial, err := NewQwen35(g, len(ids)+1)
	if err != nil {
		t.Fatal(err)
	}
	parallel, err := NewQwen35(g, len(ids)+1)
	if err != nil {
		t.Fatal(err)
	}
	if parallel.ssmPool == nil {
		t.Skip("parallel Qwen SSM pool is disabled")
	}
	serial.ssmWorkers = 1
	parallel.ssmWorkers = min(32, parallel.ValueHeads, parallel.ssmPool.workers)
	if parallel.ssmWorkers < 2 {
		t.Skip("fewer than two Qwen SSM workers are available")
	}
	parallel.ssmHeadScratch = make([]float32, parallel.ssmWorkers*2*parallel.ValueDim)
	for position, id := range ids {
		if position >= 4 {
			break
		}
		serialLogits, err := serial.Forward(id, position)
		if err != nil {
			t.Fatalf("serial forward at %d: %v", position, err)
		}
		parallelLogits, err := parallel.Forward(id, position)
		if err != nil {
			t.Fatalf("parallel forward at %d: %v", position, err)
		}
		assertFloat32BitsEqual(t, "decode logits", serialLogits, parallelLogits)
		for layer := range serial.recurrent {
			assertFloat32BitsEqual(t, "recurrent layer", serial.recurrent[layer], parallel.recurrent[layer])
			assertFloat32BitsEqual(t, "convolution layer", serial.convState[layer], parallel.convState[layer])
		}
	}
}

func TestQwen35LongContextAttentionParallelMatchesSerial(t *testing.T) {
	path := os.Getenv("LOCALAI_TEST_QWEN_GGUF")
	if path == "" {
		t.Skip("LOCALAI_TEST_QWEN_GGUF is not set")
	}
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		t.Fatal(err)
	}
	base, err := tok.Encode("Explain how a computer processor executes instructions, using clear steps and a short example.", nil)
	if err != nil {
		t.Fatal(err)
	}
	const promptTokens = 64
	ids := make([]int, promptTokens)
	for i := range ids {
		ids[i] = base[i%len(base)]
	}
	serial, err := NewQwen35(g, promptTokens+1)
	if err != nil {
		t.Fatal(err)
	}
	parallel, err := NewQwen35(g, promptTokens+1)
	if err != nil {
		t.Fatal(err)
	}
	if parallel.ssmPool == nil || parallel.ssmPool.workers < 2 {
		t.Skip("parallel Qwen head pool is disabled")
	}
	serial.ssmWorkers, serial.attnWorkers = 1, 1
	parallel.ssmWorkers = min(32, parallel.ValueHeads, parallel.ssmPool.workers)
	parallel.attnWorkers = min(32, parallel.Heads, parallel.ssmPool.workers)
	parallel.ssmHeadScratch = make([]float32, parallel.ssmWorkers*2*parallel.ValueDim)
	parallel.attnScoreScratch = make([]float64, parallel.attnWorkers*parallel.MaxSeq)
	serialPromptLogits, err := serial.ForwardSequence(ids)
	if err != nil {
		t.Fatalf("serial prompt prefill: %v", err)
	}
	parallelPromptLogits, err := parallel.ForwardSequence(ids)
	if err != nil {
		t.Fatalf("parallel prompt prefill: %v", err)
	}
	assertFloat32BitsEqual(t, "long-context prompt logits", serialPromptLogits, parallelPromptLogits)
	next := base[0]
	serialLogits, err := serial.Forward(next, promptTokens)
	if err != nil {
		t.Fatalf("serial long-context decode: %v", err)
	}
	parallelLogits, err := parallel.Forward(next, promptTokens)
	if err != nil {
		t.Fatalf("parallel long-context decode: %v", err)
	}
	assertFloat32BitsEqual(t, "long-context decode logits", serialLogits, parallelLogits)
	for layer := range serial.recurrent {
		assertFloat32BitsEqual(t, "long-context recurrent state", serial.recurrent[layer], parallel.recurrent[layer])
		assertFloat32BitsEqual(t, "long-context convolution state", serial.convState[layer], parallel.convState[layer])
	}
	for layer := range serial.kCache {
		assertFloat32BitsEqual(t, "long-context K cache", serial.kCache[layer], parallel.kCache[layer])
		assertFloat32BitsEqual(t, "long-context V cache", serial.vCache[layer], parallel.vCache[layer])
	}
}

func BenchmarkQwen35SSMHeadUpdate(b *testing.B) {
	const heads, keyDim, valueDim = 32, 128, 128
	baseState := make([]float32, heads*keyDim*valueDim)
	qv := make([]float32, heads*keyDim)
	kv := make([]float32, heads*keyDim)
	v := make([]float32, heads*valueDim)
	beta := make([]float32, heads)
	decay := make([]float32, heads)
	core := make([]float32, heads*valueDim)
	predicted := make([]float32, valueDim)
	delta := make([]float32, valueDim)
	for i := range baseState {
		baseState[i] = float32((i*37)%101-50) / 200
	}
	for i := range qv {
		qv[i] = float32((i*13)%79-39) / 100
		kv[i] = float32((i*17)%83-41) / 100
	}
	for i := range v {
		v[i] = float32((i*19)%89-44) / 100
	}
	for h := 0; h < heads; h++ {
		beta[h] = float32(h+1) / 64
		decay[h] = -float32(h+1) / 1000
	}
	pool := qwen35SSMHeadPoolInstance()
	for _, workers := range []int{1, 2, 4, 8, 16, 32} {
		if workers > pool.workers {
			continue
		}
		b.Run(fmt.Sprintf("workers_%d", workers), func(b *testing.B) {
			state := append([]float32(nil), baseState...)
			d := &Qwen35{
				KeyDim: keyDim, ValueDim: valueDim, ValueHeads: heads,
				ssmWorkers: workers, ssmHeadScratch: make([]float32, workers*2*valueDim), ssmPool: pool,
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				clear(core)
				if workers == 1 {
					qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
						state: state, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: core,
						predicted: predicted, delta: delta,
						keyDim: keyDim, valueDim: valueDim, start: 0, end: heads,
					})
				} else {
					d.ssmPool.run(d, state, qv, kv, v, beta, decay, core)
				}
			}
		})
	}
}

func BenchmarkQwen35AttentionHeadUpdate(b *testing.B) {
	const heads, kvHeads, headDim = 32, 8, 128
	pool := qwen35SSMHeadPoolInstance()
	for _, context := range []int{128, 512, 2048} {
		kvWidth := kvHeads * headDim
		q := make([]float32, heads*headDim)
		kCache := make([]float32, context*kvWidth)
		vCache := make([]float32, context*kvWidth)
		for i := range q {
			q[i] = float32((i*13)%79-39) / 100
		}
		for i := range kCache {
			kCache[i] = float32((i*17)%83-41) / 100
			vCache[i] = float32((i*19)%89-44) / 100
		}
		for _, workers := range []int{1, 2, 4, 8, 16, 32} {
			if workers > pool.workers {
				continue
			}
			b.Run(fmt.Sprintf("context_%d/workers_%d", context, workers), func(b *testing.B) {
				output := make([]float32, heads*headDim)
				d := &Qwen35{
					Heads: heads, KVHeads: kvHeads, HeadDim: headDim, MaxSeq: context,
					attnWorkers: workers, attnScoreScratch: make([]float64, workers*context), ssmPool: pool,
				}
				task := qwen35AttentionHeadTask{
					q: q, kCache: kCache, vCache: vCache, output: output, scores: make([]float64, context),
					heads: heads, kvHeads: kvHeads, headDim: headDim, position: context - 1, start: 0, end: heads,
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					clear(output)
					if workers == 1 {
						qwen35AttentionHeadRange(task)
					} else {
						d.ssmPool.runAttention(d, q, kCache, vCache, output, context-1)
					}
				}
			})
		}
	}
}

func assertFloat32BitsEqual(t *testing.T, name string, want, got []float32) {
	t.Helper()
	if len(want) != len(got) {
		t.Fatalf("%s length mismatch: %d != %d", name, len(want), len(got))
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("%s differs at %d: %.9g != %.9g", name, i, want[i], got[i])
		}
	}
}
