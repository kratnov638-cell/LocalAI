package model

import (
	"math"
	"os"
	"strconv"
	"sync"

	"localai/internal/experimental/ssmavx2"
	"localai/internal/experimental/ssmnative"
	"localai/internal/hwprofile"
)

const qwen35ParallelAttentionMinContext = 64

// qwen35SSMHeadTask owns a disjoint contiguous range of value heads for one
// token. Every mutable state/core/scratch slice is partitioned by head/worker.
type qwen35SSMHeadTask struct {
	state, qv, kv, v, beta, decay, core []float32
	predicted, delta                    []float32
	factors                             []float32
	keyDim, valueDim                    int
	start, end                          int
	native                              bool
}

type qwen35AttentionHeadTask struct {
	q, kCache, vCache, output []float32
	scores                    []float64
	heads, kvHeads, headDim   int
	position, start, end      int
}

type qwen35HeadTaskKind uint8

const (
	qwen35HeadTaskSSM qwen35HeadTaskKind = iota + 1
	qwen35HeadTaskAttention
)

// One tagged FIFO keeps SSM and attention work on the same bounded worker set
// without select-based queue starvation or a second competing pool.
type qwen35HeadTask struct {
	kind      qwen35HeadTaskKind
	ssm       qwen35SSMHeadTask
	attention qwen35AttentionHeadTask
	done      *sync.WaitGroup
}

type qwen35SSMHeadPool struct {
	workers int
	jobs    chan qwen35HeadTask
}

var qwen35SSMGlobal struct {
	sync.Mutex
	pool *qwen35SSMHeadPool
}

// qwen35SSMWorkerLimit keeps this secondary Go pool bounded to the maximum
// number of independent Qwen3.5 value heads. Smaller hosts use their visible
// worker budget; larger hosts can use up to 32 head workers. The override can
// reduce fan-out on machines with competing workloads.
func qwen35SSMWorkerLimit() int {
	limit := min(hwprofile.WorkerLimit(), 32)
	if raw := os.Getenv("LOCALAI_QWEN_SSM_THREADS"); raw != "" {
		if requested, err := strconv.Atoi(raw); err == nil && requested > 0 {
			limit = min(limit, requested)
		}
	}
	return max(1, limit)
}

func qwen35SSMHeadPoolInstance() *qwen35SSMHeadPool {
	qwen35SSMGlobal.Lock()
	defer qwen35SSMGlobal.Unlock()
	if qwen35SSMGlobal.pool != nil {
		return qwen35SSMGlobal.pool
	}
	workers := qwen35SSMWorkerLimit()
	pool := &qwen35SSMHeadPool{workers: workers, jobs: make(chan qwen35HeadTask, workers)}
	for worker := 0; worker < workers; worker++ {
		go func(workerIndex int) {
			defer hwprofile.PinWorker(workerIndex)()
			for task := range pool.jobs {
				switch task.kind {
				case qwen35HeadTaskSSM:
					qwen35UpdateSSMHeadRange(task.ssm)
				case qwen35HeadTaskAttention:
					qwen35AttentionHeadRange(task.attention)
				}
				task.done.Done()
			}
		}(worker)
	}
	qwen35SSMGlobal.pool = pool
	return pool
}

func (p *qwen35SSMHeadPool) run(d *Qwen35, state, qv, kv, v, beta, decay, core []float32) {
	workers := min(d.ssmWorkers, p.workers, d.ValueHeads)
	if workers <= 1 {
		qwen35UpdateSSMHeadRange(qwen35SSMHeadTask{
			state: state, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: core,
			predicted: d.ssmPredicted, delta: d.ssmDelta, factors: d.ssmFactorScratch,
			keyDim: d.KeyDim, valueDim: d.ValueDim, start: 0, end: d.ValueHeads, native: d.ssmNative,
		})
		return
	}
	perWorker := 2 * d.ValueDim
	d.ssmWait.Add(workers)
	for worker := 0; worker < workers; worker++ {
		start := worker * d.ValueHeads / workers
		end := (worker + 1) * d.ValueHeads / workers
		scratch := d.ssmHeadScratch[worker*perWorker : (worker+1)*perWorker]
		var factors []float32
		if d.ssmNative {
			factors = d.ssmFactorScratch[start:end]
		}
		p.jobs <- qwen35HeadTask{
			kind: qwen35HeadTaskSSM,
			ssm: qwen35SSMHeadTask{
				state: state, qv: qv, kv: kv, v: v, beta: beta, decay: decay, core: core,
				predicted: scratch[:d.ValueDim], delta: scratch[d.ValueDim:], factors: factors,
				keyDim: d.KeyDim, valueDim: d.ValueDim, start: start, end: end, native: d.ssmNative,
			},
			done: &d.ssmWait,
		}
	}
	d.ssmWait.Wait()
}

func qwen35AttentionWorkerLimit(ssmWorkers int) int {
	// Attention shares the SSM worker pool; this override can only reduce the
	// attention fan-out, never create a second worker set.
	if raw := os.Getenv("LOCALAI_QWEN_ATTN_THREADS"); raw != "" {
		if requested, err := strconv.Atoi(raw); err == nil && requested > 0 {
			return min(ssmWorkers, requested)
		}
	}
	return ssmWorkers
}

func (p *qwen35SSMHeadPool) runAttention(d *Qwen35, q, kCache, vCache, output []float32, position int) {
	workers := min(d.attnWorkers, p.workers, d.Heads)
	if workers <= 1 {
		qwen35AttentionHeadRange(qwen35AttentionHeadTask{
			q: q, kCache: kCache, vCache: vCache, output: output, scores: d.attnScores,
			heads: d.Heads, kvHeads: d.KVHeads, headDim: d.HeadDim,
			position: position, start: 0, end: d.Heads,
		})
		return
	}
	d.ssmWait.Add(workers)
	for worker := 0; worker < workers; worker++ {
		start := worker * d.Heads / workers
		end := (worker + 1) * d.Heads / workers
		scores := d.attnScoreScratch[worker*d.MaxSeq : (worker+1)*d.MaxSeq]
		p.jobs <- qwen35HeadTask{
			kind: qwen35HeadTaskAttention,
			attention: qwen35AttentionHeadTask{
				q: q, kCache: kCache, vCache: vCache, output: output, scores: scores,
				heads: d.Heads, kvHeads: d.KVHeads, headDim: d.HeadDim,
				position: position, start: start, end: end,
			},
			done: &d.ssmWait,
		}
	}
	d.ssmWait.Wait()
}

// qwen35UpdateSSMHeadRange preserves the serial per-head arithmetic and i/j
// accumulation order. Parallel tasks own disjoint head state and output slices,
// so scheduling cannot reorder any floating-point reduction.
func qwen35UpdateSSMHeadRange(task qwen35SSMHeadTask) {
	if task.native && len(task.factors) >= task.end-task.start {
		for h := task.start; h < task.end; h++ {
			task.factors[h-task.start] = float32(math.Exp(float64(task.decay[h])))
		}
		if err := ssmnative.UpdateRange(task.state, task.qv, task.kv, task.v, task.beta, task.factors,
			task.core, task.predicted, task.delta, len(task.beta), task.start, task.end, task.keyDim, task.valueDim); err == nil {
			return
		}
	}
	headState := task.keyDim * task.valueDim
	for h := task.start; h < task.end; h++ {
		base := h * headState
		factor := float32(math.Exp(float64(task.decay[h])))
		qBase := h * task.keyDim
		vBase := h * task.valueDim
		if err := ssmavx2.UpdateHead(
			task.state[base:base+headState],
			task.core[vBase:vBase+task.valueDim],
			task.predicted[:task.valueDim],
			task.delta[:task.valueDim],
			task.qv[qBase:qBase+task.keyDim],
			task.kv[qBase:qBase+task.keyDim],
			task.v[vBase:vBase+task.valueDim],
			task.keyDim,
			task.valueDim,
			factor,
			task.beta[h],
		); err != nil {
			// Fallback to in-place scalar update if slice bounds ever mismatch.
			clear(task.predicted)
			for i := 0; i < task.keyDim; i++ {
				off := base + i*task.valueDim
				kval := task.kv[qBase+i]
				for j := 0; j < task.valueDim; j++ {
					decayed := task.state[off+j] * factor
					task.state[off+j] = decayed
					task.predicted[j] += decayed * kval
				}
			}
			for j := 0; j < task.valueDim; j++ {
				task.delta[j] = (task.v[vBase+j] - task.predicted[j]) * task.beta[h]
			}
			for i := 0; i < task.keyDim; i++ {
				off := base + i*task.valueDim
				kval := task.kv[qBase+i]
				qval := task.qv[qBase+i]
				for j := 0; j < task.valueDim; j++ {
					task.state[off+j] += kval * task.delta[j]
					task.core[vBase+j] += task.state[off+j] * qval
				}
			}
		}
	}
}

// qwen35AttentionHeadRange preserves the serial per-head float64 score and
// float32 value accumulation order. Each task owns disjoint output heads and
// its own score scratch, so no cross-head reduction is introduced.
func qwen35AttentionHeadRange(task qwen35AttentionHeadTask) {
	group := task.heads / task.kvHeads
	width := task.kvHeads * task.headDim
	for h := task.start; h < task.end; h++ {
		kvh := h / group
		qh := task.q[h*task.headDim : (h+1)*task.headDim]
		scores := task.scores[:task.position+1]
		mx := math.Inf(-1)
		for pos := 0; pos <= task.position; pos++ {
			base := pos*width + kvh*task.headDim
			var dot float64
			for j := 0; j < task.headDim; j++ {
				dot += float64(qh[j]) * float64(task.kCache[base+j])
			}
			scores[pos] = dot / math.Sqrt(float64(task.headDim))
			if scores[pos] > mx {
				mx = scores[pos]
			}
		}
		var total float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - mx)
			total += scores[i]
		}
		for pos := 0; pos <= task.position; pos++ {
			prob := float32(scores[pos] / total)
			base := pos*width + kvh*task.headDim
			for j := 0; j < task.headDim; j++ {
				task.output[h*task.headDim+j] += prob * task.vCache[base+j]
			}
		}
	}
}
