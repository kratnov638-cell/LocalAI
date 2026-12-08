package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/pprof"
	"strconv"
	"strings"
	"time"

	"localai/internal/bridge"
	"localai/internal/gguf"
	"localai/internal/hwprofile"
	"localai/internal/model"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

type summary struct {
	Path         string         `json:"path"`
	Version      uint32         `json:"version"`
	Architecture any            `json:"architecture"`
	TensorCount  int            `json:"tensor_count"`
	Metadata     map[string]any `json:"metadata"`
	Tensors      []gguf.Tensor  `json:"tensors"`
}

type generator interface {
	Generate(context.Context, []int, *tokenizer.Tokenizer, func(string), float64, float64, float64, int, int) error
	LastPrefill() time.Duration
	LastGenerated() int
}

func main() {
	if len(os.Args) == 2 && os.Args[1] == "hardware" {
		profile := hwprofile.Current()
		nativeErr := nativequant.Status()
		out := map[string]any{
			"profile":                 profile,
			"native_compatible":       profile.NativeCompatible(),
			"native_enabled":          nativeErr == nil,
			"native_dll_version":      nativequant.NativeDLLVersion(),
			"native_kernel":           nativequant.NativeKernelBuild(),
			"native_dll_path":         nativequant.NativeDLLPath(),
			"native_max_threads":      nativequant.NativeMaxThreads(),
			"native_processor_groups": nativequant.NativeProcessorGroups(),
		}
		attempted, succeeded, failed := nativequant.NativeAffinityStats()
		out["native_affinity"] = map[string]uint32{"attempted": attempted, "succeeded": succeeded, "failed": failed}
		if nativeErr != nil {
			out["native_status"] = nativeErr.Error()
		} else {
			out["native_status"] = "enabled"
		}
		if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: localai-engine hardware | <inspect|tokenize|validate|forward|sequence|prefill|generate|benchgen|serve|trace|matvec|matmul> <model.gguf> [arguments]")
		os.Exit(2)
	}
	g, err := gguf.Open(os.Args[2])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer g.Close()
	if os.Args[1] == "serve" {
		maxSeq := 2048
		if len(os.Args) > 3 {
			v, e := strconv.Atoi(os.Args[3])
			if e != nil || v < 1 {
				fmt.Fprintln(os.Stderr, "invalid context length")
				os.Exit(2)
			}
			maxSeq = v
		}
		if err := bridge.Serve(g, os.Stdin, os.Stdout, maxSeq); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if os.Args[1] == "tokenize" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "tokenize requires text")
			os.Exit(2)
		}
		tok, err := tokenizer.New(g.Metadata)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		ids, err := tok.Encode(os.Args[3], nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"token_ids": ids, "decoded": tok.Decode(ids), "count": len(ids)})
		return
	}
	if os.Args[1] == "validate" {
		arch, _ := g.Metadata["general.architecture"].(string)
		var out map[string]any
		switch arch {
		case "qwen35", "qwen3.5":
			m, err := model.NewQwen35(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			out = map[string]any{"architecture": arch, "layers": m.Layers, "hidden_size": m.Dim, "heads": m.Heads, "kv_heads": m.KVHeads, "head_dim": m.HeadDim, "ssm_key_heads": m.KeyHeads, "ssm_value_heads": m.ValueHeads, "context_test_capacity": m.MaxSeq, "status": "metadata-and-required-tensors-valid"}
		case "zaya":
			m, err := model.NewZaya(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			out = map[string]any{"architecture": arch, "layers": m.Layers, "hidden_size": m.Dim, "heads": m.Heads, "kv_heads": m.KVHeads, "head_dim": m.HeadDim, "experts": m.Experts, "context_test_capacity": m.MaxSeq, "status": "metadata-and-required-tensors-valid"}
		default:
			m, err := model.NewDense(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			out = map[string]any{"architecture": m.Arch, "layers": m.Layers, "hidden_size": m.Dim, "heads": m.Heads, "kv_heads": m.KVHeads, "head_dim": m.HeadDim, "vocab": m.Vocab, "context_test_capacity": m.MaxSeq, "status": "metadata-and-required-tensors-valid"}
		}
		_ = json.NewEncoder(os.Stdout).Encode(out)
		return
	}
	if os.Args[1] == "forward" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "forward requires a token ID")
			os.Exit(2)
		}
		token, err := strconv.Atoi(os.Args[3])
		if err != nil {
			fmt.Fprintln(os.Stderr, "invalid token ID:", err)
			os.Exit(2)
		}
		arch, _ := g.Metadata["general.architecture"].(string)
		var logits []float32
		switch arch {
		case "qwen35", "qwen3.5":
			m, err := model.NewQwen35(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			logits, err = m.Forward(token, 0)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		case "zaya":
			m, err := model.NewZaya(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			logits, err = m.Forward(token, 0)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		default:
			m, err := model.NewDense(g, 16)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			logits, err = m.Forward(token, 0)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"logits": logits, "count": len(logits)})
		return
	}
	if os.Args[1] == "trace" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "trace requires a token ID")
			os.Exit(2)
		}
		token, err := strconv.Atoi(os.Args[3])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		m, err := model.NewQwen35(g, 16)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		logits, layers, err := m.ForwardTrace(token, 0)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"logits": logits, "layers": layers})
		return
	}
	if os.Args[1] == "matvec" {
		if len(os.Args) < 5 {
			fmt.Fprintln(os.Stderr, "matvec requires tensor name and input token ID")
			os.Exit(2)
		}
		token, err := strconv.Atoi(os.Args[4])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		emb := g.Tensors["token_embd.weight"]
		block, bpb, err := gguf.BlockLayout(emb.Type)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		raw := make([]byte, int(emb.Shape[1]/block*bpb))
		if err = g.ReadAt(emb.Name, uint64(token)*uint64(len(raw)), raw); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		x, err := gguf.Dequantize(raw, emb.Type, int(emb.Shape[1]))
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		y, err := g.MatVec(os.Args[3], x, 0)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"values": y, "count": len(y)})
		return
	}
	if os.Args[1] == "matmul" {
		if len(os.Args) < 5 {
			fmt.Fprintln(os.Stderr, "matmul requires tensor name and comma-separated embedding token IDs")
			os.Exit(2)
		}
		emb, ok := g.Tensors["token_embd.weight"]
		if !ok || len(emb.Shape) != 2 {
			fmt.Fprintln(os.Stderr, "model has no 2-D token_embd.weight")
			os.Exit(1)
		}
		target, ok := g.Tensors[os.Args[3]]
		if !ok || len(target.Shape) != 2 || target.Shape[1] != emb.Shape[1] {
			fmt.Fprintln(os.Stderr, "target tensor must be a matrix whose input width matches token_embd.weight")
			os.Exit(1)
		}
		parts := strings.Split(os.Args[4], ",")
		vectors := make([][]float32, len(parts))
		block, bpb, e := gguf.BlockLayout(emb.Type)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		rowBytes := emb.Shape[1] / block * bpb
		for i, part := range parts {
			id, e := strconv.Atoi(strings.TrimSpace(part))
			if e != nil || id < 0 || uint64(id) >= emb.Shape[0] {
				fmt.Fprintln(os.Stderr, "invalid embedding token ID:", part)
				os.Exit(2)
			}
			raw := make([]byte, int(rowBytes))
			if e = g.ReadAt(emb.Name, uint64(id)*rowBytes, raw); e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			vectors[i], e = gguf.Dequantize(raw, emb.Type, int(emb.Shape[1]))
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
		}
		started := time.Now()
		batched, e := g.MatMul(os.Args[3], vectors, 0)
		batchDuration := time.Since(started)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		started = time.Now()
		maxError := float64(0)
		for i, vector := range vectors {
			individual, e := g.MatVec(os.Args[3], vector, 0)
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			for j := range individual {
				if delta := math.Abs(float64(individual[j] - batched[i][j])); delta > maxError {
					maxError = delta
				}
			}
		}
		individualDuration := time.Since(started)
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{
			"tensor": os.Args[3], "rows": target.Shape[0], "cols": target.Shape[1], "tokens": len(vectors),
			"batched_ms":              float64(batchDuration.Microseconds()) / 1000,
			"individual_matvec_ms":    float64(individualDuration.Microseconds()) / 1000,
			"speedup":                 float64(individualDuration) / math.Max(float64(batchDuration), 1),
			"max_abs_error_vs_matvec": maxError,
		})
		return
	}
	if os.Args[1] == "sequence" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "sequence requires comma-separated token IDs")
			os.Exit(2)
		}
		parts := strings.Split(os.Args[3], ",")
		ids := make([]int, len(parts))
		for i, p := range parts {
			v, e := strconv.Atoi(strings.TrimSpace(p))
			if e != nil {
				fmt.Fprintln(os.Stderr, "invalid token ID:", e)
				os.Exit(2)
			}
			ids[i] = v
		}
		arch, _ := g.Metadata["general.architecture"].(string)
		all := make([][]float32, 0, len(ids))
		switch arch {
		case "qwen35", "qwen3.5":
			m, e := model.NewQwen35(g, max(16, len(ids)))
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			for pos, id := range ids {
				v, e := m.Forward(id, pos)
				if e != nil {
					fmt.Fprintln(os.Stderr, e)
					os.Exit(1)
				}
				all = append(all, v)
			}
		case "zaya":
			m, e := model.NewZaya(g, max(16, len(ids)))
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			for pos, id := range ids {
				v, e := m.Forward(id, pos)
				if e != nil {
					fmt.Fprintln(os.Stderr, e)
					os.Exit(1)
				}
				all = append(all, v)
			}
		default:
			m, e := model.NewDense(g, max(16, len(ids)))
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			for pos, id := range ids {
				v, e := m.Forward(id, pos)
				if e != nil {
					fmt.Fprintln(os.Stderr, e)
					os.Exit(1)
				}
				all = append(all, v)
			}
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"logits": all, "tokens": ids})
		return
	}
	if os.Args[1] == "prefill" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "prefill requires comma-separated token IDs")
			os.Exit(2)
		}
		parts := strings.Split(os.Args[3], ",")
		ids := make([]int, len(parts))
		for i, p := range parts {
			v, e := strconv.Atoi(strings.TrimSpace(p))
			if e != nil {
				fmt.Fprintln(os.Stderr, "invalid token ID:", e)
				os.Exit(2)
			}
			ids[i] = v
		}
		arch, _ := g.Metadata["general.architecture"].(string)
		started := time.Now()
		var logits []float32
		var e error
		if arch == "qwen35" || arch == "qwen3.5" {
			m, loadErr := model.NewQwen35(g, max(16, len(ids)))
			if loadErr != nil {
				fmt.Fprintln(os.Stderr, loadErr)
				os.Exit(1)
			}
			logits, e = m.ForwardSequence(ids)
		} else {
			m, loadErr := model.NewDense(g, max(16, len(ids)))
			if loadErr != nil {
				fmt.Fprintln(os.Stderr, loadErr)
				os.Exit(1)
			}
			logits, e = m.ForwardSequence(ids, context.Background())
		}
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"logits": logits, "tokens": ids, "prefill_ms": float64(time.Since(started).Microseconds()) / 1000})
		return
	}
	if os.Args[1] == "generate" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "generate requires prompt text")
			os.Exit(2)
		}
		maxNew := 1
		if len(os.Args) > 4 {
			v, e := strconv.Atoi(os.Args[4])
			if e != nil || v < 0 {
				fmt.Fprintln(os.Stderr, "invalid max_new")
				os.Exit(2)
			}
			maxNew = v
		}
		tok, e := tokenizer.NewWithPath(g.Metadata, g.Path)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		ids, e := tok.Encode(os.Args[3], nil)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		arch, _ := g.Metadata["general.architecture"].(string)
		var m generator
		switch arch {
		case "qwen35", "qwen3.5":
			m, e = model.NewQwen35(g, 2048)
		case "zaya":
			m, e = model.NewZaya(g, 2048)
		default:
			m, e = model.NewDense(g, 2048)
		}
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		var output strings.Builder
		if e = m.Generate(context.Background(), ids, tok, func(s string) { output.WriteString(s) }, 0, 1, 1, 0, maxNew); e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"text": output.String(), "prompt_tokens": len(ids), "generated_tokens": m.LastGenerated(), "prefill_ms": m.LastPrefill().Milliseconds()})
		return
	}
	if os.Args[1] == "benchgen" {
		if len(os.Args) < 4 {
			fmt.Fprintln(os.Stderr, "benchgen requires prompt text")
			os.Exit(2)
		}
		maxNew, runs, warmups := 32, 3, 1
		if len(os.Args) > 4 {
			maxNew, err = strconv.Atoi(os.Args[4])
			if err != nil || maxNew < 1 {
				fmt.Fprintln(os.Stderr, "invalid max_new")
				os.Exit(2)
			}
		}
		if len(os.Args) > 5 {
			runs, err = strconv.Atoi(os.Args[5])
			if err != nil || runs < 1 || runs > 20 {
				fmt.Fprintln(os.Stderr, "runs must be in [1,20]")
				os.Exit(2)
			}
		}
		if len(os.Args) > 6 {
			warmups, err = strconv.Atoi(os.Args[6])
			if err != nil || warmups < 0 || warmups > 10 {
				fmt.Fprintln(os.Stderr, "warmups must be in [0,10]")
				os.Exit(2)
			}
		}
		tok, e := tokenizer.NewWithPath(g.Metadata, g.Path)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		ids, e := tok.Encode(os.Args[3], nil)
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		arch, _ := g.Metadata["general.architecture"].(string)
		var m generator
		switch arch {
		case "qwen35", "qwen3.5":
			m, e = model.NewQwen35(g, 2048)
		case "zaya":
			m, e = model.NewZaya(g, 2048)
		default:
			m, e = model.NewDense(g, 2048)
		}
		if e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(1)
		}
		run := func() (time.Duration, time.Duration, int, uint64, uint64, error) {
			if r, ok := m.(interface{ Reset() }); ok {
				r.Reset()
			}
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			started := time.Now()
			err := m.Generate(context.Background(), ids, tok, func(string) {}, 0, 1, 1, 0, maxNew)
			elapsed := time.Since(started)
			runtime.ReadMemStats(&after)
			if err != nil {
				return elapsed, m.LastPrefill(), m.LastGenerated(), 0, 0, err
			}
			return elapsed, m.LastPrefill(), m.LastGenerated(), after.TotalAlloc - before.TotalAlloc, after.Mallocs - before.Mallocs, nil
		}
		var cpuProfile *os.File
		if profilePath := os.Getenv("LOCALAI_CPU_PROFILE"); profilePath != "" {
			cpuProfile, err = os.Create(profilePath)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			if err = pprof.StartCPUProfile(cpuProfile); err != nil {
				_ = cpuProfile.Close()
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		for i := 0; i < warmups; i++ {
			if _, _, _, _, _, e := run(); e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
		}
		type sample struct {
			WallMS       float64 `json:"wall_ms"`
			PrefillMS    float64 `json:"prefill_ms"`
			DecodeMS     float64 `json:"decode_ms"`
			Generated    int     `json:"generated_tokens"`
			DecodeTokSec float64 `json:"decode_tokens_per_second"`
			AllocBytes   uint64  `json:"allocated_bytes"`
			Mallocs      uint64  `json:"mallocs"`
		}
		samples := make([]sample, 0, runs)
		for i := 0; i < runs; i++ {
			wall, prefill, generated, allocated, mallocs, e := run()
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				os.Exit(1)
			}
			decode := wall - prefill
			if decode < 0 {
				decode = 0
			}
			tps := 0.0
			if decode > 0 {
				tps = float64(generated) / decode.Seconds()
			}
			samples = append(samples, sample{float64(wall.Microseconds()) / 1000, float64(prefill.Microseconds()) / 1000, float64(decode.Microseconds()) / 1000, generated, tps, allocated, mallocs})
		}
		if cpuProfile != nil {
			pprof.StopCPUProfile()
			if err = cpuProfile.Close(); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		result := map[string]any{
			"architecture": arch, "prompt_tokens": len(ids), "requested_new_tokens": maxNew,
			"runs": runs, "warmups": warmups, "worker_limit": hwprofile.WorkerLimit(),
			"native_workers": nativequant.NativeWorkers(0), "samples": samples,
		}
		if os.Getenv("LOCALAI_QWEN_PROJECTIONS") == "1" {
			if qwen, ok := m.(*model.Qwen35); ok {
				result["projection_stats_last_run_decode_only"] = qwen.ProjectionStats()
			}
		}
		_ = json.NewEncoder(os.Stdout).Encode(result)
		if profilePath := os.Getenv("LOCALAI_ALLOC_PROFILE"); profilePath != "" {
			profile, profileErr := os.Create(profilePath)
			if profileErr != nil {
				fmt.Fprintln(os.Stderr, profileErr)
				os.Exit(1)
			}
			// Write the protobuf profile consumed by `go tool pprof`. Debug level 1
			// emits a human-readable dump that loses the normal symbolized call graph.
			if profileErr = pprof.Lookup("allocs").WriteTo(profile, 0); profileErr != nil {
				_ = profile.Close()
				fmt.Fprintln(os.Stderr, profileErr)
				os.Exit(1)
			}
			if profileErr = profile.Close(); profileErr != nil {
				fmt.Fprintln(os.Stderr, profileErr)
				os.Exit(1)
			}
		}
		return
	}
	if os.Args[1] != "inspect" {
		fmt.Fprintln(os.Stderr, "unknown command:", os.Args[1])
		os.Exit(2)
	}
	tensors := make([]gguf.Tensor, 0, len(g.Order))
	for _, name := range g.Order {
		tensors = append(tensors, g.Tensors[name])
	}
	out := summary{Path: g.Path, Version: g.Version, Architecture: g.Metadata["general.architecture"], TensorCount: len(tensors), Metadata: g.Metadata, Tensors: tensors}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(out); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
