package main

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"time"

	"localai/internal/gguf"
	"localai/internal/nativequant"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}

func embeddingTensor(g *gguf.File) (gguf.Tensor, error) {
	emb, ok := g.Tensors["token_embd.weight"]
	if !ok {
		return gguf.Tensor{}, fmt.Errorf("model does not contain required tensor token_embd.weight")
	}
	if len(emb.Shape) != 2 || emb.Shape[1] == 0 {
		return gguf.Tensor{}, fmt.Errorf("token_embd.weight must be a non-empty 2-D tensor")
	}
	return emb, nil
}

func run() error {
	if len(os.Args) < 3 {
		return fmt.Errorf("usage: nativebench model.gguf workers [tensor-name]")
	}
	workers, err := strconv.Atoi(os.Args[2])
	if err != nil || workers < 1 {
		return fmt.Errorf("workers must be a positive integer")
	}
	g, err := gguf.Open(os.Args[1])
	if err != nil {
		return err
	}
	defer g.Close()

	emb, err := embeddingTensor(g)
	if err != nil {
		return err
	}
	block, blockBytes, err := gguf.BlockLayout(emb.Type)
	if err != nil {
		return err
	}
	embRowBytes := emb.Shape[1] / block * blockBytes
	embRow := make([]byte, int(embRowBytes))
	if err = g.ReadAt(emb.Name, embRowBytes, embRow); err != nil {
		return err
	}
	x, err := gguf.Dequantize(embRow, emb.Type, int(emb.Shape[1]))
	if err != nil {
		return err
	}

	fmt.Printf("dll=%s capacity=%d groups=%d requested=%d\n", nativequant.NativeDLLVersion(), nativequant.NativeMaxThreads(), nativequant.NativeProcessorGroups(), workers)
	cases := []struct {
		name   string
		expert bool
	}{
		{"blk.0.attn_k.weight", false},
		{"blk.0.cca_val_proj1.weight", false},
		{"blk.0.cca_val_proj2.weight", false},
		{"blk.0.attn_q.weight", false},
		{"blk.0.attn_output.weight", false},
		{"blk.1.ffn_gate.weight", false},
		{"blk.0.ffn_gate.weight", false},
		{"blk.0.ffn_up.weight", false},
		{"blk.0.ffn_down.weight", false},
		{"blk.0.attn_qkv.weight", false},
		{"blk.1.zaya_router_mlp4.weight", false},
		{"blk.1.ffn_gate_up_exps.weight", true},
		{"blk.1.ffn_down_exps.weight", true},
		{"token_embd.weight", false}, // tied output head on models without output.weight
		{"output.weight", false},     // untied output head (Qwen3.5); benchmarked separately due to its size
	}
	for _, c := range cases {
		if len(os.Args) > 3 && os.Args[3] != c.name {
			continue
		}
		t, ok := g.Tensors[c.name]
		if !ok {
			continue
		}
		if (!c.expert && len(t.Shape) != 2) || (c.expert && len(t.Shape) != 3) {
			return fmt.Errorf("%s has unexpected rank %d", c.name, len(t.Shape))
		}
		rows, cols := int(t.Shape[0]), int(t.Shape[1])
		if c.expert {
			rows, cols = int(t.Shape[1]), int(t.Shape[2])
		}
		if rows < 1 || cols < 1 || len(x) == 0 {
			return fmt.Errorf("%s has invalid benchmark dimensions %dx%d", c.name, rows, cols)
		}
		block, blockBytes, err := gguf.BlockLayout(t.Type)
		if err != nil {
			return err
		}
		raw := make([]byte, int(uint64(rows)*uint64(cols)/block*blockBytes))
		if err = g.ReadAt(c.name, 0, raw); err != nil {
			return err
		}
		// The embedding row supplies a deterministic, non-zero activation
		// pattern. Repeat it for wider FFN-down inputs so every matrix shape
		// can be benchmarked without loading a second model-specific vector.
		input := make([]float32, cols)
		for i := range input {
			input[i] = x[i%len(x)]
		}
		run := func() error {
			_, used, callErr := nativequant.MatVec(raw, input, rows, cols, t.Type, workers)
			if callErr != nil || !used {
				return fmt.Errorf("%s native call failed used=%v err=%v", c.name, used, callErr)
			}
			return nil
		}

		large := c.name == "token_embd.weight" || c.name == "output.weight"
		warmups, reps, sampleCount := 5, 30, 7
		if len(raw) < 100000 {
			// Tiny router projections complete too quickly for a short timer batch.
			warmups, reps, sampleCount = 50, 1000, 5
		}
		if large {
			// The vocabulary/output matrix is hundreds of MiB. Measure one full
			// pass per sample to avoid turning the diagnostic into a long stress test.
			warmups, reps, sampleCount = 1, 1, 5
		}
		for i := 0; i < warmups; i++ {
			if err := run(); err != nil {
				return err
			}
		}
		samples := make([]float64, sampleCount)
		for i := range samples {
			start := time.Now()
			for j := 0; j < reps; j++ {
				if err := run(); err != nil {
					return err
				}
			}
			samples[i] = float64(time.Since(start).Nanoseconds()) / float64(reps)
		}
		sort.Float64s(samples)
		medianNS := samples[len(samples)/2]
		bandwidth := float64(len(raw)) / medianNS // bytes/ns is numerically equal to GB/s
		fmt.Printf("%s rows=%d cols=%d type=%d bytes=%d median_us=%.2f min_us=%.2f packed_GB_s=%.2f\n", c.name, rows, cols, t.Type, len(raw), medianNS/1e3, samples[0]/1e3, bandwidth)
	}
	attempted, succeeded, failed := nativequant.NativeAffinityStats()
	fmt.Printf("affinity_attempted=%d succeeded=%d failed=%d\n", attempted, succeeded, failed)
	matvecWorkers, matmulWorkers := nativequant.NativePoolWorkerCounts()
	fmt.Printf("pool_workers matvec=%d matmul=%d\n", matvecWorkers, matmulWorkers)
	return nil
}
