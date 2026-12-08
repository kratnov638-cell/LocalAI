// Package bridge exposes one loaded model as a newline-delimited JSON service.
// It keeps the resident GGUF bytes, tokenizer, model weights and recurrent state alive
// across requests; stdout is reserved exclusively for protocol messages.
package bridge

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"localai/internal/gguf"
	"localai/internal/hwprofile"
	"localai/internal/model"
	"localai/internal/nativequant"
	"localai/internal/tokenizer"
)

type generator interface {
	Generate(context.Context, []int, *tokenizer.Tokenizer, func(string), float64, float64, float64, int, int) error
	LastPrefill() time.Duration
	LastGenerated() int
}

type request struct {
	ID                string  `json:"id"`
	Op                string  `json:"op"`
	Text              string  `json:"text"`
	PromptIDs         []int   `json:"prompt_ids"`
	AddBOS            *bool   `json:"add_bos"`
	MaxNew            int     `json:"max_new"`
	Temperature       float64 `json:"temperature"`
	TopP              float64 `json:"top_p"`
	RepetitionPenalty float64 `json:"repetition_penalty"`
	TopK              int     `json:"top_k"`
}

type response struct {
	ID              string `json:"id"`
	Event           string `json:"event"`
	Text            string `json:"text,omitempty"`
	TokenIDs        []int  `json:"token_ids,omitempty"`
	Count           int    `json:"count,omitempty"`
	PromptTokens    int    `json:"prompt_tokens,omitempty"`
	GeneratedTokens int    `json:"generated_tokens,omitempty"`
	PrefillMS       int64  `json:"prefill_ms,omitempty"`
	Error           string `json:"error,omitempty"`
	Cancelled       bool   `json:"cancelled,omitempty"`
}

// Serve runs the persistent JSONL protocol until EOF or a close request.
func Serve(g *gguf.File, in io.Reader, out io.Writer, maxSeq int) error {
	if maxSeq < 1 {
		return errors.New("bridge context must be positive")
	}
	// Validate tokenizer and model architecture/tensor descriptors before
	// reading multi-GiB GGUF weights into process RAM.
	tok, err := tokenizer.NewWithPath(g.Metadata, g.Path)
	if err != nil {
		return fmt.Errorf("load tokenizer: %w", err)
	}
	arch, _ := g.Metadata["general.architecture"].(string)
	var m generator
	switch strings.ToLower(arch) {
	case "qwen35", "qwen3.5":
		m, err = model.NewQwen35(g, maxSeq)
	case "zaya":
		m, err = model.NewZaya(g, maxSeq)
	default:
		m, err = model.NewDense(g, maxSeq)
	}
	if err != nil {
		return fmt.Errorf("load %s model: %w", arch, err)
	}
	profile := hwprofile.Current()
	if canLoad, reason := hwprofile.ModelRAMDecisionFor(profile.TotalRAM, profile.AvailableRAM, g.Size()); canLoad {
		fmt.Fprintf(os.Stderr, "[LocalAI memory] loading complete %.2f GiB GGUF into process RAM before inference...\n", float64(g.Size())/(1<<30))
		stats, err := g.LoadIntoRAM(func(done, total uint64) {
			fmt.Fprintf(os.Stderr, "[LocalAI memory] RAM load progress: %.1f%%\n", 100*float64(done)/float64(total))
		})
		if err != nil {
			return fmt.Errorf("load complete GGUF into RAM before inference: %w", err)
		} else {
			fmt.Fprintf(os.Stderr, "[LocalAI memory] complete GGUF resident in process RAM: %.2f GiB, pages=%d, elapsed=%.2fs; %s\n",
				float64(stats.Bytes)/(1<<30), stats.Pages, stats.Elapsed.Seconds(), reason)
		}
	} else {
		return fmt.Errorf("refusing to start inference without loading the complete model into RAM: %s (file=%.2f GiB)", reason, float64(g.Size())/(1<<30))
	}
	nativeErr := nativequant.Status()
	if nativeErr == nil {
		fmt.Fprintf(os.Stderr, "[LocalAI hardware] %s; native_quant=enabled\n", profile.String())
	} else {
		fmt.Fprintf(os.Stderr, "[LocalAI hardware] %s; native_quant=portable-fallback (%v)\n", profile.String(), nativeErr)
	}
	enc := json.NewEncoder(out)
	var writeMu sync.Mutex
	write := func(v response) error {
		writeMu.Lock()
		defer writeMu.Unlock()
		return enc.Encode(v)
	}
	if err := write(response{Event: "ready", Text: arch, Count: maxSeq}); err != nil {
		return err
	}
	scanner := bufio.NewScanner(in)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	var activeCancel context.CancelFunc
	activeID := ""
	activeDone := make(chan struct{})
	busy := false
	var nativePostInferenceOnce sync.Once
	for scanner.Scan() {
		if busy {
			select {
			case <-activeDone:
				busy, activeCancel, activeID = false, nil, ""
				activeDone = make(chan struct{})
			default:
			}
		}
		var req request
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
			if e := write(response{Event: "error", Error: "invalid JSON request: " + err.Error()}); e != nil {
				return e
			}
			continue
		}
		switch req.Op {
		case "info":
			if err := write(response{ID: req.ID, Event: "info", Text: arch, Count: maxSeq}); err != nil {
				return err
			}
		case "tokenize":
			ids, e := tok.Encode(req.Text, req.AddBOS)
			if e != nil {
				if err := write(response{ID: req.ID, Event: "error", Error: e.Error()}); err != nil {
					return err
				}
				continue
			}
			if err := write(response{ID: req.ID, Event: "tokenized", TokenIDs: ids, Text: tok.Decode(ids), Count: len(ids)}); err != nil {
				return err
			}
		case "reset":
			if busy {
				if err := write(response{ID: req.ID, Event: "error", Error: "model is busy; cancel or await the active request"}); err != nil {
					return err
				}
				continue
			}
			if r, ok := m.(interface{ Reset() }); ok {
				r.Reset()
			}
			if err := write(response{ID: req.ID, Event: "reset"}); err != nil {
				return err
			}
		case "cancel":
			if busy && (req.ID == "" || req.ID == activeID) {
				activeCancel()
				if err := write(response{ID: req.ID, Event: "cancelling"}); err != nil {
					return err
				}
			} else if err := write(response{ID: req.ID, Event: "error", Error: "no matching generation is active"}); err != nil {
				return err
			}
		case "generate":
			if busy {
				if err := write(response{ID: req.ID, Event: "error", Error: "model is busy; cancel or await the active request"}); err != nil {
					return err
				}
				continue
			}
			ids := append([]int(nil), req.PromptIDs...)
			if req.Text != "" {
				ids, err = tok.Encode(req.Text, req.AddBOS)
				if err != nil {
					if e := write(response{ID: req.ID, Event: "error", Error: err.Error()}); e != nil {
						return e
					}
					continue
				}
			}
			if len(ids) == 0 {
				ids = []int{tok.BOS}
			}
			if err := write(response{ID: req.ID, Event: "progress", PromptTokens: len(ids)}); err != nil {
				return err
			}
			if req.MaxNew < 0 {
				req.MaxNew = 0
			}
			temp, topP, repeat := req.Temperature, req.TopP, req.RepetitionPenalty
			if temp == 0 {
				temp = 0
			}
			if topP <= 0 || topP > 1 {
				topP = 1
			}
			if repeat <= 0 {
				repeat = 1
			}
			ctx, cancel := context.WithCancel(context.Background())
			activeCancel, activeID, busy = cancel, req.ID, true
			done := activeDone
			go func(id string, prompt []int, maxNew, topK int, temperature, topP, repetition float64, ctx context.Context, cancel context.CancelFunc) {
				doneClosed := false
				defer func() {
					if !doneClosed {
						close(done)
					}
				}()
				defer cancel()
				err := m.Generate(ctx, prompt, tok, func(piece string) {
					_ = write(response{ID: id, Event: "progress", GeneratedTokens: m.LastGenerated(), PrefillMS: m.LastPrefill().Milliseconds()})
					_ = write(response{ID: id, Event: "text", Text: piece})
				}, temperature, topP, repetition, topK, maxNew)
				generatedTokens := m.LastGenerated()
				prefillMS := m.LastPrefill().Milliseconds()
				cancelled := ctx.Err() != nil
				if prefillMS > 0 || generatedTokens > 0 {
					nativePostInferenceOnce.Do(func() {
						attempted, succeeded, failed := nativequant.NativeAffinityStats()
						fmt.Fprintf(os.Stderr, "[LocalAI native] dll=%s kernel=%s capacity=%d groups=%d affinity_attempted=%d succeeded=%d failed=%d\n",
							nativequant.NativeDLLVersion(), nativequant.NativeKernelBuild(), nativequant.NativeMaxThreads(), nativequant.NativeProcessorGroups(), attempted, succeeded, failed)
					})
				}
				if err != nil {
					_ = write(response{ID: id, Event: "error", Error: err.Error()})
				}
				// Mark done closed inside writeMu right before emitting "done" so an
				// immediate follow-up request after reading "done" never races busy=true.
				writeMu.Lock()
				doneClosed = true
				close(done)
				_ = enc.Encode(response{ID: id, Event: "done", PromptTokens: len(prompt), GeneratedTokens: generatedTokens, PrefillMS: prefillMS, Cancelled: cancelled})
				writeMu.Unlock()
			}(req.ID, ids, req.MaxNew, req.TopK, temp, topP, repeat, ctx, cancel)
		case "close":
			if busy {
				activeCancel()
				<-activeDone
			}
			_ = write(response{ID: req.ID, Event: "closed"})
			return nil
		default:
			if err := write(response{ID: req.ID, Event: "error", Error: "unsupported operation: " + req.Op}); err != nil {
				return err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}
	if busy {
		activeCancel()
		<-activeDone
	}
	return nil
}
