// Package bridge exposes one loaded model as a newline-delimited JSON service.
// It keeps the GGUF mmap, tokenizer, model weights and recurrent state alive
// across requests; stdout is reserved exclusively for protocol messages.
package bridge

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"time"

	"localai/internal/gguf"
	"localai/internal/model"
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
				defer close(done)
				defer cancel()
				err := m.Generate(ctx, prompt, tok, func(piece string) {
					_ = write(response{ID: id, Event: "progress", GeneratedTokens: m.LastGenerated(), PrefillMS: m.LastPrefill().Milliseconds()})
					_ = write(response{ID: id, Event: "text", Text: piece})
				}, temperature, topP, repetition, topK, maxNew)
				if err != nil {
					_ = write(response{ID: id, Event: "error", Error: err.Error()})
				}
				_ = write(response{ID: id, Event: "done", PromptTokens: len(prompt), GeneratedTokens: m.LastGenerated(), PrefillMS: m.LastPrefill().Milliseconds(), Cancelled: ctx.Err() != nil})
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
