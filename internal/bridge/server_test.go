package bridge

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"localai/internal/gguf"
)

func writeGGUFString(b *bytes.Buffer, s string) {
	_ = binary.Write(b, binary.LittleEndian, uint64(len(s)))
	b.WriteString(s)
}

func makeTinyServeGGUF(t *testing.T, arch string) string {
	t.Helper()
	type tensorSpec struct {
		name   string
		shape  []uint64
		values []float32
	}
	eye4 := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	ones4 := []float32{1, 1, 1, 1}
	tensors := []tensorSpec{
		{"token_embd.weight", []uint64{6, 4}, []float32{
			0.1, 0.2, 0.3, 0.4,
			0.4, 0.3, 0.2, 0.1,
			0.2, 0.1, 0.4, 0.3,
			0.3, 0.4, 0.1, 0.2,
			0.5, 0.1, 0.2, 0.3,
			0.2, 0.4, 0.3, 0.1,
		}},
		{"blk.0.attn_norm.weight", []uint64{4}, ones4},
		{"blk.0.attn_q.weight", []uint64{4, 4}, eye4},
		{"blk.0.attn_k.weight", []uint64{2, 4}, []float32{1, 0, 0, 0, 0, 0, 1, 0}},
		{"blk.0.attn_v.weight", []uint64{2, 4}, []float32{0, 1, 0, 0, 0, 0, 0, 1}},
		{"blk.0.attn_output.weight", []uint64{4, 4}, eye4},
		{"blk.0.ffn_norm.weight", []uint64{4}, ones4},
		{"blk.0.ffn_gate.weight", []uint64{4, 4}, eye4},
		{"blk.0.ffn_up.weight", []uint64{4, 4}, eye4},
		{"blk.0.ffn_down.weight", []uint64{4, 4}, eye4},
		{"output_norm.weight", []uint64{4}, ones4},
		{"output.weight", []uint64{6, 4}, []float32{
			1, 0, 0, 0,
			0, 1, 0, 0,
			0, 0, 1, 0,
			0, 0, 0, 1,
			2, 2, 2, 2,
			-1, -1, -1, -1,
		}},
	}
	var b bytes.Buffer
	b.WriteString("GGUF")
	_ = binary.Write(&b, binary.LittleEndian, uint32(3))
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(tensors)))
	meta := []struct {
		k   string
		typ uint32
		v   any
	}{
		{"general.alignment", 4, uint32(32)},
		{"general.architecture", 8, arch},
		{"llama.block_count", 4, uint32(1)},
		{"llama.attention.head_count", 4, uint32(2)},
		{"llama.attention.head_count_kv", 4, uint32(1)},
		{"llama.embedding_length", 4, uint32(4)},
		{"llama.feed_forward_length", 4, uint32(4)},
		{"llama.attention.layer_norm_rms_epsilon", 6, float32(1e-5)},
		{"llama.rope.dimension_count", 4, uint32(2)},
		{"tokenizer.ggml.tokens", 9, []string{"a", "b", "c", "d", "e", "<eos>"}},
		{"tokenizer.ggml.eos_token_id", 4, uint32(5)},
	}
	_ = binary.Write(&b, binary.LittleEndian, uint64(len(meta)))
	for _, m := range meta {
		writeGGUFString(&b, m.k)
		_ = binary.Write(&b, binary.LittleEndian, m.typ)
		switch v := m.v.(type) {
		case string:
			writeGGUFString(&b, v)
		case uint32:
			_ = binary.Write(&b, binary.LittleEndian, v)
		case float32:
			_ = binary.Write(&b, binary.LittleEndian, v)
		case []string:
			_ = binary.Write(&b, binary.LittleEndian, uint32(8))
			_ = binary.Write(&b, binary.LittleEndian, uint64(len(v)))
			for _, s := range v {
				writeGGUFString(&b, s)
			}
		}
	}
	var data bytes.Buffer
	offsets := make([]uint64, len(tensors))
	for i, ts := range tensors {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		offsets[i] = uint64(data.Len())
		for _, v := range ts.values {
			_ = binary.Write(&data, binary.LittleEndian, v)
		}
	}
	for i, ts := range tensors {
		writeGGUFString(&b, ts.name)
		_ = binary.Write(&b, binary.LittleEndian, uint32(len(ts.shape)))
		for j := len(ts.shape) - 1; j >= 0; j-- {
			_ = binary.Write(&b, binary.LittleEndian, ts.shape[j])
		}
		_ = binary.Write(&b, binary.LittleEndian, uint32(0))
		_ = binary.Write(&b, binary.LittleEndian, offsets[i])
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(data.Bytes())
	path := filepath.Join(t.TempDir(), "bridge.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestServeRejectsUnsupportedArchitectureBeforeRAMPreload(t *testing.T) {
	path := makeTinyServeGGUF(t, "unsupported_vision_arch")
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	// Closing the underlying OS file handle before Serve forces LoadIntoRAM to
	// fail with "GGUF file is closed" if called. Returning the architecture error
	// instead proves validation runs strictly before RAM preload.
	if err := g.Close(); err != nil {
		t.Fatal(err)
	}
	err = Serve(g, strings.NewReader(""), io.Discard, 16)
	if err == nil || !strings.Contains(err.Error(), "unsupported_vision_arch") {
		t.Fatalf("expected architecture rejection error before RAM preload, got %v", err)
	}
}

func TestServeBackToBackGenerateNeverRacesBusyAfterDone(t *testing.T) {
	path := makeTinyServeGGUF(t, "llama")
	g, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	clientInR, clientInW := io.Pipe()
	serverOutR, serverOutW := io.Pipe()
	serveErr := make(chan error, 1)
	go func() {
		defer serverOutW.Close()
		serveErr <- Serve(g, clientInR, serverOutW, 32)
	}()

	scanner := bufio.NewScanner(serverOutR)
	readEvent := func() response {
		t.Helper()
		if !scanner.Scan() {
			t.Fatalf("unexpected EOF waiting for bridge event (err=%v)", scanner.Err())
		}
		var resp response
		if err := json.Unmarshal(scanner.Bytes(), &resp); err != nil {
			t.Fatalf("unmarshal response: %v", err)
		}
		return resp
	}
	sendReq := func(req request) {
		t.Helper()
		raw, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := clientInW.Write(append(raw, '\n')); err != nil {
			t.Fatal(err)
		}
	}

	if ready := readEvent(); ready.Event != "ready" {
		t.Fatalf("expected ready event, got %+v", ready)
	}

	// Fire 25 back-to-back generations immediately upon receiving each "done".
	for i := 0; i < 25; i++ {
		id := "req"
		sendReq(request{
			ID:        id,
			Op:        "generate",
			PromptIDs: []int{0, 1, 2},
			MaxNew:    2,
		})
		for {
			ev := readEvent()
			if ev.Event == "error" {
				t.Fatalf("iteration %d unexpected bridge error: %s", i, ev.Error)
			}
			if ev.Event == "done" {
				break
			}
		}
	}

	sendReq(request{ID: "rst", Op: "reset"})
	if ev := readEvent(); ev.Event != "reset" {
		t.Fatalf("expected reset ack, got %+v", ev)
	}
	sendReq(request{ID: "cls", Op: "close"})
	if ev := readEvent(); ev.Event != "closed" {
		t.Fatalf("expected closed ack, got %+v", ev)
	}
	_ = clientInW.Close()
	if err := <-serveErr; err != nil {
		t.Fatalf("Serve returned error: %v", err)
	}
}
