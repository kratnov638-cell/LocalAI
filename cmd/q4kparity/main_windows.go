//go:build windows && amd64

// q4kparity compares the isolated Q4_K row-pair candidate against the
// production v7 DLL without changing the engine's DLL loader or runtime.
package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"syscall"
	"unsafe"

	"localai/internal/gguf"
)

type q4DLL struct {
	name string
	dll  *syscall.DLL
	mat  *syscall.Proc
	abi  *syscall.Proc
}

func loadDLL(name, path string) (*q4DLL, error) {
	dll, err := syscall.LoadDLL(path)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", name, err)
	}
	mat, err := dll.FindProc("localai_q4k_matvec")
	if err != nil {
		_ = dll.Release()
		return nil, fmt.Errorf("%s missing localai_q4k_matvec: %w", name, err)
	}
	abi, err := dll.FindProc("localai_v7_abi_version")
	if err != nil {
		_ = dll.Release()
		return nil, fmt.Errorf("%s missing ABI marker: %w", name, err)
	}
	version, _, _ := abi.Call()
	if version != 7 {
		_ = dll.Release()
		return nil, fmt.Errorf("%s ABI version=%d, expected 7", name, version)
	}
	return &q4DLL{name: name, dll: dll, mat: mat, abi: abi}, nil
}

func (d *q4DLL) close() { _ = d.dll.Release() }

func (d *q4DLL) matvec(raw []byte, x, out []float32, rows, cols, workers int) {
	d.mat.Call(
		uintptr(unsafe.Pointer(&raw[0])), uintptr(unsafe.Pointer(&x[0])),
		uintptr(unsafe.Pointer(&out[0])), uintptr(rows), uintptr(cols), uintptr(workers),
	)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(x)
	runtime.KeepAlive(out)
}

func compareCase(label string, baseline, candidate *q4DLL, raw []byte, x []float32, rows, cols int, workers int) error {
	base := make([]float32, rows)
	cand := make([]float32, rows)
	baseline.matvec(raw, x, base, rows, cols, workers)
	candidate.matvec(raw, x, cand, rows, cols, workers)
	for i := range base {
		if math.Float32bits(base[i]) != math.Float32bits(cand[i]) {
			return fmt.Errorf("%s rows=%d cols=%d workers=%d first mismatch row=%d baseline=%08x candidate=%08x (%g vs %g)",
				label, rows, cols, workers, i, math.Float32bits(base[i]), math.Float32bits(cand[i]), base[i], cand[i])
		}
	}
	fmt.Printf("PASS %-34s rows=%-7d cols=%-6d workers=%d bitwise\n", label, rows, cols, workers)
	return nil
}

func activation(cols, seed, mode int) []float32 {
	x := make([]float32, cols)
	rng := rand.New(rand.NewSource(int64(seed)))
	for i := range x {
		switch mode {
		case 0: // all zeros: isolates minimum correction and signed-zero behavior.
			x[i] = 0
		case 1: // small signed values.
			x[i] = float32(rng.Intn(2001)-1000) * 1e-8
		case 2: // deterministic broad signed range.
			x[i] = float32(rng.Intn(20001)-10000) / 10000
		case 3: // mixed magnitudes and alternating signs.
			v := float32(rng.Intn(2001)-1000) / 1000
			if i%7 == 0 {
				v *= 1e-4
			} else if i%11 == 0 {
				v *= 1e2
			}
			if i&1 != 0 {
				v = -v
			}
			x[i] = v
		}
	}
	return x
}

func syntheticWeights(rows, cols int, seed int64) []byte {
	const bytesPerBlock = 144
	raw := make([]byte, rows*(cols/256)*bytesPerBlock)
	rng := rand.New(rand.NewSource(seed))
	for row := 0; row < rows; row++ {
		for block := 0; block < cols/256; block++ {
			p := row*(cols/256*bytesPerBlock) + block*bytesPerBlock
			// Finite non-zero half scales; arbitrary packed scale/minimum and nibble data.
			raw[p+0], raw[p+1] = 0x00, 0x3a // d = 0.75
			raw[p+2], raw[p+3] = 0x00, 0x38 // dmin = 0.5
			for i := 4; i < bytesPerBlock; i++ {
				raw[p+i] = byte(rng.Intn(256))
			}
		}
	}
	return raw
}

func runRealTensor(g *gguf.File, name string, baseline, candidate *q4DLL) error {
	t, ok := g.Tensors[name]
	if !ok {
		return fmt.Errorf("model missing tensor %s", name)
	}
	if t.Type != 12 || len(t.Shape) != 2 {
		return fmt.Errorf("%s expected 2-D Q4_K type=12, got type=%d shape=%v", name, t.Type, t.Shape)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	if rows < 1 || cols < 256 || cols%256 != 0 || rows%2 != 0 {
		return fmt.Errorf("%s unexpected dimensions rows=%d cols=%d (expected even rows and 256-aligned cols)", name, rows, cols)
	}
	rowBytes := cols / 256 * 144
	raw := make([]byte, rows*rowBytes)
	if err := g.ReadAt(name, 0, raw); err != nil {
		return fmt.Errorf("read %s: %w", name, err)
	}
	for mode := 0; mode <= 2; mode += 2 {
		x := activation(cols, 0x51a7+mode, mode)
		for _, workers := range []int{1, 4, 7, 8} {
			label := fmt.Sprintf("%s/act%d", filepath.Base(name), mode)
			if err := compareCase(label, baseline, candidate, raw, x, rows, cols, workers); err != nil {
				return err
			}
		}
	}
	fmt.Printf("REAL_TENSOR %s rows=%d cols=%d bytes=%d\n", name, rows, cols, len(raw))
	return nil
}

func runSynthetic(baseline, candidate *q4DLL) error {
	shapes := []struct{ rows, cols int }{
		{1, 256}, {2, 256}, {7, 256}, {8, 256}, {17, 1024},
		{64, 4096}, {127, 4096}, {256, 8192},
	}
	for si, shape := range shapes {
		raw := syntheticWeights(shape.rows, shape.cols, int64(9001+si))
		modes := []int{0, 1, 2, 3}
		for _, mode := range modes {
			x := activation(shape.cols, 0x7123+si*17+mode, mode)
			for _, workers := range []int{1, 4, 7, 8} {
				label := fmt.Sprintf("synthetic/s%d/act%d", si, mode)
				if err := compareCase(label, baseline, candidate, raw, x, shape.rows, shape.cols, workers); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func run() error {
	if len(os.Args) != 4 {
		return fmt.Errorf("usage: q4kparity model.gguf baseline_v7.dll candidate_q4_row2.dll")
	}
	baseline, err := loadDLL("baseline-v7", os.Args[2])
	if err != nil {
		return err
	}
	defer baseline.close()
	candidate, err := loadDLL("q4-row2-candidate", os.Args[3])
	if err != nil {
		return err
	}
	defer candidate.close()
	g, err := gguf.Open(os.Args[1])
	if err != nil {
		return err
	}
	defer g.Close()
	fmt.Printf("baseline=%s candidate=%s model=%s\n", filepath.Base(os.Args[2]), filepath.Base(os.Args[3]), g.Path)
	if err := runSynthetic(baseline, candidate); err != nil {
		return err
	}
	for _, name := range []string{"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"} {
		if err := runRealTensor(g, name, baseline, candidate); err != nil {
			return err
		}
	}
	fmt.Println("ALL_Q4K_PARITY_CASES_PASSED: bitwise identical")
	return nil
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "Q4K PARITY FAILED:", err)
		os.Exit(1)
	}
}
