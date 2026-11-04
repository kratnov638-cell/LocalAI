// Package gguf implements the project-owned GGUF v2/v3 reader.
// Tensor payloads are read lazily; opening a multi-gigabyte model does not
// allocate a second copy of its weights.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"sort"
	"strconv"
	"sync"

	"localai/internal/nativequant"
)

const (
	uint8Type = iota
	int8Type
	uint16Type
	int16Type
	uint32Type
	int32Type
	float32Type
	boolType
	stringType
	arrayType
	uint64Type
	int64Type
	float64Type
)

type Tensor struct {
	Name   string
	Shape  []uint64 // GGUF dimensions are exposed in runtime order.
	Type   uint32
	Offset uint64 // Absolute file offset.
	Bytes  uint64
}

type File struct {
	Path        string
	Version     uint32
	Metadata    map[string]any
	Tensors     map[string]Tensor
	Order       []string
	Alignment   uint64
	file        *os.File
	size        int64
	packedMu    sync.Mutex
	packed      map[string][]byte
	packedBytes uint64
	packedLimit uint64
}

func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	cacheGB := uint64(8)
	if value := os.Getenv("LOCALAI_PACKED_CACHE_GB"); value != "" {
		if parsed, parseErr := strconv.ParseUint(value, 10, 8); parseErr == nil {
			cacheGB = parsed
		}
	}
	g := &File{Path: path, file: f, size: st.Size(), Metadata: map[string]any{}, Tensors: map[string]Tensor{}, Alignment: 32, packed: map[string][]byte{}, packedLimit: cacheGB * (1 << 30)}
	if err := g.parse(); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return g, nil
}

func (g *File) Close() error {
	if g.file == nil {
		return nil
	}
	err := g.file.Close()
	g.file = nil
	g.packedMu.Lock()
	g.packed = nil
	g.packedBytes = 0
	g.packedMu.Unlock()
	return err
}

type reader struct {
	f    *os.File
	pos  int64
	size int64
}

func (r *reader) read(n uint64) ([]byte, error) {
	if n > uint64(r.size-r.pos) || n > uint64(math.MaxInt) {
		return nil, fmt.Errorf("truncated GGUF at byte %d", r.pos)
	}
	b := make([]byte, int(n))
	got, err := r.f.ReadAt(b, r.pos)
	r.pos += int64(got)
	if err != nil && err != io.EOF {
		return nil, err
	}
	if got != len(b) {
		return nil, fmt.Errorf("truncated GGUF at byte %d", r.pos)
	}
	return b, nil
}
func (r *reader) u32() (uint32, error) {
	b, e := r.read(4)
	if e != nil {
		return 0, e
	}
	return binary.LittleEndian.Uint32(b), nil
}
func (r *reader) u64() (uint64, error) {
	b, e := r.read(8)
	if e != nil {
		return 0, e
	}
	return binary.LittleEndian.Uint64(b), nil
}
func (r *reader) str() (string, error) {
	n, e := r.u64()
	if e != nil {
		return "", e
	}
	if n > uint64(r.size) {
		return "", errors.New("invalid GGUF string length")
	}
	b, e := r.read(n)
	return string(b), e
}
func (r *reader) value(t uint32) (any, error) {
	switch t {
	case stringType:
		return r.str()
	case arrayType:
		et, e := r.u32()
		if e != nil {
			return nil, e
		}
		n, e := r.u64()
		if e != nil {
			return nil, e
		}
		if n > 100_000_000 {
			return nil, errors.New("unreasonable GGUF array length")
		}
		a := make([]any, int(n))
		for i := range a {
			a[i], e = r.value(et)
			if e != nil {
				return nil, e
			}
		}
		return a, nil
	case uint8Type, int8Type:
		b, e := r.read(1)
		if e != nil {
			return nil, e
		}
		if t == uint8Type {
			return uint8(b[0]), nil
		}
		return int8(b[0]), nil
	case uint16Type, int16Type:
		b, e := r.read(2)
		if e != nil {
			return nil, e
		}
		v := binary.LittleEndian.Uint16(b)
		if t == uint16Type {
			return v, nil
		}
		return int16(v), nil
	case uint32Type, int32Type, float32Type:
		b, e := r.read(4)
		if e != nil {
			return nil, e
		}
		v := binary.LittleEndian.Uint32(b)
		if t == uint32Type {
			return v, nil
		}
		if t == int32Type {
			return int32(v), nil
		}
		return math.Float32frombits(v), nil
	case boolType:
		b, e := r.read(1)
		if e != nil {
			return nil, e
		}
		if b[0] > 1 {
			return nil, errors.New("invalid GGUF boolean")
		}
		return b[0] == 1, nil
	case uint64Type, int64Type, float64Type:
		b, e := r.read(8)
		if e != nil {
			return nil, e
		}
		v := binary.LittleEndian.Uint64(b)
		if t == uint64Type {
			return v, nil
		}
		if t == int64Type {
			return int64(v), nil
		}
		return math.Float64frombits(v), nil
	default:
		return nil, fmt.Errorf("unsupported GGUF metadata value type %d", t)
	}
}

func (g *File) parse() error {
	r := &reader{f: g.file, size: g.size}
	magic, e := r.read(4)
	if e != nil {
		return e
	}
	if string(magic) != "GGUF" {
		return errors.New("not a GGUF file")
	}
	g.Version, e = r.u32()
	if e != nil {
		return e
	}
	if g.Version != 2 && g.Version != 3 {
		return fmt.Errorf("unsupported GGUF version %d (expected 2 or 3)", g.Version)
	}
	nt, e := r.u64()
	if e != nil {
		return e
	}
	nk, e := r.u64()
	if e != nil {
		return e
	}
	if nt > 10_000_000 || nk > 1_000_000 {
		return errors.New("invalid GGUF counts")
	}
	for i := uint64(0); i < nk; i++ {
		k, er := r.str()
		if er != nil {
			return er
		}
		typ, er := r.u32()
		if er != nil {
			return er
		}
		v, er := r.value(typ)
		if er != nil {
			return fmt.Errorf("metadata %q: %w", k, er)
		}
		g.Metadata[k] = v
	}
	if v, ok := g.Metadata["general.alignment"]; ok {
		switch n := v.(type) {
		case uint32:
			g.Alignment = uint64(n)
		case uint64:
			g.Alignment = n
		}
	}
	if g.Alignment == 0 || g.Alignment > 4096 {
		g.Alignment = 32
	}
	infos := make([]Tensor, 0, int(nt))
	seen := map[string]bool{}
	for i := uint64(0); i < nt; i++ {
		name, er := r.str()
		if er != nil {
			return er
		}
		nd, er := r.u32()
		if er != nil {
			return er
		}
		if nd < 1 || nd > 8 {
			return fmt.Errorf("tensor %s: invalid dimension count %d", name, nd)
		}
		dims := make([]uint64, nd)
		for j := range dims {
			dims[j], er = r.u64()
			if er != nil {
				return er
			}
			if dims[j] == 0 {
				return fmt.Errorf("tensor %s: zero dimension", name)
			}
		}
		typ, er := r.u32()
		if er != nil {
			return er
		}
		off, er := r.u64()
		if er != nil {
			return er
		}
		if seen[name] {
			return fmt.Errorf("duplicate tensor %q", name)
		}
		seen[name] = true
		for l, h := 0, len(dims)-1; l < h; l, h = l+1, h-1 {
			dims[l], dims[h] = dims[h], dims[l]
		}
		if off%g.Alignment != 0 {
			return fmt.Errorf("tensor %s: unaligned data offset %d", name, off)
		}
		infos = append(infos, Tensor{Name: name, Shape: dims, Type: typ, Offset: off})
	}
	dataStart := (uint64(r.pos) + g.Alignment - 1) / g.Alignment * g.Alignment
	for _, t := range infos {
		t.Offset += dataStart
		n, known, er := tensorBytes(t)
		if er != nil {
			return fmt.Errorf("tensor %s: %w", t.Name, er)
		}
		if known {
			if t.Offset+n > uint64(g.size) {
				return fmt.Errorf("tensor %s extends past end of file", t.Name)
			}
			t.Bytes = n
		}
		g.Tensors[t.Name] = t
		g.Order = append(g.Order, t.Name)
	}
	// Detect overlap for every tensor whose storage layout is known.
	type span struct {
		a, b uint64
		name string
	}
	spans := []span{}
	for _, t := range g.Tensors {
		if t.Bytes > 0 {
			spans = append(spans, span{t.Offset, t.Offset + t.Bytes, t.Name})
		}
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].a < spans[j].a })
	for i := 1; i < len(spans); i++ {
		if spans[i].a < spans[i-1].b {
			return fmt.Errorf("tensor ranges overlap: %q and %q", spans[i-1].name, spans[i].name)
		}
	}
	return nil
}

// blockLayout returns the number of elements and bytes per GGML block.
func blockLayout(t uint32) (uint64, uint64, error) {
	switch t {
	case 0:
		return 1, 4, nil
	case 1:
		return 1, 2, nil
	case 2:
		return 32, 18, nil
	case 3:
		return 32, 20, nil
	case 6:
		return 32, 22, nil
	case 7:
		return 32, 24, nil
	case 8:
		return 32, 34, nil
	case 12:
		return 256, 144, nil
	case 13:
		return 256, 176, nil
	case 14:
		return 256, 210, nil
	default:
		return 0, 0, fmt.Errorf("unsupported GGML tensor type %d", t)
	}
}

// BlockLayout exposes the encoded block dimensions to model/runtime packages.
func BlockLayout(t uint32) (elementsPerBlock, bytesPerBlock uint64, err error) {
	return blockLayout(t)
}
func tensorBytes(t Tensor) (uint64, bool, error) {
	b, s, e := blockLayout(t.Type)
	if e != nil {
		return 0, false, nil
	}
	n := uint64(1)
	for _, d := range t.Shape {
		if d > math.MaxUint64/n {
			return 0, false, errors.New("tensor size overflow")
		}
		n *= d
	}
	if n%b != 0 {
		return 0, false, fmt.Errorf("%d elements are not divisible by block size %d", n, b)
	}
	return n / b * s, true, nil
}

func (g *File) ReadTensor(name string) ([]byte, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if t.Bytes == 0 {
		return nil, fmt.Errorf("tensor %q has unsupported GGML type %d", name, t.Type)
	}
	if t.Bytes > uint64(math.MaxInt) {
		return nil, errors.New("tensor too large for a single allocation")
	}
	b := make([]byte, int(t.Bytes))
	n, e := g.file.ReadAt(b, int64(t.Offset))
	if e != nil && e != io.EOF {
		return nil, e
	}
	if n != len(b) {
		return nil, io.ErrUnexpectedEOF
	}
	return b, nil
}

// TensorData returns a reusable packed tensor buffer when it fits the remaining
// LOCALAI_PACKED_CACHE_GB budget (8 GiB by default). Oversized/uncacheable
// tensors return a nil slice so callers can use bounded row chunks instead.
func (g *File) TensorData(name string) ([]byte, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if t.Bytes == 0 || t.Bytes > uint64(math.MaxInt) {
		return nil, fmt.Errorf("tensor %q has unsupported size/type", name)
	}
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if raw, ok := g.packed[name]; ok {
		return raw, nil
	}
	if t.Bytes > g.packedLimit-g.packedBytes {
		return nil, nil
	}
	raw, err := g.ReadTensor(name)
	if err != nil {
		return nil, err
	}
	g.packed[name] = raw
	g.packedBytes += t.Bytes
	return raw, nil
}
func (g *File) ReadAt(name string, offset uint64, dst []byte) error {
	t, ok := g.Tensors[name]
	if !ok {
		return fmt.Errorf("unknown tensor %q", name)
	}
	if t.Bytes == 0 || offset > t.Bytes || uint64(len(dst)) > t.Bytes-offset {
		return errors.New("tensor read out of bounds")
	}
	n, e := g.file.ReadAt(dst, int64(t.Offset+offset))
	if e != nil && e != io.EOF {
		return e
	}
	if n != len(dst) {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// MatVec computes W*x for a GGUF matrix stored as [out,in]. It keeps packed
// weights on disk, dispatches supported quant formats to the existing native
// AVX2 DLL in bounded row chunks, and retains the scalar Go fallback.
func (g *File) MatVec(name string, x []float32, workers int) ([]float32, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("%s: MatVec requires a 2-D tensor", name)
	}
	rows, cols := t.Shape[0], t.Shape[1]
	if uint64(len(x)) != cols {
		return nil, fmt.Errorf("%s: expected vector length %d, got %d", name, cols, len(x))
	}
	block, bpb, err := blockLayout(t.Type)
	if err != nil {
		return nil, err
	}
	if cols%block != 0 {
		return nil, fmt.Errorf("%s: row length is not quantization-block aligned", name)
	}
	rowBytes := cols / block * bpb
	// Reuse the project's existing MSVC AVX2/FMA kernels when their DLL is
	// available. Read bounded row chunks so even a very large output head does
	// not need to be copied into a second full-size allocation.
	if t.Type == 2 || t.Type == 8 || t.Type == 12 || t.Type == 13 || t.Type == 14 {
		if workers < 1 {
			// Match the Python engine's measured per-format decode policy. The
			// native DLL uses shared worker scheduling; passing a different worker
			// count can change both throughput and numerical behavior.
			switch {
			case rows >= 65536 && t.Type != 8:
				workers = 8
			case t.Type == 12 && rows >= 4096:
				workers = 8
			case t.Type == 14 && rows >= 4096:
				workers = 7
			case t.Type == 8 || t.Type == 12 || t.Type == 13 || t.Type == 14:
				workers = 6
			default:
				workers = 4
			}
		}
		// The Python reference passes a zero-copy mmap view to the native kernel.
		// Do the same here: one DLL call per complete matrix, not 2k-row chunks.
		// This avoids repeated worker-pool setup and preserves the same AVX2 path.
		if raw, err := g.TensorData(name); err != nil {
			return nil, err
		} else if len(raw) > 0 {
			if result, ok, err := nativequant.MatVec(raw, x, int(rows), int(cols), t.Type, workers); err != nil {
				return nil, err
			} else if ok {
				return result, nil
			}
		}
		const nativeChunkRows = uint64(2048)
		nativeOut := make([]float32, int(rows))
		usedNative := true
		for first := uint64(0); first < rows; first += nativeChunkRows {
			count := nativeChunkRows
			if first+count > rows {
				count = rows - first
			}
			raw := make([]byte, int(count*rowBytes))
			if err := g.ReadAt(name, first*rowBytes, raw); err != nil {
				return nil, err
			}
			part, ok, err := nativequant.MatVec(raw, x, int(count), int(cols), t.Type, workers)
			if err != nil {
				return nil, err
			}
			if !ok {
				usedNative = false
				break
			}
			copy(nativeOut[int(first):int(first+count)], part)
		}
		if usedNative {
			return nativeOut, nil
		}
	}
	if workers < 1 {
		workers = runtime.GOMAXPROCS(0)
	}
	if workers > int(rows) {
		workers = int(rows)
	}
	if workers < 1 {
		workers = 1
	}
	out := make([]float32, int(rows))
	const rowsPerTask = uint64(16)
	tasks := make(chan uint64, workers*2)
	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for first := range tasks {
				count := rowsPerTask
				if first+count > rows {
					count = rows - first
				}
				raw := make([]byte, int(count*rowBytes))
				if e := g.ReadAt(name, first*rowBytes, raw); e != nil {
					errOnce.Do(func() { firstErr = e })
					continue
				}
				weights, e := Dequantize(raw, t.Type, int(count*cols))
				if e != nil {
					errOnce.Do(func() { firstErr = e })
					continue
				}
				for r := uint64(0); r < count; r++ {
					var sum float32
					base := int(r * cols)
					for c, v := range x {
						sum += weights[base+c] * v
					}
					out[int(first+r)] = sum
				}
			}
		}()
	}
	for first := uint64(0); first < rows; first += rowsPerTask {
		tasks <- first
	}
	close(tasks)
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}

// MatMul computes W*X where W is a GGUF [out,in] matrix and X is a row-major
// [tokens,in] matrix. The result is row-major [tokens,out]. Packed quantized
// weights are read in bounded row chunks and dispatched to the existing native
// AVX2/FMA DLL; unsupported formats use the scalar Go fallback.
func (g *File) MatMul(name string, vectors [][]float32, workers int) ([][]float32, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 || len(vectors) == 0 {
		return nil, fmt.Errorf("%s: MatMul requires a 2-D tensor and at least one vector", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	flat := make([]float32, len(vectors)*cols)
	for i, v := range vectors {
		if len(v) != cols {
			return nil, fmt.Errorf("%s: vector %d has width %d, expected %d", name, i, len(v), cols)
		}
		copy(flat[i*cols:], v)
	}
	block, bpb, err := blockLayout(t.Type)
	if err != nil {
		return nil, err
	}
	if uint64(cols)%block != 0 {
		return nil, fmt.Errorf("%s: row length is not quantization-block aligned", name)
	}
	rowBytes := cols / int(block) * int(bpb)
	out := make([][]float32, len(vectors))
	for i := range out {
		out[i] = make([]float32, rows)
	}
	if workers < 1 {
		switch {
		case rows >= 65536 && t.Type != 8:
			workers = 8
		case t.Type == 12 && rows >= 4096:
			workers = 8
		case t.Type == 14 && rows >= 4096:
			workers = 7
		case t.Type == 8 || t.Type == 12 || t.Type == 13 || t.Type == 14:
			workers = 6
		default:
			workers = 4
		}
	}
	if raw, err := g.TensorData(name); err != nil {
		return nil, err
	} else if len(raw) > 0 {
		if part, used, err := nativequant.MatMul(raw, flat, rows, cols, len(vectors), t.Type, workers); err != nil {
			return nil, err
		} else if used {
			for token := range out {
				copy(out[token], part[token*rows:(token+1)*rows])
			}
			return out, nil
		}
	}
	const chunkRows = 1024
	for first := 0; first < rows; first += chunkRows {
		count := min(chunkRows, rows-first)
		raw := make([]byte, count*rowBytes)
		if err := g.ReadAt(name, uint64(first*rowBytes), raw); err != nil {
			return nil, err
		}
		part, used, err := nativequant.MatMul(raw, flat, count, cols, len(vectors), t.Type, workers)
		if err != nil {
			return nil, err
		}
		if used {
			for token := range out {
				copy(out[token][first:first+count], part[token*count:(token+1)*count])
			}
			continue
		}
		weights, err := Dequantize(raw, t.Type, count*cols)
		if err != nil {
			return nil, err
		}
		for token, vector := range vectors {
			for r := 0; r < count; r++ {
				var sum float32
				base := r * cols
				for c, value := range vector {
					sum += weights[base+c] * value
				}
				out[token][first+r] = sum
			}
		}
	}
	return out, nil
}
