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
	"sort"
	"strconv"
	"sync"

	"localai/internal/hwprofile"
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

type matMulRowTask struct {
	row     int
	local   int
	weights []float32
	done    *sync.WaitGroup
}

type File struct {
	Path         string
	Version      uint32
	Metadata     map[string]any
	Tensors      map[string]Tensor
	Order        []string
	Alignment    uint64
	file         *os.File
	size         int64
	resident     []byte
	mapped       []byte
	unmap        func() error
	mapAttempted bool
	packedMu     sync.Mutex
	packed       map[string][]byte
	packedBytes  uint64
	packedLimit  uint64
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
	cacheBytes := hwprofile.RecommendedPackedCacheBytes()
	if value := os.Getenv("LOCALAI_PACKED_CACHE_GB"); value != "" {
		if parsed, parseErr := strconv.ParseUint(value, 10, 8); parseErr == nil {
			cacheBytes = parsed * (1 << 30)
		}
	}
	g := &File{Path: path, file: f, size: st.Size(), Metadata: map[string]any{}, Tensors: map[string]Tensor{}, Alignment: 32, packed: map[string][]byte{}, packedLimit: cacheBytes}
	if err := g.parse(); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return g, nil
}

// Close releases the file, resident model buffer and mmap. The caller must
// first stop all inference and finish every operation using data returned by
// ReadTensor or TensorData; zero-copy views are bounded by the owning File.
func (g *File) Close() error {
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.file == nil && g.unmap == nil && g.resident == nil && len(g.packed) == 0 {
		return nil
	}
	var unmapErr error
	if g.unmap != nil {
		unmapErr = g.unmap()
		// Never expose a mapping after a close attempt, even if Windows reports
		// an unmap/handle error. Keep the idempotent cleanup closure for retry.
		g.mapped = nil
		if unmapErr == nil {
			g.unmap = nil
		}
	}
	g.resident = nil
	g.packed = nil
	g.packedBytes = 0
	var closeErr error
	if g.file != nil {
		closeErr = g.file.Close()
		// os.File.Close invalidates its descriptor even when the underlying
		// CloseHandle reports an error; retrying Close on the same *os.File is
		// not valid. Keep only the mmap cleanup closure retryable.
		g.file = nil
	}
	if unmapErr != nil && closeErr != nil {
		return errors.Join(unmapErr, closeErr)
	}
	if unmapErr != nil {
		return unmapErr
	}
	return closeErr
}

type reader struct {
	f         *os.File
	pos       int64
	size      int64
	allocated uint64
}

const maxGGUFMetadataAllocation = uint64(128 << 20)

func (r *reader) reserve(n uint64) error {
	if n > maxGGUFMetadataAllocation-r.allocated {
		return errors.New("GGUF metadata allocation budget exceeded")
	}
	r.allocated += n
	return nil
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
	if n > math.MaxUint64-16 {
		return "", errors.New("GGUF string allocation overflows")
	}
	if e = r.reserve(n + 16); e != nil {
		return "", e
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
		// GGUF metadata arrays contain scalar values; nested arrays are not
		// part of the format. Reject them before recursive parsing so hostile
		// metadata cannot exhaust the goroutine stack with deep nesting.
		if et == arrayType {
			return nil, errors.New("nested GGUF metadata arrays are unsupported")
		}
		n, e := r.u64()
		if e != nil {
			return nil, e
		}
		if n > 100_000_000 {
			return nil, errors.New("unreasonable GGUF array length")
		}
		if n > 1_000_000 {
			return nil, errors.New("GGUF metadata array exceeds element limit")
		}
		minElementBytes := uint64(0)
		switch et {
		case uint8Type, int8Type, boolType:
			minElementBytes = 1
		case uint16Type, int16Type:
			minElementBytes = 2
		case uint32Type, int32Type, float32Type:
			minElementBytes = 4
		case uint64Type, int64Type, float64Type:
			minElementBytes = 8
		case stringType:
			minElementBytes = 8 // string length prefix
		default:
			return nil, fmt.Errorf("unsupported GGUF array element type %d", et)
		}
		remaining := uint64(r.size - r.pos)
		if n > remaining/minElementBytes {
			return nil, errors.New("GGUF metadata array exceeds remaining file data")
		}
		if n > math.MaxUint64/16 {
			return nil, errors.New("GGUF metadata array allocation overflows")
		}
		if e = r.reserve(n * 16); e != nil {
			return nil, e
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
	if nt > 100_000 || nk > 1_000_000 {
		return errors.New("invalid GGUF counts")
	}
	if nt > math.MaxUint64/128 || nk > math.MaxUint64/64 {
		return errors.New("GGUF metadata count allocation overflows")
	}
	if e = r.reserve(nt * 128); e != nil {
		return fmt.Errorf("GGUF tensor table: %w", e)
	}
	if e = r.reserve(nk * 64); e != nil {
		return fmt.Errorf("GGUF metadata table: %w", e)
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
	position := uint64(r.pos)
	if position > math.MaxUint64-(g.Alignment-1) {
		return errors.New("GGUF tensor data alignment overflows")
	}
	dataStart := (position + g.Alignment - 1) / g.Alignment * g.Alignment
	if dataStart > uint64(g.size) {
		return errors.New("GGUF tensor data starts past end of file")
	}
	for _, t := range infos {
		if t.Offset > math.MaxUint64-dataStart {
			return fmt.Errorf("tensor %s: data offset overflows", t.Name)
		}
		t.Offset += dataStart
		if t.Offset > uint64(g.size) {
			return fmt.Errorf("tensor %s starts past end of file", t.Name)
		}
		n, known, er := tensorBytes(t)
		if er != nil {
			return fmt.Errorf("tensor %s: %w", t.Name, er)
		}
		if known {
			if n > uint64(g.size)-t.Offset {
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
	blocks := n / b
	if blocks > math.MaxUint64/s {
		return 0, false, errors.New("tensor byte size overflow")
	}
	return blocks * s, true, nil
}

func (g *File) tensorView(t Tensor) ([]byte, bool, bool) {
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.resident != nil {
		if t.Offset > uint64(len(g.resident)) || t.Bytes > uint64(len(g.resident))-t.Offset || t.Offset > uint64(math.MaxInt) || t.Bytes > uint64(math.MaxInt) {
			return nil, true, false
		}
		start := int(t.Offset)
		return g.resident[start : start+int(t.Bytes)], true, true
	}
	if g.file == nil {
		return nil, false, false
	}
	if !g.mapAttempted {
		g.mapAttempted = true
		if mapped, unmap, mapErr := mapFile(g.file, g.size); mapErr == nil {
			g.mapped, g.unmap = mapped, unmap
		}
	}
	if g.mapped == nil {
		return nil, false, false
	}
	if t.Offset > uint64(math.MaxInt) || t.Bytes > uint64(math.MaxInt) || t.Offset > math.MaxUint64-t.Bytes {
		return nil, false, false
	}
	endOffset := t.Offset + t.Bytes
	if endOffset > uint64(len(g.mapped)) {
		return nil, false, false
	}
	start, end := int(t.Offset), int(endOffset)
	if start < 0 || end < start || end > len(g.mapped) {
		return nil, false, false
	}
	return g.mapped[start:end], false, true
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
	if view, resident, ok := g.tensorView(t); ok {
		return view, nil
	} else if resident {
		return nil, fmt.Errorf("tensor %q is outside the resident GGUF buffer", name)
	}
	b := make([]byte, int(t.Bytes))
	if t.Offset > math.MaxInt64 {
		return nil, errors.New("tensor offset exceeds file API range")
	}
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.file == nil {
		return nil, errors.New("GGUF file is closed")
	}
	n, e := g.file.ReadAt(b, int64(t.Offset))
	if e != nil && e != io.EOF {
		return nil, e
	}
	if n != len(b) {
		return nil, io.ErrUnexpectedEOF
	}
	return b, nil
}

// TensorData returns a zero-copy read-only view into the resident GGUF buffer
// after LoadIntoRAM. Before that call it can use a read-only mmap and then the
// bounded packed-copy cache as compatibility fallbacks. The view remains valid
// only until File.Close.
func (g *File) TensorData(name string) ([]byte, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if t.Bytes == 0 || t.Bytes > uint64(math.MaxInt) {
		return nil, fmt.Errorf("tensor %q has unsupported size/type", name)
	}
	if view, resident, ok := g.tensorView(t); ok {
		return view, nil
	} else if resident {
		return nil, fmt.Errorf("tensor %q is outside the resident GGUF buffer", name)
	}
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.file == nil {
		return nil, errors.New("GGUF file is closed")
	}
	if raw, ok := g.packed[name]; ok {
		return raw, nil
	}
	if g.packedBytes >= g.packedLimit || t.Bytes > g.packedLimit-g.packedBytes {
		return nil, nil
	}
	// tensorView has already attempted mmap and failed. Do not call
	// ReadTensor here: it calls tensorView again and would recursively lock
	// packedMu on platforms/files where mapping is unavailable.
	if t.Offset > math.MaxInt64 {
		return nil, errors.New("tensor offset exceeds file API range")
	}
	raw := make([]byte, int(t.Bytes))
	n, err := g.file.ReadAt(raw, int64(t.Offset))
	if err != nil && err != io.EOF {
		return nil, err
	}
	if n != len(raw) {
		return nil, io.ErrUnexpectedEOF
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
	if t.Offset > math.MaxInt64 || offset > uint64(math.MaxInt64)-t.Offset {
		return errors.New("tensor absolute read offset overflows")
	}
	g.packedMu.Lock()
	defer g.packedMu.Unlock()
	if g.resident != nil {
		start := t.Offset + offset
		if start > uint64(len(g.resident)) || uint64(len(dst)) > uint64(len(g.resident))-start {
			return errors.New("tensor read exceeds resident GGUF buffer")
		}
		copy(dst, g.resident[int(start):int(start)+len(dst)])
		return nil
	}
	if g.file == nil {
		return errors.New("GGUF file is closed")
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

// defaultNativeWorkers is the measured policy for small matrices and <=8-thread
// machines. Large matrices on larger hosts are scaled separately below.
func defaultNativeWorkers(rows uint64, typ uint32) int {
	switch {
	case rows >= 65536 && typ == 14: // Keep Q6_K output heads at six on <=8-thread CPUs.
		return 6
	case rows >= 65536 && typ != 8:
		return 8
	case typ == 12 && rows >= 4096:
		return 8
	case typ == 14 && rows >= 4096:
		return 7
	case typ == 8 || typ == 12 || typ == 13 || typ == 14:
		return 6
	default:
		return 4
	}
}

// selectNativeWorkers keeps measured policies for <=8 logical CPUs while
// scaling to the process-visible capacity on larger hosts. Explicit requests
// remain explicit and are always bounded by the available capacity.
func selectNativeWorkers(rows uint64, typ uint32, requested, capacity int) int {
	if capacity < 1 {
		capacity = 1
	}
	workers := requested
	if workers < 1 {
		workers = defaultNativeWorkers(rows, typ)
		// On <=8-thread desktop CPUs, the measured Q4_K/Q5_K mid-sized
		// projection sweet spot is seven workers. Keep the eight-worker policy
		// for larger hosts and vocabulary-sized matrices, where extra parallelism
		// is useful.
		if capacity <= 8 && (typ == 12 || typ == 13) && rows >= 4096 && rows < 65536 {
			workers = 7
		}
		// Only very large row counts amortize the scheduling cost of a server-sized
		// worker pool. Small FFN/router projections keep the measured 6-8 worker
		// policy even when the host exposes dozens of logical CPUs.
		if capacity > 8 && rows >= 65536 {
			workers = capacity
		}
	}
	if workers > capacity {
		workers = capacity
	}
	if workers < 1 {
		return 1
	}
	return workers
}

// nativeDLLUsesScalableWorkerPolicy identifies DLL generations that expose
// the worker-capacity/topology contract used by selectNativeWorkers.
func nativeDLLUsesScalableWorkerPolicy(version string) bool {
	return version == "v6" || version == "v7"
}

// NativeBatchWorkers selects a conservative worker count for batched MatVec.
// It deliberately reuses the measured per-matrix policy instead of blindly
// fanning every prefill projection out to all 64/80+ logical CPUs. Large output
// matrices may use the full topology; smaller projections stay at their tuned
// default unless LOCALAI_CPU_THREADS explicitly overrides it.
func NativeBatchWorkers(rows uint64, typ uint32, requested int) int {
	capacity := min(nativequant.NativeMaxThreads(), hwprofile.WorkerLimit())
	if capacity < 1 {
		capacity = 1
	}
	if requested < 1 {
		if _, set := hwprofile.CPUThreadsOverride(); set {
			requested = nativequant.NativeWorkers(0)
		}
	}
	// MatVecManyInto applies the final DLL/CPU clamp itself. Avoid calling
	// NativeWorkers here as that would repeat the topology probe for every
	// projection in a long prefill.
	return selectNativeWorkers(rows, typ, requested, capacity)
}

func checkedIntProduct(a, b int) (int, error) {
	if a < 0 || b < 0 {
		return 0, errors.New("negative size")
	}
	maxInt := int(^uint(0) >> 1)
	if a != 0 && b > maxInt/a {
		return 0, errors.New("size multiplication overflows int")
	}
	return a * b, nil
}

// MatVec computes W*x for a GGUF matrix stored as [out,in]. Production
// inference calls LoadIntoRAM first, so packed weights are read from the
// resident GGUF buffer. The direct API retains mmap/file fallbacks.
func (g *File) MatVec(name string, x []float32, workers int) ([]float32, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 {
		return nil, fmt.Errorf("%s: MatVec requires a 2-D tensor", name)
	}
	if t.Shape[0] > uint64(int(^uint(0)>>1)) {
		return nil, fmt.Errorf("%s: output row count exceeds platform int", name)
	}
	if uint64(len(x)) != t.Shape[1] {
		return nil, fmt.Errorf("%s: expected vector length %d, got %d", name, t.Shape[1], len(x))
	}
	out := make([]float32, int(t.Shape[0]))
	if err := g.MatVecInto(name, x, workers, out); err != nil {
		return nil, err
	}
	return out, nil
}

// MatVecInto computes W*x into caller-owned dst. dst must have exactly one
// element per output row and must not overlap x. The destination is fully
// overwritten on success, allowing model-owned projection scratch to avoid a
// fresh output allocation for every transformer layer/token.
func (g *File) MatVecInto(name string, x []float32, workers int, dst []float32) error {
	t, ok := g.Tensors[name]
	if !ok {
		return fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 {
		return fmt.Errorf("%s: MatVec requires a 2-D tensor", name)
	}
	rows, cols := t.Shape[0], t.Shape[1]
	if uint64(len(dst)) != rows {
		return fmt.Errorf("%s: expected destination length %d, got %d", name, rows, len(dst))
	}
	if uint64(len(x)) != cols {
		return fmt.Errorf("%s: expected vector length %d, got %d", name, cols, len(x))
	}
	block, bpb, err := blockLayout(t.Type)
	if err != nil {
		return err
	}
	if cols%block != 0 {
		return fmt.Errorf("%s: row length is not quantization-block aligned", name)
	}
	rowBytes := cols / block * bpb
	if rowBytes > uint64(int(^uint(0)>>1)) {
		return errors.New("packed row size exceeds platform int")
	}
	// TensorData returns a view into resident or mapped GGUF bytes when possible,
	// independently of whether the native DLL supports this CPU. Keep bytes
	// quantized; the Go fallback below decodes only bounded row chunks.
	raw, err := g.TensorData(name)
	if err != nil {
		return err
	}
	// Reuse the project's existing MSVC AVX2/FMA kernels when their DLL is
	// available. Read bounded row chunks so even a very large output head does
	// not need to be copied into a second full-size allocation.
	if t.Type == 2 || t.Type == 8 || t.Type == 12 || t.Type == 13 || t.Type == 14 {
		requestedWorkers := workers
		if version := nativequant.NativeDLLVersion(); version == "v6" || version == "v7" {
			capacity := nativequant.NativeWorkers(0)
			workers = selectNativeWorkers(rows, t.Type, requestedWorkers, capacity)
		} else {
			if workers < 1 {
				workers = defaultNativeWorkers(rows, t.Type)
			}
			workers = min(workers, hwprofile.WorkerLimit())
		}
		// The Python reference passes a zero-copy mmap view to the native kernel.
		// Do the same here: one DLL call per complete matrix, not 2k-row chunks.
		// This avoids repeated worker-pool setup and preserves the same AVX2 path.
		if len(raw) > 0 {
			if used, err := nativequant.MatVecInto(raw, x, dst, int(rows), int(cols), t.Type, workers); err != nil {
				return err
			} else if used {
				return nil
			}
		}
		// If the complete tensor did not fit the packed cache and mmap is
		// unavailable, retain the bounded native path only when the DLL loaded.
		// On CPUs without AVX2/FMA, skip thousands of futile native calls and
		// proceed directly to the sequential portable fallback.
		if len(raw) == 0 && nativequant.NativeDLLVersion() != "unavailable" {
			const nativeChunkRows = uint64(2048)
			usedNative := true
			for first := uint64(0); first < rows; first += nativeChunkRows {
				count := min(nativeChunkRows, rows-first)
				chunkBytes, sizeErr := checkedIntProduct(int(count), int(rowBytes))
				if sizeErr != nil {
					return sizeErr
				}
				chunk := make([]byte, chunkBytes)
				if err := g.ReadAt(name, first*rowBytes, chunk); err != nil {
					return err
				}
				used, err := nativequant.MatVecInto(chunk, x, dst[int(first):int(first+count)], int(count), int(cols), t.Type, workers)
				if err != nil {
					return err
				}
				if !used {
					usedNative = false
					break
				}
			}
			if usedNative {
				return nil
			}
		}
	}
	// Portable fallback reads/dequantizes bounded sequential chunks. A mapped
	// tensor is sliced directly, avoiding both file I/O and per-16-row HDD seeks.
	const fallbackChunkRows = 128
	if workers < 1 {
		workers = hwprofile.WorkerLimit()
	} else {
		workers = min(workers, hwprofile.WorkerLimit())
	}
	workers = min(workers, int(rows))
	if workers < 1 {
		workers = 1
	}
	fallbackTasks := make(chan matMulRowTask, workers*2)
	var fallbackWG sync.WaitGroup
	for worker := 0; worker < workers; worker++ {
		fallbackWG.Add(1)
		go func(worker int) {
			defer fallbackWG.Done()
			defer hwprofile.PinWorker(worker)()
			for task := range fallbackTasks {
				base := task.local * int(cols)
				var sum float32
				for c, value := range x {
					sum += task.weights[base+c] * value
				}
				dst[task.row] = sum
				task.done.Done()
			}
		}(worker)
	}
	defer func() {
		close(fallbackTasks)
		fallbackWG.Wait()
	}()
	maxFallbackRows := min(uint64(fallbackChunkRows), rows)
	maxFallbackElements, sizeErr := checkedIntProduct(int(maxFallbackRows), int(cols))
	if sizeErr != nil {
		return sizeErr
	}
	// Reuse one bounded dequantization buffer across sequential chunks. Workers
	// finish each chunk before it is reused, so this is safe without copying or
	// changing the portable dot-product order.
	weightsScratch := make([]float32, maxFallbackElements)
	for first := uint64(0); first < rows; first += fallbackChunkRows {
		count := min(fallbackChunkRows, rows-first)
		chunkBytes, sizeErr := checkedIntProduct(int(count), int(rowBytes))
		if sizeErr != nil {
			return sizeErr
		}
		chunk := raw
		if len(raw) > 0 {
			start := int(first * rowBytes)
			chunk = raw[start : start+chunkBytes]
		} else {
			chunk = make([]byte, chunkBytes)
			if err := g.ReadAt(name, first*rowBytes, chunk); err != nil {
				return err
			}
		}
		elements, sizeErr := checkedIntProduct(int(count), int(cols))
		if sizeErr != nil {
			return sizeErr
		}
		weights := weightsScratch[:elements]
		if err := DequantizeInto(chunk, t.Type, weights); err != nil {
			return err
		}
		var chunkDone sync.WaitGroup
		chunkDone.Add(int(count))
		for r := 0; r < int(count); r++ {
			fallbackTasks <- matMulRowTask{row: int(first) + r, local: r, weights: weights, done: &chunkDone}
		}
		chunkDone.Wait()
	}
	return nil
}

// MatMul computes W*X where W is a GGUF [out,in] matrix and X is a row-major
// [tokens,in] matrix. The result is row-major [tokens,out]. Production
// inference reads packed weights from the resident GGUF buffer; unsupported
// formats use the scalar Go fallback.
func (g *File) MatMul(name string, vectors [][]float32, workers int) ([][]float32, error) {
	t, ok := g.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 || len(vectors) == 0 || t.Shape[0] == 0 || t.Shape[1] == 0 {
		return nil, fmt.Errorf("%s: MatMul requires a 2-D tensor and at least one vector", name)
	}
	maxInt := int(^uint(0) >> 1)
	if t.Shape[0] > uint64(maxInt) || t.Shape[1] > uint64(maxInt) {
		return nil, fmt.Errorf("%s: matrix dimensions exceed platform int", name)
	}
	rows, cols := int(t.Shape[0]), int(t.Shape[1])
	inputCount, err := checkedIntProduct(len(vectors), cols)
	if err != nil {
		return nil, fmt.Errorf("%s: flattened input size: %w", name, err)
	}
	outputCount, err := checkedIntProduct(len(vectors), rows)
	if err != nil {
		return nil, fmt.Errorf("%s: flattened output size: %w", name, err)
	}
	for i, v := range vectors {
		if len(v) != cols {
			return nil, fmt.Errorf("%s: vector %d has width %d, expected %d", name, i, len(v), cols)
		}
	}
	block, bpb, err := blockLayout(t.Type)
	if err != nil {
		return nil, err
	}
	if uint64(cols)%block != 0 {
		return nil, fmt.Errorf("%s: row length is not quantization-block aligned", name)
	}
	rowBytes, err := checkedIntProduct(cols/int(block), int(bpb))
	if err != nil {
		return nil, fmt.Errorf("%s: packed row size: %w", name, err)
	}
	if _, err = checkedIntProduct(rows, rowBytes); err != nil {
		return nil, fmt.Errorf("%s: packed matrix size: %w", name, err)
	}
	flat := make([]float32, inputCount)
	for i, v := range vectors {
		copy(flat[i*cols:], v)
	}
	requestedWorkers := workers
	if nativeDLLUsesScalableWorkerPolicy(nativequant.NativeDLLVersion()) {
		capacity := nativequant.NativeWorkers(0)
		workers = selectNativeWorkers(uint64(rows), t.Type, requestedWorkers, capacity)
	} else {
		if workers < 1 {
			workers = defaultNativeWorkers(uint64(rows), t.Type)
		}
		workers = min(workers, hwprofile.WorkerLimit())
	}
	workers = min(workers, rows)
	raw, err := g.TensorData(name)
	if err != nil {
		return nil, err
	}
	if len(raw) > 0 {
		if part, used, err := nativequant.MatMul(raw, flat, rows, cols, len(vectors), t.Type, workers); err != nil {
			return nil, err
		} else if used {
			out := make([][]float32, len(vectors))
			for token := range out {
				start := token * rows
				out[token] = part[start : start+rows : start+rows]
			}
			return out, nil
		}
	}
	flatOut := make([]float32, outputCount)
	out := make([][]float32, len(vectors))
	for token := range out {
		start := token * rows
		out[token] = flatOut[start : start+rows : start+rows]
	}
	const chunkRows = 1024
	nativeAvailable := nativequant.NativeDLLVersion() != "unavailable"
	var fallbackTasks chan matMulRowTask
	var fallbackWG sync.WaitGroup
	defer func() {
		if fallbackTasks != nil {
			close(fallbackTasks)
			fallbackWG.Wait()
		}
	}()
	for first := 0; first < rows; first += chunkRows {
		count := min(chunkRows, rows-first)
		chunkBytes, sizeErr := checkedIntProduct(count, rowBytes)
		if sizeErr != nil {
			return nil, sizeErr
		}
		chunk := raw
		if len(raw) > 0 {
			start := first * rowBytes
			chunk = raw[start : start+chunkBytes]
		} else {
			chunk = make([]byte, chunkBytes)
			if err := g.ReadAt(name, uint64(first*rowBytes), chunk); err != nil {
				return nil, err
			}
		}
		if nativeAvailable {
			part, used, err := nativequant.MatMul(chunk, flat, count, cols, len(vectors), t.Type, workers)
			if err != nil {
				return nil, err
			}
			if used {
				for token := range out {
					copy(out[token][first:first+count], part[token*count:(token+1)*count])
				}
				continue
			}
		}
		elements, err := checkedIntProduct(count, cols)
		if err != nil {
			return nil, err
		}
		weights, err := Dequantize(chunk, t.Type, elements)
		if err != nil {
			return nil, err
		}
		if fallbackTasks == nil {
			fallbackTasks = make(chan matMulRowTask, workers*2)
			for worker := 0; worker < workers; worker++ {
				fallbackWG.Add(1)
				go func(worker int) {
					defer fallbackWG.Done()
					defer hwprofile.PinWorker(worker)()
					for task := range fallbackTasks {
						base := task.local * cols
						for token, vector := range vectors {
							var sum float32
							for c, value := range vector {
								sum += task.weights[base+c] * value
							}
							out[token][task.row] = sum
						}
						task.done.Done()
					}
				}(worker)
			}
		}
		var chunkDone sync.WaitGroup
		chunkDone.Add(count)
		for r := 0; r < count; r++ {
			fallbackTasks <- matMulRowTask{row: first + r, local: r, weights: weights, done: &chunkDone}
		}
		chunkDone.Wait()
	}
	return out, nil
}

// MatMulInto computes W*X into caller-owned row-major dst. inputScratch is used
// to flatten vectors for the native ABI; nativeScratch is the native [rows,
// tokens] output buffer. All three scratch/destination buffers must be distinct
// and remain owned by the caller for the duration of the call.
func (g *File) MatMulInto(name string, vectors [][]float32, workers int, inputScratch, nativeScratch, dst []float32) error {
	t, ok := g.Tensors[name]
	if !ok {
		return fmt.Errorf("unknown tensor %q", name)
	}
	if len(t.Shape) != 2 || len(vectors) == 0 || t.Shape[0] == 0 || t.Shape[1] == 0 {
		return fmt.Errorf("%s: MatMulInto requires a 2-D tensor and at least one vector", name)
	}
	maxInt := int(^uint(0) >> 1)
	if t.Shape[0] > uint64(maxInt) || t.Shape[1] > uint64(maxInt) {
		return fmt.Errorf("%s: matrix dimensions exceed platform int", name)
	}
	rows, cols, tokens := int(t.Shape[0]), int(t.Shape[1]), len(vectors)
	inputCount, err := checkedIntProduct(tokens, cols)
	if err != nil {
		return fmt.Errorf("%s: flattened input size: %w", name, err)
	}
	outputCount, err := checkedIntProduct(tokens, rows)
	if err != nil {
		return fmt.Errorf("%s: flattened output size: %w", name, err)
	}
	if len(inputScratch) < inputCount || len(dst) < outputCount {
		return fmt.Errorf("%s: MatMulInto scratch too small: input=%d/%d dst=%d/%d", name, len(inputScratch), inputCount, len(dst), outputCount)
	}
	flat, out := inputScratch[:inputCount], dst[:outputCount]
	for i, vector := range vectors {
		if len(vector) != cols {
			return fmt.Errorf("%s: vector %d has width %d, expected %d", name, i, len(vector), cols)
		}
		copy(flat[i*cols:], vector)
	}
	block, bpb, err := blockLayout(t.Type)
	if err != nil {
		return err
	}
	if uint64(cols)%block != 0 {
		return fmt.Errorf("%s: row length is not quantization-block aligned", name)
	}
	rowBytes, err := checkedIntProduct(cols/int(block), int(bpb))
	if err != nil {
		return fmt.Errorf("%s: packed row size: %w", name, err)
	}
	if _, err = checkedIntProduct(rows, rowBytes); err != nil {
		return fmt.Errorf("%s: packed matrix size: %w", name, err)
	}
	requestedWorkers := workers
	if nativeDLLUsesScalableWorkerPolicy(nativequant.NativeDLLVersion()) {
		capacity := nativequant.NativeWorkers(0)
		workers = selectNativeWorkers(uint64(rows), t.Type, requestedWorkers, capacity)
	} else {
		if workers < 1 {
			workers = defaultNativeWorkers(uint64(rows), t.Type)
		}
		workers = min(workers, hwprofile.WorkerLimit())
	}
	workers = max(1, min(workers, rows))
	raw, err := g.TensorData(name)
	if err != nil {
		return err
	}
	if len(raw) > 0 && len(nativeScratch) >= outputCount {
		if used, callErr := nativequant.MatMulInto(raw, flat, rows, cols, tokens, t.Type, workers, nativeScratch[:outputCount], out); callErr != nil {
			return callErr
		} else if used {
			return nil
		}
	}
	const chunkRows = 1024
	nativeAvailable := nativequant.NativeDLLVersion() != "unavailable"
	var fallbackTasks chan matMulRowTask
	var fallbackWG sync.WaitGroup
	defer func() {
		if fallbackTasks != nil {
			close(fallbackTasks)
			fallbackWG.Wait()
		}
	}()
	for first := 0; first < rows; first += chunkRows {
		count := min(chunkRows, rows-first)
		chunkBytes, sizeErr := checkedIntProduct(count, rowBytes)
		if sizeErr != nil {
			return sizeErr
		}
		chunk := raw
		if len(raw) > 0 {
			start := first * rowBytes
			chunk = raw[start : start+chunkBytes]
		} else {
			chunk = make([]byte, chunkBytes)
			if err := g.ReadAt(name, uint64(first*rowBytes), chunk); err != nil {
				return err
			}
		}
		if nativeAvailable {
			part, used, callErr := nativequant.MatMul(chunk, flat, count, cols, tokens, t.Type, workers)
			if callErr != nil {
				return callErr
			}
			if used {
				for token := 0; token < tokens; token++ {
					copy(out[token*rows+first:token*rows+first+count], part[token*count:(token+1)*count])
				}
				continue
			}
		}
		elements, sizeErr := checkedIntProduct(count, cols)
		if sizeErr != nil {
			return sizeErr
		}
		weights, dequantErr := Dequantize(chunk, t.Type, elements)
		if dequantErr != nil {
			return dequantErr
		}
		if fallbackTasks == nil {
			fallbackTasks = make(chan matMulRowTask, workers*2)
			for worker := 0; worker < workers; worker++ {
				fallbackWG.Add(1)
				go func(worker int) {
					defer fallbackWG.Done()
					defer hwprofile.PinWorker(worker)()
					for task := range fallbackTasks {
						base := task.local * cols
						for token := 0; token < tokens; token++ {
							var sum float32
							for col := 0; col < cols; col++ {
								sum += task.weights[base+col] * flat[token*cols+col]
							}
							out[token*rows+task.row] = sum
						}
						task.done.Done()
					}
				}(worker)
			}
		}
		var chunkDone sync.WaitGroup
		chunkDone.Add(count)
		for row := 0; row < count; row++ {
			fallbackTasks <- matMulRowTask{row: first + row, local: row, weights: weights, done: &chunkDone}
		}
		chunkDone.Wait()
	}
	return nil
}
