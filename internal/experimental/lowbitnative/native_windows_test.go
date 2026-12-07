//go:build windows && amd64

package lowbitnative

import (
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"testing"
	"unsafe"

	"localai/internal/experimental/lowbit"
	"localai/internal/nativequant"
)

var q4kQ15AllocsSink []float32

func TestMatMulManyRejectsAliasedBuffersBeforeLoadingDLL(t *testing.T) {
	raw := make([]byte, 34)
	vectors := make([]float32, 32)
	nativeOut := make([]float32, 1)
	if used, err := MatMulManyInto(raw, vectors, 1, 32, 1, 8, 1, true, nativeOut, nativeOut); used || err != lowbit.ErrInvalidInput {
		t.Fatalf("overlapping nativeOut/dst: used=%t err=%v", used, err)
	}
	if used, err := MatMulManyInto(raw, vectors, 1, 32, 1, 8, 1, true, nativeOut, vectors[:1]); used || err != lowbit.ErrInvalidInput {
		t.Fatalf("overlapping vectors/dst: used=%t err=%v", used, err)
	}
	if used, err := MatMulManyInto(raw, vectors, 1, 32, 1, 8, 1, true, nativeOut, make([]float32, 0)); used || err != lowbit.ErrInvalidInput {
		t.Fatalf("invalid output length: used=%t err=%v", used, err)
	}
}

func TestQ4KQ15RejectsInvalidInputBeforeLoadingDLL(t *testing.T) {
	raw := make([]byte, 144)
	x := make([]float32, 256)
	for _, tc := range []struct {
		name       string
		rows, cols int
		threads    int
		raw        []byte
		x          []float32
	}{
		{name: "zero rows", rows: 0, cols: 256, threads: 1, raw: raw, x: x},
		{name: "short columns", rows: 1, cols: 128, threads: 1, raw: raw, x: x[:128]},
		{name: "unaligned columns", rows: 1, cols: 257, threads: 1, raw: raw, x: make([]float32, 257)},
		{name: "bad raw size", rows: 1, cols: 256, threads: 1, raw: raw[:143], x: x},
		{name: "bad activation size", rows: 1, cols: 256, threads: 1, raw: raw, x: x[:255]},
		{name: "zero threads", rows: 1, cols: 256, threads: 0, raw: raw, x: x},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := MatVecQ4KQ15(tc.raw, tc.rows, tc.cols, tc.x, tc.threads); err != lowbit.ErrInvalidInput {
				t.Fatalf("MatVecQ4KQ15 error=%v, want %v", err, lowbit.ErrInvalidInput)
			}
		})
	}
}

func TestQ4KQ15IntoRejectsInvalidDestinationBeforeLoadingDLL(t *testing.T) {
	raw := make([]byte, 144)
	x := make([]float32, 256)
	for _, dst := range [][]float32{nil, {}, make([]float32, 2)} {
		if err := MatVecQ4KQ15Into(raw, 1, 256, x, 1, dst); err != lowbit.ErrInvalidInput {
			t.Fatalf("destination length=%d: error=%v, want %v", len(dst), err, lowbit.ErrInvalidInput)
		}
	}
}

func TestQ4KQ15IntoRejectsAliasedBuffersBeforeLoadingDLL(t *testing.T) {
	raw := make([]byte, 144)
	x := make([]float32, 256)
	if err := MatVecQ4KQ15Into(raw, 1, 256, x, 1, x[:1]); err != lowbit.ErrInvalidInput {
		t.Fatalf("overlapping x/dst: error=%v, want %v", err, lowbit.ErrInvalidInput)
	}
	rawAsFloat := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), 1)
	if err := MatVecQ4KQ15Into(raw, 1, 256, x, 1, rawAsFloat); err != lowbit.ErrInvalidInput {
		t.Fatalf("overlapping raw/dst: error=%v, want %v", err, lowbit.ErrInvalidInput)
	}
}

func TestQ4KQ15RejectsDimensionsOutsideNativeInt32BeforeLoadingDLL(t *testing.T) {
	raw := make([]byte, 144)
	x := make([]float32, 256)
	maxInt32PlusOne := int(^uint32(0)>>1) + 1
	for _, tc := range []struct {
		name       string
		rows, cols int
		threads    int
		dstLen     int
	}{
		{name: "rows", rows: maxInt32PlusOne, cols: 256, threads: 1, dstLen: maxInt32PlusOne},
		{name: "columns", rows: 1, cols: maxInt32PlusOne, threads: 1, dstLen: 1},
		{name: "threads", rows: 1, cols: 256, threads: maxInt32PlusOne, dstLen: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateQ4KQ15(raw, tc.rows, tc.cols, x, tc.threads, tc.dstLen); err != lowbit.ErrInvalidInput {
				t.Fatalf("error=%v, want %v", err, lowbit.ErrInvalidInput)
			}
		})
	}
}

func TestQ4KQ15IntoMatchesAllocatingWrapperBitwise(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
	const rows, cols = 19, 1024
	rng := rand.New(rand.NewSource(0x38_04_15))
	raw := make([]byte, rows*(cols/256)*144)
	if _, err := rng.Read(raw); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(rng.NormFloat64() * 0.2)
	}
	for _, threads := range []int{1, 2, 4, 8} {
		want, err := MatVecQ4KQ15(raw, rows, cols, x, threads)
		if err != nil {
			t.Fatalf("allocating wrapper threads=%d: %v", threads, err)
		}
		got := make([]float32, rows)
		for i := range got {
			got[i] = float32(-123.5)
		}
		if err := MatVecQ4KQ15Into(raw, rows, cols, x, threads, got); err != nil {
			t.Fatalf("Into threads=%d: %v", threads, err)
		}
		for row := range want {
			if math.Float32bits(got[row]) != math.Float32bits(want[row]) {
				t.Fatalf("threads=%d row=%d Into=%g wrapper=%g", threads, row, got[row], want[row])
			}
		}
	}
}

func TestQ4KQ15IntoAvoidsOutputAllocation(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
	const rows, cols = 1, 256
	raw := make([]byte, 144)
	x := make([]float32, cols)
	dst := make([]float32, rows)
	intoAllocs := testing.AllocsPerRun(100, func() {
		if err := MatVecQ4KQ15Into(raw, rows, cols, x, 1, dst); err != nil {
			t.Fatalf("Into: %v", err)
		}
	})
	wrapperAllocs := testing.AllocsPerRun(100, func() {
		var err error
		q4kQ15AllocsSink, err = MatVecQ4KQ15(raw, rows, cols, x, 1)
		if err != nil {
			t.Fatalf("allocating wrapper: %v", err)
		}
	})
	t.Logf("Q4K_Q15_ALLOCS into=%.2f allocating_wrapper=%.2f", intoAllocs, wrapperAllocs)
	if intoAllocs >= wrapperAllocs {
		t.Fatalf("Into allocations %.2f should be lower than allocating wrapper %.2f", intoAllocs, wrapperAllocs)
	}
}

func TestAVX2CandidateMatchesGoReference(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
	if ABIVersion() != 8 {
		t.Fatalf("ABI version=%d, want 8", ABIVersion())
	}

	for _, format3 := range []bool{true, false} {
		groupSize := lowbit.Affine4GroupSize
		encoder := lowbit.EncodeAffine4_64
		if format3 {
			groupSize, encoder = lowbit.Affine3GroupSize, lowbit.EncodeAffine3_32
		}
		for _, cols := range []int{128, 4096, 12288} {
			if cols%groupSize != 0 {
				t.Fatalf("invalid fixture cols=%d group=%d", cols, groupSize)
			}
			const rows = 17
			rng := rand.New(rand.NewSource(int64(cols) + int64(groupSize)))
			weights := make([]float32, rows*cols)
			for i := range weights {
				weights[i] = float32(rng.NormFloat64() * 0.35)
			}
			packed, err := encoder(weights)
			if err != nil {
				t.Fatalf("format3=%t cols=%d encode: %v", format3, cols, err)
			}
			if format3 {
				packed, err = lowbit.TranscodeAffine3_32Planar(packed)
				if err != nil {
					t.Fatalf("cols=%d planar transcode: %v", cols, err)
				}
			}
			x := make([]float32, cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.2)
			}
			for _, mode := range []lowbit.ActivationMode{lowbit.ActivationQ8Group32, lowbit.ActivationQ15Group16} {
				var want []float32
				if format3 {
					// The scalar reference consumes the original continuous 3-bit
					// representation, so transcode a fresh copy for that path.
					original, encErr := encoder(weights)
					if encErr != nil {
						t.Fatal(encErr)
					}
					want, err = lowbit.MatVecAffine3_32(original, rows, cols, x, mode)
				} else {
					want, err = lowbit.MatVecAffine4_64(packed, rows, cols, x, mode)
				}
				if err != nil {
					t.Fatalf("reference format3=%t cols=%d mode=%d: %v", format3, cols, mode, err)
				}
				for _, threads := range []int{1, 2, 4, 8} {
					got, callErr := MatVec(packed, rows, cols, x, format3, mode, threads)
					if callErr != nil {
						t.Fatalf("candidate format3=%t cols=%d mode=%d threads=%d: %v", format3, cols, mode, threads, callErr)
					}
					for row := range want {
						if math.Float32bits(got[row]) != math.Float32bits(want[row]) {
							delta := math.Abs(float64(got[row] - want[row]))
							tolerance := math.Max(1e-4, math.Abs(float64(want[row]))*1e-4)
							if delta > tolerance {
								t.Fatalf("candidate mismatch format3=%t cols=%d mode=%d threads=%d row=%d got=%.9g want=%.9g delta=%.9g", format3, cols, mode, threads, row, got[row], want[row], delta)
							}
						}
					}
				}
			}
		}
	}
}

func TestMatMulManyV8MatchesV7MatVecManyBitwise(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if nativequant.NativeDLLVersion() != "v7" {
		t.Skipf("v7 production baseline is required; selected %q", nativequant.NativeDLLVersion())
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
	const rows, cols, tokens = 256, 4096, 5
	rng := rand.New(rand.NewSource(0x38_08_06))
	for _, tt := range []struct {
		name string
		typ  uint32
	}{
		{name: "Q8_0", typ: 8},
		{name: "Q6_K", typ: 14},
	} {
		t.Run(tt.name, func(t *testing.T) {
			block, bytesPerBlock := 32, 34
			if tt.typ == 14 {
				block, bytesPerBlock = 256, 210
			}
			rowBytes := cols / block * bytesPerBlock
			raw := make([]byte, rows*rowBytes)
			for row := 0; row < rows; row++ {
				for offset := 0; offset < rowBytes; offset += bytesPerBlock {
					base := row*rowBytes + offset
					binary.LittleEndian.PutUint16(raw[base:], 0x3800) // finite FP16 scale 0.5
					if tt.typ == 14 {
						for i := 0; i < 16; i++ {
							raw[base+192+i] = byte(int8(rng.Intn(255) - 127))
						}
					}
				}
				for i := 0; i < rowBytes; i++ {
					if tt.typ == 8 && i%34 < 2 {
						continue
					}
					if tt.typ == 14 && i%210 >= 208 {
						continue
					}
					raw[row*rowBytes+i] = byte(rng.Intn(256))
				}
			}
			// Restore valid block scales after filling quantized payload bytes.
			for row := 0; row < rows; row++ {
				for offset := 0; offset < rowBytes; offset += bytesPerBlock {
					binary.LittleEndian.PutUint16(raw[row*rowBytes+offset:], 0x3800)
					if tt.typ == 14 {
						for i := 0; i < 16; i++ {
							raw[row*rowBytes+offset+192+i] = byte(int8(rng.Intn(255) - 127))
						}
						binary.LittleEndian.PutUint16(raw[row*rowBytes+offset+208:], 0x3800)
					}
				}
			}
			vectors := make([]float32, tokens*cols)
			for i := range vectors {
				vectors[i] = float32(rng.NormFloat64() * 0.2)
			}
			for _, threads := range []int{1, 2, 4, 8} {
				baselineNative := make([]float32, rows*tokens)
				baseline := make([]float32, rows*tokens)
				used, err := nativequant.MatVecManyInto(raw, vectors, rows, cols, tokens, tt.typ, threads, baselineNative, baseline)
				if err != nil || !used {
					t.Fatalf("v7 MatVecMany threads=%d: used=%t err=%v", threads, used, err)
				}
				for _, microtile2 := range []bool{false, true} {
					nativeOut := make([]float32, rows*tokens)
					got := make([]float32, rows*tokens)
					used, err = MatMulManyInto(raw, vectors, rows, cols, tokens, tt.typ, threads, microtile2, nativeOut, got)
					if err != nil || !used {
						t.Fatalf("v8 MatMulMany threads=%d microtile2=%t: used=%t err=%v", threads, microtile2, used, err)
					}
					for i := range baseline {
						if math.Float32bits(got[i]) != math.Float32bits(baseline[i]) {
							t.Fatalf("v8 mismatch threads=%d microtile2=%t token=%d row=%d got=%g want=%g", threads, microtile2, i/rows, i%rows, got[i], baseline[i])
						}
					}
				}
			}
		})
	}
}

func TestQ8Q15CandidateMatchesIntegerReference(t *testing.T) {
	if os.Getenv("LOCALAI_QWEN38_V8_DLL") == "" {
		t.Skip("set LOCALAI_QWEN38_V8_DLL to the isolated ABI v8 candidate DLL")
	}
	if err := Status(); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(0x3815))
	for _, cols := range []int{128, 4096, 12288} {
		const rows = 17
		raw := make([]byte, rows*(cols/32)*34)
		for row := 0; row < rows; row++ {
			for block := 0; block < cols/32; block++ {
				base := (row*(cols/32) + block) * 34
				binary.LittleEndian.PutUint16(raw[base:], 0x2e66) // finite FP16 block scale
				for i := 0; i < 32; i++ {
					raw[base+2+i] = byte(int8(rng.Intn(255) - 127))
				}
			}
		}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.2)
		}
		qx := make([]int32, cols)
		activationScales := make([]float32, cols/16)
		for group := range activationScales {
			start, maxAbs := group*16, float32(0)
			for _, value := range x[start : start+16] {
				if a := float32(math.Abs(float64(value))); a > maxAbs {
					maxAbs = a
				}
			}
			scale := float32(1)
			if maxAbs > 1e-20 {
				scale = maxAbs / 32767
			}
			activationScales[group] = scale
			for i, value := range x[start : start+16] {
				q := int(math.RoundToEven(float64(value / scale)))
				if q < -32767 {
					q = -32767
				}
				if q > 32767 {
					q = 32767
				}
				qx[start+i] = int32(q)
			}
		}
		want := make([]float32, rows)
		for row := 0; row < rows; row++ {
			var sum float32
			for group := 0; group < cols/16; group++ {
				block := group / 2
				half := group & 1
				base := (row*(cols/32) + block) * 34
				weightScale := testHalfToFloat(binary.LittleEndian.Uint16(raw[base:]))
				var dot int64
				for i := 0; i < 16; i++ {
					dot += int64(int8(raw[base+2+half*16+i])) * int64(qx[group*16+i])
				}
				factor := weightScale * activationScales[group]
				sum += float32(dot) * factor
			}
			want[row] = sum
		}
		for _, threads := range []int{1, 2, 4, 8} {
			got, err := MatVecQ8Q15(raw, rows, cols, x, threads)
			if err != nil {
				t.Fatalf("cols=%d threads=%d: %v", cols, threads, err)
			}
			for row := range want {
				delta := math.Abs(float64(got[row] - want[row]))
				tolerance := math.Max(1e-4, math.Abs(float64(want[row]))*3e-6)
				if delta > tolerance {
					t.Fatalf("Q8 Q15 mismatch cols=%d threads=%d row=%d got=%.9g want=%.9g delta=%.9g tolerance=%.9g", cols, threads, row, got[row], want[row], delta, tolerance)
				}
			}
		}
	}
}

func testHalfToFloat(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := (h >> 10) & 31
	mant := uint32(h & 1023)
	var bits uint32
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			e := int32(-14)
			for mant&0x400 == 0 {
				mant <<= 1
				e--
			}
			mant &= 0x3ff
			bits = sign | uint32(e+127)<<23 | mant<<13
		}
	} else if exp == 31 {
		bits = sign | 0x7f800000 | mant<<13
	} else {
		bits = sign | uint32(exp+112)<<23 | mant<<13
	}
	return math.Float32frombits(bits)
}
