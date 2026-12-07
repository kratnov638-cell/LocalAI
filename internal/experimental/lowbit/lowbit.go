// Package lowbit contains an isolated 3.5-bit experimental weight format.
// It is deliberately not imported by production inference packages.
package lowbit

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

const (
	GroupSize          = 32
	GroupBytes         = 14 // FP16 scale + 96 bits of signed-magnitude-offset codes.
	AffineGroupSize    = 64
	AffineGroupBytes   = 28 // FP16 scale + FP16 minimum + 192 code bits.
	Block16AffineSize  = 256
	Block16AffineBytes = 112 // 96B 3-bit codes + 12B local scales + FP16 global scale + FP16 bias.
	Affine3GroupSize   = 32
	Affine3GroupBytes  = 16 // 12B 3-bit unsigned codes + FP16 scale + FP16 minimum.
	Affine4GroupSize   = 64
	Affine4GroupBytes  = 36 // 32B 4-bit unsigned codes + FP16 scale + FP16 minimum.
)

var ErrInvalidInput = errors.New("lowbit: invalid input")

// ActivationMode selects the exact v7 activation quantizer used by the source
// kernels: Q4_K/Q5_K use signed Q8 in groups of 32; Q6_K uses signed int16 in
// groups of 16. The mode is explicit so calibration cannot silently compare
// different activation arithmetic.
type ActivationMode uint8

const (
	ActivationQ8Group32 ActivationMode = iota
	ActivationQ15Group16
)

// Encode maps each 32 weights to 32 signed values in [-3,3]. The scale is
// max(abs(group))/3 rounded to IEEE FP16; zero groups use scale 1.
func Encode(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%GroupSize != 0 {
		return nil, fmt.Errorf("%w: weight count %d must be a positive multiple of 32", ErrInvalidInput, len(src))
	}
	out := make([]byte, len(src)/GroupSize*GroupBytes)
	for g := 0; g < len(src)/GroupSize; g++ {
		values := src[g*GroupSize : (g+1)*GroupSize]
		maxAbs := float32(0)
		for _, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("%w: non-finite weight at index %d", ErrInvalidInput, g*GroupSize)
			}
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := float32(1)
		if maxAbs > 0 {
			scale = maxAbs / 3
		}
		h := float32ToHalf(scale)
		scale = halfToFloat(h)
		if scale == 0 || math.IsInf(float64(scale), 0) {
			return nil, fmt.Errorf("%w: scale cannot be represented as FP16", ErrInvalidInput)
		}
		base := g * GroupBytes
		binary.LittleEndian.PutUint16(out[base:], h)
		for i, v := range values {
			q := int(math.RoundToEven(float64(v / scale)))
			if q < -3 {
				q = -3
			}
			if q > 3 {
				q = 3
			}
			code := byte(q + 3) // 0..6; code 7 is reserved.
			byteIndex, bit := i/8, uint(i%8)
			for plane := uint(0); plane < 3; plane++ {
				if (code & (1 << plane)) != 0 {
					out[base+2+int(plane)*4+byteIndex] |= 1 << bit
				}
			}
		}
	}
	return out, nil
}

// Decode expands a complete encoded tensor into row-major float32 values.
func Decode(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%GroupBytes != 0 {
		return nil, fmt.Errorf("%w: packed byte count %d must be a positive multiple of 14", ErrInvalidInput, len(packed))
	}
	out := make([]float32, len(packed)/GroupBytes*GroupSize)
	for g := 0; g < len(packed)/GroupBytes; g++ {
		base := g * GroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
			return nil, fmt.Errorf("%w: invalid scale in group %d", ErrInvalidInput, g)
		}
		for i := 0; i < GroupSize; i++ {
			bi, bit := i/8, uint(i%8)
			var code byte
			for plane := 0; plane < 3; plane++ {
				if packed[base+2+plane*4+bi]&(1<<bit) != 0 {
					code |= 1 << plane
				}
			}
			if code == 7 {
				return nil, fmt.Errorf("%w: reserved code 7 in group %d index %d", ErrInvalidInput, g, i)
			}
			out[g*GroupSize+i] = float32(int(code)-3) * scale
		}
	}
	return out, nil
}

// EncodeAffine is an equal-rate comparison format: 64 values use FP16 scale,
// FP16 minimum and 3 bitplanes (28 bytes, exactly 3.5 bits/value). Four
// least-squares refinement passes fit scale/minimum to the assigned codes.
func EncodeAffine(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%AffineGroupSize != 0 {
		return nil, fmt.Errorf("%w: affine weight count must be a positive multiple of 64", ErrInvalidInput)
	}
	out := make([]byte, len(src)/AffineGroupSize*AffineGroupBytes)
	for g := 0; g < len(src)/AffineGroupSize; g++ {
		v := src[g*64 : (g+1)*64]
		lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
		for i, x := range v {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return nil, fmt.Errorf("%w: non-finite affine weight at %d", ErrInvalidInput, g*64+i)
			}
			if x < lo {
				lo = x
			}
			if x > hi {
				hi = x
			}
		}
		scale := float32(1)
		if hi > lo {
			scale = (hi - lo) / 7
		}
		minimum := lo
		codes := make([]int, 64)
		for pass := 0; pass < 4; pass++ {
			if scale <= 0 {
				scale = 1
			}
			for i, x := range v {
				q := int(math.RoundToEven(float64((x - minimum) / scale)))
				if q < 0 {
					q = 0
				}
				if q > 7 {
					q = 7
				}
				codes[i] = q
			}
			var sx, sy, sxx, sxy float64
			for i, q := range codes {
				x := float64(q)
				y := float64(v[i])
				sx += x
				sy += y
				sxx += x * x
				sxy += x * y
			}
			den := 64*sxx - sx*sx
			if den > 1e-20 {
				scale = float32((64*sxy - sx*sy) / den)
				minimum = float32((sy - float64(scale)*sx) / 64)
			}
		}
		if scale <= 0 {
			scale = 1
		}
		sh, mh := float32ToHalf(scale), float32ToHalf(minimum)
		scale, minimum = halfToFloat(sh), halfToFloat(mh)
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: affine parameters cannot be represented as FP16 in group %d", ErrInvalidInput, g)
		}
		base := g * AffineGroupBytes
		binary.LittleEndian.PutUint16(out[base:], sh)
		binary.LittleEndian.PutUint16(out[base+2:], mh)
		for i, x := range v {
			q := int(math.RoundToEven(float64((x - minimum) / scale)))
			if q < 0 {
				q = 0
			}
			if q > 7 {
				q = 7
			}
			bi, bit := i/8, uint(i%8)
			for plane := 0; plane < 3; plane++ {
				if q&(1<<plane) != 0 {
					out[base+4+plane*8+bi] |= 1 << bit
				}
			}
		}
	}
	return out, nil
}

func DecodeAffine(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%AffineGroupBytes != 0 {
		return nil, fmt.Errorf("%w: affine packed length must be a positive multiple of 28", ErrInvalidInput)
	}
	out := make([]float32, len(packed)/AffineGroupBytes*64)
	for g := 0; g < len(packed)/AffineGroupBytes; g++ {
		base := g * AffineGroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: invalid affine parameters at group %d", ErrInvalidInput, g)
		}
		for i := 0; i < 64; i++ {
			bi, bit := i/8, uint(i%8)
			var q int
			for plane := 0; plane < 3; plane++ {
				if packed[base+4+plane*8+bi]&(1<<bit) != 0 {
					q |= 1 << plane
				}
			}
			out[g*64+i] = minimum + float32(q)*scale
		}
	}
	return out, nil
}

// EncodeAffine3_32 stores 32 unsigned 3-bit codes with an FP16 scale and
// minimum. Each group is exactly 16 bytes (4 bits per weight including params).
func EncodeAffine3_32(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%Affine3GroupSize != 0 {
		return nil, fmt.Errorf("%w: Affine3_32 weight count must be a positive multiple of 32", ErrInvalidInput)
	}
	out := make([]byte, len(src)/Affine3GroupSize*Affine3GroupBytes)
	for group := 0; group < len(src)/Affine3GroupSize; group++ {
		values := src[group*Affine3GroupSize : (group+1)*Affine3GroupSize]
		lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
		for i, value := range values {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, fmt.Errorf("%w: non-finite Affine3_32 weight at %d", ErrInvalidInput, group*Affine3GroupSize+i)
			}
			if value < lo {
				lo = value
			}
			if value > hi {
				hi = value
			}
		}
		scale := float32(1)
		if hi > lo {
			scale = (hi - lo) / 7
		}
		minimum := lo
		var codes [Affine3GroupSize]int
		for pass := 0; pass < 4; pass++ {
			if scale <= 0 {
				scale = 1
			}
			for i, value := range values {
				q := int(math.RoundToEven(float64((value - minimum) / scale)))
				if q < 0 {
					q = 0
				}
				if q > 7 {
					q = 7
				}
				codes[i] = q
			}
			var sx, sy, sxx, sxy float64
			for i, q := range codes {
				x, y := float64(q), float64(values[i])
				sx += x
				sy += y
				sxx += x * x
				sxy += x * y
			}
			den := float64(Affine3GroupSize)*sxx - sx*sx
			if den > 1e-20 {
				scale = float32((float64(Affine3GroupSize)*sxy - sx*sy) / den)
				minimum = float32((sy - float64(scale)*sx) / float64(Affine3GroupSize))
			}
		}
		if scale <= 0 {
			scale = 1
		}
		sh, mh := float32ToHalf(scale), float32ToHalf(minimum)
		minimumWasNonZero := minimum != 0
		scale, minimum = halfToFloat(sh), halfToFloat(mh)
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) || (minimumWasNonZero && minimum == 0) {
			return nil, fmt.Errorf("%w: Affine3_32 FP16 parameters invalid in group %d", ErrInvalidInput, group)
		}
		base := group * Affine3GroupBytes
		binary.LittleEndian.PutUint16(out[base:], sh)
		binary.LittleEndian.PutUint16(out[base+2:], mh)
		for i, value := range values {
			q := int(math.RoundToEven(float64((value - minimum) / scale)))
			if q < 0 {
				q = 0
			}
			if q > 7 {
				q = 7
			}
			packBits(out[base+4:base+16], i*3, 3, uint32(q))
		}
	}
	return out, nil
}

// DecodeAffine3_32 decodes complete 32-weight affine groups.
func DecodeAffine3_32(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%Affine3GroupBytes != 0 {
		return nil, fmt.Errorf("%w: Affine3_32 packed length must be a positive multiple of 16", ErrInvalidInput)
	}
	out := make([]float32, len(packed)/Affine3GroupBytes*Affine3GroupSize)
	for group := 0; group < len(packed)/Affine3GroupBytes; group++ {
		base := group * Affine3GroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: invalid Affine3_32 parameters in group %d", ErrInvalidInput, group)
		}
		for i := 0; i < Affine3GroupSize; i++ {
			q := unpackBits(packed[base+4:base+16], i*3, 3)
			out[group*Affine3GroupSize+i] = minimum + float32(q)*scale
		}
	}
	return out, nil
}

// MatVecAffine3_32 computes a reference matrix-vector product. Q8 uses one
// activation scale for the full 32-weight group; Q15 splits it into two 16-value
// halves, each with its own activation scale and integer dot/sum.
func MatVecAffine3_32(packed []byte, rows, cols int, x []float32, mode ActivationMode) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%Affine3GroupSize != 0 || rows > int(^uint(0)>>1)/cols || len(x) != cols || len(packed) != rows*cols/Affine3GroupSize*Affine3GroupBytes || (mode != ActivationQ8Group32 && mode != ActivationQ15Group16) {
		return nil, fmt.Errorf("%w: Affine3_32 matrix=%dx%d input=%d packed=%d mode=%d", ErrInvalidInput, rows, cols, len(x), len(packed), mode)
	}
	groupSize, limit := 32, 127
	if mode == ActivationQ15Group16 {
		groupSize, limit = 16, 32767
	}
	qx, scales := make([]int32, cols), make([]float32, cols/groupSize)
	for g := range scales {
		start, maxAbs := g*groupSize, float32(0)
		for _, value := range x[start : start+groupSize] {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, ErrInvalidInput
			}
			if a := float32(math.Abs(float64(value))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := float32(1)
		if maxAbs > 1e-20 {
			scale = maxAbs / float32(limit)
		}
		scales[g] = scale
		for i, value := range x[start : start+groupSize] {
			q := int(math.RoundToEven(float64(value / scale)))
			if q < -limit {
				q = -limit
			}
			if q > limit {
				q = limit
			}
			qx[start+i] = int32(q)
		}
	}
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var sum float32
		for group := 0; group < cols/Affine3GroupSize; group++ {
			base := (row*(cols/Affine3GroupSize) + group) * Affine3GroupBytes
			weightScale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
			minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
			halfCount := 1
			if mode == ActivationQ15Group16 {
				halfCount = 2
			}
			for half := 0; half < halfCount; half++ {
				start := group*Affine3GroupSize + half*groupSize
				var dot, activationSum int64
				for i := 0; i < groupSize; i++ {
					q := int64(unpackBits(packed[base+4:base+16], (half*groupSize+i)*3, 3))
					a := int64(qx[start+i])
					dot += q * a
					activationSum += a
				}
				contribution := float32(activationSum)*minimum + float32(dot)*weightScale
				sum += contribution * scales[start/groupSize]
			}
		}
		out[row] = sum
	}
	return out, nil
}

// EncodeAffine4_64 stores 64 unsigned 4-bit codes with an FP16 scale and
// minimum: 36 bytes per group (4.5 bits per weight). Four deterministic
// least-squares passes fit the affine parameters before FP16 requantization.
func EncodeAffine4_64(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%Affine4GroupSize != 0 {
		return nil, fmt.Errorf("%w: Affine4_64 weight count must be a positive multiple of 64", ErrInvalidInput)
	}
	out := make([]byte, len(src)/Affine4GroupSize*Affine4GroupBytes)
	for group := 0; group < len(src)/Affine4GroupSize; group++ {
		values := src[group*Affine4GroupSize : (group+1)*Affine4GroupSize]
		lo, hi := float32(math.Inf(1)), float32(math.Inf(-1))
		for i, value := range values {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, fmt.Errorf("%w: non-finite Affine4_64 weight at %d", ErrInvalidInput, group*Affine4GroupSize+i)
			}
			if value < lo {
				lo = value
			}
			if value > hi {
				hi = value
			}
		}
		scale := float32(1)
		if hi > lo {
			scale = (hi - lo) / 15
		}
		minimum := lo
		var codes [Affine4GroupSize]int
		for pass := 0; pass < 4; pass++ {
			if scale <= 0 {
				scale = 1
			}
			for i, value := range values {
				q := int(math.RoundToEven(float64((value - minimum) / scale)))
				if q < 0 {
					q = 0
				}
				if q > 15 {
					q = 15
				}
				codes[i] = q
			}
			var sx, sy, sxx, sxy float64
			for i, q := range codes {
				x, y := float64(q), float64(values[i])
				sx += x
				sy += y
				sxx += x * x
				sxy += x * y
			}
			den := float64(Affine4GroupSize)*sxx - sx*sx
			if den > 1e-20 {
				scale = float32((float64(Affine4GroupSize)*sxy - sx*sy) / den)
				minimum = float32((sy - float64(scale)*sx) / float64(Affine4GroupSize))
			}
		}
		if scale <= 0 {
			scale = 1
		}
		sh, mh := float32ToHalf(scale), float32ToHalf(minimum)
		minimumWasNonZero := minimum != 0
		scale, minimum = halfToFloat(sh), halfToFloat(mh)
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) || (minimumWasNonZero && minimum == 0) {
			return nil, fmt.Errorf("%w: Affine4_64 FP16 parameters invalid in group %d", ErrInvalidInput, group)
		}
		base := group * Affine4GroupBytes
		binary.LittleEndian.PutUint16(out[base:], sh)
		binary.LittleEndian.PutUint16(out[base+2:], mh)
		for i, value := range values {
			q := int(math.RoundToEven(float64((value - minimum) / scale)))
			if q < 0 {
				q = 0
			}
			if q > 15 {
				q = 15
			}
			packBits(out[base+4:base+36], i*4, 4, uint32(q))
		}
	}
	return out, nil
}

// DecodeAffine4_64 expands complete 64-weight affine groups.
func DecodeAffine4_64(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%Affine4GroupBytes != 0 {
		return nil, fmt.Errorf("%w: Affine4_64 packed length must be a positive multiple of 36", ErrInvalidInput)
	}
	out := make([]float32, len(packed)/Affine4GroupBytes*Affine4GroupSize)
	for group := 0; group < len(packed)/Affine4GroupBytes; group++ {
		base := group * Affine4GroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: invalid Affine4_64 parameters in group %d", ErrInvalidInput, group)
		}
		for i := 0; i < Affine4GroupSize; i++ {
			q := unpackBits(packed[base+4:base+36], i*4, 4)
			out[group*Affine4GroupSize+i] = minimum + float32(q)*scale
		}
	}
	return out, nil
}

// MatVecAffine4_64 follows the v7 activation grouping exactly. Q8x32 splits
// each 64-weight group into two 32-value halves; Q15x16 splits it into four
// 16-value halves. Every half gets its own integer dot/sum and activation scale.
func MatVecAffine4_64(packed []byte, rows, cols int, x []float32, mode ActivationMode) ([]float32, error) {
	maxInt := int(^uint(0) >> 1)
	if rows <= 0 || cols <= 0 || cols%Affine4GroupSize != 0 || rows > maxInt/cols || len(x) != cols || (mode != ActivationQ8Group32 && mode != ActivationQ15Group16) {
		return nil, fmt.Errorf("%w: Affine4_64 matrix=%dx%d input=%d packed=%d mode=%d", ErrInvalidInput, rows, cols, len(x), len(packed), mode)
	}
	groups := rows * (cols / Affine4GroupSize)
	if groups > maxInt/Affine4GroupBytes {
		return nil, fmt.Errorf("%w: Affine4_64 packed size overflows int", ErrInvalidInput)
	}
	wantBytes := groups * Affine4GroupBytes
	if len(packed) != wantBytes {
		return nil, fmt.Errorf("%w: Affine4_64 packed length %d, want %d", ErrInvalidInput, len(packed), wantBytes)
	}
	groupSize, limit := 32, 127
	if mode == ActivationQ15Group16 {
		groupSize, limit = 16, 32767
	}
	qx, scales := make([]int32, cols), make([]float32, cols/groupSize)
	for group := range scales {
		start, maxAbs := group*groupSize, float32(0)
		for _, value := range x[start : start+groupSize] {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return nil, ErrInvalidInput
			}
			if a := float32(math.Abs(float64(value))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := float32(1)
		if maxAbs > 1e-20 {
			scale = maxAbs / float32(limit)
		}
		scales[group] = scale
		for i, value := range x[start : start+groupSize] {
			q := int(math.RoundToEven(float64(value / scale)))
			if q < -limit {
				q = -limit
			}
			if q > limit {
				q = limit
			}
			qx[start+i] = int32(q)
		}
	}
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var sum float32
		for group := 0; group < cols/Affine4GroupSize; group++ {
			base := (row*(cols/Affine4GroupSize) + group) * Affine4GroupBytes
			weightScale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
			minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
			if weightScale <= 0 || math.IsNaN(float64(weightScale)) || math.IsInf(float64(weightScale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
				return nil, fmt.Errorf("%w: invalid Affine4_64 parameters at row %d group %d", ErrInvalidInput, row, group)
			}
			for half := 0; half < Affine4GroupSize/groupSize; half++ {
				start := group*Affine4GroupSize + half*groupSize
				var dot, activationSum int64
				for i := 0; i < groupSize; i++ {
					q := int64(unpackBits(packed[base+4:base+36], (half*groupSize+i)*4, 4))
					a := int64(qx[start+i])
					dot += q * a
					activationSum += a
				}
				contribution := float32(activationSum)*minimum + float32(dot)*weightScale
				sum += contribution * scales[start/groupSize]
			}
		}
		out[row] = sum
	}
	return out, nil
}

// EncodeBlock16Affine encodes 256 weights into a distinct experimental 3.5bpw
// layout. It is not GGUF Q3_K: each block stores FP16 bias/global scale, sixteen
// 6-bit local scales (one per 16 values), and 256 offset-binary 3-bit codes.
// Decoding is w = bias + globalScale*localScaleCode*(code-4), with q in [-4,3].
func EncodeBlock16Affine(src []float32) ([]byte, error) {
	importance := make([]float32, Block16AffineSize)
	for i := range importance {
		importance[i] = 1
	}
	return EncodeBlock16AffineWeighted(src, importance)
}

// EncodeBlock16AffineWeighted fits the experimental Block16Affine format with
// per-input-column importance weights. importance is one complete input row
// (its length must be a multiple of 256); it is reused for each matrix row.
// Values are non-negative finite mean-square activation weights. Zero entries
// are allowed, but the total importance and every fitted local group must have
// nonzero support where the corresponding weights vary.
func EncodeBlock16AffineWeighted(src, importance []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%Block16AffineSize != 0 {
		return nil, fmt.Errorf("%w: Block16Affine weight count must be a positive multiple of 256", ErrInvalidInput)
	}
	if len(importance) == 0 || len(importance)%Block16AffineSize != 0 || len(src)%len(importance) != 0 {
		return nil, fmt.Errorf("%w: Block16Affine importance width %d must be a positive multiple of 256 dividing weight count %d", ErrInvalidInput, len(importance), len(src))
	}
	var importanceTotal float64
	for i, weight := range importance {
		if weight < 0 || math.IsNaN(float64(weight)) || math.IsInf(float64(weight), 0) {
			return nil, fmt.Errorf("%w: invalid Block16Affine importance at column %d", ErrInvalidInput, i)
		}
		importanceTotal += float64(weight)
	}
	if importanceTotal <= 0 {
		return nil, fmt.Errorf("%w: Block16Affine importance must have positive total weight", ErrInvalidInput)
	}
	out := make([]byte, len(src)/Block16AffineSize*Block16AffineBytes)
	for block := 0; block < len(src)/Block16AffineSize; block++ {
		values := src[block*Block16AffineSize : (block+1)*Block16AffineSize]
		var weightedSum, weightSum float64
		for i, v := range values {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("%w: non-finite Block16Affine weight at %d", ErrInvalidInput, block*Block16AffineSize+i)
			}
			w := float64(importance[(block*Block16AffineSize+i)%len(importance)])
			weightedSum += w * float64(v)
			weightSum += w
		}
		if weightSum <= 0 {
			return nil, fmt.Errorf("%w: Block16Affine block %d has zero importance", ErrInvalidInput, block)
		}
		bias := float32(weightedSum / weightSum)
		biasHalf := float32ToHalf(bias)
		bias = halfToFloat(biasHalf)
		if math.IsNaN(float64(bias)) || math.IsInf(float64(bias), 0) {
			return nil, fmt.Errorf("%w: Block16Affine bias cannot be represented as FP16 in block %d", ErrInvalidInput, block)
		}

		var localScales [16]float64
		var codes [Block16AffineSize]int
		maxScale := float64(0)
		for group := 0; group < 16; group++ {
			v := values[group*16 : (group+1)*16]
			residual := [16]float64{}
			weights := [16]float64{}
			maxAbs := float64(0)
			for i, x := range v {
				residual[i] = float64(x - bias)
				weights[i] = float64(importance[(block*Block16AffineSize+group*16+i)%len(importance)])
				if weights[i] > 0 {
					if a := math.Abs(residual[i]); a > maxAbs {
						maxAbs = a
					}
				}
			}
			var groupImportance float64
			for _, w := range weights {
				groupImportance += w
			}
			if maxAbs == 0 || groupImportance == 0 {
				continue
			}
			scale := maxAbs / 4
			for pass := 0; pass < 6; pass++ {
				var sq, sqq float64
				for i, x := range residual {
					q := int(math.RoundToEven(x / scale))
					if q < -4 {
						q = -4
					}
					if q > 3 {
						q = 3
					}
					codes[group*16+i] = q
					sq += weights[i] * x * float64(q)
					sqq += weights[i] * float64(q*q)
				}
				if sqq > 0 {
					fitted := sq / sqq
					if fitted > 0 && !math.IsInf(fitted, 0) && !math.IsNaN(fitted) {
						scale = fitted
					}
				}
			}
			localScales[group] = scale
			if scale > maxScale {
				maxScale = scale
			}
		}

		global := float32(1)
		if maxScale > 0 {
			global = float32(maxScale / 63)
		}
		globalHalf := float32ToHalf(global)
		global = halfToFloat(globalHalf)
		if global <= 0 || math.IsNaN(float64(global)) || math.IsInf(float64(global), 0) {
			return nil, fmt.Errorf("%w: Block16Affine global scale cannot be represented as FP16 in block %d", ErrInvalidInput, block)
		}
		var localCodes [16]uint8
		for group, scale := range localScales {
			if scale <= 0 {
				continue
			}
			code := int(math.RoundToEven(scale / float64(global)))
			if code < 1 {
				code = 1
			}
			if code > 63 {
				code = 63
			}
			localCodes[group] = uint8(code)
			storedScale := float64(global) * float64(code)
			for i := 0; i < 16; i++ {
				q := int(math.RoundToEven(float64(values[group*16+i]-bias) / storedScale))
				if q < -4 {
					q = -4
				}
				if q > 3 {
					q = 3
				}
				codes[group*16+i] = q
			}
		}

		base := block * Block16AffineBytes
		binary.LittleEndian.PutUint16(out[base:], globalHalf)
		binary.LittleEndian.PutUint16(out[base+2:], biasHalf)
		for i, code := range localCodes {
			packBits(out[base+4:base+16], i*6, 6, uint32(code))
		}
		for i, q := range codes {
			packBits(out[base+16:base+112], i*3, 3, uint32(q+4))
		}
	}
	return out, nil
}

// DecodeBlock16Affine decodes the experimental 256-value superblock format.
func DecodeBlock16Affine(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%Block16AffineBytes != 0 {
		return nil, fmt.Errorf("%w: Block16Affine packed length must be a positive multiple of 112", ErrInvalidInput)
	}
	out := make([]float32, len(packed)/Block16AffineBytes*Block16AffineSize)
	for block := 0; block < len(packed)/Block16AffineBytes; block++ {
		base := block * Block16AffineBytes
		global := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		bias := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if global <= 0 || math.IsNaN(float64(global)) || math.IsInf(float64(global), 0) || math.IsNaN(float64(bias)) || math.IsInf(float64(bias), 0) {
			return nil, fmt.Errorf("%w: invalid Block16Affine FP16 parameters in block %d", ErrInvalidInput, block)
		}
		for i := 0; i < Block16AffineSize; i++ {
			group := i / 16
			local := unpackBits(packed[base+4:base+16], group*6, 6)
			code := unpackBits(packed[base+16:base+112], i*3, 3)
			out[block*Block16AffineSize+i] = bias + global*float32(local)*float32(int(code)-4)
		}
	}
	return out, nil
}

// MatVecBlock16Affine computes a reference matrix-vector product using the
// exact signed Q8x32 or Q15x16 activation quantization used by native v7.
func MatVecBlock16Affine(packed []byte, rows, cols int, x []float32, mode ActivationMode) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%Block16AffineSize != 0 || rows > int(^uint(0)>>1)/cols || len(x) != cols || len(packed) != rows*cols/Block16AffineSize*Block16AffineBytes || (mode != ActivationQ8Group32 && mode != ActivationQ15Group16) {
		return nil, fmt.Errorf("%w: Block16Affine matrix=%dx%d input=%d packed=%d mode=%d", ErrInvalidInput, rows, cols, len(x), len(packed), mode)
	}
	qx := make([]int32, cols)
	groupSize, limit := 32, 127
	if mode == ActivationQ15Group16 {
		groupSize, limit = 16, 32767
	}
	activationScales := make([]float32, cols/groupSize)
	for group := range activationScales {
		start := group * groupSize
		maxAbs := float32(0)
		for _, v := range x[start : start+groupSize] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, ErrInvalidInput
			}
			if a := float32(math.Abs(float64(v))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := float32(1)
		if maxAbs > 1e-20 {
			scale = maxAbs / float32(limit)
		}
		activationScales[group] = scale
		for i, v := range x[start : start+groupSize] {
			q := int(math.RoundToEven(float64(v / scale)))
			if q < -limit {
				q = -limit
			}
			if q > limit {
				q = limit
			}
			qx[start+i] = int32(q)
		}
	}
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var sum float32
		for block := 0; block < cols/Block16AffineSize; block++ {
			base := (row*(cols/Block16AffineSize) + block) * Block16AffineBytes
			global := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
			bias := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
			for group := 0; group < 16; group++ {
				start := block*Block16AffineSize + group*16
				activationGroup := start / groupSize
				var dot, activationSum int64
				for i := 0; i < 16; i++ {
					q := int64(int(unpackBits(packed[base+16:base+112], (group*16+i)*3, 3)) - 4)
					a := int64(qx[start+i])
					dot += q * a
					activationSum += a
				}
				local := float32(unpackBits(packed[base+4:base+16], group*6, 6))
				weightScale := global * local
				contribution := float32(activationSum)*bias + float32(dot)*weightScale
				// Q8x32 activation groups span two 16-value weight groups; Q15x16
				// has one activation scale per weight group.
				sum += contribution * activationScales[activationGroup]
			}
		}
		out[row] = sum
	}
	return out, nil
}

func packBits(dst []byte, bitOffset, width int, value uint32) {
	for bit := 0; bit < width; bit++ {
		if value&(1<<uint(bit)) != 0 {
			pos := bitOffset + bit
			dst[pos/8] |= 1 << uint(pos%8)
		}
	}
}

func unpackBits(src []byte, bitOffset, width int) uint32 {
	var value uint32
	for bit := 0; bit < width; bit++ {
		pos := bitOffset + bit
		if src[pos/8]&(1<<uint(pos%8)) != 0 {
			value |= 1 << uint(bit)
		}
	}
	return value
}

// MatVec computes one row-major matrix-vector product. Each 32-value weight
// group is dotted with activations quantized exactly as the selected v7 path.
func MatVec(packed []byte, rows, cols int, x []float32, mode ActivationMode) ([]float32, error) {
	if rows <= 0 || cols <= 0 || cols%GroupSize != 0 || len(x) != cols || len(packed) != rows*cols/GroupSize*GroupBytes {
		return nil, fmt.Errorf("%w: matrix=%dx%d input=%d packed=%d", ErrInvalidInput, rows, cols, len(x), len(packed))
	}
	if mode != ActivationQ8Group32 && mode != ActivationQ15Group16 {
		return nil, fmt.Errorf("%w: activation mode %d", ErrInvalidInput, mode)
	}
	qx := make([]int32, cols)
	activationScale := make([]float32, cols/16)
	if mode == ActivationQ8Group32 {
		for g := 0; g < cols/GroupSize; g++ {
			maxAbs := float32(0)
			for _, v := range x[g*32 : (g+1)*32] {
				if a := float32(math.Abs(float64(v))); a > maxAbs {
					maxAbs = a
				}
			}
			s := float32(1)
			if maxAbs > 1e-20 {
				s = maxAbs / 127
			}
			activationScale[g] = s
			for i, v := range x[g*32 : (g+1)*32] {
				q := int(math.RoundToEven(float64(v / s)))
				if q < -127 {
					q = -127
				}
				if q > 127 {
					q = 127
				}
				qx[g*32+i] = int32(q)
			}
		}
	} else {
		for g := 0; g < cols/16; g++ {
			maxAbs := float32(0)
			for _, v := range x[g*16 : (g+1)*16] {
				if a := float32(math.Abs(float64(v))); a > maxAbs {
					maxAbs = a
				}
			}
			s := float32(1)
			if maxAbs > 1e-20 {
				s = maxAbs / 32767
			}
			activationScale[g] = s
			for i, v := range x[g*16 : (g+1)*16] {
				q := int(math.RoundToEven(float64(v / s)))
				if q < -32767 {
					q = -32767
				}
				if q > 32767 {
					q = 32767
				}
				qx[g*16+i] = int32(q)
			}
		}
	}
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for g := 0; g < cols/GroupSize; g++ {
			scale := groupScale(packed, r*cols/GroupSize+g)
			if mode == ActivationQ8Group32 {
				var dot int64
				for i := 0; i < 32; i++ {
					dot += int64(weightCode(packed, r*cols/GroupSize+g, i)) * int64(qx[g*32+i])
				}
				factor := scale * activationScale[g]
				sum += float32(dot) * factor
			} else {
				for half := 0; half < 2; half++ {
					var dot int64
					for i := 0; i < 16; i++ {
						dot += int64(weightCode(packed, r*cols/GroupSize+g, half*16+i)) * int64(qx[g*32+half*16+i])
					}
					factor := scale * activationScale[g*2+half]
					sum += float32(dot) * factor
				}
			}
		}
		out[r] = sum
	}
	return out, nil
}

func groupScale(p []byte, group int) float32 {
	return halfToFloat(binary.LittleEndian.Uint16(p[group*GroupBytes:]))
}

func weightCode(p []byte, group, index int) int32 {
	base := group*GroupBytes + 2
	bi, bit := index/8, uint(index%8)
	var code byte
	for plane := 0; plane < 3; plane++ {
		if p[base+plane*4+bi]&(1<<bit) != 0 {
			code |= 1 << plane
		}
	}
	return int32(code) - 3
}

func float32ToHalf(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16((b >> 16) & 0x8000)
	exp := int((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		rounded := (mant + (1 << (shift - 1)) - 1 + ((mant >> shift) & 1)) >> shift
		return sign | uint16(rounded)
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	rounded := mant + 0xfff + ((mant >> 13) & 1)
	if rounded&0x800000 != 0 {
		rounded = 0
		exp++
		if exp >= 31 {
			return sign | 0x7c00
		}
	}
	return sign | uint16(exp<<10) | uint16(rounded>>13)
}

func halfToFloat(h uint16) float32 {
	s := uint32(h&0x8000) << 16
	e := (h >> 10) & 31
	m := uint32(h & 1023)
	var bits uint32
	if e == 0 {
		if m == 0 {
			bits = s
		} else {
			exp := int32(-14)
			for m&0x400 == 0 {
				m <<= 1
				exp--
			}
			m &= 0x3ff
			bits = s | uint32(exp+127)<<23 | m<<13
		}
	} else if e == 31 {
		bits = s | 0x7f800000 | m<<13
	} else {
		bits = s | uint32(e+112)<<23 | m<<13
	}
	return math.Float32frombits(bits)
}
