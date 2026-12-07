// Package q3kref contains an isolated Go reference implementation of the
// 256-element GGML Q3_K block layout (type 11). It is not wired into GGUF or
// any production inference path.
//
// The decoder follows the public GGML block_q3_K layout exactly. Encode uses
// a deterministic, local least-squares scale fit; it intentionally does not
// claim bit-for-bit equivalence with GGML's optimizer, whose weighted
// make_qx_quants search is more elaborate. The resulting bytes use the same
// on-disk format and are decoded by Decode.
package q3kref

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

const (
	BlockValues = 256
	BlockBytes  = 110

	hmaskOffset  = 0
	qsOffset     = 32
	scalesOffset = 96
	dOffset      = 108
)

var ErrInvalidInput = errors.New("q3kref: invalid input")

// Encode quantizes src into consecutive official-layout Q3_K blocks. The
// input length must be a multiple of 256. NaN and infinity are rejected.
func Encode(src []float32) ([]byte, error) {
	if len(src) == 0 || len(src)%BlockValues != 0 {
		return nil, fmt.Errorf("%w: source length %d is not a positive multiple of %d", ErrInvalidInput, len(src), BlockValues)
	}
	for i, v := range src {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("%w: non-finite source value at %d", ErrInvalidInput, i)
		}
	}

	out := make([]byte, len(src)/BlockValues*BlockBytes)
	for block := 0; block < len(src)/BlockValues; block++ {
		if err := encodeBlock(src[block*BlockValues:(block+1)*BlockValues], out[block*BlockBytes:(block+1)*BlockBytes]); err != nil {
			return nil, fmt.Errorf("block %d: %w", block, err)
		}
	}
	return out, nil
}

// Decode expands one or more consecutive 110-byte Q3_K blocks into FP32.
func Decode(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%BlockBytes != 0 {
		return nil, fmt.Errorf("%w: packed length %d is not a positive multiple of %d", ErrInvalidInput, len(packed), BlockBytes)
	}
	out := make([]float32, len(packed)/BlockBytes*BlockValues)
	for block := 0; block < len(packed)/BlockBytes; block++ {
		blockData := packed[block*BlockBytes : (block+1)*BlockBytes]
		d := halfToFloat(binary.LittleEndian.Uint16(blockData[dOffset:]))
		if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) {
			return nil, fmt.Errorf("%w: non-finite FP16 block scale in block %d", ErrInvalidInput, block)
		}
		decodeBlock(blockData, out[block*BlockValues:(block+1)*BlockValues])
	}
	return out, nil
}

func encodeBlock(x []float32, dst []byte) error {
	var local [16]float64
	var codes [16]int
	maxLocal := 0.0
	for g := 0; g < 16; g++ {
		v := x[g*16 : (g+1)*16]
		// Initialize from the asymmetric signed Q3 range [-4, 3].
		neg, pos := 0.0, 0.0
		for _, z := range v {
			if float64(z) < neg {
				neg = float64(z)
			}
			if float64(z) > pos {
				pos = float64(z)
			}
		}
		s := math.Max(-neg/4, pos/3)
		if s == 0 {
			local[g] = 0
			continue
		}
		// Refine the positive local scale by least squares for the clamped
		// integer levels. The bounded iterations make Encode deterministic.
		for iter := 0; iter < 4; iter++ {
			var xy, yy float64
			for _, z := range v {
				q := clampInt(roundEven(float64(z)/s), -4, 3)
				xy += float64(z) * float64(q)
				yy += float64(q * q)
			}
			if yy > 0 {
				s = math.Max(0, xy/yy)
			}
		}
		local[g] = s
		if s > maxLocal {
			maxLocal = s
		}
	}

	// Q3_K stores 16 local scales as signed six-bit values in [-32,31],
	// reconstructed as d * (storedValue - 32). For this non-negative scale
	// fitter the useful range is [0,31].
	d := float32(0)
	if maxLocal > 0 {
		d = float32(maxLocal / 31)
	}
	dHalf := float32ToHalf(d)
	d = halfToFloat(dHalf)
	if math.IsInf(float64(d), 0) || math.IsNaN(float64(d)) || (maxLocal > 0 && d <= 0) {
		return fmt.Errorf("%w: block scale is outside the finite nonzero FP16 range", ErrInvalidInput)
	}
	binary.LittleEndian.PutUint16(dst[dOffset:], dHalf)
	if d > 0 {
		for g := 0; g < 16; g++ {
			codes[g] = clampInt(roundEven(local[g]/float64(d)), 0, 31)
		}
	}
	packScales(dst[scalesOffset:scalesOffset+12], codes[:])

	for i, value := range x {
		g := i / 16
		scale := float64(d) * float64(codes[g])
		q := 0
		if scale > 0 {
			q = clampInt(roundEven(float64(value)/scale), -4, 3)
		}
		setQ3Code(dst, i, q)
	}
	return nil
}

func decodeBlock(src []byte, dst []float32) {
	d := halfToFloat(binary.LittleEndian.Uint16(src[dOffset:]))
	var scales [16]int
	unpackScales(src[scalesOffset:scalesOffset+12], scales[:])
	for i := 0; i < BlockValues; i++ {
		q := getQ3Code(src, i)
		dst[i] = d * float32(scales[i/16]) * float32(q)
	}
}

// qs stores four 2-bit planes per byte: for each 128-value half, a byte
// carries positions lane, lane+32, lane+64 and lane+96. hmask carries the
// corresponding sign/high bit, with one bit per 32-value quarter.
func setQ3Code(block []byte, index, q int) {
	chunk := index / 128
	lane := index % 32
	quarter := (index % 128) / 32
	pos := qsOffset + chunk*32 + lane
	block[pos] |= byte(q&3) << uint(quarter*2)
	if q >= 0 {
		block[hmaskOffset+lane] |= 1 << uint(index/32)
	}
}

func getQ3Code(block []byte, index int) int {
	chunk := index / 128
	lane := index % 32
	quarter := (index % 128) / 32
	packed := block[qsOffset+chunk*32+lane]
	q := int((packed >> uint(quarter*2)) & 3)
	if block[hmaskOffset+lane]&(1<<uint(index/32)) == 0 {
		q -= 4
	}
	return q
}

// The 16 unsigned six-bit scale payloads are (signedScale + 32). Payloads
// 0..7 occupy low nibbles in scales[0..7], payloads 8..15 occupy high
// nibbles there. Their two high bits are interleaved in scales[8..11].
func packScales(dst []byte, signed []int) {
	for i := 0; i < 16; i++ {
		u := byte(clampInt(signed[i]+32, 0, 63))
		if i < 8 {
			dst[i] |= u & 0x0f
		} else {
			dst[i-8] |= (u & 0x0f) << 4
		}
		dst[8+i%4] |= (u >> 4) << uint(2*(i/4))
	}
}

func unpackScales(src []byte, signed []int) {
	for i := 0; i < 16; i++ {
		var low byte
		if i < 8 {
			low = src[i] & 0x0f
		} else {
			low = src[i-8] >> 4
		}
		hi := (src[8+i%4] >> uint(2*(i/4))) & 3
		signed[i] = int(low|(hi<<4)) - 32
	}
}

func roundEven(v float64) int { return int(math.RoundToEven(v)) }

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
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
