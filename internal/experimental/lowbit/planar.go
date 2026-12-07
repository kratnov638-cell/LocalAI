package lowbit

import (
	"encoding/binary"
	"fmt"
	"math"
)

// TranscodeAffine3_32Planar converts the reference Affine3_32 layout into an
// AVX2-friendly 3-plane layout without changing group size or packed size.
// Each 16-byte group remains [fp16 scale][fp16 minimum][plane0][plane1][plane2],
// where each plane is a 32-bit little-endian bitset over the 32 code positions.
// The source GGUF and the original packed bytes are never modified.
func TranscodeAffine3_32Planar(packed []byte) ([]byte, error) {
	if len(packed) == 0 || len(packed)%Affine3GroupBytes != 0 {
		return nil, fmt.Errorf("%w: Affine3_32 planar source length must be a positive multiple of 16", ErrInvalidInput)
	}
	out := make([]byte, len(packed))
	for group := 0; group < len(packed)/Affine3GroupBytes; group++ {
		base := group * Affine3GroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: invalid Affine3_32 planar source parameters in group %d", ErrInvalidInput, group)
		}
		copy(out[base:base+4], packed[base:base+4])
		for i := 0; i < Affine3GroupSize; i++ {
			code := unpackBits(packed[base+4:base+Affine3GroupBytes], i*3, 3)
			mask := byte(1 << uint(i&7))
			byteIndex := i >> 3
			for plane := 0; plane < 3; plane++ {
				if code&(1<<uint(plane)) != 0 {
					out[base+4+plane*4+byteIndex] |= mask
				}
			}
		}
	}
	return out, nil
}

// DecodeAffine3_32Planar decodes the AVX2-friendly 3-plane representation.
func DecodeAffine3_32Planar(packed []byte) ([]float32, error) {
	if len(packed) == 0 || len(packed)%Affine3GroupBytes != 0 {
		return nil, fmt.Errorf("%w: Affine3_32 planar length must be a positive multiple of 16", ErrInvalidInput)
	}
	out := make([]float32, len(packed)/Affine3GroupBytes*Affine3GroupSize)
	for group := 0; group < len(packed)/Affine3GroupBytes; group++ {
		base := group * Affine3GroupBytes
		scale := halfToFloat(binary.LittleEndian.Uint16(packed[base:]))
		minimum := halfToFloat(binary.LittleEndian.Uint16(packed[base+2:]))
		if scale <= 0 || math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) || math.IsNaN(float64(minimum)) || math.IsInf(float64(minimum), 0) {
			return nil, fmt.Errorf("%w: invalid Affine3_32 planar parameters in group %d", ErrInvalidInput, group)
		}
		for i := 0; i < Affine3GroupSize; i++ {
			mask := byte(1 << uint(i&7))
			byteIndex := i >> 3
			var code uint32
			for plane := 0; plane < 3; plane++ {
				if packed[base+4+plane*4+byteIndex]&mask != 0 {
					code |= 1 << uint(plane)
				}
			}
			out[group*Affine3GroupSize+i] = minimum + float32(code)*scale
		}
	}
	return out, nil
}
