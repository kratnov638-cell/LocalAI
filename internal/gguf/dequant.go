package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

func half(b []byte) float32 {
	v := binary.LittleEndian.Uint16(b)
	sign := 1.0
	if v&0x8000 != 0 {
		sign = -1
	}
	exp, frac := int((v>>10)&0x1f), int(v&0x03ff)
	switch exp {
	case 0:
		return float32(sign * math.Ldexp(float64(frac), -24))
	case 31:
		if frac == 0 {
			return float32(math.Inf(int(sign)))
		}
		return float32(math.NaN())
	default:
		return float32(sign * math.Ldexp(float64(1024+frac), exp-25))
	}
}

// Dequantize converts the supported GGML block encodings into row-major FP32.
// It is intentionally a correctness-first scalar implementation; hot AVX2
// kernels are added separately and must match this reference implementation.
func Dequantize(raw []byte, typ uint32, elements int) ([]float32, error) {
	block, bpb, err := blockLayout(typ)
	if err != nil {
		return nil, err
	}
	if elements < 0 || uint64(elements)%block != 0 {
		return nil, fmt.Errorf("%d elements are not divisible by block size %d", elements, block)
	}
	count := elements / int(block)
	if len(raw) != count*int(bpb) {
		return nil, fmt.Errorf("invalid tensor byte length: got %d, want %d", len(raw), count*int(bpb))
	}
	out := make([]float32, elements)
	if err := DequantizeInto(raw, typ, out); err != nil {
		return nil, err
	}
	return out, nil
}

// DequantizeInto decodes a packed tensor into caller-owned storage. dst is
// fully overwritten on success and must not alias raw. This lets decode paths
// reuse a single embedding row without allocating one float slice per token.
func DequantizeInto(raw []byte, typ uint32, dst []float32) error {
	block, bpb, err := blockLayout(typ)
	if err != nil {
		return err
	}
	if uint64(len(dst))%block != 0 {
		return fmt.Errorf("%d elements are not divisible by block size %d", len(dst), block)
	}
	count := len(dst) / int(block)
	if len(raw) != count*int(bpb) {
		return fmt.Errorf("invalid tensor byte length: got %d, want %d", len(raw), count*int(bpb))
	}
	for bi := 0; bi < count; bi++ {
		p := raw[bi*int(bpb) : (bi+1)*int(bpb)]
		row := dst[bi*int(block) : (bi+1)*int(block)]
		switch typ {
		case 0:
			for i := range row {
				row[i] = math.Float32frombits(binary.LittleEndian.Uint32(p[i*4:]))
			}
		case 1:
			for i := range row {
				row[i] = half(p[i*2:])
			}
		case 2:
			d := half(p)
			for i := 0; i < 16; i++ {
				v := p[2+i]
				row[i] = float32(int(v&15)-8) * d
				row[i+16] = float32(int(v>>4)-8) * d
			}
		case 3:
			d, m := half(p), half(p[2:])
			for i := 0; i < 16; i++ {
				v := p[4+i]
				row[i] = float32(v&15)*d + m
				row[i+16] = float32(v>>4)*d + m
			}
		case 6, 7:
			d := half(p)
			var m float32
			qho := 2
			if typ == 7 {
				m = half(p[2:])
				qho = 4
			}
			qh, qs := p[qho:qho+4], p[qho+4:qho+20]
			for i := 0; i < 32; i++ {
				lo := int(qs[i%16]>>uint((i/16)*4)) & 15
				hi := (int(qh[i/8]) >> uint(i%8)) & 1
				q := lo | (hi << 4)
				if typ == 6 {
					row[i] = float32(q-16) * d
				} else {
					row[i] = float32(q)*d + m
				}
			}
		case 8:
			d := half(p)
			for i := 0; i < 32; i++ {
				row[i] = float32(int8(p[2+i])) * d
			}
		case 12, 13:
			d, dmin := half(p), half(p[2:])
			scales := p[4:16]
			for group := 0; group < 8; group++ {
				var sc, mn byte
				if group < 4 {
					sc = scales[group] & 63
					mn = scales[group+4] & 63
				} else {
					sc = (scales[group+4] & 15) | ((scales[group-4] >> 6) << 4)
					mn = (scales[group+4] >> 4) | ((scales[group] >> 6) << 4)
				}
				for j := 0; j < 32; j++ {
					var q int
					if typ == 12 {
						v := p[16+(group/2)*32+j]
						if group%2 == 0 {
							q = int(v & 15)
						} else {
							q = int(v >> 4)
						}
					} else {
						v := p[48+(group/2)*32+j]
						if group%2 == 0 {
							q = int(v & 15)
						} else {
							q = int(v >> 4)
						}
						q |= int((p[16+j]>>uint(group))&1) << 4
					}
					row[group*32+j] = float32(q)*(d*float32(sc)) - dmin*float32(mn)
				}
			}
		case 14:
			for h := 0; h < 2; h++ {
				ql := p[h*64 : h*64+64]
				qh := p[128+h*32 : 128+(h+1)*32]
				si := p[192+h*8 : 192+(h+1)*8]
				d := half(p[208:])
				for quad := 0; quad < 4; quad++ {
					for j := 0; j < 32; j++ {
						idx := j % 32
						lo := ql[(quad%2)*32+idx]
						hi := qh[idx]
						var q int
						switch quad {
						case 0:
							q = int(lo&15) | int(hi&3)<<4
						case 1:
							q = int(lo&15) | int((hi>>2)&3)<<4
						case 2:
							q = int(lo>>4) | int((hi>>4)&3)<<4
						case 3:
							q = int(lo>>4) | int((hi>>6)&3)<<4
						}
						scale := int8(si[quad*2+j/16])
						row[h*128+quad*32+j] = float32(q-32) * d * float32(scale)
					}
				}
			}
		default:
			return errors.New("unsupported GGML type")
		}
	}
	return nil
}
