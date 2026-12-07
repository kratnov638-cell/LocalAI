package model

import "math"

// ropeTable caches the position-dependent rotary coefficients shared by every
// attention head and layer. The table is deliberately bounded: very long
// contexts fall back to on-demand trigonometry rather than reserving excessive
// memory during model construction.
type ropeTable struct {
	half int
	cos  []float32
	sin  []float32
}

const maxRopeTableBytes = uint64(64 << 20)

func newRopeTable(maxSeq int, inverseFrequencies []float64, angleDivisor float64) *ropeTable {
	half := len(inverseFrequencies)
	if maxSeq < 1 || half < 1 || uint64(maxSeq) > (maxRopeTableBytes/8)/uint64(half) {
		return nil
	}
	n := maxSeq * half
	t := &ropeTable{half: half, cos: make([]float32, n), sin: make([]float32, n)}
	for position := 0; position < maxSeq; position++ {
		base := position * half
		for i, inv := range inverseFrequencies {
			angle := float64(position) * inv
			if angleDivisor > 1 {
				angle /= angleDivisor
			}
			t.cos[base+i] = float32(math.Cos(angle))
			t.sin[base+i] = float32(math.Sin(angle))
		}
	}
	return t
}

func (r *ropeTable) coefficients(position, index int) (float32, float32, bool) {
	if r == nil || position < 0 || position >= len(r.cos)/r.half || index < 0 || index >= r.half {
		return 0, 0, false
	}
	off := position*r.half + index
	return r.cos[off], r.sin[off], true
}
