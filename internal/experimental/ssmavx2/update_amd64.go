//go:build amd64

package ssmavx2

import "golang.org/x/sys/cpu"

func hasAVX2() bool { return cpu.X86.HasAVX && cpu.X86.HasAVX2 }

// updateAVX2 is implemented in Go assembler. Its vector operations deliberately
// use VMULPS followed by VADDPS, never FMA, to preserve scalar rounding points.
func updateAVX2(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32)

func avx2Probe()

func probeArgs(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32)

func probeStore(dst *float32)

func probeStoreCX(dst *float32)

func probeMul(dst *float32)

func probeDeltaMath(dst, v, predicted *float32)

func probeDeltaLowStore(dst, v, predicted *float32)

func probeDeltaHighStore(dst, v, predicted *float32)

func probeArgsFrame(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32)

func probeR8Frame(state, core, predicted, delta, qv, kv, v *float32, keyDim, valueDim int, factor, beta float32)
