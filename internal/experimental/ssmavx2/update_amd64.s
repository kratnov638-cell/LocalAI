#include "textflag.h"

TEXT ·avx2Probe(SB), NOSPLIT, $0-0
	VZEROUPPER
	RET

TEXT ·probeArgs(SB), NOSPLIT, $0-80
	MOVQ state+0(FP), AX
	MOVQ core+8(FP), BX
	MOVQ predicted+16(FP), CX
	MOVQ delta+24(FP), DX
	MOVQ keyDim+56(FP), R8
	MOVQ valueDim+64(FP), R9
	MOVSS factor+72(FP), X0
	MOVSS X0, (AX)
	MOVL R8, (BX)
	MOVL R9, (CX)
	MOVSS beta+76(FP), X0
	MOVSS X0, (DX)
	RET

TEXT ·probeStore(SB), NOSPLIT, $0-8
	MOVQ dst+0(FP), AX
	VXORPS Y0, Y0, Y0
	VMOVUPS Y0, (AX)
	VZEROUPPER
	RET

TEXT ·probeStoreCX(SB), NOSPLIT, $0-8
	MOVQ dst+0(FP), CX
	VXORPS Y0, Y0, Y0
	VMOVUPS Y0, (CX)
	VZEROUPPER
	RET

TEXT ·probeMul(SB), NOSPLIT, $0-8
	MOVQ dst+0(FP), CX
	MOVL $0x3f800000, AX
	MOVD AX, X7
	VBROADCASTSS X7, Y7
	VXORPS Y3, Y3, Y3
	VMULPS Y7, Y3, Y4
	VMOVUPS Y4, (CX)
	VZEROUPPER
	RET

TEXT ·probeDeltaMath(SB), NOSPLIT, $0-24
	MOVQ v+8(FP), AX
	MOVQ predicted+16(FP), BX
	MOVQ dst+0(FP), CX
	VMOVUPS (AX), Y1
	VMOVUPS (BX), Y2
	VSUBPS Y2, Y1, Y3
	MOVL $0x3f800000, DX
	MOVD DX, X7
	VBROADCASTSS X7, Y7
	VMULPS Y7, Y3, Y4
	VZEROUPPER
	RET

TEXT ·probeDeltaLowStore(SB), NOSPLIT, $0-24
	MOVQ v+8(FP), AX
	MOVQ predicted+16(FP), BX
	MOVQ dst+0(FP), CX
	VMOVUPS (AX), Y1
	VMOVUPS (BX), Y2
	VSUBPS Y2, Y1, Y3
	MOVL $0x3f800000, DX
	MOVD DX, X7
	VBROADCASTSS X7, Y7
	VMULPS Y7, Y3, Y4
	VMOVUPS X4, (CX)
	VZEROUPPER
	RET

TEXT ·probeDeltaHighStore(SB), NOSPLIT, $0-24
	MOVQ v+8(FP), AX
	MOVQ predicted+16(FP), BX
	MOVQ dst+0(FP), CX
	VMOVUPS (AX), Y1
	VMOVUPS (BX), Y2
	VSUBPS Y2, Y1, Y3
	MOVL $0x3f800000, DX
	MOVD DX, X7
	VBROADCASTSS X7, Y7
	VMULPS Y7, Y3, Y4
	VEXTRACTF128 $1, Y4, X5
	VMOVUPS X5, 16(CX)
	VZEROUPPER
	RET

TEXT ·probeArgsFrame(SB), NOSPLIT, $8-80
	MOVQ R15, 0(SP)
	MOVQ state+0(FP), AX
	MOVQ AX, ·zzArgs+0(SB)
	MOVQ core+8(FP), AX
	MOVQ AX, ·zzArgs+8(SB)
	MOVQ predicted+16(FP), AX
	MOVQ AX, ·zzArgs+16(SB)
	MOVQ delta+24(FP), AX
	MOVQ AX, ·zzArgs+24(SB)
	MOVQ qv+32(FP), AX
	MOVQ AX, ·zzArgs+32(SB)
	MOVQ kv+40(FP), AX
	MOVQ AX, ·zzArgs+40(SB)
	MOVQ v+48(FP), AX
	MOVQ AX, ·zzArgs+48(SB)
	MOVQ keyDim+56(FP), AX
	MOVQ AX, ·zzArgs+56(SB)
	MOVQ valueDim+64(FP), AX
	MOVQ AX, ·zzArgs+64(SB)
	MOVSS factor+72(FP), X0
	MOVSS X0, ·zzArgs+72(SB)
	MOVSS beta+76(FP), X0
	MOVSS X0, ·zzArgs+76(SB)
	MOVQ 0(SP), R15
	RET

TEXT ·probeR8Frame(SB), NOSPLIT, $8-80
	MOVQ R15, 0(SP)
	MOVQ v+48(FP), R8
	MOVSS factor+72(FP), X6
	VBROADCASTSS X6, Y6
	VMOVSS beta+76(FP), X7
	VBROADCASTSS X7, Y7
	MOVQ R8, ·zzR8(SB)
	MOVQ 0(SP), R15
	VZEROUPPER
	RET

// func updateAVX2(state, core, predicted, delta, qv, kv, v *float32,
//     keyDim, valueDim int, factor, beta float32)
//
// Strip-mined across independent j columns (32-wide 4xYMM, 8-wide 1xYMM, 1-wide
// scalar tail) so each 32-column state strip (16 KiB for keyDim=128) stays hot
// in L1D across Phase 1 -> Phase 2 -> Phase 3 while predicted, delta, and core
// accumulate purely in registers. Uses VMULPS + VADDPS (never FMA) and visits
// i = 0 .. keyDim-1 in ascending order for 0-ULP bitwise parity with scalar Go.
TEXT ·updateAVX2(SB), NOSPLIT, $8-80
	MOVQ R15, 0(SP)
	MOVQ state+0(FP), AX
	MOVQ core+8(FP), BX
	MOVQ predicted+16(FP), CX
	MOVQ delta+24(FP), DX
	MOVQ qv+32(FP), SI
	MOVQ kv+40(FP), DI
	MOVQ v+48(FP), R8
	MOVQ keyDim+56(FP), R9
	MOVQ valueDim+64(FP), R10

	XORQ R13, R13

// ============================================================================
// 32-column strip loop (4 x YMM = 32 float32 lanes)
// ============================================================================
ssm_strip32_loop:
	LEAQ 32(R13), R15
	CMPQ R15, R10
	JG ssm_strip8_loop

	VMOVSS factor+72(FP), X6
	VBROADCASTSS X6, Y6
	VXORPS Y8, Y8, Y8
	VXORPS Y9, Y9, Y9
	VXORPS Y10, Y10, Y10
	VXORPS Y11, Y11, Y11

	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_strip32_p1:
	CMPQ R11, R9
	JGE ssm_strip32_p2
	VMOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0

	VMOVUPS 0(R12), Y1
	VMOVUPS 32(R12), Y2
	VMOVUPS 64(R12), Y3
	VMOVUPS 96(R12), Y4

	VMULPS Y6, Y1, Y1
	VMULPS Y6, Y2, Y2
	VMULPS Y6, Y3, Y3
	VMULPS Y6, Y4, Y4

	VMOVUPS Y1, 0(R12)
	VMOVUPS Y2, 32(R12)
	VMOVUPS Y3, 64(R12)
	VMOVUPS Y4, 96(R12)

	VMULPS Y0, Y1, Y1
	VMULPS Y0, Y2, Y2
	VMULPS Y0, Y3, Y3
	VMULPS Y0, Y4, Y4

	VADDPS Y1, Y8, Y8
	VADDPS Y2, Y9, Y9
	VADDPS Y3, Y10, Y10
	VADDPS Y4, Y11, Y11

	ADDQ R15, R12
	INCQ R11
	JMP ssm_strip32_p1

ssm_strip32_p2:
	LEAQ (CX)(R13*4), R15
	VMOVUPS Y8, 0(R15)
	VMOVUPS Y9, 32(R15)
	VMOVUPS Y10, 64(R15)
	VMOVUPS Y11, 96(R15)

	VMOVSS beta+76(FP), X7
	VBROADCASTSS X7, Y7

	LEAQ (R8)(R13*4), R15
	VMOVUPS 0(R15), Y1
	VMOVUPS 32(R15), Y2
	VMOVUPS 64(R15), Y3
	VMOVUPS 96(R15), Y4

	VSUBPS Y8, Y1, Y8
	VSUBPS Y9, Y2, Y9
	VSUBPS Y10, Y3, Y10
	VSUBPS Y11, Y4, Y11

	VMULPS Y7, Y8, Y8
	VMULPS Y7, Y9, Y9
	VMULPS Y7, Y10, Y10
	VMULPS Y7, Y11, Y11

	LEAQ (DX)(R13*4), R15
	VMOVUPS Y8, 0(R15)
	VMOVUPS Y9, 32(R15)
	VMOVUPS Y10, 64(R15)
	VMOVUPS Y11, 96(R15)

	LEAQ (BX)(R13*4), R15
	VMOVUPS 0(R15), Y12
	VMOVUPS 32(R15), Y13
	VMOVUPS 64(R15), Y14
	VMOVUPS 96(R15), Y7

	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_strip32_p3:
	CMPQ R11, R9
	JGE ssm_strip32_done
	VMOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0
	VMOVSS (SI)(R11*4), X1
	VBROADCASTSS X1, Y1

	VMOVUPS 0(R12), Y2
	VMOVUPS 32(R12), Y4
	VMULPS Y8, Y0, Y3
	VMULPS Y9, Y0, Y5
	VADDPS Y3, Y2, Y2
	VADDPS Y5, Y4, Y4
	VMOVUPS Y2, 0(R12)
	VMOVUPS Y4, 32(R12)
	VMULPS Y1, Y2, Y3
	VMULPS Y1, Y4, Y5
	VADDPS Y3, Y12, Y12
	VADDPS Y5, Y13, Y13

	VMOVUPS 64(R12), Y2
	VMOVUPS 96(R12), Y4
	VMULPS Y10, Y0, Y3
	VMULPS Y11, Y0, Y5
	VADDPS Y3, Y2, Y2
	VADDPS Y5, Y4, Y4
	VMOVUPS Y2, 64(R12)
	VMOVUPS Y4, 96(R12)
	VMULPS Y1, Y2, Y3
	VMULPS Y1, Y4, Y5
	VADDPS Y3, Y14, Y14
	VADDPS Y5, Y7, Y7

	ADDQ R15, R12
	INCQ R11
	JMP ssm_strip32_p3

ssm_strip32_done:
	LEAQ (BX)(R13*4), R15
	VMOVUPS Y12, 0(R15)
	VMOVUPS Y13, 32(R15)
	VMOVUPS Y14, 64(R15)
	VMOVUPS Y7, 96(R15)

	ADDQ $32, R13
	JMP ssm_strip32_loop

// ============================================================================
// 8-column strip loop (1 x YMM = 8 float32 lanes)
// ============================================================================
ssm_strip8_loop:
	LEAQ 8(R13), R15
	CMPQ R15, R10
	JG ssm_tail_loop

	VMOVSS factor+72(FP), X6
	VBROADCASTSS X6, Y6
	VXORPS Y8, Y8, Y8

	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_strip8_p1:
	CMPQ R11, R9
	JGE ssm_strip8_p2
	VMOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0
	VMOVUPS 0(R12), Y1
	VMULPS Y6, Y1, Y1
	VMOVUPS Y1, 0(R12)
	VMULPS Y0, Y1, Y2
	VADDPS Y2, Y8, Y8
	ADDQ R15, R12
	INCQ R11
	JMP ssm_strip8_p1

ssm_strip8_p2:
	VMOVUPS Y8, (CX)(R13*4)
	VMOVSS beta+76(FP), X7
	VBROADCASTSS X7, Y7
	VMOVUPS (R8)(R13*4), Y1
	VSUBPS Y8, Y1, Y8
	VMULPS Y7, Y8, Y8
	VMOVUPS Y8, (DX)(R13*4)

	VMOVUPS (BX)(R13*4), Y12
	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_strip8_p3:
	CMPQ R11, R9
	JGE ssm_strip8_done
	VMOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0
	VMOVSS (SI)(R11*4), X1
	VBROADCASTSS X1, Y1
	VMOVUPS 0(R12), Y2
	VMULPS Y8, Y0, Y3
	VADDPS Y3, Y2, Y2
	VMOVUPS Y2, 0(R12)
	VMULPS Y1, Y2, Y3
	VADDPS Y3, Y12, Y12
	ADDQ R15, R12
	INCQ R11
	JMP ssm_strip8_p3

ssm_strip8_done:
	VMOVUPS Y12, (BX)(R13*4)
	ADDQ $8, R13
	JMP ssm_strip8_loop

// ============================================================================
// 1-column scalar tail loop (XMM scalar lanes)
// ============================================================================
ssm_tail_loop:
	CMPQ R13, R10
	JGE ssm_done

	VMOVSS factor+72(FP), X6
	VXORPS X8, X8, X8

	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_tail_p1:
	CMPQ R11, R9
	JGE ssm_tail_p2
	VMOVSS (DI)(R11*4), X0
	VMOVSS 0(R12), X1
	VMULSS X6, X1, X1
	VMOVSS X1, 0(R12)
	VMULSS X0, X1, X2
	VADDSS X2, X8, X8
	ADDQ R15, R12
	INCQ R11
	JMP ssm_tail_p1

ssm_tail_p2:
	VMOVSS X8, (CX)(R13*4)
	VMOVSS beta+76(FP), X7
	VMOVSS (R8)(R13*4), X1
	VSUBSS X8, X1, X8
	VMULSS X7, X8, X8
	VMOVSS X8, (DX)(R13*4)

	VMOVSS (BX)(R13*4), X12
	LEAQ (AX)(R13*4), R12
	MOVQ R10, R15
	SHLQ $2, R15
	XORQ R11, R11

ssm_tail_p3:
	CMPQ R11, R9
	JGE ssm_tail_done
	VMOVSS (DI)(R11*4), X0
	VMOVSS (SI)(R11*4), X1
	VMOVSS 0(R12), X2
	VMULSS X8, X0, X3
	VADDSS X3, X2, X2
	VMOVSS X2, 0(R12)
	VMULSS X1, X2, X3
	VADDSS X3, X12, X12
	ADDQ R15, R12
	INCQ R11
	JMP ssm_tail_p3

ssm_tail_done:
	VMOVSS X12, (BX)(R13*4)
	INCQ R13
	JMP ssm_tail_loop

ssm_done:
	VZEROUPPER
	MOVQ 0(SP), R15
	RET
