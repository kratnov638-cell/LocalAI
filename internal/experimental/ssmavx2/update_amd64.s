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
	MOVSS beta+76(FP), X7
	VBROADCASTSS X7, Y7
	MOVQ R8, ·zzR8(SB)
	MOVQ 0(SP), R15
	VZEROUPPER
	RET

// func updateAVX2(state, core, predicted, delta, qv, kv, v *float32,
//     keyDim, valueDim int, factor, beta float32)
TEXT ·updateAVX2(SB), NOSPLIT, $8-80
	// R15 is a general-purpose scratch register, but preserve it for ABI
	// compatibility with any caller that keeps a value live across the call.
	MOVQ R15, 0(SP)
	MOVQ state+0(FP), AX
	MOVQ core+8(FP), BX
	MOVQ predicted+16(FP), CX
	MOVQ qv+32(FP), SI
	MOVQ kv+40(FP), DI
	MOVQ v+48(FP), R8
	MOVQ keyDim+56(FP), R9
	MOVQ valueDim+64(FP), R10
	MOVSS factor+72(FP), X6
	VBROADCASTSS X6, Y6
	MOVSS beta+76(FP), X7
	VBROADCASTSS X7, Y7

// Phase 1: state[i,j] *= factor; predicted[j] += state[i,j] * kv[i].
	XORQ R11, R11
ssm_decay_i:
	CMPQ R9, R11
	JGE ssm_delta_begin
	MOVQ R11, R12
	IMULQ R10, R12
	SHLQ $2, R12
	ADDQ AX, R12
	MOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0
	XORQ R13, R13
ssm_decay_j_vec:
	LEAQ 8(R13), R15
	CMPQ R10, R15
	JG ssm_decay_j_tail
	VMOVUPS (R12)(R13*4), Y1
	VMULPS Y6, Y1, Y2
	VMOVUPS Y2, (R12)(R13*4)
	VMULPS Y0, Y2, Y4
	VMOVUPS (CX)(R13*4), Y3
	VADDPS Y4, Y3, Y3
	VMOVUPS Y3, (CX)(R13*4)
	ADDQ $8, R13
	JMP ssm_decay_j_vec
ssm_decay_j_tail:
	CMPQ R10, R13
	JGE ssm_decay_next_i
	MOVSS (R12)(R13*4), X1
	VMULSS X6, X1, X1
	MOVSS X1, (R12)(R13*4)
	MOVSS (CX)(R13*4), X2
	VMULSS X0, X1, X3
	VADDSS X3, X2, X2
	MOVSS X2, (CX)(R13*4)
	INCQ R13
	JMP ssm_decay_j_tail
ssm_decay_next_i:
	INCQ R11
	JMP ssm_decay_i

// Phase 2: delta[j] = (v[j] - predicted[j]) * beta.
ssm_delta_begin:
	MOVQ CX, R12
	MOVQ delta+24(FP), CX
	XORQ R13, R13
ssm_delta_vec:
	LEAQ 8(R13), R15
	CMPQ R10, R15
	JG ssm_delta_tail
		VMOVUPS (R8), Y1
		VMOVUPS (R12), Y2
	VSUBPS Y2, Y1, Y3
	VMULPS Y7, Y3, Y4
	VMOVUPS X4, (CX)
	VEXTRACTF128 $1, Y4, X5
	VMOVUPS X5, 16(CX)
		ADDQ $32, R8
		ADDQ $32, R12
	ADDQ $32, CX
	ADDQ $8, R13
	JMP ssm_delta_vec
ssm_delta_tail:
	CMPQ R10, R13
	JGE ssm_done
		MOVSS (R8), X1
		MOVSS (R12), X2
	VSUBSS X2, X1, X3
	VMULSS X7, X3, X3
	MOVSS X3, (CX)
		ADDQ $4, R8
		ADDQ $4, R12
	ADDQ $4, CX
	INCQ R13
	JMP ssm_delta_tail

// Phase 3: state += kv[i]*delta; core += state*qv[i].
ssm_update_begin:
	MOVQ delta+24(FP), DX
	MOVQ BX, CX
	XORQ R11, R11
ssm_update_i:
	CMPQ R9, R11
		JGE ssm_update_begin
	MOVQ R11, R12
	IMULQ R10, R12
	SHLQ $2, R12
	ADDQ AX, R12
	MOVSS (DI)(R11*4), X0
	VBROADCASTSS X0, Y0
	MOVSS (SI)(R11*4), X1
	VBROADCASTSS X1, Y1
	XORQ R13, R13
	MOVQ BX, CX
ssm_update_j_vec:
	LEAQ 8(R13), R15
	CMPQ R10, R15
	JG ssm_update_j_tail
	VMOVUPS (R12)(R13*4), Y2
	VMOVUPS (DX)(R13*4), Y3
	VMULPS Y0, Y3, Y4
	VADDPS Y4, Y2, Y2
	VMOVUPS Y2, (R12)(R13*4)
	VMULPS Y1, Y2, Y5
	VMOVUPS (CX), Y6
	VADDPS Y5, Y6, Y6
	VMOVUPS X6, (CX)
	VEXTRACTF128 $1, Y6, X8
	VMOVUPS X8, 16(CX)
	ADDQ $32, CX
	ADDQ $8, R13
	JMP ssm_update_j_vec
ssm_update_j_tail:
	CMPQ R10, R13
	JGE ssm_update_next_i
	MOVSS (R12)(R13*4), X2
	MOVSS (DX)(R13*4), X3
	VMULSS X0, X3, X4
	VADDSS X4, X2, X2
	MOVSS X2, (R12)(R13*4)
	MOVSS (CX), X5
	VMULSS X1, X2, X6
	VADDSS X6, X5, X5
	MOVSS X5, (CX)
	ADDQ $4, CX
	INCQ R13
	JMP ssm_update_j_tail
ssm_update_next_i:
	INCQ R11
	JMP ssm_update_i

ssm_done:
	VZEROUPPER
	MOVQ 0(SP), R15
	RET
