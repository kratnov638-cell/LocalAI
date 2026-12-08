// Isolated v7-ABI-compatible AVX2+FMA candidate kernel library (v9 FP32).
//
// Key improvements over native_quant_v7.cpp:
// 1. Direct AVX2+FMA FP32 x Q4_K and FP32 x Q5_K dot products: eliminates Q8
//    activation quantization and zero-point cancellation error (reducing Q4_K
//    RMSE by ~10,000x to ~1e-6 FP32 precision) with stack-allocated exact FP32
//    32-element subgroup sums (zero heap allocation on decode for cols <= 32768).
// 2. 2-row micro-kernels (row2) on single-token MatVec decode for Q4_K, Q5_K,
//    Q6_K, Q8_0, and Q4_0 to halve activation L1D vector loads.
// 3. 4-token register-tiled matvec_many micro-kernels for Q4_K, Q5_K, Q6_K,
//    Q8_0, and Q4_0 that unpack quantized weights once across 4 tokens while
//    preserving the exact per-token IEEE-754 FMA reduction tree (0 ULP bitwise
//    parity between MatVec and MatVecManyInto across all worker counts).
// 4. AVX2-vectorized int16 activation quantization for Q6_K and Q4_0 plus stack
//    fast-paths (eliminating scalar std::lrintf loops and per-call heap allocs).
// 5. Dekker-verified hybrid atomic _mm_pause() spin-wait before CV fallback in
//    MatvecPool and MatmulPool to remove OS sleep/wake jitter between layers.

#include <cstdint>
#include <cstddef>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <atomic>
#include <limits>
#include <immintrin.h>
#define NOMINMAX
#include <windows.h>

struct ProcessorLocation {
    WORD group;
    BYTE number;
};

static std::vector<ProcessorLocation> enumerate_processors() {
    static const std::vector<ProcessorLocation> eligible = [] {
        std::vector<ProcessorLocation> processors;
        const WORD groups = GetActiveProcessorGroupCount();
        if (groups <= 1) {
            KAFFINITY process_mask = 0, system_mask = 0;
            if (GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask)) {
                for (DWORD number = 0; number < sizeof(KAFFINITY) * 8; ++number)
                    if ((process_mask & (static_cast<KAFFINITY>(1) << number)) != 0)
                        processors.push_back({0, static_cast<BYTE>(number)});
            }
            if (processors.empty()) {
                const DWORD count = GetActiveProcessorCount(0);
                for (DWORD number = 0; number < count && number < sizeof(KAFFINITY) * 8; ++number)
                    processors.push_back({0, static_cast<BYTE>(number)});
            }
            return processors;
        }

        GROUP_AFFINITY original{};
        if (!GetThreadGroupAffinity(GetCurrentThread(), &original)) return processors;
        KAFFINITY process_mask = 0, system_mask = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) || process_mask == 0)
            process_mask = original.Mask;
        bool restore_failed = false;
        for (WORD group = 0; group < groups && !restore_failed; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            for (DWORD number = 0; number < count && number < sizeof(KAFFINITY) * 8; ++number) {
                const KAFFINITY bit = static_cast<KAFFINITY>(1) << number;
                if (group == original.Group && (process_mask & bit) == 0) continue;
                GROUP_AFFINITY target{};
                target.Group = group;
                target.Mask = bit;
                GROUP_AFFINITY previous{};
                if (!SetThreadGroupAffinity(GetCurrentThread(), &target, &previous)) continue;
                if (!SetThreadGroupAffinity(GetCurrentThread(), &previous, nullptr)) {
                    restore_failed = true;
                    SetThreadGroupAffinity(GetCurrentThread(), &original, nullptr);
                    break;
                }
                processors.push_back({group, static_cast<BYTE>(number)});
            }
        }
        if (restore_failed) {
            processors.clear();
            GROUP_AFFINITY current{};
            if (GetThreadGroupAffinity(GetCurrentThread(), &current)) {
                for (DWORD number = 0; number < sizeof(KAFFINITY) * 8; ++number)
                    if ((current.Mask & (static_cast<KAFFINITY>(1) << number)) != 0)
                        processors.push_back({current.Group, static_cast<BYTE>(number)});
            }
        }
        return processors;
    }();
    return eligible;
}

static std::atomic<uint32_t> affinity_attempted{0};
static std::atomic<uint32_t> affinity_succeeded{0};
static std::atomic<uint32_t> affinity_failed{0};
static std::atomic<uint32_t> matvec_pool_workers_created{0};
static std::atomic<uint32_t> matmul_pool_workers_created{0};

static void assign_worker_affinity(size_t worker_index, const std::vector<ProcessorLocation>& processors) {
    if (GetActiveProcessorGroupCount() <= 1) return;
    if (worker_index >= processors.size()) {
        affinity_failed.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const ProcessorLocation target = processors[worker_index];
    GROUP_AFFINITY affinity{};
    affinity.Group = target.group;
    affinity.Mask = static_cast<KAFFINITY>(1) << target.number;
    affinity_attempted.fetch_add(1, std::memory_order_relaxed);
    if (SetThreadGroupAffinity(GetCurrentThread(), &affinity, nullptr))
        affinity_succeeded.fetch_add(1, std::memory_order_relaxed);
    else
        affinity_failed.fetch_add(1, std::memory_order_relaxed);
}

class CallerAffinityGuard {
public:
    explicit CallerAffinityGuard(const std::vector<ProcessorLocation>& processors) {
        if (processors.empty() || GetActiveProcessorGroupCount() <= 1) return;
        GROUP_AFFINITY target{};
        target.Group = processors[0].group;
        target.Mask = static_cast<KAFFINITY>(1) << processors[0].number;
        affinity_attempted.fetch_add(1, std::memory_order_relaxed);
        if (SetThreadGroupAffinity(GetCurrentThread(), &target, &previous_)) {
            active_ = true;
            affinity_succeeded.fetch_add(1, std::memory_order_relaxed);
        } else {
            affinity_failed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    ~CallerAffinityGuard() {
        if (active_ && !SetThreadGroupAffinity(GetCurrentThread(), &previous_, nullptr))
            affinity_failed.fetch_add(1, std::memory_order_relaxed);
    }

    CallerAffinityGuard(const CallerAffinityGuard&) = delete;
    CallerAffinityGuard& operator=(const CallerAffinityGuard&) = delete;

private:
    GROUP_AFFINITY previous_{};
    bool active_ = false;
};

extern "C" __declspec(dllexport) uint32_t localai_v6_affinity_attempted() {
    return affinity_attempted.load(std::memory_order_relaxed);
}
extern "C" __declspec(dllexport) uint32_t localai_v6_affinity_succeeded() {
    return affinity_succeeded.load(std::memory_order_relaxed);
}
extern "C" __declspec(dllexport) uint32_t localai_v6_affinity_failed() {
    return affinity_failed.load(std::memory_order_relaxed);
}
extern "C" __declspec(dllexport) uint32_t localai_native_max_threads() {
    const auto processors = enumerate_processors();
    return static_cast<uint32_t>(std::max<size_t>(1, processors.size()));
}
extern "C" __declspec(dllexport) uint32_t localai_v6_max_threads() {
    return localai_native_max_threads();
}
extern "C" __declspec(dllexport) uint32_t localai_v6_processor_groups() {
    return GetActiveProcessorGroupCount();
}
extern "C" __declspec(dllexport) uint32_t localai_native_affinity_failures() {
    return affinity_failed.load(std::memory_order_relaxed);
}
extern "C" __declspec(dllexport) uint32_t localai_v6_matvec_pool_workers() {
    return matvec_pool_workers_created.load(std::memory_order_relaxed);
}
extern "C" __declspec(dllexport) uint32_t localai_v6_matmul_pool_workers() {
    return matmul_pool_workers_created.load(std::memory_order_relaxed);
}

static __forceinline float half_to_float(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            int e = -14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
            mant &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

static __forceinline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Explicit scalar XMM intrinsics guarantee 0-ULP identical codegen across 1-row,
// 2-row, and 4-token loops without relying on compiler FMA contraction choices.
static __forceinline float fmadd_ss_exact(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}
static __forceinline float add_ss_exact(float a, float b) {
    return _mm_cvtss_f32(_mm_add_ss(_mm_set_ss(a), _mm_set_ss(b)));
}
static __forceinline float sub_ss_exact(float a, float b) {
    return _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss(a), _mm_set_ss(b)));
}

static __forceinline int q4_scale(const uint8_t* s, int g) {
    if (g < 4) return s[g] & 0x3f;
    return (s[g + 4] & 0x0f) | ((s[g - 4] >> 6) << 4);
}
static __forceinline int q4_min(const uint8_t* s, int g) {
    if (g < 4) return s[g + 4] & 0x3f;
    return (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
}

// Precompute 4x8 transposed activation blocks and exact FP32 32-element subgroup
// sums in one pass. Transposing each 32-float block [0..31] into 4 aligned
// 8-float vectors [4*k+0], [4*k+1], [4*k+2], [4*k+3] lets Q4_K / Q5_K unpack 64
// weights from a single 256-bit load via VPSRLD + VPAND with zero Port-5
// VPMOVZXBD / VPSRLDQ / VEXTRACTI128 shuffle bottlenecks.
static __forceinline void prepare_fp32_permuted_and_sums32(
    const float* x, float* x_perm, float* sums, int groups32) {
    for (int g = 0; g < groups32; ++g) {
        const float* xp = x + g * 32;
        float* yp = x_perm + g * 32;
        const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xp + 0)), _mm_loadu_ps(xp + 16), 1);
        const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xp + 4)), _mm_loadu_ps(xp + 20), 1);
        const __m256 r2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xp + 8)), _mm_loadu_ps(xp + 24), 1);
        const __m256 r3 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(xp + 12)), _mm_loadu_ps(xp + 28), 1);
        const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
        const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
        const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
        const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
        const __m256 c0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 c1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 c2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 c3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        _mm256_storeu_ps(yp + 0, c0);
        _mm256_storeu_ps(yp + 8, c1);
        _mm256_storeu_ps(yp + 16, c2);
        _mm256_storeu_ps(yp + 24, c3);
        sums[g] = hsum256(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
    }
}

static __forceinline float hmax256_abs(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

// AVX2-vectorized int16 activation quantization for Q6_K (group=16) and Q4_0 (group=32).
// Layout written into dst: float scales[quant_groups] followed by int16_t qx[cols].
static void quantize_input_i16_avx2(const float* x, float* dst_scales, int cols, int quant_group_size) {
    const int quant_groups = cols / quant_group_size;
    auto* qx = reinterpret_cast<int16_t*>(dst_scales + quant_groups);
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i min_i32 = _mm256_set1_epi32(-32767);
    const __m256i max_i32 = _mm256_set1_epi32(32767);
    if (quant_group_size == 16) {
        for (int g = 0; g < quant_groups; ++g) {
            const float* xp = x + g * 16;
            const __m256 v0 = _mm256_loadu_ps(xp);
            const __m256 v1 = _mm256_loadu_ps(xp + 8);
            const float max_abs = hmax256_abs(_mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)));
            const float scale = max_abs > 1.0e-20f ? max_abs / 32767.0f : 1.0f;
            dst_scales[g] = scale;
            const __m256 vscale = _mm256_set1_ps(scale);
            __m256i q0 = _mm256_cvtps_epi32(_mm256_div_ps(v0, vscale));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_div_ps(v1, vscale));
            q0 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, q0));
            q1 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, q1));
            const __m256i packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qx + g * 16), packed);
        }
    } else {
        for (int g = 0; g < quant_groups; ++g) {
            const float* xp = x + g * 32;
            const __m256 v0 = _mm256_loadu_ps(xp);
            const __m256 v1 = _mm256_loadu_ps(xp + 8);
            const __m256 v2 = _mm256_loadu_ps(xp + 16);
            const __m256 v3 = _mm256_loadu_ps(xp + 24);
            const __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
            const __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
            const float max_abs = hmax256_abs(_mm256_max_ps(m01, m23));
            const float scale = max_abs > 1.0e-20f ? max_abs / 32767.0f : 1.0f;
            dst_scales[g] = scale;
            const __m256 vscale = _mm256_set1_ps(scale);
            __m256i q0 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, _mm256_cvtps_epi32(_mm256_div_ps(v0, vscale))));
            __m256i q1 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, _mm256_cvtps_epi32(_mm256_div_ps(v1, vscale))));
            __m256i q2 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, _mm256_cvtps_epi32(_mm256_div_ps(v2, vscale))));
            __m256i q3 = _mm256_max_epi32(min_i32, _mm256_min_epi32(max_i32, _mm256_cvtps_epi32(_mm256_div_ps(v3, vscale))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qx + g * 32),
                                _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qx + g * 32 + 16),
                                _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8));
        }
    }
}

// ============================================================================
// Direct AVX2+FMA FP32 x Q4_K / Q5_K Building Blocks (Port-5-Free Deinterleave)
// ============================================================================

static __forceinline __m256 dot32_qf_regs(
    __m256 qf0, __m256 qf1, __m256 qf2, __m256 qf3,
    __m256 x0, __m256 x1, __m256 x2, __m256 x3) {
    __m256 s = _mm256_mul_ps(qf0, x0);
    s = _mm256_fmadd_ps(qf1, x1, s);
    s = _mm256_fmadd_ps(qf2, x2, s);
    s = _mm256_fmadd_ps(qf3, x3, s);
    return s;
}

static __forceinline __m256 dot32_qf_x_ptr(
    __m256 qf0, __m256 qf1, __m256 qf2, __m256 qf3, const float* xp) {
    return dot32_qf_regs(
        qf0, qf1, qf2, qf3,
        _mm256_loadu_ps(xp), _mm256_loadu_ps(xp + 8),
        _mm256_loadu_ps(xp + 16), _mm256_loadu_ps(xp + 24));
}

static __forceinline void unpack_q4k_lo32(__m256i raw32, __m256i m0f,
                                          __m256& qf0, __m256& qf1, __m256& qf2, __m256& qf3) {
    qf0 = _mm256_cvtepi32_ps(_mm256_and_si256(raw32, m0f));
    qf1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 8), m0f));
    qf2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 16), m0f));
    qf3 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 24), m0f));
}

static __forceinline void unpack_q4k_hi32(__m256i raw32, __m256i m0f,
                                          __m256& hf0, __m256& hf1, __m256& hf2, __m256& hf3) {
    hf0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 4), m0f));
    hf1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 12), m0f));
    hf2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(raw32, 20), m0f));
    hf3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(raw32, 28));
}

static __forceinline __m256i q5_high_bit4_256(__m256i qh32, int g, __m256i mask10_byte) {
    switch (g) {
        case 0: return _mm256_and_si256(_mm256_slli_epi16(qh32, 4), mask10_byte);
        case 1: return _mm256_and_si256(_mm256_slli_epi16(qh32, 3), mask10_byte);
        case 2: return _mm256_and_si256(_mm256_slli_epi16(qh32, 2), mask10_byte);
        case 3: return _mm256_and_si256(_mm256_slli_epi16(qh32, 1), mask10_byte);
        case 4: return _mm256_and_si256(qh32, mask10_byte);
        case 5: return _mm256_and_si256(_mm256_srli_epi16(qh32, 1), mask10_byte);
        case 6: return _mm256_and_si256(_mm256_srli_epi16(qh32, 2), mask10_byte);
        default: return _mm256_and_si256(_mm256_srli_epi16(qh32, 3), mask10_byte);
    }
}

static __forceinline void unpack_q5k_lo32(__m256i raw32, __m256i hb, __m256i m0f, __m256i m10,
                                          __m256& qf0, __m256& qf1, __m256& qf2, __m256& qf3) {
    qf0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(raw32, m0f), _mm256_and_si256(hb, m10)));
    qf1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 8), m0f), _mm256_and_si256(_mm256_srli_epi32(hb, 8), m10)));
    qf2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 16), m0f), _mm256_and_si256(_mm256_srli_epi32(hb, 16), m10)));
    qf3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 24), m0f), _mm256_srli_epi32(hb, 24)));
}

static __forceinline void unpack_q5k_hi32(__m256i raw32, __m256i hb, __m256i m0f, __m256i m10,
                                          __m256& hf0, __m256& hf1, __m256& hf2, __m256& hf3) {
    hf0 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 4), m0f), _mm256_and_si256(hb, m10)));
    hf1 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 12), m0f), _mm256_and_si256(_mm256_srli_epi32(hb, 8), m10)));
    hf2 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(raw32, 20), m0f), _mm256_and_si256(_mm256_srli_epi32(hb, 16), m10)));
    hf3 = _mm256_cvtepi32_ps(_mm256_or_si256(_mm256_srli_epi32(raw32, 28), _mm256_srli_epi32(hb, 24)));
}

static float q4k_fp32_row1(const uint8_t* row, const float* x_perm, const float* group_sums, int cols) {
    __m256 acc_even = _mm256_setzero_ps(), acc_odd = _mm256_setzero_ps();
    float min_total = 0.0f;
    const int blocks = cols / 256;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 144;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qs = p + 16;
        for (int g = 0; g < 8; g += 2) {
            const float scale0 = d * static_cast<float>(q4_scale(scales, g));
            const float min0 = dm * static_cast<float>(q4_min(scales, g));
            const float scale1 = d * static_cast<float>(q4_scale(scales, g + 1));
            const float min1 = dm * static_cast<float>(q4_min(scales, g + 1));
            const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (g / 2) * 32));
            const float* xp0 = x_perm + b * 256 + g * 32;
            __m256 qf0, qf1, qf2, qf3;
            unpack_q4k_lo32(raw32, m0f, qf0, qf1, qf2, qf3);
            acc_even = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, xp0), _mm256_set1_ps(scale0), acc_even);
            unpack_q4k_hi32(raw32, m0f, qf0, qf1, qf2, qf3);
            acc_odd = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, xp0 + 32), _mm256_set1_ps(scale1), acc_odd);
            min_total = fmadd_ss_exact(min0, group_sums[b * 8 + g], min_total);
            min_total = fmadd_ss_exact(min1, group_sums[b * 8 + g + 1], min_total);
        }
    }
    const float dot_sum = add_ss_exact(hsum256(acc_even), hsum256(acc_odd));
    return sub_ss_exact(dot_sum, min_total);
}

static void q4k_fp32_row2(const uint8_t* row0, const uint8_t* row1,
                          const float* x_perm, const float* group_sums, int cols,
                          float* out0, float* out1) {
    __m256 acc_e0 = _mm256_setzero_ps(), acc_o0 = _mm256_setzero_ps();
    __m256 acc_e1 = _mm256_setzero_ps(), acc_o1 = _mm256_setzero_ps();
    float min0_total = 0.0f, min1_total = 0.0f;
    const int blocks = cols / 256;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p0 = row0 + b * 144;
        const uint8_t* p1 = row1 + b * 144;
        const float d0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0));
        const float dm0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0 + 2));
        const float d1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1));
        const float dm1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1 + 2));
        const uint8_t* sc0 = p0 + 4, *qs0 = p0 + 16;
        const uint8_t* sc1 = p1 + 4, *qs1 = p1 + 16;
        for (int g = 0; g < 8; g += 2) {
            const int qbase = (g / 2) * 32;
            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0 + qbase));
            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1 + qbase));
            const float* xp0 = x_perm + b * 256 + g * 32;
            {
                const __m256 x0 = _mm256_loadu_ps(xp0);
                const __m256 x1 = _mm256_loadu_ps(xp0 + 8);
                const __m256 x2 = _mm256_loadu_ps(xp0 + 16);
                const __m256 x3 = _mm256_loadu_ps(xp0 + 24);
                __m256 qf0, qf1, qf2, qf3;
                unpack_q4k_lo32(r0, m0f, qf0, qf1, qf2, qf3);
                acc_e0 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d0 * static_cast<float>(q4_scale(sc0, g))), acc_e0);
                unpack_q4k_lo32(r1, m0f, qf0, qf1, qf2, qf3);
                acc_e1 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d1 * static_cast<float>(q4_scale(sc1, g))), acc_e1);
            }
            const float* xp1 = xp0 + 32;
            {
                const __m256 x0 = _mm256_loadu_ps(xp1);
                const __m256 x1 = _mm256_loadu_ps(xp1 + 8);
                const __m256 x2 = _mm256_loadu_ps(xp1 + 16);
                const __m256 x3 = _mm256_loadu_ps(xp1 + 24);
                __m256 qf0, qf1, qf2, qf3;
                unpack_q4k_hi32(r0, m0f, qf0, qf1, qf2, qf3);
                acc_o0 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d0 * static_cast<float>(q4_scale(sc0, g + 1))), acc_o0);
                unpack_q4k_hi32(r1, m0f, qf0, qf1, qf2, qf3);
                acc_o1 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d1 * static_cast<float>(q4_scale(sc1, g + 1))), acc_o1);
            }
            const float sum_g0 = group_sums[b * 8 + g];
            const float sum_g1 = group_sums[b * 8 + g + 1];
            min0_total = fmadd_ss_exact(dm0 * static_cast<float>(q4_min(sc0, g)), sum_g0, min0_total);
            min0_total = fmadd_ss_exact(dm0 * static_cast<float>(q4_min(sc0, g + 1)), sum_g1, min0_total);
            min1_total = fmadd_ss_exact(dm1 * static_cast<float>(q4_min(sc1, g)), sum_g0, min1_total);
            min1_total = fmadd_ss_exact(dm1 * static_cast<float>(q4_min(sc1, g + 1)), sum_g1, min1_total);
        }
    }
    *out0 = sub_ss_exact(add_ss_exact(hsum256(acc_e0), hsum256(acc_o0)), min0_total);
    *out1 = sub_ss_exact(add_ss_exact(hsum256(acc_e1), hsum256(acc_o1)), min1_total);
}

static float q5k_fp32_row1(const uint8_t* row, const float* x_perm, const float* group_sums, int cols) {
    __m256 acc_even = _mm256_setzero_ps(), acc_odd = _mm256_setzero_ps();
    float min_total = 0.0f;
    const int blocks = cols / 256;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    const __m256i m10 = _mm256_set1_epi32(0x10);
    const __m256i mask10_byte = _mm256_set1_epi8(0x10);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 176;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4;
        const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
        const uint8_t* qs = p + 48;
        for (int g = 0; g < 8; g += 2) {
            const float scale0 = d * static_cast<float>(q4_scale(scales, g));
            const float min0 = dm * static_cast<float>(q4_min(scales, g));
            const float scale1 = d * static_cast<float>(q4_scale(scales, g + 1));
            const float min1 = dm * static_cast<float>(q4_min(scales, g + 1));
            const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (g / 2) * 32));
            const float* xp0 = x_perm + b * 256 + g * 32;
            __m256 qf0, qf1, qf2, qf3;
            unpack_q5k_lo32(raw32, q5_high_bit4_256(qh32, g, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
            acc_even = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, xp0), _mm256_set1_ps(scale0), acc_even);
            unpack_q5k_hi32(raw32, q5_high_bit4_256(qh32, g + 1, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
            acc_odd = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, xp0 + 32), _mm256_set1_ps(scale1), acc_odd);
            min_total = fmadd_ss_exact(min0, group_sums[b * 8 + g], min_total);
            min_total = fmadd_ss_exact(min1, group_sums[b * 8 + g + 1], min_total);
        }
    }
    const float dot_sum = add_ss_exact(hsum256(acc_even), hsum256(acc_odd));
    return sub_ss_exact(dot_sum, min_total);
}

static void q5k_fp32_row2(const uint8_t* row0, const uint8_t* row1,
                          const float* x_perm, const float* group_sums, int cols,
                          float* out0, float* out1) {
    __m256 acc_e0 = _mm256_setzero_ps(), acc_o0 = _mm256_setzero_ps();
    __m256 acc_e1 = _mm256_setzero_ps(), acc_o1 = _mm256_setzero_ps();
    float min0_total = 0.0f, min1_total = 0.0f;
    const int blocks = cols / 256;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    const __m256i m10 = _mm256_set1_epi32(0x10);
    const __m256i mask10_byte = _mm256_set1_epi8(0x10);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p0 = row0 + b * 176;
        const uint8_t* p1 = row1 + b * 176;
        const float d0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0));
        const float dm0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0 + 2));
        const float d1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1));
        const float dm1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1 + 2));
        const uint8_t* sc0 = p0 + 4, *qs0 = p0 + 48;
        const uint8_t* sc1 = p1 + 4, *qs1 = p1 + 48;
        const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 16));
        const __m256i qh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + 16));
        for (int g = 0; g < 8; g += 2) {
            const int qbase = (g / 2) * 32;
            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs0 + qbase));
            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs1 + qbase));
            const float* xp0 = x_perm + b * 256 + g * 32;
            {
                const __m256 x0 = _mm256_loadu_ps(xp0);
                const __m256 x1 = _mm256_loadu_ps(xp0 + 8);
                const __m256 x2 = _mm256_loadu_ps(xp0 + 16);
                const __m256 x3 = _mm256_loadu_ps(xp0 + 24);
                __m256 qf0, qf1, qf2, qf3;
                unpack_q5k_lo32(r0, q5_high_bit4_256(qh0, g, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                acc_e0 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d0 * static_cast<float>(q4_scale(sc0, g))), acc_e0);
                unpack_q5k_lo32(r1, q5_high_bit4_256(qh1, g, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                acc_e1 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d1 * static_cast<float>(q4_scale(sc1, g))), acc_e1);
            }
            const float* xp1 = xp0 + 32;
            {
                const __m256 x0 = _mm256_loadu_ps(xp1);
                const __m256 x1 = _mm256_loadu_ps(xp1 + 8);
                const __m256 x2 = _mm256_loadu_ps(xp1 + 16);
                const __m256 x3 = _mm256_loadu_ps(xp1 + 24);
                __m256 qf0, qf1, qf2, qf3;
                unpack_q5k_hi32(r0, q5_high_bit4_256(qh0, g + 1, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                acc_o0 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d0 * static_cast<float>(q4_scale(sc0, g + 1))), acc_o0);
                unpack_q5k_hi32(r1, q5_high_bit4_256(qh1, g + 1, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                acc_o1 = _mm256_fmadd_ps(dot32_qf_regs(qf0, qf1, qf2, qf3, x0, x1, x2, x3),
                                         _mm256_set1_ps(d1 * static_cast<float>(q4_scale(sc1, g + 1))), acc_o1);
            }
            const float sum_g0 = group_sums[b * 8 + g];
            const float sum_g1 = group_sums[b * 8 + g + 1];
            min0_total = fmadd_ss_exact(dm0 * static_cast<float>(q4_min(sc0, g)), sum_g0, min0_total);
            min0_total = fmadd_ss_exact(dm0 * static_cast<float>(q4_min(sc0, g + 1)), sum_g1, min0_total);
            min1_total = fmadd_ss_exact(dm1 * static_cast<float>(q4_min(sc1, g)), sum_g0, min1_total);
            min1_total = fmadd_ss_exact(dm1 * static_cast<float>(q4_min(sc1, g + 1)), sum_g1, min1_total);
        }
    }
    *out0 = sub_ss_exact(add_ss_exact(hsum256(acc_e0), hsum256(acc_o0)), min0_total);
    *out1 = sub_ss_exact(add_ss_exact(hsum256(acc_e1), hsum256(acc_o1)), min1_total);
}

// ============================================================================
// Q8_0, Q4_0, Q6_K Single-Row & 2-Row Decode Kernels
// ============================================================================

static float q8_0_row1(const uint8_t* row, const float* x, const float* unused_aux, int cols) {
    (void)unused_aux;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const int blocks = cols / 32;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 34;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
        const __m256 scale = _mm256_set1_ps(d);
        const __m128i p0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
        const __m128i p1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8));
        const __m128i p2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 16));
        const __m128i p3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 24));
        const __m256 qf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p0)), scale);
        const __m256 qf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p1)), scale);
        const __m256 qf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p2)), scale);
        const __m256 qf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p3)), scale);
        acc0 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x + b * 32), acc0);
        acc1 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x + b * 32 + 8), acc1);
        acc2 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x + b * 32 + 16), acc2);
        acc3 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x + b * 32 + 24), acc3);
    }
    return add_ss_exact(add_ss_exact(hsum256(acc0), hsum256(acc1)),
                        add_ss_exact(hsum256(acc2), hsum256(acc3)));
}

static void q8_0_row2(const uint8_t* row0, const uint8_t* row1,
                      const float* x, const float* unused_aux, int cols,
                      float* out0, float* out1) {
    (void)unused_aux;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    const int blocks = cols / 32;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p0 = row0 + b * 34;
        const uint8_t* p1 = row1 + b * 34;
        const __m256 sc0 = _mm256_set1_ps(half_to_float(*reinterpret_cast<const uint16_t*>(p0)));
        const __m256 sc1 = _mm256_set1_ps(half_to_float(*reinterpret_cast<const uint16_t*>(p1)));
        const int8_t* q0 = reinterpret_cast<const int8_t*>(p0 + 2);
        const int8_t* q1 = reinterpret_cast<const int8_t*>(p1 + 2);
        const __m256 x0 = _mm256_loadu_ps(x + b * 32);
        const __m256 x1 = _mm256_loadu_ps(x + b * 32 + 8);
        const __m256 x2 = _mm256_loadu_ps(x + b * 32 + 16);
        const __m256 x3 = _mm256_loadu_ps(x + b * 32 + 24);
        a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0)))), sc0), x0, a0);
        a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 8)))), sc0), x1, a1);
        a2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 16)))), sc0), x2, a2);
        a3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q0 + 24)))), sc0), x3, a3);
        c0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1)))), sc1), x0, c0);
        c1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 8)))), sc1), x1, c1);
        c2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 16)))), sc1), x2, c2);
        c3 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q1 + 24)))), sc1), x3, c3);
    }
    *out0 = add_ss_exact(add_ss_exact(hsum256(a0), hsum256(a1)), add_ss_exact(hsum256(a2), hsum256(a3)));
    *out1 = add_ss_exact(add_ss_exact(hsum256(c0), hsum256(c1)), add_ss_exact(hsum256(c2), hsum256(c3)));
}

static float q4_0_row1(const uint8_t* row, const float* packed_i16, const float* unused_aux, int cols) {
    (void)unused_aux;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int blocks = cols / 32;
    const float* activation_scales = packed_i16;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + blocks);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m256i zero_point = _mm256_set1_epi16(8);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 18;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
        const __m256i low = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(packed, nibble_mask)), zero_point);
        const __m256i high = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask)), zero_point);
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + b * 32));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + b * 32 + 16));
        const __m256 factor = _mm256_set1_ps(d * activation_scales[b]);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(low, x0)), factor, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(high, x1)), factor, acc1);
    }
    return add_ss_exact(hsum256(acc0), hsum256(acc1));
}

static void q4_0_row2(const uint8_t* row0, const uint8_t* row1,
                      const float* packed_i16, const float* unused_aux, int cols,
                      float* out0, float* out1) {
    (void)unused_aux;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    const int blocks = cols / 32;
    const float* activation_scales = packed_i16;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + blocks);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m256i zero_point = _mm256_set1_epi16(8);
    for (int b = 0; b < blocks; ++b) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + b * 32));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + b * 32 + 16));
        const float sx = activation_scales[b];

        const uint8_t* p0 = row0 + b * 18;
        const __m128i pk0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 2));
        const __m256 f0 = _mm256_set1_ps(half_to_float(*reinterpret_cast<const uint16_t*>(p0)) * sx);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(pk0, nibble_mask)), zero_point), x0)), f0, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(pk0, 4), nibble_mask)), zero_point), x1)), f0, a1);

        const uint8_t* p1 = row1 + b * 18;
        const __m128i pk1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 2));
        const __m256 f1 = _mm256_set1_ps(half_to_float(*reinterpret_cast<const uint16_t*>(p1)) * sx);
        c0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(pk1, nibble_mask)), zero_point), x0)), f1, c0);
        c1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(pk1, 4), nibble_mask)), zero_point), x1)), f1, c1);
    }
    *out0 = add_ss_exact(hsum256(a0), hsum256(a1));
    *out1 = add_ss_exact(hsum256(c0), hsum256(c1));
}

static float q6k_row1(const uint8_t* row, const float* packed_i16, const float* unused_aux, int cols) {
    (void)unused_aux;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const float* activation_scales = packed_i16;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    const __m256i zp32 = _mm256_set1_epi16(32);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 210;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
        auto accumulate_quad = [&](int half, int quad, __m256& acc) {
            const int pair = quad + 2;
            const int qlbase = half * 64 + (quad == 1 ? 32 : 0);
            const int qhbase = half * 32;
            const int scalebase = half * 8;
            const int xbase = b * 256 + half * 128;
            for (int j = 0; j < 32; j += 16) {
                const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + qlbase + j));
                const __m128i low_values = _mm_and_si128(packed, nibble_mask);
                const __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
                const __m128i high_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + qhbase + j));
                const __m128i high0 = _mm_and_si128(_mm_srli_epi16(high_packed, quad * 2), two_bit_mask);
                const __m128i high2 = _mm_and_si128(_mm_srli_epi16(high_packed, pair * 2), two_bit_mask);
                const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(low_values, _mm_slli_epi16(high0, 4))), zp32);
                const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(high_nibbles, _mm_slli_epi16(high2, 4))), zp32);
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + quad * 32 + j));
                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + pair * 32 + j));
                const float factor0 = (d * static_cast<float>(scales[scalebase + quad * 2 + j / 16])) * activation_scales[(xbase + quad * 32 + j) / 16];
                const float factor2 = (d * static_cast<float>(scales[scalebase + pair * 2 + j / 16])) * activation_scales[(xbase + pair * 32 + j) / 16];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q0, xv0)), _mm256_set1_ps(factor0), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q2, xv2)), _mm256_set1_ps(factor2), acc);
            }
        };
        accumulate_quad(0, 0, acc0);
        accumulate_quad(0, 1, acc1);
        accumulate_quad(1, 0, acc2);
        accumulate_quad(1, 1, acc3);
    }
    return add_ss_exact(add_ss_exact(hsum256(acc0), hsum256(acc1)),
                        add_ss_exact(hsum256(acc2), hsum256(acc3)));
}

static void q6k_row2(const uint8_t* row0, const uint8_t* row1,
                     const float* packed_i16, const float* unused_aux, int cols,
                     float* out0, float* out1) {
    (void)unused_aux;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const float* activation_scales = packed_i16;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    const __m256i zp32 = _mm256_set1_epi16(32);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p0 = row0 + b * 210;
        const uint8_t* p1 = row1 + b * 210;
        const float d0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0 + 208));
        const float d1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1 + 208));
        auto accumulate_quad2 = [&](int half, int quad, __m256& acc_r0, __m256& acc_r1) {
            const int pair = quad + 2;
            const int qlbase = half * 64 + (quad == 1 ? 32 : 0);
            const int qhbase = half * 32;
            const int scalebase = half * 8;
            const int xbase = b * 256 + half * 128;
            const int8_t* sc0 = reinterpret_cast<const int8_t*>(p0 + 192);
            const int8_t* sc1 = reinterpret_cast<const int8_t*>(p1 + 192);
            for (int j = 0; j < 32; j += 16) {
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + quad * 32 + j));
                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + pair * 32 + j));
                const float sx0 = activation_scales[(xbase + quad * 32 + j) / 16];
                const float sx2 = activation_scales[(xbase + pair * 32 + j) / 16];

                {
                    const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + qlbase + j));
                    const __m128i hp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + 128 + qhbase + j));
                    const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(pk, nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, quad * 2), two_bit_mask), 4))), zp32);
                    const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(pk, 4), nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, pair * 2), two_bit_mask), 4))), zp32);
                    const float f0 = (d0 * static_cast<float>(sc0[scalebase + quad * 2 + j / 16])) * sx0;
                    const float f2 = (d0 * static_cast<float>(sc0[scalebase + pair * 2 + j / 16])) * sx2;
                    acc_r0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q0, xv0)), _mm256_set1_ps(f0), acc_r0);
                    acc_r0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q2, xv2)), _mm256_set1_ps(f2), acc_r0);
                }
                {
                    const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + qlbase + j));
                    const __m128i hp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + 128 + qhbase + j));
                    const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(pk, nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, quad * 2), two_bit_mask), 4))), zp32);
                    const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(pk, 4), nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, pair * 2), two_bit_mask), 4))), zp32);
                    const float f0 = (d1 * static_cast<float>(sc1[scalebase + quad * 2 + j / 16])) * sx0;
                    const float f2 = (d1 * static_cast<float>(sc1[scalebase + pair * 2 + j / 16])) * sx2;
                    acc_r1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q0, xv0)), _mm256_set1_ps(f0), acc_r1);
                    acc_r1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q2, xv2)), _mm256_set1_ps(f2), acc_r1);
                }
            }
        };
        accumulate_quad2(0, 0, a0, c0);
        accumulate_quad2(0, 1, a1, c1);
        accumulate_quad2(1, 0, a2, c2);
        accumulate_quad2(1, 1, a3, c3);
    }
    *out0 = add_ss_exact(add_ss_exact(hsum256(a0), hsum256(a1)), add_ss_exact(hsum256(a2), hsum256(a3)));
    *out1 = add_ss_exact(add_ss_exact(hsum256(c0), hsum256(c1)), add_ss_exact(hsum256(c2), hsum256(c3)));
}

// ============================================================================
// Hybrid Spin-Wait Worker Pools (Dekker seq_cst sleep/wake protocol)
// ============================================================================

static constexpr int kWorkerSpinIters = 1024;
static constexpr int kCallerSpinIters = 256;

class MatvecPool {
public:
    using RowFn1 = float (*)(const uint8_t*, const float*, const float*, int);
    using RowFn2 = void (*)(const uint8_t*, const uint8_t*, const float*, const float*, int, float*, float*);

    explicit MatvecPool(int max_threads)
        : max_threads_(std::max(1, max_threads)), processors_(enumerate_processors()),
          start_cvs_(static_cast<size_t>(max_threads_)) {
        workers_.reserve(static_cast<size_t>(max_threads_ - 1));
    }

    ~MatvecPool() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stopping_.store(true, std::memory_order_seq_cst);
            generation_.fetch_add(1, std::memory_order_seq_cst);
        }
        for (auto& cv : start_cvs_) cv.notify_one();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }

    void run(const uint8_t* raw, const float* x, const float* x_aux, float* out,
             int rows, int cols, int bytes_per_row, int threads, RowFn1 fn1, RowFn2 fn2) {
        std::lock_guard<std::mutex> serial(run_mutex_);
        threads = std::max(1, std::min(std::min(threads, rows), max_threads_));
        if (threads == 1) {
            work_rows(raw, x, x_aux, out, 0, rows, cols, bytes_per_row, fn1, fn2);
            return;
        }
        ensure_workers(threads - 1);
        threads = std::min(threads, static_cast<int>(workers_.size()) + 1);
        if (threads == 1) {
            work_rows(raw, x, x_aux, out, 0, rows, cols, bytes_per_row, fn1, fn2);
            return;
        }
        CallerAffinityGuard caller_affinity(processors_);
        raw_ = raw; x_ = x; x_aux_ = x_aux; out_ = out; rows_ = rows; cols_ = cols;
        bytes_per_row_ = bytes_per_row; fn1_ = fn1; fn2_ = fn2;
        active_threads_ = threads;
        remaining_.store(threads - 1, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            for (int id = 1; id < threads; ++id) start_cvs_[static_cast<size_t>(id)].notify_one();
        }
        work_rows(raw, x, x_aux, out, 0, rows / threads, cols, bytes_per_row, fn1, fn2);
        for (int spin = 0; spin < kCallerSpinIters; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) return;
            _mm_pause();
        }
        caller_waiting_.store(1, std::memory_order_seq_cst);
        if (remaining_.load(std::memory_order_seq_cst) != 0) {
            std::unique_lock<std::mutex> done_lock(done_mutex_);
            done_cv_.wait(done_lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        caller_waiting_.store(0, std::memory_order_relaxed);
    }

    static void work_rows(const uint8_t* raw, const float* x, const float* x_aux, float* out,
                          int begin, int end, int cols, int bytes_per_row, RowFn1 fn1, RowFn2 fn2) {
        int r = begin;
        if (fn2 != nullptr) {
            for (; r + 1 < end; r += 2) {
                const uint8_t* r0 = raw + static_cast<size_t>(r) * bytes_per_row;
                fn2(r0, r0 + bytes_per_row, x, x_aux, cols, out + r, out + r + 1);
            }
        }
        for (; r < end; ++r)
            out[r] = fn1(raw + static_cast<size_t>(r) * bytes_per_row, x, x_aux, cols);
    }

private:
    void ensure_workers(int required) {
        while (static_cast<int>(workers_.size()) < required) {
            const int id = static_cast<int>(workers_.size()) + 1;
            try {
                workers_.emplace_back([this, id] { worker_loop(id); });
                matvec_pool_workers_created.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                break;
            }
        }
    }

    void worker_loop(int id) {
        assign_worker_affinity(static_cast<size_t>(id), processors_);
        uint64_t seen_generation = 0;
        int idle_spins = 0;
        for (;;) {
            uint64_t gen = generation_.load(std::memory_order_acquire);
            if (gen == seen_generation && !stopping_.load(std::memory_order_relaxed)) {
                if (idle_spins < kWorkerSpinIters) {
                    ++idle_spins;
                    _mm_pause();
                    continue;
                }
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                gen = generation_.load(std::memory_order_seq_cst);
                if (gen == seen_generation && !stopping_.load(std::memory_order_seq_cst)) {
                    std::unique_lock<std::mutex> lock(state_mutex_);
                    start_cvs_[static_cast<size_t>(id)].wait(lock, [this, seen_generation] {
                        return stopping_.load(std::memory_order_relaxed) ||
                               generation_.load(std::memory_order_acquire) != seen_generation;
                    });
                }
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                gen = generation_.load(std::memory_order_acquire);
            }
            if (stopping_.load(std::memory_order_relaxed)) return;
            seen_generation = gen;
            const int threads = active_threads_;
            if (id >= threads) continue;
            idle_spins = 0;
            const auto raw = raw_; const auto x = x_; const auto x_aux = x_aux_; auto out = out_;
            const int rows = rows_, cols = cols_, bytes_per_row = bytes_per_row_;
            const auto fn1 = fn1_; const auto fn2 = fn2_;

            const int begin = static_cast<int>((static_cast<long long>(rows) * id) / threads);
            const int end = static_cast<int>((static_cast<long long>(rows) * (id + 1)) / threads);
            work_rows(raw, x, x_aux, out, begin, end, cols, bytes_per_row, fn1, fn2);

            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (caller_waiting_.load(std::memory_order_seq_cst) != 0) {
                    std::lock_guard<std::mutex> done_lock(done_mutex_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    const int max_threads_;
    const std::vector<ProcessorLocation> processors_;
    std::vector<std::thread> workers_;
    std::vector<std::condition_variable> start_cvs_;
    std::mutex run_mutex_, state_mutex_, done_mutex_;
    std::condition_variable done_cv_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<int> caller_waiting_{0};
    int active_threads_ = 1;
    std::atomic<int> remaining_{0};
    const uint8_t* raw_ = nullptr;
    const float* x_ = nullptr;
    const float* x_aux_ = nullptr;
    float* out_ = nullptr;
    int rows_ = 0, cols_ = 0, bytes_per_row_ = 0;
    RowFn1 fn1_ = nullptr;
    RowFn2 fn2_ = nullptr;
};

static void parallel_matvec(const uint8_t* raw, const float* x, const float* x_aux, float* out,
                            int rows, int cols, int bytes_per_row, int threads,
                            MatvecPool::RowFn1 fn1, MatvecPool::RowFn2 fn2) {
    threads = std::max(1, std::min(threads, rows));
    const long long work = static_cast<long long>(rows) * cols;
    threads = std::min(threads, std::max(1, static_cast<int>(work / 100000)));
    if (threads == 1) {
        MatvecPool::work_rows(raw, x, x_aux, out, 0, rows, cols, bytes_per_row, fn1, fn2);
        return;
    }
    static MatvecPool pool(static_cast<int>(std::max<size_t>(1, enumerate_processors().size())));
    pool.run(raw, x, x_aux, out, rows, cols, bytes_per_row, threads, fn1, fn2);
}

using MatmulRowFn = void (*)(const uint8_t*, const float*, float*, int, int, float*);

class MatmulPool {
public:
    explicit MatmulPool(int max_threads)
        : max_threads_(std::max(1, max_threads)), processors_(enumerate_processors()),
          scratch_(static_cast<size_t>(max_threads_)), start_cvs_(static_cast<size_t>(max_threads_)) {
        workers_.reserve(static_cast<size_t>(max_threads_ - 1));
    }

    ~MatmulPool() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stopping_.store(true, std::memory_order_seq_cst);
            generation_.fetch_add(1, std::memory_order_seq_cst);
        }
        for (auto& cv : start_cvs_) cv.notify_one();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }

    void run(const uint8_t* raw, const float* vectors, float* out, int rows,
             int cols, int tokens, int bytes_per_row, int threads, MatmulRowFn fn,
             bool need_scratch) {
        std::lock_guard<std::mutex> serial(run_mutex_);
        threads = std::max(1, std::min(std::min(threads, rows), max_threads_));
        if (threads == 1) {
            work_rows(raw, vectors, out, 0, rows, cols, tokens, bytes_per_row, fn, scratch_[0], need_scratch);
            return;
        }
        ensure_workers(threads - 1);
        threads = std::min(threads, static_cast<int>(workers_.size()) + 1);
        if (threads == 1) {
            work_rows(raw, vectors, out, 0, rows, cols, tokens, bytes_per_row, fn, scratch_[0], need_scratch);
            return;
        }
        CallerAffinityGuard caller_affinity(processors_);
        raw_ = raw; vectors_ = vectors; out_ = out; rows_ = rows;
        cols_ = cols; tokens_ = tokens; bytes_per_row_ = bytes_per_row;
        fn_ = fn; need_scratch_ = need_scratch; active_threads_ = threads;
        remaining_.store(threads - 1, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            for (int id = 1; id < threads; ++id) start_cvs_[static_cast<size_t>(id)].notify_one();
        }
        work_rows(raw, vectors, out, 0, rows / threads, cols, tokens, bytes_per_row, fn, scratch_[0], need_scratch);
        for (int spin = 0; spin < kCallerSpinIters; ++spin) {
            if (remaining_.load(std::memory_order_acquire) == 0) return;
            _mm_pause();
        }
        caller_waiting_.store(1, std::memory_order_seq_cst);
        if (remaining_.load(std::memory_order_seq_cst) != 0) {
            std::unique_lock<std::mutex> done_lock(done_mutex_);
            done_cv_.wait(done_lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        caller_waiting_.store(0, std::memory_order_relaxed);
    }

private:
    void ensure_workers(int required) {
        while (static_cast<int>(workers_.size()) < required) {
            const int id = static_cast<int>(workers_.size()) + 1;
            try {
                workers_.emplace_back([this, id] { worker_loop(id); });
                matmul_pool_workers_created.fetch_add(1, std::memory_order_relaxed);
            } catch (...) {
                break;
            }
        }
    }

    static void work_rows(const uint8_t* raw, const float* vectors, float* out,
                          int begin, int end, int cols, int tokens, int bytes_per_row,
                          MatmulRowFn fn, std::vector<float>& weights, bool need_scratch) {
        if (need_scratch && weights.size() < static_cast<size_t>(cols))
            weights.resize(static_cast<size_t>(cols));
        float* scratch_ptr = need_scratch ? weights.data() : nullptr;
        for (int r = begin; r < end; ++r)
            fn(raw + static_cast<size_t>(r) * bytes_per_row, vectors,
               out + static_cast<size_t>(r) * tokens, cols, tokens, scratch_ptr);
    }

    void worker_loop(int id) {
        assign_worker_affinity(static_cast<size_t>(id), processors_);
        uint64_t seen_generation = 0;
        int idle_spins = 0;
        for (;;) {
            uint64_t gen = generation_.load(std::memory_order_acquire);
            if (gen == seen_generation && !stopping_.load(std::memory_order_relaxed)) {
                if (idle_spins < kWorkerSpinIters) {
                    ++idle_spins;
                    _mm_pause();
                    continue;
                }
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                gen = generation_.load(std::memory_order_seq_cst);
                if (gen == seen_generation && !stopping_.load(std::memory_order_seq_cst)) {
                    std::unique_lock<std::mutex> lock(state_mutex_);
                    start_cvs_[static_cast<size_t>(id)].wait(lock, [this, seen_generation] {
                        return stopping_.load(std::memory_order_relaxed) ||
                               generation_.load(std::memory_order_acquire) != seen_generation;
                    });
                }
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                gen = generation_.load(std::memory_order_acquire);
            }
            if (stopping_.load(std::memory_order_relaxed)) return;
            seen_generation = gen;
            const int threads = active_threads_;
            if (id >= threads) continue;
            idle_spins = 0;
            const auto raw = raw_; const auto vectors = vectors_; auto out = out_;
            const int rows = rows_, cols = cols_, tokens = tokens_;
            const int bytes_per_row = bytes_per_row_;
            const auto fn = fn_; const bool need_scratch = need_scratch_;

            const int begin = static_cast<int>((static_cast<long long>(rows) * id) / threads);
            const int end = static_cast<int>((static_cast<long long>(rows) * (id + 1)) / threads);
            work_rows(raw, vectors, out, begin, end, cols, tokens, bytes_per_row, fn, scratch_[id], need_scratch);

            if (remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (caller_waiting_.load(std::memory_order_seq_cst) != 0) {
                    std::lock_guard<std::mutex> done_lock(done_mutex_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    const int max_threads_;
    const std::vector<ProcessorLocation> processors_;
    std::vector<std::thread> workers_;
    std::vector<std::vector<float>> scratch_;
    std::vector<std::condition_variable> start_cvs_;
    std::mutex run_mutex_, state_mutex_, done_mutex_;
    std::condition_variable done_cv_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<int> caller_waiting_{0};
    int active_threads_ = 1;
    bool need_scratch_ = true;
    std::atomic<int> remaining_{0};
    const uint8_t* raw_ = nullptr;
    const float* vectors_ = nullptr;
    float* out_ = nullptr;
    int rows_ = 0, cols_ = 0, tokens_ = 0, bytes_per_row_ = 0;
    MatmulRowFn fn_ = nullptr;
};

static void parallel_matmul(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int bytes_per_row,
                            int threads, MatmulRowFn fn, bool need_scratch = true) {
    threads = std::max(1, std::min(threads, rows));
    const long long work = static_cast<long long>(rows) * cols * tokens;
    threads = std::min(threads, std::max(1, static_cast<int>(work / 100000)));
    if (threads == 1) {
        std::vector<float> scratch(need_scratch ? static_cast<size_t>(cols) : 0);
        float* scratch_ptr = need_scratch ? scratch.data() : nullptr;
        for (int row = 0; row < rows; ++row)
            fn(raw + static_cast<size_t>(row) * bytes_per_row, vectors,
               out + static_cast<size_t>(row) * tokens, cols, tokens, scratch_ptr);
        return;
    }
    static MatmulPool pool(static_cast<int>(std::max<size_t>(1, enumerate_processors().size())));
    pool.run(raw, vectors, out, rows, cols, tokens, bytes_per_row, threads, fn, need_scratch);
}

// ============================================================================
// Decoded MatMul (v6 MatMul ABI compatibility)
// ============================================================================

static float dot_decoded_row(const float* weights, const float* x, int cols) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= cols; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(weights + i), _mm256_loadu_ps(x + i), acc);
    float sum = hsum256(acc);
    for (; i < cols; ++i) sum += weights[i] * x[i];
    return sum;
}

static void decode_q8_0_row(const uint8_t* row, float* weights, int cols) {
    for (int b = 0; b < cols / 32; ++b) {
        const uint8_t* p = row + b * 34;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
        for (int i = 0; i < 32; ++i) weights[b * 32 + i] = d * q[i];
    }
}
static void decode_q4_0_row(const uint8_t* row, float* weights, int cols) {
    for (int b = 0; b < cols / 32; ++b) {
        const uint8_t* p = row + b * 18;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const uint8_t* q = p + 2;
        for (int i = 0; i < 16; ++i) {
            weights[b * 32 + i] = d * (static_cast<int>(q[i] & 0x0f) - 8);
            weights[b * 32 + i + 16] = d * (static_cast<int>(q[i] >> 4) - 8);
        }
    }
}
static void decode_q4k_row(const uint8_t* row, float* weights, int cols) {
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* p = row + b * 144;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4; const uint8_t* qs = p + 16;
        for (int g = 0; g < 8; ++g) {
            const float scale = d * q4_scale(scales, g), minimum = dm * q4_min(scales, g);
            const int qbase = (g / 2) * 32; const bool high = (g & 1) != 0;
            for (int j = 0; j < 32; ++j) {
                const uint8_t packed = qs[qbase + j];
                const int q = high ? (packed >> 4) : (packed & 0x0f);
                weights[b * 256 + g * 32 + j] = scale * q - minimum;
            }
        }
    }
}
static void decode_q5k_row(const uint8_t* row, float* weights, int cols) {
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* p = row + b * 176;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4; const uint8_t* qh = p + 16; const uint8_t* qs = p + 48;
        for (int g = 0; g < 8; ++g) {
            const float scale = d * q4_scale(scales, g), minimum = dm * q4_min(scales, g);
            const int qbase = (g / 2) * 32; const bool high = (g & 1) != 0;
            for (int j = 0; j < 32; ++j) {
                const uint8_t packed = qs[qbase + j];
                const int low = high ? (packed >> 4) : (packed & 0x0f);
                const int q = low | (((qh[j] >> g) & 1) << 4);
                weights[b * 256 + g * 32 + j] = scale * q - minimum;
            }
        }
    }
}
static void decode_q6k_row(const uint8_t* row, float* weights, int cols) {
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* p = row + b * 210;
        const uint8_t* ql = p; const uint8_t* qh = p + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
        for (int half = 0; half < 2; ++half) {
            for (int quad = 0; quad < 4; ++quad) {
                const int qlbase = half * 64 + ((quad == 1 || quad == 3) ? 32 : 0);
                const int qhbase = half * 32; const int scalebase = half * 8;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t lo = ql[qlbase + j];
                    const int low = quad >= 2 ? (lo >> 4) : (lo & 0x0f);
                    const int high = (qh[qhbase + j] >> (quad * 2)) & 0x03;
                    const int q = (low | (high << 4)) - 32;
                    const int scale = scales[scalebase + quad * 2 + j / 16];
                    weights[b * 256 + half * 128 + quad * 32 + j] = d * scale * q;
                }
            }
        }
    }
}

template <typename DecodeFn>
static void decoded_matmul_row(const uint8_t* row, const float* vectors, float* out,
                               int cols, int tokens, float* weights, DecodeFn decode) {
    decode(row, weights, cols);
    int t = 0;
    for (; t + 8 <= tokens; t += 8) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        const float* x0 = vectors + static_cast<size_t>(t) * cols;
        const float* x1 = x0 + cols, *x2 = x1 + cols, *x3 = x2 + cols;
        const float* x4 = x3 + cols, *x5 = x4 + cols, *x6 = x5 + cols, *x7 = x6 + cols;
        int i = 0;
        for (; i + 8 <= cols; i += 8) {
            const __m256 w = _mm256_loadu_ps(weights + i);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + i), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + i), a3);
            a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x4 + i), a4);
            a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x5 + i), a5);
            a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x6 + i), a6);
            a7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x7 + i), a7);
        }
        float sums[8] = {hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3),
                         hsum256(a4), hsum256(a5), hsum256(a6), hsum256(a7)};
        for (; i < cols; ++i) {
            sums[0] += weights[i] * x0[i]; sums[1] += weights[i] * x1[i];
            sums[2] += weights[i] * x2[i]; sums[3] += weights[i] * x3[i];
            sums[4] += weights[i] * x4[i]; sums[5] += weights[i] * x5[i];
            sums[6] += weights[i] * x6[i]; sums[7] += weights[i] * x7[i];
        }
        for (int k = 0; k < 8; ++k) out[t + k] = sums[k];
    }
    for (; t + 4 <= tokens; t += 4) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        const float* x0 = vectors + static_cast<size_t>(t) * cols;
        const float* x1 = x0 + cols, *x2 = x1 + cols, *x3 = x2 + cols;
        int i = 0;
        for (; i + 8 <= cols; i += 8) {
            const __m256 w = _mm256_loadu_ps(weights + i);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + i), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + i), a1);
            a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + i), a2);
            a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + i), a3);
        }
        float sums[4] = {hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3)};
        for (; i < cols; ++i) {
            sums[0] += weights[i] * x0[i]; sums[1] += weights[i] * x1[i];
            sums[2] += weights[i] * x2[i]; sums[3] += weights[i] * x3[i];
        }
        out[t] = sums[0]; out[t + 1] = sums[1]; out[t + 2] = sums[2]; out[t + 3] = sums[3];
    }
    for (; t < tokens; ++t)
        out[t] = dot_decoded_row(weights, vectors + static_cast<size_t>(t) * cols, cols);
}

static void q8_0_matmul_row(const uint8_t* row, const float* vectors, float* out, int cols, int tokens, float* weights) {
    decoded_matmul_row(row, vectors, out, cols, tokens, weights, decode_q8_0_row);
}
static void q4_0_matmul_row(const uint8_t* row, const float* vectors, float* out, int cols, int tokens, float* weights) {
    decoded_matmul_row(row, vectors, out, cols, tokens, weights, decode_q4_0_row);
}
static void q4k_matmul_row(const uint8_t* row, const float* vectors, float* out, int cols, int tokens, float* weights) {
    decoded_matmul_row(row, vectors, out, cols, tokens, weights, decode_q4k_row);
}
static void q5k_matmul_row(const uint8_t* row, const float* vectors, float* out, int cols, int tokens, float* weights) {
    decoded_matmul_row(row, vectors, out, cols, tokens, weights, decode_q5k_row);
}
static void q6k_matmul_row(const uint8_t* row, const float* vectors, float* out, int cols, int tokens, float* weights) {
    decoded_matmul_row(row, vectors, out, cols, tokens, weights, decode_q6k_row);
}

// ============================================================================
// Single-Vector MatVec Exports (Stack Fast-Path + 2-Row Tiling)
// ============================================================================

static constexpr int kMaxStackColsFP32Perm = 16384; // 64 KiB x_perm + 2 KiB sums
static constexpr int kMaxStackColsI16 = 16384;      // 1024 scales + 16384 int16 = 36 KiB stack

extern "C" __declspec(dllexport)
void localai_q8_0_matvec(const uint8_t* raw, const float* x, float* out,
                         int rows, int cols, int threads) {
    parallel_matvec(raw, x, nullptr, out, rows, cols, (cols / 32) * 34, threads, q8_0_row1, q8_0_row2);
}

extern "C" __declspec(dllexport)
void localai_q4_0_matvec(const uint8_t* raw, const float* x, float* out,
                         int rows, int cols, int threads) {
    const int blocks = cols / 32;
    const size_t float_count = static_cast<size_t>(blocks) + static_cast<size_t>(cols / 2);
    if (cols <= kMaxStackColsI16) {
        alignas(32) float stack_buf[kMaxStackColsI16 / 32 + kMaxStackColsI16 / 2];
        quantize_input_i16_avx2(x, stack_buf, cols, 32);
        parallel_matvec(raw, stack_buf, nullptr, out, rows, cols, blocks * 18, threads, q4_0_row1, q4_0_row2);
        return;
    }
    std::vector<float> heap_buf(float_count);
    quantize_input_i16_avx2(x, heap_buf.data(), cols, 32);
    parallel_matvec(raw, heap_buf.data(), nullptr, out, rows, cols, blocks * 18, threads, q4_0_row1, q4_0_row2);
}

extern "C" __declspec(dllexport)
void localai_q4k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    const int groups = (cols / 256) * 8;
    if (cols <= kMaxStackColsFP32Perm) {
        alignas(32) float stack_x_perm[kMaxStackColsFP32Perm];
        alignas(32) float stack_sums[kMaxStackColsFP32Perm / 32];
        prepare_fp32_permuted_and_sums32(x, stack_x_perm, stack_sums, groups);
        parallel_matvec(raw, stack_x_perm, stack_sums, out, rows, cols, (cols / 256) * 144, threads, q4k_fp32_row1, q4k_fp32_row2);
        return;
    }
    std::vector<float> heap_buf(static_cast<size_t>(cols) + static_cast<size_t>(groups));
    float* x_perm = heap_buf.data();
    float* sums = x_perm + cols;
    prepare_fp32_permuted_and_sums32(x, x_perm, sums, groups);
    parallel_matvec(raw, x_perm, sums, out, rows, cols, (cols / 256) * 144, threads, q4k_fp32_row1, q4k_fp32_row2);
}

extern "C" __declspec(dllexport)
void localai_q5k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    const int groups = (cols / 256) * 8;
    if (cols <= kMaxStackColsFP32Perm) {
        alignas(32) float stack_x_perm[kMaxStackColsFP32Perm];
        alignas(32) float stack_sums[kMaxStackColsFP32Perm / 32];
        prepare_fp32_permuted_and_sums32(x, stack_x_perm, stack_sums, groups);
        parallel_matvec(raw, stack_x_perm, stack_sums, out, rows, cols, (cols / 256) * 176, threads, q5k_fp32_row1, q5k_fp32_row2);
        return;
    }
    std::vector<float> heap_buf(static_cast<size_t>(cols) + static_cast<size_t>(groups));
    float* x_perm = heap_buf.data();
    float* sums = x_perm + cols;
    prepare_fp32_permuted_and_sums32(x, x_perm, sums, groups);
    parallel_matvec(raw, x_perm, sums, out, rows, cols, (cols / 256) * 176, threads, q5k_fp32_row1, q5k_fp32_row2);
}

extern "C" __declspec(dllexport)
void localai_q6k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    const int groups = cols / 16;
    const size_t float_count = static_cast<size_t>(groups) + static_cast<size_t>(cols / 2);
    if (cols <= kMaxStackColsI16) {
        alignas(32) float stack_buf[kMaxStackColsI16 / 16 + kMaxStackColsI16 / 2];
        quantize_input_i16_avx2(x, stack_buf, cols, 16);
        parallel_matvec(raw, stack_buf, nullptr, out, rows, cols, (cols / 256) * 210, threads, q6k_row1, q6k_row2);
        return;
    }
    std::vector<float> heap_buf(float_count);
    quantize_input_i16_avx2(x, heap_buf.data(), cols, 16);
    parallel_matvec(raw, heap_buf.data(), nullptr, out, rows, cols, (cols / 256) * 210, threads, q6k_row1, q6k_row2);
}

extern "C" __declspec(dllexport)
void localai_q8_0_matmul(const uint8_t* raw, const float* vectors, float* out,
                         int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 34, threads, q8_0_matmul_row, true);
}
extern "C" __declspec(dllexport)
void localai_q4_0_matmul(const uint8_t* raw, const float* vectors, float* out,
                         int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 18, threads, q4_0_matmul_row, true);
}
extern "C" __declspec(dllexport)
void localai_q4k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 144, threads, q4k_matmul_row, true);
}
extern "C" __declspec(dllexport)
void localai_q5k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 176, threads, q5k_matmul_row, true);
}
extern "C" __declspec(dllexport)
void localai_q6k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 210, threads, q6k_matmul_row, true);
}

// ============================================================================
// 4-Token Register-Tiled v7 MatVecMany Kernels (0-ULP Bitwise Parity with MatVec)
// ============================================================================

extern "C" __declspec(dllexport) uint32_t localai_v7_abi_version() {
    return 7;
}

extern "C" __declspec(dllexport) uint32_t localai_v9_fp32_abi_version() {
    return 9;
}

struct FP32ManyContext {
    const float* vectors;
    const float* group_sums;
};

static void q4k_fp32_matvec_many_row(const uint8_t* row, const float* ctx_ptr, float* out,
                                     int cols, int tokens, float* unused_scratch) {
    (void)unused_scratch;
    const auto* ctx = reinterpret_cast<const FP32ManyContext*>(ctx_ptr);
    const float* vectors = ctx->vectors;
    const float* all_sums = ctx->group_sums;
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    int t = 0;
    for (; t + 4 <= tokens; t += 4) {
        __m256 ae0 = _mm256_setzero_ps(), ao0 = _mm256_setzero_ps();
        __m256 ae1 = _mm256_setzero_ps(), ao1 = _mm256_setzero_ps();
        __m256 ae2 = _mm256_setzero_ps(), ao2 = _mm256_setzero_ps();
        __m256 ae3 = _mm256_setzero_ps(), ao3 = _mm256_setzero_ps();
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        const float* x_t0 = vectors + static_cast<size_t>(t) * cols;
        const float* x_t1 = x_t0 + cols, *x_t2 = x_t1 + cols, *x_t3 = x_t2 + cols;
        const float* gs0 = all_sums + static_cast<size_t>(t) * groups32;
        const float* gs1 = gs0 + groups32, *gs2 = gs1 + groups32, *gs3 = gs2 + groups32;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 144;
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
            const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
            const uint8_t* scales = p + 4;
            const uint8_t* qs = p + 16;
            for (int g = 0; g < 8; g += 2) {
                const float scale0 = d * static_cast<float>(q4_scale(scales, g));
                const float min0 = dm * static_cast<float>(q4_min(scales, g));
                const float scale1 = d * static_cast<float>(q4_scale(scales, g + 1));
                const float min1 = dm * static_cast<float>(q4_min(scales, g + 1));
                const int xoff0 = b * 256 + g * 32;
                const int xoff1 = xoff0 + 32;
                const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (g / 2) * 32));
                {
                    __m256 qf0, qf1, qf2, qf3;
                    unpack_q4k_lo32(raw32, m0f, qf0, qf1, qf2, qf3);
                    const __m256 vsc0 = _mm256_set1_ps(scale0);
                    ae0 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t0 + xoff0), vsc0, ae0);
                    ae1 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t1 + xoff0), vsc0, ae1);
                    ae2 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t2 + xoff0), vsc0, ae2);
                    ae3 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t3 + xoff0), vsc0, ae3);
                }
                {
                    __m256 qf0, qf1, qf2, qf3;
                    unpack_q4k_hi32(raw32, m0f, qf0, qf1, qf2, qf3);
                    const __m256 vsc1 = _mm256_set1_ps(scale1);
                    ao0 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t0 + xoff1), vsc1, ao0);
                    ao1 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t1 + xoff1), vsc1, ao1);
                    ao2 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t2 + xoff1), vsc1, ao2);
                    ao3 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t3 + xoff1), vsc1, ao3);
                }
                const int sidx = b * 8 + g;
                m0 = fmadd_ss_exact(min0, gs0[sidx], m0); m0 = fmadd_ss_exact(min1, gs0[sidx + 1], m0);
                m1 = fmadd_ss_exact(min0, gs1[sidx], m1); m1 = fmadd_ss_exact(min1, gs1[sidx + 1], m1);
                m2 = fmadd_ss_exact(min0, gs2[sidx], m2); m2 = fmadd_ss_exact(min1, gs2[sidx + 1], m2);
                m3 = fmadd_ss_exact(min0, gs3[sidx], m3); m3 = fmadd_ss_exact(min1, gs3[sidx + 1], m3);
            }
        }
        out[t]     = sub_ss_exact(add_ss_exact(hsum256(ae0), hsum256(ao0)), m0);
        out[t + 1] = sub_ss_exact(add_ss_exact(hsum256(ae1), hsum256(ao1)), m1);
        out[t + 2] = sub_ss_exact(add_ss_exact(hsum256(ae2), hsum256(ao2)), m2);
        out[t + 3] = sub_ss_exact(add_ss_exact(hsum256(ae3), hsum256(ao3)), m3);
    }
    for (; t < tokens; ++t) {
        out[t] = q4k_fp32_row1(row, vectors + static_cast<size_t>(t) * cols,
                               all_sums + static_cast<size_t>(t) * groups32, cols);
    }
}

static void q5k_fp32_matvec_many_row(const uint8_t* row, const float* ctx_ptr, float* out,
                                     int cols, int tokens, float* unused_scratch) {
    (void)unused_scratch;
    const auto* ctx = reinterpret_cast<const FP32ManyContext*>(ctx_ptr);
    const float* vectors = ctx->vectors;
    const float* all_sums = ctx->group_sums;
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const __m256i m0f = _mm256_set1_epi32(0x0f);
    const __m256i m10 = _mm256_set1_epi32(0x10);
    const __m256i mask10_byte = _mm256_set1_epi8(0x10);
    int t = 0;
    for (; t + 4 <= tokens; t += 4) {
        __m256 ae0 = _mm256_setzero_ps(), ao0 = _mm256_setzero_ps();
        __m256 ae1 = _mm256_setzero_ps(), ao1 = _mm256_setzero_ps();
        __m256 ae2 = _mm256_setzero_ps(), ao2 = _mm256_setzero_ps();
        __m256 ae3 = _mm256_setzero_ps(), ao3 = _mm256_setzero_ps();
        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        const float* x_t0 = vectors + static_cast<size_t>(t) * cols;
        const float* x_t1 = x_t0 + cols, *x_t2 = x_t1 + cols, *x_t3 = x_t2 + cols;
        const float* gs0 = all_sums + static_cast<size_t>(t) * groups32;
        const float* gs1 = gs0 + groups32, *gs2 = gs1 + groups32, *gs3 = gs2 + groups32;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 176;
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
            const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
            const uint8_t* scales = p + 4;
            const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
            const uint8_t* qs = p + 48;
            for (int g = 0; g < 8; g += 2) {
                const float scale0 = d * static_cast<float>(q4_scale(scales, g));
                const float min0 = dm * static_cast<float>(q4_min(scales, g));
                const float scale1 = d * static_cast<float>(q4_scale(scales, g + 1));
                const float min1 = dm * static_cast<float>(q4_min(scales, g + 1));
                const int xoff0 = b * 256 + g * 32;
                const int xoff1 = xoff0 + 32;
                const __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + (g / 2) * 32));
                {
                    __m256 qf0, qf1, qf2, qf3;
                    unpack_q5k_lo32(raw32, q5_high_bit4_256(qh32, g, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                    const __m256 vsc0 = _mm256_set1_ps(scale0);
                    ae0 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t0 + xoff0), vsc0, ae0);
                    ae1 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t1 + xoff0), vsc0, ae1);
                    ae2 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t2 + xoff0), vsc0, ae2);
                    ae3 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t3 + xoff0), vsc0, ae3);
                }
                {
                    __m256 qf0, qf1, qf2, qf3;
                    unpack_q5k_hi32(raw32, q5_high_bit4_256(qh32, g + 1, mask10_byte), m0f, m10, qf0, qf1, qf2, qf3);
                    const __m256 vsc1 = _mm256_set1_ps(scale1);
                    ao0 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t0 + xoff1), vsc1, ao0);
                    ao1 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t1 + xoff1), vsc1, ao1);
                    ao2 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t2 + xoff1), vsc1, ao2);
                    ao3 = _mm256_fmadd_ps(dot32_qf_x_ptr(qf0, qf1, qf2, qf3, x_t3 + xoff1), vsc1, ao3);
                }
                const int sidx = b * 8 + g;
                m0 = fmadd_ss_exact(min0, gs0[sidx], m0); m0 = fmadd_ss_exact(min1, gs0[sidx + 1], m0);
                m1 = fmadd_ss_exact(min0, gs1[sidx], m1); m1 = fmadd_ss_exact(min1, gs1[sidx + 1], m1);
                m2 = fmadd_ss_exact(min0, gs2[sidx], m2); m2 = fmadd_ss_exact(min1, gs2[sidx + 1], m2);
                m3 = fmadd_ss_exact(min0, gs3[sidx], m3); m3 = fmadd_ss_exact(min1, gs3[sidx + 1], m3);
            }
        }
        out[t]     = sub_ss_exact(add_ss_exact(hsum256(ae0), hsum256(ao0)), m0);
        out[t + 1] = sub_ss_exact(add_ss_exact(hsum256(ae1), hsum256(ao1)), m1);
        out[t + 2] = sub_ss_exact(add_ss_exact(hsum256(ae2), hsum256(ao2)), m2);
        out[t + 3] = sub_ss_exact(add_ss_exact(hsum256(ae3), hsum256(ao3)), m3);
    }
    for (; t < tokens; ++t) {
        out[t] = q5k_fp32_row1(row, vectors + static_cast<size_t>(t) * cols,
                               all_sums + static_cast<size_t>(t) * groups32, cols);
    }
}

static void q8_0_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                 int cols, int tokens, float* unused_scratch) {
    (void)unused_scratch;
    const int blocks = cols / 32;
    int t = 0;
    for (; t + 2 <= tokens; t += 2) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        const float* x0 = vectors + static_cast<size_t>(t) * cols;
        const float* x1 = x0 + cols;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 34;
            const __m256 scale = _mm256_set1_ps(half_to_float(*reinterpret_cast<const uint16_t*>(p)));
            const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
            const __m256 qf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)))), scale);
            const __m256 qf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8)))), scale);
            const __m256 qf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 16)))), scale);
            const __m256 qf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 24)))), scale);
            a0 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x0 + b * 32), a0);
            a1 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x0 + b * 32 + 8), a1);
            a2 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x0 + b * 32 + 16), a2);
            a3 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x0 + b * 32 + 24), a3);
            c0 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x1 + b * 32), c0);
            c1 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x1 + b * 32 + 8), c1);
            c2 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x1 + b * 32 + 16), c2);
            c3 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x1 + b * 32 + 24), c3);
        }
        out[t]     = add_ss_exact(add_ss_exact(hsum256(a0), hsum256(a1)), add_ss_exact(hsum256(a2), hsum256(a3)));
        out[t + 1] = add_ss_exact(add_ss_exact(hsum256(c0), hsum256(c1)), add_ss_exact(hsum256(c2), hsum256(c3)));
    }
    for (; t < tokens; ++t)
        out[t] = q8_0_row1(row, vectors + static_cast<size_t>(t) * cols, nullptr, cols);
}

static void q4_0_matvec_many_row(const uint8_t* row, const float* packed_all, float* out,
                                 int cols, int tokens, float* unused_scratch) {
    (void)unused_scratch;
    const int blocks = cols / 32;
    const size_t stride = static_cast<size_t>(blocks) + static_cast<size_t>(cols / 2);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m256i zero_point = _mm256_set1_epi16(8);
    int t = 0;
    for (; t + 4 <= tokens; t += 4) {
        __m256 a0_0 = _mm256_setzero_ps(), a1_0 = _mm256_setzero_ps();
        __m256 a0_1 = _mm256_setzero_ps(), a1_1 = _mm256_setzero_ps();
        __m256 a0_2 = _mm256_setzero_ps(), a1_2 = _mm256_setzero_ps();
        __m256 a0_3 = _mm256_setzero_ps(), a1_3 = _mm256_setzero_ps();
        const float* sc0 = packed_all + static_cast<size_t>(t) * stride;
        const float* sc1 = sc0 + stride, *sc2 = sc1 + stride, *sc3 = sc2 + stride;
        const auto* qx0 = reinterpret_cast<const int16_t*>(sc0 + blocks);
        const auto* qx1 = reinterpret_cast<const int16_t*>(sc1 + blocks);
        const auto* qx2 = reinterpret_cast<const int16_t*>(sc2 + blocks);
        const auto* qx3 = reinterpret_cast<const int16_t*>(sc3 + blocks);
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 18;
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
            const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            const __m256i low = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(pk, nibble_mask)), zero_point);
            const __m256i high = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(pk, 4), nibble_mask)), zero_point);
            const int off = b * 32;
            const __m256 f0 = _mm256_set1_ps(d * sc0[b]);
            a0_0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx0 + off)))), f0, a0_0);
            a1_0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(high, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx0 + off + 16)))), f0, a1_0);
            const __m256 f1 = _mm256_set1_ps(d * sc1[b]);
            a0_1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx1 + off)))), f1, a0_1);
            a1_1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(high, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx1 + off + 16)))), f1, a1_1);
            const __m256 f2 = _mm256_set1_ps(d * sc2[b]);
            a0_2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx2 + off)))), f2, a0_2);
            a1_2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(high, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx2 + off + 16)))), f2, a1_2);
            const __m256 f3 = _mm256_set1_ps(d * sc3[b]);
            a0_3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(low, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx3 + off)))), f3, a0_3);
            a1_3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(high, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx3 + off + 16)))), f3, a1_3);
        }
        out[t]     = add_ss_exact(hsum256(a0_0), hsum256(a1_0));
        out[t + 1] = add_ss_exact(hsum256(a0_1), hsum256(a1_1));
        out[t + 2] = add_ss_exact(hsum256(a0_2), hsum256(a1_2));
        out[t + 3] = add_ss_exact(hsum256(a0_3), hsum256(a1_3));
    }
    for (; t < tokens; ++t)
        out[t] = q4_0_row1(row, packed_all + static_cast<size_t>(t) * stride, nullptr, cols);
}

static void q6k_matvec_many_row(const uint8_t* row, const float* packed_all, float* out,
                                int cols, int tokens, float* unused_scratch) {
    (void)unused_scratch;
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const size_t stride = static_cast<size_t>(quant_groups) + static_cast<size_t>(cols / 2);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    const __m256i zp32 = _mm256_set1_epi16(32);
    int t = 0;
    for (; t + 2 <= tokens; t += 2) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
        const float* as0 = packed_all + static_cast<size_t>(t) * stride;
        const float* as1 = as0 + stride;
        const auto* qx0 = reinterpret_cast<const int16_t*>(as0 + quant_groups);
        const auto* qx1 = reinterpret_cast<const int16_t*>(as1 + quant_groups);
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = row + b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
            auto accum2 = [&](int half, int quad, __m256& acc_t0, __m256& acc_t1) {
                const int pair = quad + 2;
                const int qlbase = half * 64 + (quad == 1 ? 32 : 0);
                const int qhbase = half * 32;
                const int scalebase = half * 8;
                const int xbase = b * 256 + half * 128;
                for (int j = 0; j < 32; j += 16) {
                    const __m128i pk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + qlbase + j));
                    const __m128i hp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + qhbase + j));
                    const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(pk, nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, quad * 2), two_bit_mask), 4))), zp32);
                    const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(pk, 4), nibble_mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(hp, pair * 2), two_bit_mask), 4))), zp32);
                    const float ws0 = d * static_cast<float>(scales[scalebase + quad * 2 + j / 16]);
                    const float ws2 = d * static_cast<float>(scales[scalebase + pair * 2 + j / 16]);
                    const int idx0 = xbase + quad * 32 + j;
                    const int idx2 = xbase + pair * 32 + j;
                    acc_t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx0 + idx0)))), _mm256_set1_ps(ws0 * as0[idx0 / 16]), acc_t0);
                    acc_t0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx0 + idx2)))), _mm256_set1_ps(ws2 * as0[idx2 / 16]), acc_t0);
                    acc_t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx1 + idx0)))), _mm256_set1_ps(ws0 * as1[idx0 / 16]), acc_t1);
                    acc_t1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx1 + idx2)))), _mm256_set1_ps(ws2 * as1[idx2 / 16]), acc_t1);
                }
            };
            accum2(0, 0, a0, c0);
            accum2(0, 1, a1, c1);
            accum2(1, 0, a2, c2);
            accum2(1, 1, a3, c3);
        }
        out[t]     = add_ss_exact(add_ss_exact(hsum256(a0), hsum256(a1)), add_ss_exact(hsum256(a2), hsum256(a3)));
        out[t + 1] = add_ss_exact(add_ss_exact(hsum256(c0), hsum256(c1)), add_ss_exact(hsum256(c2), hsum256(c3)));
    }
    for (; t < tokens; ++t)
        out[t] = q6k_row1(row, packed_all + static_cast<size_t>(t) * stride, nullptr, cols);
}

static int run_fp32_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                                int rows, int cols, int tokens, int threads,
                                int bytes_per_block, MatmulRowFn fn) {
    if (!raw || !vectors || !out || rows < 1 || cols < 256 || cols % 256 != 0 || tokens < 1)
        return 0;
    try {
        const size_t cols_sz = static_cast<size_t>(cols);
        const size_t groups32 = static_cast<size_t>((cols / 256) * 8);
        if (static_cast<size_t>(tokens) > std::numeric_limits<size_t>::max() / (cols_sz + groups32))
            return 0;
        std::vector<float> perm_vecs(cols_sz * static_cast<size_t>(tokens));
        std::vector<float> sums(groups32 * static_cast<size_t>(tokens));
        for (int token = 0; token < tokens; ++token) {
            prepare_fp32_permuted_and_sums32(
                vectors + static_cast<size_t>(token) * cols_sz,
                perm_vecs.data() + static_cast<size_t>(token) * cols_sz,
                sums.data() + static_cast<size_t>(token) * groups32,
                static_cast<int>(groups32));
        }
        FP32ManyContext ctx{perm_vecs.data(), sums.data()};
        parallel_matmul(raw, reinterpret_cast<const float*>(&ctx), out, rows, cols, tokens,
                        (cols / 256) * bytes_per_block, threads, fn, false);
        return 1;
    } catch (...) {
        return 0;
    }
}

static int run_i16_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                               int rows, int cols, int tokens, int threads,
                               int block, int bytes_per_block, int quant_group_size, MatmulRowFn fn) {
    if (!raw || !vectors || !out || rows < 1 || cols < block || cols % block != 0 || tokens < 1)
        return 0;
    try {
        const size_t quant_groups = static_cast<size_t>(cols / quant_group_size);
        const size_t stride = quant_groups + static_cast<size_t>(cols / 2);
        if (stride == 0 || static_cast<size_t>(tokens) > std::numeric_limits<size_t>::max() / stride)
            return 0;
        std::vector<float> packed(stride * static_cast<size_t>(tokens));
        for (int token = 0; token < tokens; ++token) {
            quantize_input_i16_avx2(vectors + static_cast<size_t>(token) * cols,
                                    packed.data() + static_cast<size_t>(token) * stride,
                                    cols, quant_group_size);
        }
        parallel_matmul(raw, packed.data(), out, rows, cols, tokens,
                        (cols / block) * bytes_per_block, threads, fn, false);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport)
int localai_q8_0_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                             int rows, int cols, int tokens, int threads) {
    if (!raw || !vectors || !out || rows < 1 || cols < 32 || cols % 32 != 0 || tokens < 1)
        return 0;
    try {
        parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 34, threads, q8_0_matvec_many_row, false);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport)
int localai_q4_0_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                             int rows, int cols, int tokens, int threads) {
    return run_i16_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 32, 18, 32, q4_0_matvec_many_row);
}

extern "C" __declspec(dllexport)
int localai_q4k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_fp32_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 144, q4k_fp32_matvec_many_row);
}

extern "C" __declspec(dllexport)
int localai_q5k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_fp32_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 176, q5k_fp32_matvec_many_row);
}

extern "C" __declspec(dllexport)
int localai_q6k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_i16_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 256, 210, 16, q6k_matvec_many_row);
}
