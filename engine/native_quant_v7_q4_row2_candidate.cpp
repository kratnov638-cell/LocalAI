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

static inline float half_to_float(uint16_t h) {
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
static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Quantize activations to signed int16 in small groups: 32 values for Q4_K /
// Q5_K and 16 for Q6_K. The 15-bit range keeps error tiny while allowing AVX2
// integer dot products to replace repeated int-to-float conversions and FMAs.
// Layout: x[cols], optional 32-value sums, one float scale per quant group,
// followed by cols int16 activation values in the final float slots.
static std::vector<float> quantize_input(const float* x, int cols, int sum_groups, int quant_group_size) {
    const int quant_groups = cols / quant_group_size;
    const size_t float_count = static_cast<size_t>(cols) + sum_groups + quant_groups + cols / 2;
    std::vector<float> packed(float_count);
    std::memcpy(packed.data(), x, static_cast<size_t>(cols) * sizeof(float));
    for (int g = 0; g < sum_groups; ++g) {
        float sum = 0.0f;
        const int first = g * 32;
        for (int j = 0; j < 32; ++j) sum += x[first + j];
        packed[cols + g] = sum;
    }
    float* scales = packed.data() + cols + sum_groups;
    auto* qx = reinterpret_cast<int16_t*>(scales + quant_groups);
    for (int g = 0; g < quant_groups; ++g) {
        float max_abs = 0.0f;
        const int first = g * quant_group_size;
        for (int j = 0; j < quant_group_size; ++j) max_abs = std::max(max_abs, std::fabs(x[first + j]));
        const float scale = max_abs > 1.0e-20f ? max_abs / 32767.0f : 1.0f;
        scales[g] = scale;
        for (int j = 0; j < quant_group_size; ++j) {
            long q = std::lrintf(x[first + j] / scale);
            q = std::max(-32767L, std::min(32767L, q));
            qx[first + j] = static_cast<int16_t>(q);
        }
    }
    return packed;
}

// Q4_K/Q5_K use one activation scale per 32-value group. An int8 activation
// vector lets the AVX2 kernels consume the packed weight nibbles directly with
// VPMADDUBSW instead of expanding every nibble to int16 first.
static std::vector<float> quantize_input_q8(const float* x, int cols, int sum_groups) {
    const int quant_groups = cols / 32;
    const size_t float_count = static_cast<size_t>(cols) + sum_groups + quant_groups + (cols + 3) / 4;
    std::vector<float> packed(float_count);
    std::memcpy(packed.data(), x, static_cast<size_t>(cols) * sizeof(float));
    for (int g = 0; g < sum_groups; ++g) {
        float sum = 0.0f;
        for (int j = 0; j < 32; ++j) sum += x[g * 32 + j];
        packed[cols + g] = sum;
    }
    float* scales = packed.data() + cols + sum_groups;
    auto* qx = reinterpret_cast<int8_t*>(scales + quant_groups);
    for (int g = 0; g < quant_groups; ++g) {
        const int first = g * 32;
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j) max_abs = std::max(max_abs, std::fabs(x[first + j]));
        const float scale = max_abs > 1.0e-20f ? max_abs / 127.0f : 1.0f;
        scales[g] = scale;
        for (int j = 0; j < 32; ++j) {
            long q = std::lrintf(x[first + j] / scale);
            q = std::max(-127L, std::min(127L, q));
            qx[first + j] = static_cast<int8_t>(q);
        }
    }
    return packed;
}

static inline __m256i dot_u8_s8_32_lanes(__m256i q8, const int8_t* x8) {
    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x8));
    const __m256i pairs = _mm256_maddubs_epi16(q8, xv);
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

alignas(32) static const uint8_t q4k_nibble_mask_data[32] = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15
};
alignas(32) static const int16_t q4k_dot_ones_data[16] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static inline __m256i q4k_dot_loaded(__m256i q8, __m256i xv) {
    const __m256i pairs = _mm256_maddubs_epi16(q8, xv);
    return _mm256_madd_epi16(pairs, _mm256_load_si256(reinterpret_cast<const __m256i*>(q4k_dot_ones_data)));
}

static inline int q4_scale(const uint8_t* s, int g) {
    if (g < 4) return s[g] & 0x3f;
    return (s[g + 4] & 0x0f) | ((s[g - 4] >> 6) << 4);
}
static inline int q4_min(const uint8_t* s, int g) {
    if (g < 4) return s[g + 4] & 0x3f;
    return (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
}

static float q8_0_row(const uint8_t* row, const float* x, int cols) {
    // Each 8-value slice has its own accumulator across all blocks. Explicitly
    // unroll the four slices so the compiler can overlap independent loads and
    // FMAs without a per-block horizontal reduction or branch-heavy dispatch.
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
    return (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
}

// Q4_0 is common in compact GGUF checkpoints but was previously falling back
// to full row dequantization on every token. Quantize activations once per
// 32-value block and do the signed 4-bit dot in AVX2 integer lanes.
static float q4_0_row(const uint8_t* row, const float* x, int cols) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int blocks = cols / 32;
    const float* activation_scales = x + cols + blocks;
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
        const __m256i dot0 = _mm256_madd_epi16(low, x0);
        const __m256i dot1 = _mm256_madd_epi16(high, x1);
        const __m256 factor = _mm256_set1_ps(d * activation_scales[b]);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), factor, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), factor, acc1);
    }
    // The SIMD lanes already hold signed values (nibble - 8), so no separate
    // zero-point correction term is required.
    return hsum256(acc0) + hsum256(acc1);
}

static float q4k_row(const uint8_t* row, const float* x, int cols) {
    // Keep dot products in SIMD lanes across blocks. The old path horizontally
    // reduced every 32-value group to a scalar, creating many reductions and a
    // long dependency chain. Four independent vector accumulators reduce only
    // once per stream at the end of the row.
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float minimum_total = 0.0f;
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const float* activation_scales = x + cols + groups32;
    const auto* qx = reinterpret_cast<const int8_t*>(activation_scales + groups32);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 144;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qs = p + 16;
        auto accumulate_pair = [&](int g, __m256& acc) {
            const float scale0 = d * q4_scale(scales, g);
            const float minimum0 = dm * q4_min(scales, g);
            const float scale1 = d * q4_scale(scales, g + 1);
            const float minimum1 = dm * q4_min(scales, g + 1);
            const int qbase = (g / 2) * 32;
            const int xbase0 = b * 256 + g * 32;
            const int xbase1 = xbase0 + 32;
            // Each byte stores one low-nibble value for group g and one
            // high-nibble value for group g+1, so both 32-value dots are
            // computed directly without expanding to int16.
            const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + qbase));
            const __m256i q0 = _mm256_and_si256(bytes, nibble_mask);
            const __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), nibble_mask);
            const __m256i dot0 = dot_u8_s8_32_lanes(q0, qx + xbase0);
            const __m256i dot1 = dot_u8_s8_32_lanes(q1, qx + xbase1);
            const float sx0 = activation_scales[b * 8 + g];
            const float sx1 = activation_scales[b * 8 + g + 1];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(scale0 * sx0), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(scale1 * sx1), acc);
            minimum_total += minimum0 * x[cols + b * 8 + g];
            minimum_total += minimum1 * x[cols + b * 8 + g + 1];
        };
        accumulate_pair(0, acc0);
        accumulate_pair(2, acc1);
        accumulate_pair(4, acc2);
        accumulate_pair(6, acc3);
    }
    return ((hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3))) - minimum_total;
}

static __forceinline __m256 q4k_pair_accumulate_low(__m256i bytes, __m256i xq,
                                                   float d, int scale, float sx, __m256 acc) {
    const __m256i q = _mm256_and_si256(bytes, _mm256_load_si256(reinterpret_cast<const __m256i*>(q4k_nibble_mask_data)));
    const __m256i dot = q4k_dot_loaded(q, xq);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps((d * scale) * sx), acc);
}

static __forceinline __m256 q4k_pair_accumulate_high(__m256i bytes, __m256i xq,
                                                    float d, int scale, float sx, __m256 acc) {
    const __m256i q = _mm256_and_si256(_mm256_srli_epi16(bytes, 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(q4k_nibble_mask_data)));
    const __m256i dot = q4k_dot_loaded(q, xq);
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps((d * scale) * sx), acc);
}

// Experimental Q4_K two-row MatVec. The Q8 activation bytes are common to
// adjacent output rows, so load each 32-byte activation vector once and reuse
// it for both rows. Four accumulators per row and the original arithmetic order
// are retained; explicit unrolling avoids dynamic accumulator references.
static void q4k_row_pair(const uint8_t* row0, const uint8_t* row1,
                         const float* x, float* out0, float* out1, int cols) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    float minimum0 = 0.0f, minimum1 = 0.0f;
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const float* activation_scales = x + cols + groups32;
    const auto* qx = reinterpret_cast<const int8_t*>(activation_scales + groups32);

    for (int block = 0; block < blocks; ++block) {
        const uint8_t* p0 = row0 + block * 144;
        const uint8_t* p1 = row1 + block * 144;
        const float d0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0));
        const float dm0 = half_to_float(*reinterpret_cast<const uint16_t*>(p0 + 2));
        const float d1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1));
        const float dm1 = half_to_float(*reinterpret_cast<const uint16_t*>(p1 + 2));
        const uint8_t* s0 = p0 + 4;
        const uint8_t* s1 = p1 + 4;
        const uint8_t* q0 = p0 + 16;
        const uint8_t* q1 = p1 + 16;

        const __m256i bytes00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 0));
        const __m256i bytes01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + 0));
        const __m256i x00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 0));
        a0 = q4k_pair_accumulate_low(bytes00, x00, d0, q4_scale(s0, 0), activation_scales[block * 8 + 0], a0);
        b0 = q4k_pair_accumulate_low(bytes01, x00, d1, q4_scale(s1, 0), activation_scales[block * 8 + 0], b0);
        const __m256i x01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 32));
        a0 = q4k_pair_accumulate_high(bytes00, x01, d0, q4_scale(s0, 1), activation_scales[block * 8 + 1], a0);
        b0 = q4k_pair_accumulate_high(bytes01, x01, d1, q4_scale(s1, 1), activation_scales[block * 8 + 1], b0);
        minimum0 += (dm0 * q4_min(s0, 0)) * x[cols + block * 8 + 0];
        minimum0 += (dm0 * q4_min(s0, 1)) * x[cols + block * 8 + 1];
        minimum1 += (dm1 * q4_min(s1, 0)) * x[cols + block * 8 + 0];
        minimum1 += (dm1 * q4_min(s1, 1)) * x[cols + block * 8 + 1];

        const __m256i bytes20 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 32));
        const __m256i bytes21 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + 32));
        const __m256i x20 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 64));
        a1 = q4k_pair_accumulate_low(bytes20, x20, d0, q4_scale(s0, 2), activation_scales[block * 8 + 2], a1);
        b1 = q4k_pair_accumulate_low(bytes21, x20, d1, q4_scale(s1, 2), activation_scales[block * 8 + 2], b1);
        const __m256i x21 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 96));
        a1 = q4k_pair_accumulate_high(bytes20, x21, d0, q4_scale(s0, 3), activation_scales[block * 8 + 3], a1);
        b1 = q4k_pair_accumulate_high(bytes21, x21, d1, q4_scale(s1, 3), activation_scales[block * 8 + 3], b1);
        minimum0 += (dm0 * q4_min(s0, 2)) * x[cols + block * 8 + 2];
        minimum0 += (dm0 * q4_min(s0, 3)) * x[cols + block * 8 + 3];
        minimum1 += (dm1 * q4_min(s1, 2)) * x[cols + block * 8 + 2];
        minimum1 += (dm1 * q4_min(s1, 3)) * x[cols + block * 8 + 3];

        const __m256i bytes40 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 64));
        const __m256i bytes41 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + 64));
        const __m256i x40 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 128));
        a2 = q4k_pair_accumulate_low(bytes40, x40, d0, q4_scale(s0, 4), activation_scales[block * 8 + 4], a2);
        b2 = q4k_pair_accumulate_low(bytes41, x40, d1, q4_scale(s1, 4), activation_scales[block * 8 + 4], b2);
        const __m256i x41 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 160));
        a2 = q4k_pair_accumulate_high(bytes40, x41, d0, q4_scale(s0, 5), activation_scales[block * 8 + 5], a2);
        b2 = q4k_pair_accumulate_high(bytes41, x41, d1, q4_scale(s1, 5), activation_scales[block * 8 + 5], b2);
        minimum0 += (dm0 * q4_min(s0, 4)) * x[cols + block * 8 + 4];
        minimum0 += (dm0 * q4_min(s0, 5)) * x[cols + block * 8 + 5];
        minimum1 += (dm1 * q4_min(s1, 4)) * x[cols + block * 8 + 4];
        minimum1 += (dm1 * q4_min(s1, 5)) * x[cols + block * 8 + 5];

        const __m256i bytes60 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + 96));
        const __m256i bytes61 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + 96));
        const __m256i x60 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 192));
        a3 = q4k_pair_accumulate_low(bytes60, x60, d0, q4_scale(s0, 6), activation_scales[block * 8 + 6], a3);
        b3 = q4k_pair_accumulate_low(bytes61, x60, d1, q4_scale(s1, 6), activation_scales[block * 8 + 6], b3);
        const __m256i x61 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + block * 256 + 224));
        a3 = q4k_pair_accumulate_high(bytes60, x61, d0, q4_scale(s0, 7), activation_scales[block * 8 + 7], a3);
        b3 = q4k_pair_accumulate_high(bytes61, x61, d1, q4_scale(s1, 7), activation_scales[block * 8 + 7], b3);
        minimum0 += (dm0 * q4_min(s0, 6)) * x[cols + block * 8 + 6];
        minimum0 += (dm0 * q4_min(s0, 7)) * x[cols + block * 8 + 7];
        minimum1 += (dm1 * q4_min(s1, 6)) * x[cols + block * 8 + 6];
        minimum1 += (dm1 * q4_min(s1, 7)) * x[cols + block * 8 + 7];
    }
    *out0 = ((hsum256(a0) + hsum256(a1)) + (hsum256(a2) + hsum256(a3))) - minimum0;
    *out1 = ((hsum256(b0) + hsum256(b1)) + (hsum256(b2) + hsum256(b3))) - minimum1;
}

static float q5k_row(const uint8_t* row, const float* x, int cols) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float minimum_total = 0.0f;
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const float* activation_scales = x + cols + groups32;
    const auto* qx = reinterpret_cast<const int8_t*>(activation_scales + groups32);
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i bit_mask = _mm256_set1_epi8(0x01);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 176;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const float dm = half_to_float(*reinterpret_cast<const uint16_t*>(p + 2));
        const uint8_t* scales = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* qs = p + 48;
        auto accumulate_pair = [&](int g, __m256& acc) {
            const float scale0 = d * q4_scale(scales, g), minimum0 = dm * q4_min(scales, g);
            const float scale1 = d * q4_scale(scales, g + 1), minimum1 = dm * q4_min(scales, g + 1);
            const int qbase = (g / 2) * 32;
            const int xbase0 = b * 256 + g * 32, xbase1 = xbase0 + 32;
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + qbase));
            const __m256i low0 = _mm256_and_si256(packed, nibble_mask);
            const __m256i low1 = _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask);
            const __m256i high_packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh));
            const __m256i high0 = _mm256_and_si256(_mm256_srli_epi16(high_packed, g), bit_mask);
            const __m256i high1 = _mm256_and_si256(_mm256_srli_epi16(high_packed, g + 1), bit_mask);
            const __m256i q0 = _mm256_or_si256(low0, _mm256_slli_epi16(high0, 4));
            const __m256i q1 = _mm256_or_si256(low1, _mm256_slli_epi16(high1, 4));
            const __m256i dot0 = dot_u8_s8_32_lanes(q0, qx + xbase0);
            const __m256i dot1 = dot_u8_s8_32_lanes(q1, qx + xbase1);
            const float sx0 = activation_scales[b * 8 + g];
            const float sx1 = activation_scales[b * 8 + g + 1];
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(scale0 * sx0), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot1), _mm256_set1_ps(scale1 * sx1), acc);
            minimum_total += minimum0 * x[cols + b * 8 + g];
            minimum_total += minimum1 * x[cols + b * 8 + g + 1];
        };
        accumulate_pair(0, acc0);
        accumulate_pair(2, acc1);
        accumulate_pair(4, acc2);
        accumulate_pair(6, acc3);
    }
    return ((hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3))) - minimum_total;
}

static float q6k_row(const uint8_t* row, const float* x, int cols) {
    // Q6_K has sixteen small dot products per 256-value block. Keep their
    // eight-lane int32 results in four independent float SIMD accumulators;
    // only horizontally reduce after the whole row instead of every 16 values.
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const float* activation_scales = x + cols;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* p = row + b * 210;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
        auto accumulate_quad = [&](int half, int quad, __m256& acc) {
            const int pair = quad + 2;
            const int qlbase = half * 64;
            const int qhbase = half * 32;
            const int scalebase = half * 8;
            const int xbase = b * 256 + half * 128;
            const int qb = qlbase + (quad == 1 ? 32 : 0);
            // Q6_K packs quads 0/2 and 1/3 into the low/high nibbles of
            // the same bytes. Reuse each packed slice for both dot products.
            for (int j = 0; j < 32; j += 16) {
                const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + qb + j));
                const __m128i low_values = _mm_and_si128(packed, nibble_mask);
                const __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
                const __m128i high_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + qhbase + j));
                const __m128i high0 = _mm_and_si128(_mm_srli_epi16(high_packed, quad * 2), two_bit_mask);
                const __m128i high2 = _mm_and_si128(_mm_srli_epi16(high_packed, pair * 2), two_bit_mask);
                // Reconstruct unsigned 6-bit values in byte lanes before widening.
                const __m128i q0_bytes = _mm_or_si128(low_values, _mm_slli_epi16(high0, 4));
                const __m128i q2_bytes = _mm_or_si128(high_nibbles, _mm_slli_epi16(high2, 4));
                const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q0_bytes), _mm256_set1_epi16(32));
                const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q2_bytes), _mm256_set1_epi16(32));
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + quad * 32 + j));
                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + xbase + pair * 32 + j));
                const int scale0 = scales[scalebase + quad * 2 + j / 16];
                const int scale2 = scales[scalebase + pair * 2 + j / 16];
                const __m256i dot0 = _mm256_madd_epi16(q0, xv0);
                const __m256i dot2 = _mm256_madd_epi16(q2, xv2);
                const float factor0 = d * static_cast<float>(scale0) * activation_scales[(xbase + quad * 32 + j) / 16];
                const float factor2 = d * static_cast<float>(scale2) * activation_scales[(xbase + pair * 32 + j) / 16];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(factor0), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot2), _mm256_set1_ps(factor2), acc);
            }
        };
        accumulate_quad(0, 0, acc0);
        accumulate_quad(0, 1, acc1);
        accumulate_quad(1, 0, acc2);
        accumulate_quad(1, 1, acc3);
    }
    return (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
}

class MatvecPool {
public:
    using RowFn = float (*)(const uint8_t*, const float*, int);

    explicit MatvecPool(int max_threads)
        : max_threads_(std::max(1, max_threads)), processors_(enumerate_processors()),
          start_cvs_(static_cast<size_t>(max_threads_)) {
        // Worker threads are created on demand by run(). Creating the entire
        // machine-sized pool on the first small parallel matrix needlessly
        // starts dozens of threads (and affinity changes) that may never run.
        workers_.reserve(static_cast<size_t>(max_threads_ - 1));
    }

    ~MatvecPool() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stopping_ = true;
            ++generation_;
        }
        for (auto& cv : start_cvs_) cv.notify_one();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }

    void run(const uint8_t* raw, const float* x, float* out, int rows, int cols,
             int bytes_per_row, int threads, RowFn fn) {
        // A GGUF inference session is sequential, but serialize native calls so
        // future GUI/background callers cannot overwrite an active job.
        std::lock_guard<std::mutex> serial(run_mutex_);
        threads = std::max(1, std::min(std::min(threads, rows), max_threads_));
        if (threads == 1) {
            work_rows(raw, x, out, 0, rows, cols, bytes_per_row, fn);
            return;
        }
        ensure_workers(threads - 1);
        // Thread creation can fail under process/system resource pressure.
        // Use the workers that were successfully created rather than letting
        // a C++ exception escape through the exported C ABI.
        threads = std::min(threads, static_cast<int>(workers_.size()) + 1);
        if (threads == 1) {
            work_rows(raw, x, out, 0, rows, cols, bytes_per_row, fn);
            return;
        }
        CallerAffinityGuard caller_affinity(processors_);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            raw_ = raw; x_ = x; out_ = out; rows_ = rows; cols_ = cols;
            bytes_per_row_ = bytes_per_row; fn_ = fn;
            active_threads_ = threads;
            remaining_ = threads - 1;
            ++generation_;
        }
        // Wake only workers participating in this matrix.
        for (int id = 1; id < threads; ++id) start_cvs_[static_cast<size_t>(id)].notify_one();
        work_rows(raw, x, out, 0, rows / threads, cols, bytes_per_row, fn);
        std::unique_lock<std::mutex> done_lock(done_mutex_);
        done_cv_.wait(done_lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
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

    static void work_rows(const uint8_t* raw, const float* x, float* out,
                          int begin, int end, int cols, int bytes_per_row, RowFn fn) {
        for (int r = begin; r < end; ++r)
            out[r] = fn(raw + static_cast<size_t>(r) * bytes_per_row, x, cols);
    }

    void worker_loop(int id) {
        assign_worker_affinity(static_cast<size_t>(id), processors_);
        uint64_t seen_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(state_mutex_);
            start_cvs_[static_cast<size_t>(id)].wait(lock, [this, &seen_generation] {
                return stopping_ || generation_ != seen_generation;
            });
            if (stopping_) return;
            seen_generation = generation_;
            if (id >= active_threads_) continue;
            const auto raw = raw_; const auto x = x_; auto out = out_;
            const int rows = rows_, cols = cols_, bytes_per_row = bytes_per_row_;
            const int threads = active_threads_; const auto fn = fn_;
            lock.unlock();

            const int begin = static_cast<int>((static_cast<long long>(rows) * id) / threads);
            const int end = static_cast<int>((static_cast<long long>(rows) * (id + 1)) / threads);
            work_rows(raw, x, out, begin, end, cols, bytes_per_row, fn);

            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> done_lock(done_mutex_);
                done_cv_.notify_one();
            }
        }
    }

    const int max_threads_;
    const std::vector<ProcessorLocation> processors_;
    std::vector<std::thread> workers_;
    std::vector<std::condition_variable> start_cvs_;
    std::mutex run_mutex_, state_mutex_, done_mutex_;
    std::condition_variable done_cv_;
    bool stopping_ = false;
    uint64_t generation_ = 0;
    int active_threads_ = 1;
    std::atomic<int> remaining_{0};
    const uint8_t* raw_ = nullptr;
    const float* x_ = nullptr;
    float* out_ = nullptr;
    int rows_ = 0, cols_ = 0, bytes_per_row_ = 0;
    RowFn fn_ = nullptr;
};

using Q4RowPairFn = void (*)(const uint8_t*, const uint8_t*, const float*, float*, float*, int);

// Separate persistent pool because Q4_K work units are pairs of output rows.
// The original row pool and every legacy export remain unchanged.
class Q4RowPairPool {
public:
    explicit Q4RowPairPool(int max_threads)
        : max_threads_(std::max(1, max_threads)), processors_(enumerate_processors()),
          start_cvs_(static_cast<size_t>(max_threads_)) {
        workers_.reserve(static_cast<size_t>(max_threads_ - 1));
    }
    ~Q4RowPairPool() {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            stopping_ = true;
            ++generation_;
        }
        for (auto& cv : start_cvs_) cv.notify_one();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
    void run(const uint8_t* raw, const float* x, float* out, int pairs, int cols,
             int bytes_per_row, int threads, Q4RowPairFn fn) {
        std::lock_guard<std::mutex> serial(run_mutex_);
        threads = std::max(1, std::min(std::min(threads, pairs), max_threads_));
        if (threads == 1) {
            work_pairs(raw, x, out, 0, pairs, cols, bytes_per_row, fn);
            return;
        }
        ensure_workers(threads - 1);
        threads = std::min(threads, static_cast<int>(workers_.size()) + 1);
        if (threads == 1) {
            work_pairs(raw, x, out, 0, pairs, cols, bytes_per_row, fn);
            return;
        }
        CallerAffinityGuard caller_affinity(processors_);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            raw_ = raw; x_ = x; out_ = out; pairs_ = pairs; cols_ = cols;
            bytes_per_row_ = bytes_per_row; fn_ = fn; active_threads_ = threads;
            remaining_ = threads - 1;
            ++generation_;
        }
        for (int id = 1; id < threads; ++id) start_cvs_[static_cast<size_t>(id)].notify_one();
        work_pairs(raw, x, out, 0, pairs / threads, cols, bytes_per_row, fn);
        std::unique_lock<std::mutex> done_lock(done_mutex_);
        done_cv_.wait(done_lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
    }
private:
    static void work_pairs(const uint8_t* raw, const float* x, float* out,
                           int begin, int end, int cols, int bytes_per_row, Q4RowPairFn fn) {
        for (int pair = begin; pair < end; ++pair) {
            const size_t row = static_cast<size_t>(pair) * 2;
            fn(raw + row * bytes_per_row, raw + (row + 1) * bytes_per_row,
               x, out + row, out + row + 1, cols);
        }
    }
    void ensure_workers(int required) {
        while (static_cast<int>(workers_.size()) < required) {
            const int id = static_cast<int>(workers_.size()) + 1;
            try {
                workers_.emplace_back([this, id] { worker_loop(id); });
                matvec_pool_workers_created.fetch_add(1, std::memory_order_relaxed);
            } catch (...) { break; }
        }
    }
    void worker_loop(int id) {
        assign_worker_affinity(static_cast<size_t>(id), processors_);
        uint64_t seen_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(state_mutex_);
            start_cvs_[static_cast<size_t>(id)].wait(lock, [this, &seen_generation] {
                return stopping_ || generation_ != seen_generation;
            });
            if (stopping_) return;
            seen_generation = generation_;
            if (id >= active_threads_) continue;
            const auto raw = raw_; const auto x = x_; auto out = out_;
            const int pairs = pairs_, cols = cols_, bytes_per_row = bytes_per_row_;
            const int threads = active_threads_; const auto fn = fn_;
            lock.unlock();
            const int begin = static_cast<int>((static_cast<long long>(pairs) * id) / threads);
            const int end = static_cast<int>((static_cast<long long>(pairs) * (id + 1)) / threads);
            work_pairs(raw, x, out, begin, end, cols, bytes_per_row, fn);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> done_lock(done_mutex_);
                done_cv_.notify_one();
            }
        }
    }
    const int max_threads_;
    const std::vector<ProcessorLocation> processors_;
    std::vector<std::thread> workers_;
    std::vector<std::condition_variable> start_cvs_;
    std::mutex run_mutex_, state_mutex_, done_mutex_;
    std::condition_variable done_cv_;
    bool stopping_ = false;
    uint64_t generation_ = 0;
    int active_threads_ = 1;
    std::atomic<int> remaining_{0};
    const uint8_t* raw_ = nullptr;
    const float* x_ = nullptr;
    float* out_ = nullptr;
    int pairs_ = 0, cols_ = 0, bytes_per_row_ = 0;
    Q4RowPairFn fn_ = nullptr;
};

static void parallel_matvec(const uint8_t* raw, const float* x, float* out,
                            int rows, int cols, int bytes_per_row, int threads,
                            MatvecPool::RowFn fn) {
    threads = std::max(1, std::min(threads, rows));
    // Scale parallelism to actual matrix work, not just output rows. This also
    // parallelizes the 128x2048 CCA value projections, while keeping tiny
    // 256x256 router matrices serial. Large expert/output matrices can use the
    // full processor-group-aware pool.
    const long long work = static_cast<long long>(rows) * cols;
    threads = std::min(threads, std::max(1, static_cast<int>(work / 100000)));
    if (threads == 1) {
        for (int r = 0; r < rows; ++r)
            out[r] = fn(raw + static_cast<size_t>(r) * bytes_per_row, x, cols);
        return;
    }
    // Keep the pool at the machine's verified capacity. Per-call worker counts
    // are adaptive, so sizing from the first matrix would permanently cap all
    // later (larger) matrices to that first matrix's smaller worker count.
    static MatvecPool pool(static_cast<int>(std::max<size_t>(1, enumerate_processors().size())));
    pool.run(raw, x, out, rows, cols, bytes_per_row, threads, fn);
}

static void parallel_q4k_matvec_row2(const uint8_t* raw, const float* x, float* out,
                                     int rows, int cols, int bytes_per_row, int threads) {
    const int pairs = rows / 2;
    if (pairs == 0) {
        parallel_matvec(raw, x, out, rows, cols, bytes_per_row, threads, q4k_row);
        return;
    }
    threads = std::max(1, std::min(threads, pairs));
    const long long work = static_cast<long long>(rows) * cols;
    threads = std::min(threads, std::max(1, static_cast<int>(work / 100000)));
    static Q4RowPairPool pool(static_cast<int>(std::max<size_t>(1, enumerate_processors().size())));
    pool.run(raw, x, out, pairs, cols, bytes_per_row, threads, q4k_row_pair);
    if ((rows & 1) != 0) {
        const size_t tail = static_cast<size_t>(rows - 1);
        out[tail] = q4k_row(raw + tail * bytes_per_row, x, cols);
    }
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
            stopping_ = true;
            ++generation_;
        }
        for (auto& cv : start_cvs_) cv.notify_one();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }

    void run(const uint8_t* raw, const float* vectors, float* out, int rows,
             int cols, int tokens, int bytes_per_row, int threads, MatmulRowFn fn) {
        std::lock_guard<std::mutex> serial(run_mutex_);
        threads = std::max(1, std::min(std::min(threads, rows), max_threads_));
        if (threads == 1) {
            work_rows(raw, vectors, out, 0, rows, cols, tokens, bytes_per_row, fn, scratch_[0]);
            return;
        }
        ensure_workers(threads - 1);
        threads = std::min(threads, static_cast<int>(workers_.size()) + 1);
        if (threads == 1) {
            work_rows(raw, vectors, out, 0, rows, cols, tokens, bytes_per_row, fn, scratch_[0]);
            return;
        }
        CallerAffinityGuard caller_affinity(processors_);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            raw_ = raw; vectors_ = vectors; out_ = out; rows_ = rows;
            cols_ = cols; tokens_ = tokens; bytes_per_row_ = bytes_per_row;
            fn_ = fn; active_threads_ = threads; remaining_ = threads - 1;
            ++generation_;
        }
        // Avoid waking inactive workers when this call needs only a fraction
        // of the processor-group-aware pool.
        for (int id = 1; id < threads; ++id) start_cvs_[static_cast<size_t>(id)].notify_one();
        work_rows(raw, vectors, out, 0, rows / threads, cols, tokens, bytes_per_row, fn, scratch_[0]);
        std::unique_lock<std::mutex> done_lock(done_mutex_);
        done_cv_.wait(done_lock, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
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
                          MatmulRowFn fn, std::vector<float>& weights) {
        if (weights.size() < static_cast<size_t>(cols)) weights.resize(static_cast<size_t>(cols));
        for (int r = begin; r < end; ++r)
            fn(raw + static_cast<size_t>(r) * bytes_per_row, vectors,
               out + static_cast<size_t>(r) * tokens, cols, tokens, weights.data());
    }

    void worker_loop(int id) {
        assign_worker_affinity(static_cast<size_t>(id), processors_);
        uint64_t seen_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(state_mutex_);
            start_cvs_[static_cast<size_t>(id)].wait(lock, [this, &seen_generation] {
                return stopping_ || generation_ != seen_generation;
            });
            if (stopping_) return;
            seen_generation = generation_;
            if (id >= active_threads_) continue;
            const auto raw = raw_; const auto vectors = vectors_; auto out = out_;
            const int rows = rows_, cols = cols_, tokens = tokens_;
            const int bytes_per_row = bytes_per_row_, threads = active_threads_;
            const auto fn = fn_;
            lock.unlock();
            const int begin = static_cast<int>((static_cast<long long>(rows) * id) / threads);
            const int end = static_cast<int>((static_cast<long long>(rows) * (id + 1)) / threads);
            work_rows(raw, vectors, out, begin, end, cols, tokens, bytes_per_row, fn, scratch_[id]);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> done_lock(done_mutex_);
                done_cv_.notify_one();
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
    bool stopping_ = false;
    uint64_t generation_ = 0;
    int active_threads_ = 1;
    std::atomic<int> remaining_{0};
    const uint8_t* raw_ = nullptr;
    const float* vectors_ = nullptr;
    float* out_ = nullptr;
    int rows_ = 0, cols_ = 0, tokens_ = 0, bytes_per_row_ = 0;
    MatmulRowFn fn_ = nullptr;
};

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
    // Reuse each decoded weight vector across eight prompt positions. The old
    // token-outer loop streamed the same 16-64 KiB row through the cache once
    // per token; this micro-kernel loads it once for eight independent dots.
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
    // A four-token tail keeps reuse high for prompt lengths not divisible by 8.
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

static void parallel_matmul(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int bytes_per_row,
                            int threads, MatmulRowFn fn) {
    threads = std::max(1, std::min(threads, rows));
    // Prompt prefill performs one dot per token for each row, so include the
    // token batch in the work estimate. Small output matrices can be parallel
    // when the prompt batch makes their total work substantial.
    const long long work = static_cast<long long>(rows) * cols * tokens;
    threads = std::min(threads, std::max(1, static_cast<int>(work / 100000)));
    if (threads == 1) {
        std::vector<float> scratch(static_cast<size_t>(cols));
        for (int row = 0; row < rows; ++row)
            fn(raw + static_cast<size_t>(row) * bytes_per_row, vectors,
               out + static_cast<size_t>(row) * tokens, cols, tokens, scratch.data());
        return;
    }
    // The first call may be a small matrix; retain full capacity for later
    // calls whose larger row counts justify more workers.
    static MatmulPool pool(static_cast<int>(std::max<size_t>(1, enumerate_processors().size())));
    pool.run(raw, vectors, out, rows, cols, tokens, bytes_per_row, threads, fn);
}

extern "C" __declspec(dllexport)
void localai_q8_0_matvec(const uint8_t* raw, const float* x, float* out,
                         int rows, int cols, int threads) {
    parallel_matvec(raw, x, out, rows, cols, (cols / 32) * 34, threads, q8_0_row);
}

extern "C" __declspec(dllexport)
void localai_q4_0_matvec(const uint8_t* raw, const float* x, float* out,
                         int rows, int cols, int threads) {
    const int blocks = cols / 32;
    auto augmented = quantize_input(x, cols, blocks, 32);
    parallel_matvec(raw, augmented.data(), out, rows, cols, blocks * 18, threads, q4_0_row);
}

extern "C" __declspec(dllexport)
void localai_q4k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    const int groups = (cols / 256) * 8;
    auto augmented = quantize_input_q8(x, cols, groups);
    parallel_q4k_matvec_row2(raw, augmented.data(), out, rows, cols, (cols / 256) * 144, threads);
}
extern "C" __declspec(dllexport)
void localai_q5k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    const int groups = (cols / 256) * 8;
    auto augmented = quantize_input_q8(x, cols, groups);
    parallel_matvec(raw, augmented.data(), out, rows, cols, (cols / 256) * 176, threads, q5k_row);
}
extern "C" __declspec(dllexport)
void localai_q6k_matvec(const uint8_t* raw, const float* x, float* out,
                        int rows, int cols, int threads) {
    auto augmented = quantize_input(x, cols, 0, 16);
    parallel_matvec(raw, augmented.data(), out, rows, cols, (cols / 256) * 210, threads, q6k_row);
}





extern "C" __declspec(dllexport)
void localai_q8_0_matmul(const uint8_t* raw, const float* vectors, float* out,
                         int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 34, threads, q8_0_matmul_row);
}
extern "C" __declspec(dllexport)
void localai_q4_0_matmul(const uint8_t* raw, const float* vectors, float* out,
                         int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 18, threads, q4_0_matmul_row);
}
extern "C" __declspec(dllexport)
void localai_q4k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 144, threads, q4k_matmul_row);
}
extern "C" __declspec(dllexport)
void localai_q5k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 176, threads, q5k_matmul_row);
}
extern "C" __declspec(dllexport)
void localai_q6k_matmul(const uint8_t* raw, const float* vectors, float* out,
                        int rows, int cols, int tokens, int threads) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 256) * 210, threads, q6k_matmul_row);
}
#include <limits>

extern "C" __declspec(dllexport) uint32_t localai_v7_abi_version() {
    return 7;
}

static void matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                            int cols, int tokens, float* scratch,
                            size_t vector_stride, MatvecPool::RowFn fn) {
    (void)scratch;
    for (int token = 0; token < tokens; ++token)
        out[token] = fn(row, vectors + static_cast<size_t>(token) * vector_stride, cols);
}

// The row callback signature matches MatmulPool's established scheduler.
// Output is [rows,tokens], exactly like the v6 MatMul ABI, but each dot calls
// the original MatVec row kernel over an activation vector quantized exactly
// as it is in the single-vector API.
static void q8_0_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                 int cols, int tokens, float* scratch) {
    matvec_many_row(row, vectors, out, cols, tokens, scratch, cols, q8_0_row);
}

static void q4_0_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                 int cols, int tokens, float* scratch) {
    const size_t groups = static_cast<size_t>(cols / 32);
    const size_t stride = static_cast<size_t>(cols) + groups + groups + static_cast<size_t>(cols / 2);
    matvec_many_row(row, vectors, out, cols, tokens, scratch, stride, q4_0_row);
}

static void q4k_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                int cols, int tokens, float* scratch) {
    const size_t groups = static_cast<size_t>((cols / 256) * 8);
    const size_t stride = static_cast<size_t>(cols) + groups + groups + (static_cast<size_t>(cols) + 3) / 4;
    matvec_many_row(row, vectors, out, cols, tokens, scratch, stride, q4k_row);
}

static void q5k_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                int cols, int tokens, float* scratch) {
    const size_t groups = static_cast<size_t>((cols / 256) * 8);
    const size_t stride = static_cast<size_t>(cols) + groups + groups + (static_cast<size_t>(cols) + 3) / 4;
    matvec_many_row(row, vectors, out, cols, tokens, scratch, stride, q5k_row);
}

static void q6k_matvec_many_row(const uint8_t* row, const float* vectors, float* out,
                                int cols, int tokens, float* scratch) {
    const size_t groups = static_cast<size_t>(cols / 16);
    const size_t stride = static_cast<size_t>(cols) + groups + static_cast<size_t>(cols / 2);
    matvec_many_row(row, vectors, out, cols, tokens, scratch, stride, q6k_row);
}

static void parallel_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                                 int rows, int cols, int tokens, int bytes_per_row,
                                 int threads, MatmulRowFn fn) {
    parallel_matmul(raw, vectors, out, rows, cols, tokens, bytes_per_row, threads, fn);
}

static std::vector<float> pack_matvec_many(const float* vectors, int cols, int tokens,
                                           int sum_groups, int quant_group_size,
                                           bool q8) {
    const int quant_groups = q8 ? cols / 32 : cols / quant_group_size;
    const size_t stride = static_cast<size_t>(cols) + static_cast<size_t>(sum_groups) +
                          static_cast<size_t>(quant_groups) +
                          (q8 ? (static_cast<size_t>(cols) + 3) / 4 : static_cast<size_t>(cols / 2));
    if (stride == 0 || static_cast<size_t>(tokens) > std::numeric_limits<size_t>::max() / stride)
        return {};
    std::vector<float> packed(stride * static_cast<size_t>(tokens));
    for (int token = 0; token < tokens; ++token) {
        const float* x = vectors + static_cast<size_t>(token) * cols;
        float* dst = packed.data() + static_cast<size_t>(token) * stride;
        std::memcpy(dst, x, static_cast<size_t>(cols) * sizeof(float));
        for (int g = 0; g < sum_groups; ++g) {
            float sum = 0.0f;
            for (int j = 0; j < 32; ++j) sum += x[g * 32 + j];
            dst[cols + g] = sum;
        }
        float* scales = dst + cols + sum_groups;
        if (q8) {
            auto* qx = reinterpret_cast<int8_t*>(scales + quant_groups);
            for (int g = 0; g < quant_groups; ++g) {
                const int first = g * 32;
                float max_abs = 0.0f;
                for (int j = 0; j < 32; ++j) max_abs = std::max(max_abs, std::fabs(x[first + j]));
                const float scale = max_abs > 1.0e-20f ? max_abs / 127.0f : 1.0f;
                scales[g] = scale;
                for (int j = 0; j < 32; ++j) {
                    long q = std::lrintf(x[first + j] / scale);
                    q = std::max(-127L, std::min(127L, q));
                    qx[first + j] = static_cast<int8_t>(q);
                }
            }
        } else {
            auto* qx = reinterpret_cast<int16_t*>(scales + quant_groups);
            for (int g = 0; g < quant_groups; ++g) {
                float max_abs = 0.0f;
                const int first = g * quant_group_size;
                for (int j = 0; j < quant_group_size; ++j)
                    max_abs = std::max(max_abs, std::fabs(x[first + j]));
                const float scale = max_abs > 1.0e-20f ? max_abs / 32767.0f : 1.0f;
                scales[g] = scale;
                for (int j = 0; j < quant_group_size; ++j) {
                    long q = std::lrintf(x[first + j] / scale);
                    q = std::max(-32767L, std::min(32767L, q));
                    qx[first + j] = static_cast<int16_t>(q);
                }
            }
        }
    }
    return packed;
}

static int run_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                           int rows, int cols, int tokens, int threads,
                           int block, int bytes_per_block, MatmulRowFn fn,
                           int sum_groups, int quant_group_size, bool q8) {
    if (!raw || !vectors || !out || rows < 1 || cols < block || cols % block != 0 || tokens < 1)
        return 0;
    try {
        std::vector<float> packed;
        const float* input = vectors;
        if (quant_group_size > 0) {
            packed = pack_matvec_many(vectors, cols, tokens, sum_groups, quant_group_size, q8);
            if (packed.empty()) return 0;
            input = packed.data();
        }
        parallel_matvec_many(raw, input, out, rows, cols, tokens,
                             (cols / block) * bytes_per_block, threads, fn);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport)
int localai_q8_0_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                             int rows, int cols, int tokens, int threads) {
    return run_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 32, 34,
                           q8_0_matvec_many_row, 0, 0, false);
}

extern "C" __declspec(dllexport)
int localai_q4_0_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                             int rows, int cols, int tokens, int threads) {
    return run_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 32, 18,
                           q4_0_matvec_many_row, cols / 32, 32, false);
}

extern "C" __declspec(dllexport)
int localai_q4k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 256, 144,
                           q4k_matvec_many_row, (cols / 256) * 8, 32, true);
}

extern "C" __declspec(dllexport)
int localai_q5k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 256, 176,
                           q5k_matvec_many_row, (cols / 256) * 8, 32, true);
}

extern "C" __declspec(dllexport)
int localai_q6k_matvec_many(const uint8_t* raw, const float* vectors, float* out,
                            int rows, int cols, int tokens, int threads) {
    return run_matvec_many(raw, vectors, out, rows, cols, tokens, threads, 256, 210,
                           q6k_matvec_many_row, 0, 16, false);
}
