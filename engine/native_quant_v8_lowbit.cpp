// Experimental ABI v8 low-bit kernels.
// This candidate includes the immutable v7 implementation to reuse its
// processor-group-aware MatVecPool and legacy exports. Production loading still
// selects native_quant_v7.dll; this file is built to a separate DLL path only.
#include "native_quant_v7.cpp"

#include <limits>

static const __m256i affine_lane_index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

struct Affine3Planes { uint32_t p0, p1, p2; };

static inline Affine3Planes affine3_load_planes(const uint8_t* group) {
    Affine3Planes planes{};
    std::memcpy(&planes.p0, group + 4, sizeof(planes.p0));
    std::memcpy(&planes.p1, group + 8, sizeof(planes.p1));
    std::memcpy(&planes.p2, group + 12, sizeof(planes.p2));
    return planes;
}

static inline __m256i affine3_codes8(const Affine3Planes& planes, int offset) {
    const __m256i shifts = _mm256_add_epi32(affine_lane_index, _mm256_set1_epi32(offset));
    const __m256i mask = _mm256_set1_epi32(1);
    const __m256i b0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(planes.p0)), shifts), mask);
    const __m256i b1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(planes.p1)), shifts), mask);
    const __m256i b2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(planes.p2)), shifts), mask);
    return _mm256_or_si256(_mm256_or_si256(b0, _mm256_slli_epi32(b1, 1)), _mm256_slli_epi32(b2, 2));
}

static inline __m256i affine4_codes8(const uint8_t* group, int offset) {
    uint32_t packed = 0;
    std::memcpy(&packed, group + 4 + (offset / 2), sizeof(packed));
    const __m256i shifts = _mm256_slli_epi32(affine_lane_index, 2);
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(packed)), shifts),
                            _mm256_set1_epi32(0x0f));
}

static inline __m128i affine3_codes16(const Affine3Planes& planes, int offset) {
    const __m256i c0 = affine3_codes8(planes, offset);
    const __m256i c1 = affine3_codes8(planes, offset + 8);
    const __m128i w0 = _mm_packus_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256(c0, 1));
    const __m128i w1 = _mm_packus_epi32(_mm256_castsi256_si128(c1), _mm256_extracti128_si256(c1, 1));
    return _mm_packus_epi16(w0, w1);
}

static inline __m256i affine3_codes32(const Affine3Planes& planes, int offset) {
    const __m128i lo = affine3_codes16(planes, offset);
    const __m128i hi = affine3_codes16(planes, offset + 16);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline __m128i affine4_codes16(__m256i packed, int offset) {
    const int lane = offset / 32;
    const __m128i bytes = lane == 0
        ? _mm256_castsi256_si128(packed)
        : _mm256_extracti128_si256(packed, 1);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i low = _mm_and_si128(bytes, mask);
    const __m128i high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
    return (offset & 16) == 0 ? _mm_unpacklo_epi8(low, high) : _mm_unpackhi_epi8(low, high);
}

static inline __m256i affine4_codes32(__m256i packed, int offset) {
    const __m128i lo = affine4_codes16(packed, offset);
    const __m128i hi = affine4_codes16(packed, offset + 16);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static float affine_row(const uint8_t* row, const float* augmented, int cols,
                        int group_size, int mode, bool affine3) {
    const int activation_size = mode == 0 ? 32 : 16;
    const int quant_groups = cols / activation_size;
    const float* activation_scales = augmented + cols;
    const int qx_float_slots = mode == 0 ? cols / 4 : cols / 2;
    const auto* activation_sums = reinterpret_cast<const int32_t*>(activation_scales + quant_groups + qx_float_slots);
    const int group_bytes = affine3 ? 16 : 36;
    const int groups = cols / group_size;
    const int subgroups = group_size / activation_size;
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int group_index = 0; group_index < groups; ++group_index) {
        const uint8_t* group = row + static_cast<size_t>(group_index) * group_bytes;
        const float weight_scale = half_to_float(*reinterpret_cast<const uint16_t*>(group));
        const float minimum = half_to_float(*reinterpret_cast<const uint16_t*>(group + 2));
        const Affine3Planes affine3_planes = affine3 ? affine3_load_planes(group) : Affine3Planes{};
        const __m256i affine4_packed = affine3 ? _mm256_setzero_si256()
            : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(group + 4));
        for (int sub = 0; sub < subgroups; ++sub) {
            const int activation_group = group_index * subgroups + sub;
            const int code_offset = sub * activation_size;
            __m256i dot_lanes;
            if (mode == 0) {
                const __m256i weights = affine3
                    ? affine3_codes32(affine3_planes, code_offset)
                    : affine4_codes32(affine4_packed, code_offset);
                const float* scales = augmented + cols;
                const uint8_t* qx = reinterpret_cast<const uint8_t*>(scales + quant_groups);
                const __m256i activations = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + activation_group * 32));
                const __m256i dot_pairs = _mm256_maddubs_epi16(weights, activations);
                dot_lanes = _mm256_madd_epi16(dot_pairs, ones16);
            } else {
                const __m128i codes = affine3
                    ? affine3_codes16(affine3_planes, code_offset)
                    : affine4_codes16(affine4_packed, code_offset);
                const __m256i weights = _mm256_cvtepu8_epi16(codes);
                const float* scales = augmented + cols;
                const uint8_t* qx = reinterpret_cast<const uint8_t*>(scales + quant_groups);
                const __m256i activations = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + activation_group * 32));
                dot_lanes = _mm256_madd_epi16(weights, activations);
            }
            // Retain eight independent integer partial sums per subgroup, then
            // accumulate their scaled contributions in four independent float
            // streams. This mirrors the proven v7 Q6_K reduction strategy and
            // avoids a horizontal reduction for every 16/32-value subgroup.
            const __m256 dot_values = _mm256_cvtepi32_ps(dot_lanes);
            const float minimum_term = static_cast<float>(activation_sums[activation_group]) * minimum;
            const __m256 weight_term = _mm256_mul_ps(dot_values, _mm256_set1_ps(weight_scale));
            const __m256 minimum_vector = _mm256_setr_ps(minimum_term, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            const __m256 contribution = _mm256_add_ps(minimum_vector, weight_term);
            const __m256 scaled = _mm256_mul_ps(contribution, _mm256_set1_ps(activation_scales[activation_group]));
            switch ((group_index * subgroups + sub) & 3) {
                case 0: acc0 = _mm256_add_ps(acc0, scaled); break;
                case 1: acc1 = _mm256_add_ps(acc1, scaled); break;
                case 2: acc2 = _mm256_add_ps(acc2, scaled); break;
                default: acc3 = _mm256_add_ps(acc3, scaled); break;
            }
        }
    }
    return (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
}

static void append_activation_sums(std::vector<float>& augmented, int cols, int mode) {
    const int activation_size = mode == 0 ? 32 : 16;
    const int quant_groups = cols / activation_size;
    const int qx_float_slots = mode == 0 ? cols / 4 : cols / 2;
    const size_t base_floats = static_cast<size_t>(cols) + quant_groups + qx_float_slots;
    if (augmented.size() < base_floats) throw std::runtime_error("activation quantizer returned a short buffer");
    augmented.resize(base_floats + static_cast<size_t>(quant_groups));
    const uint8_t* qbytes = reinterpret_cast<const uint8_t*>(augmented.data() + cols + quant_groups);
    int32_t* sums = reinterpret_cast<int32_t*>(augmented.data() + base_floats);
    for (int group = 0; group < quant_groups; ++group) {
        int32_t sum = 0;
        if (mode == 0) {
            const auto* q = reinterpret_cast<const int8_t*>(qbytes + group * 32);
            for (int i = 0; i < 32; ++i) sum += q[i];
        } else {
            const auto* q = reinterpret_cast<const int16_t*>(qbytes + group * 32);
            for (int i = 0; i < 16; ++i) sum += q[i];
        }
        sums[group] = sum;
    }
}

static float affine3_row(const uint8_t* row, const float* x, int cols) {
    return affine_row(row, x, cols, 32, 0, true);
}

static float affine4_row(const uint8_t* row, const float* x, int cols) {
    return affine_row(row, x, cols, 64, 0, false);
}

static float affine3_row_q15(const uint8_t* row, const float* x, int cols) {
    return affine_row(row, x, cols, 32, 1, true);
}

static float affine4_row_q15(const uint8_t* row, const float* x, int cols) {
    return affine_row(row, x, cols, 64, 1, false);
}

static float q8_0_row_q15(const uint8_t* row, const float* augmented, int cols) {
    const int quant_groups = cols / 16;
    const float* activation_scales = augmented + cols;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    for (int block = 0; block < cols / 32; ++block) {
        const uint8_t* p = row + block * 34;
        const float weight_scale = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        for (int half = 0; half < 2; ++half) {
            const int group = block * 2 + half;
            const __m128i qbytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 + half * 16));
            const __m256i weights = _mm256_cvtepi8_epi16(qbytes);
            const __m256i activations = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + group * 16));
            const __m256i dot_lanes = _mm256_madd_epi16(weights, activations);
            const __m256 dot_values = _mm256_cvtepi32_ps(dot_lanes);
            const __m256 factor = _mm256_set1_ps(weight_scale * activation_scales[group]);
            const __m256 scaled = _mm256_mul_ps(dot_values, factor);
            switch (group & 3) {
                case 0: acc0 = _mm256_add_ps(acc0, scaled); break;
                case 1: acc1 = _mm256_add_ps(acc1, scaled); break;
                case 2: acc2 = _mm256_add_ps(acc2, scaled); break;
                default: acc3 = _mm256_add_ps(acc3, scaled); break;
            }
        }
    }
    return (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
}

// Q4_K with Q15x16 activations. The weight decode and minimum correction are
// identical to v7 Q4_K, but Q15 activation codes reduce the intentional Q8
// activation approximation without changing GGUF weights or production ABI.
// Compact activation layout: [sum32][scale16][qx16]. Unlike the shared v7
// quantizer, this Q4_K-only path does not retain the original x copy.
static std::vector<float> quantize_q4k_q15_compact(const float* x, int cols, int sum_groups) {
    const int quant_groups = cols / 16;
    const size_t float_count = static_cast<size_t>(sum_groups) + quant_groups + cols / 2;
    std::vector<float> packed(float_count);
    for (int g = 0; g < sum_groups; ++g) {
        float sum = 0.0f;
        const int first = g * 32;
        for (int j = 0; j < 32; ++j) sum += x[first + j];
        packed[g] = sum;
    }
    float* scales = packed.data() + sum_groups;
    auto* qx = reinterpret_cast<int16_t*>(scales + quant_groups);
    for (int g = 0; g < quant_groups; ++g) {
        float max_abs = 0.0f;
        const int first = g * 16;
        for (int j = 0; j < 16; ++j) max_abs = std::max(max_abs, std::fabs(x[first + j]));
        const float scale = max_abs > 1.0e-20f ? max_abs / 32767.0f : 1.0f;
        scales[g] = scale;
        for (int j = 0; j < 16; ++j) {
            long q = std::lrintf(x[first + j] / scale);
            q = std::max(-32767L, std::min(32767L, q));
            qx[first + j] = static_cast<int16_t>(q);
        }
    }
    return packed;
}

static float q4k_row_q15_v8(const uint8_t* row, const float* augmented, int cols) {
    const int blocks = cols / 256;
    const int groups32 = blocks * 8;
    const int quant_groups16 = cols / 16;
    const float* activation_scales = augmented + groups32;
    const auto* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups16);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    float minimum_total = 0.0f;
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);

    for (int block = 0; block < blocks; ++block) {
        const uint8_t* p = row + block * 144;
        uint16_t d_bits = 0, dm_bits = 0;
        std::memcpy(&d_bits, p, sizeof(d_bits));
        std::memcpy(&dm_bits, p + 2, sizeof(dm_bits));
        const float d = half_to_float(d_bits);
        const float dm = half_to_float(dm_bits);
        const uint8_t* scales = p + 4;
        const uint8_t* qs = p + 16;
        for (int group = 0; group < 8; ++group) {
            const float weight_scale = d * static_cast<float>(q4_scale(scales, group));
            const float minimum = dm * static_cast<float>(q4_min(scales, group));
            const int qbase = (group / 2) * 32;
            const int xbase = block * 256 + group * 32;
            minimum_total += minimum * augmented[block * 8 + group];

            for (int half = 0; half < 2; ++half) {
                const int activation_group = xbase / 16 + half;
                const __m128i packed = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(qs + qbase + half * 16));
                const __m128i codes = (group & 1) == 0
                    ? _mm_and_si128(packed, nibble_mask)
                    : _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
                const __m256i weights = _mm256_cvtepu8_epi16(codes);
                const __m256i activations = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(qx + xbase + half * 16));
                const __m256i dot = _mm256_madd_epi16(weights, activations);
                const __m256 factor = _mm256_set1_ps(
                    weight_scale * activation_scales[activation_group]);
                const __m256 dot_values = _mm256_cvtepi32_ps(dot);
                switch (activation_group & 3) {
                    case 0: acc0 = _mm256_fmadd_ps(dot_values, factor, acc0); break;
                    case 1: acc1 = _mm256_fmadd_ps(dot_values, factor, acc1); break;
                    case 2: acc2 = _mm256_fmadd_ps(dot_values, factor, acc2); break;
                    default: acc3 = _mm256_fmadd_ps(dot_values, factor, acc3); break;
                }
            }
        }
    }
    return ((hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3))) - minimum_total;
}

static int run_affine_matvec(const uint8_t* raw, const float* x, float* out,
                             int rows, int cols, int threads, int mode,
                             int group_size, int group_bytes, MatvecPool::RowFn fn) {
    if (!raw || !x || !out || rows < 1 || cols < group_size || cols % group_size != 0 ||
        (mode != 0 && mode != 1)) return 0;
    const int activation_size = mode == 0 ? 32 : 16;
    if (cols % activation_size != 0) return 0;
    const size_t groups_per_row = static_cast<size_t>(cols / group_size);
    if (groups_per_row > std::numeric_limits<size_t>::max() / static_cast<size_t>(group_bytes)) return 0;
    const size_t row_bytes = groups_per_row * static_cast<size_t>(group_bytes);
    if (static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / row_bytes) return 0;
    try {
        std::vector<float> augmented = mode == 0
            ? quantize_input_q8(x, cols, 0)
            : quantize_input(x, cols, 0, 16);
        if (augmented.empty()) return 0;
        append_activation_sums(augmented, cols, mode);
        parallel_matvec(raw, augmented.data(), out, rows, cols, static_cast<int>(row_bytes), threads, fn);
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) uint32_t localai_v8_abi_version() {
    return 8;
}

extern "C" __declspec(dllexport)
int localai_affine3_32_planar_matvec(const uint8_t* raw, const float* x, float* out,
                                     int rows, int cols, int mode, int threads) {
    return run_affine_matvec(raw, x, out, rows, cols, threads, mode, 32, 16,
                             mode == 0 ? affine3_row : affine3_row_q15);
}

extern "C" __declspec(dllexport)
int localai_affine4_64_matvec(const uint8_t* raw, const float* x, float* out,
                              int rows, int cols, int mode, int threads) {
    return run_affine_matvec(raw, x, out, rows, cols, threads, mode, 64, 36,
                             mode == 0 ? affine4_row : affine4_row_q15);
}

extern "C" __declspec(dllexport)
int localai_q8_0_q15_matvec(const uint8_t* raw, const float* x, float* out,
                            int rows, int cols, int threads) {
    if (!raw || !x || !out || rows < 1 || cols < 32 || cols % 32 != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 32) * 34;
    if (static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / row_bytes ||
        static_cast<size_t>(rows) * row_bytes > static_cast<size_t>(std::numeric_limits<int>::max())) return 0;
    try {
        std::vector<float> augmented = quantize_input(x, cols, 0, 16);
        if (augmented.empty()) return 0;
        parallel_matvec(raw, augmented.data(), out, rows, cols, static_cast<int>(row_bytes), threads, q8_0_row_q15);
        return 1;
    } catch (...) {
        return 0;
    }
}

// Bitwise-order-preserving Qwen SSM update. AVX2 lanes cover contiguous value
// columns only; the key dimension remains serial so each column accumulates in
// exactly the same ascending-i order as qwen35UpdateSSMHeadRange in Go.
extern "C" __declspec(dllexport)
int32_t localai_qwen35_ssm_update_f32_v1(
    float* state, const float* qv, const float* kv, const float* v,
    const float* beta, const float* decay_factor, float* core,
    float* predicted_scratch, float* delta_scratch,
    int32_t head_count, int32_t head_start, int32_t head_end,
    int32_t key_dim, int32_t value_dim) {
    if (!state || !qv || !kv || !v || !beta || !decay_factor || !core ||
        !predicted_scratch || !delta_scratch || head_count < 1 ||
        head_start < 0 || head_end <= head_start || head_end > head_count ||
        key_dim < 1 || value_dim < 1) return 0;

    const size_t max_size = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(head_count) > max_size / static_cast<size_t>(key_dim)) return 0;
    const size_t head_key = static_cast<size_t>(head_count) * static_cast<size_t>(key_dim);
    if (head_key > max_size / static_cast<size_t>(value_dim)) return 0;
    if (static_cast<size_t>(head_count) > max_size / static_cast<size_t>(value_dim)) return 0;

    const __m256 zero = _mm256_setzero_ps();
    for (int32_t h = head_start; h < head_end; ++h) {
        float* const head_state = state + static_cast<size_t>(h) * key_dim * value_dim;
        float* const head_core = core + static_cast<size_t>(h) * value_dim;
        const float* const head_qv = qv + static_cast<size_t>(h) * key_dim;
        const float* const head_kv = kv + static_cast<size_t>(h) * key_dim;
        const float* const head_v = v + static_cast<size_t>(h) * value_dim;
        const float factor_value = decay_factor[h - head_start];
        const __m256 factor_vec = _mm256_set1_ps(factor_value);
        const float beta_value = beta[h];
        const __m256 beta_vec = _mm256_set1_ps(beta_value);

        int32_t j = 0;
        for (; j + 8 <= value_dim; j += 8) {
            _mm256_storeu_ps(predicted_scratch + j, zero);
        }
        for (; j < value_dim; ++j) predicted_scratch[j] = 0.0f;

        // Phase 1: decay state and accumulate predicted[j] in ascending key i.
        for (int32_t i = 0; i < key_dim; ++i) {
            float* const row = head_state + static_cast<size_t>(i) * value_dim;
            const __m256 key_vec = _mm256_set1_ps(head_kv[i]);
            j = 0;
            for (; j + 8 <= value_dim; j += 8) {
                const __m256 old_state = _mm256_loadu_ps(row + j);
                const __m256 decayed = _mm256_mul_ps(old_state, factor_vec);
                _mm256_storeu_ps(row + j, decayed);
                const __m256 product = _mm256_mul_ps(decayed, key_vec);
                const __m256 previous = _mm256_loadu_ps(predicted_scratch + j);
                _mm256_storeu_ps(predicted_scratch + j, _mm256_add_ps(previous, product));
            }
            for (; j < value_dim; ++j) {
                const float decayed = row[j] * factor_value;
                row[j] = decayed;
                predicted_scratch[j] += decayed * head_kv[i];
            }
        }

        // Phase 2: delta[j] = (v[j] - predicted[j]) * beta.
        j = 0;
        for (; j + 8 <= value_dim; j += 8) {
            const __m256 value_vec = _mm256_loadu_ps(head_v + j);
            const __m256 predicted_vec = _mm256_loadu_ps(predicted_scratch + j);
            const __m256 difference = _mm256_sub_ps(value_vec, predicted_vec);
            _mm256_storeu_ps(delta_scratch + j, _mm256_mul_ps(difference, beta_vec));
        }
        for (; j < value_dim; ++j) {
            delta_scratch[j] = (head_v[j] - predicted_scratch[j]) * beta_value;
        }

        // Phase 3: update state and accumulate core in ascending key i.
        for (int32_t i = 0; i < key_dim; ++i) {
            float* const row = head_state + static_cast<size_t>(i) * value_dim;
            const __m256 key_vec = _mm256_set1_ps(head_kv[i]);
            const __m256 query_vec = _mm256_set1_ps(head_qv[i]);
            j = 0;
            for (; j + 8 <= value_dim; j += 8) {
                const __m256 old_state = _mm256_loadu_ps(row + j);
                const __m256 delta_vec = _mm256_loadu_ps(delta_scratch + j);
                const __m256 updated_state = _mm256_add_ps(old_state, _mm256_mul_ps(key_vec, delta_vec));
                _mm256_storeu_ps(row + j, updated_state);
                const __m256 old_core = _mm256_loadu_ps(head_core + j);
                _mm256_storeu_ps(head_core + j, _mm256_add_ps(old_core, _mm256_mul_ps(updated_state, query_vec)));
            }
            for (; j < value_dim; ++j) {
                row[j] += head_kv[i] * delta_scratch[j];
                head_core[j] += row[j] * head_qv[i];
            }
        }
    }
    _mm256_zeroupper();
    return 1;
}

// Fused two-token Q8_0 microtile. v7 MatVecMany calls q8_0_row once per token;
// this keeps the four decoded weight vectors live and applies them to two
// activation rows before advancing to the next packed block.
static bool valid_v8_matmul_many_args(const uint8_t* raw, const float* vectors, float* out,
                                      int32_t rows, int32_t cols, int32_t tokens,
                                      int32_t threads, size_t block, size_t bytes_per_block) {
    if (!raw || !vectors || !out || rows <= 0 || cols <= 0 || tokens <= 0 || threads <= 0 ||
        block == 0 || static_cast<size_t>(cols) % block != 0) return false;
    const size_t max_size = std::numeric_limits<size_t>::max();
    // parallel_matmul (in the included v7 implementation) narrows work/100000
    // to int when selecting workers. Bound the product before that conversion.
    const size_t max_scheduler_work = static_cast<size_t>(std::numeric_limits<int>::max()) * 100000ULL;
    const size_t blocks = static_cast<size_t>(cols) / block;
    if (blocks > max_size / bytes_per_block) return false;
    const size_t row_bytes = blocks * bytes_per_block;
    if (row_bytes > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        static_cast<size_t>(rows) > max_size / row_bytes) return false;
    if (static_cast<size_t>(tokens) > max_size / static_cast<size_t>(cols) ||
        static_cast<size_t>(rows) > max_size / static_cast<size_t>(tokens)) return false;
    const size_t input_count = static_cast<size_t>(tokens) * static_cast<size_t>(cols);
    const size_t output_count = static_cast<size_t>(rows) * static_cast<size_t>(tokens);
    if (input_count > max_size / sizeof(float) || output_count > max_size / sizeof(float)) return false;
    if (static_cast<size_t>(rows) > max_scheduler_work / static_cast<size_t>(cols)) return false;
    const size_t matrix_work = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (matrix_work > max_scheduler_work / static_cast<size_t>(tokens)) return false;
    return true;
}

static void q8_0_matmul_many_k2_row_v8(const uint8_t* row, const float* vectors, float* out,
                                       int cols, int tokens, float*) {
    const int blocks = cols / 32;
    for (int token_base = 0; token_base < tokens; token_base += 2) {
        const int token_count = std::min(2, tokens - token_base);
        __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
        __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
        __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
        __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
        for (int block = 0; block < blocks; ++block) {
            const uint8_t* p = row + static_cast<size_t>(block) * 34;
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 18));
            const __m256 scale = _mm256_set1_ps(d);
            const __m256 qf0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), scale);
            const __m256 qf1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), scale);
            const __m256 qf2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), scale);
            const __m256 qf3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), scale);
            const float* x0 = vectors + static_cast<size_t>(token_base) * cols + block * 32;
            acc00 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x0), acc00);
            acc01 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x0 + 8), acc01);
            acc02 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x0 + 16), acc02);
            acc03 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x0 + 24), acc03);
            if (token_count > 1) {
                const float* x1 = vectors + static_cast<size_t>(token_base + 1) * cols + block * 32;
                acc10 = _mm256_fmadd_ps(qf0, _mm256_loadu_ps(x1), acc10);
                acc11 = _mm256_fmadd_ps(qf1, _mm256_loadu_ps(x1 + 8), acc11);
                acc12 = _mm256_fmadd_ps(qf2, _mm256_loadu_ps(x1 + 16), acc12);
                acc13 = _mm256_fmadd_ps(qf3, _mm256_loadu_ps(x1 + 24), acc13);
            }
        }
        out[token_base] = (hsum256(acc00) + hsum256(acc01)) + (hsum256(acc02) + hsum256(acc03));
        if (token_count > 1) {
            out[token_base + 1] = (hsum256(acc10) + hsum256(acc11)) + (hsum256(acc12) + hsum256(acc13));
        }
    }
}

extern "C" __declspec(dllexport) int32_t localai_q8_0_matmul_many_k2_v8(
    const uint8_t* raw, const float* vectors, float* out,
    int32_t rows, int32_t cols, int32_t tokens, int32_t threads) {
    if (!valid_v8_matmul_many_args(raw, vectors, out, rows, cols, tokens, threads, 32, 34)) return 0;
    try {
        parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 34, threads, q8_0_matmul_many_k2_row_v8);
        return 1;
    } catch (...) { return 0; }
}

// Fused two-token Q6_K microtile. The Q15 activation rows retain their v7
// per-16-value quantization; each packed Q6_K weight slice is reconstructed
// once and then dotted against both activation rows in the original FMA order.
static void q6k_matmul_many_k2_row_v8(const uint8_t* row, const float* vectors, float* out,
                                      int cols, int tokens, float*) {
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const size_t vector_stride = static_cast<size_t>(cols) + quant_groups + static_cast<size_t>(cols / 2);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    for (int token_base = 0; token_base < tokens; token_base += 2) {
        const int token_count = std::min(2, tokens - token_base);
        const float* activation_scales[2] = {nullptr, nullptr};
        const int16_t* qx[2] = {nullptr, nullptr};
        for (int token = 0; token < token_count; ++token) {
            const float* x = vectors + static_cast<size_t>(token_base + token) * vector_stride;
            activation_scales[token] = x + cols;
            qx[token] = reinterpret_cast<const int16_t*>(activation_scales[token] + quant_groups);
        }
        __m256 accum[2][4];
        for (int token = 0; token < token_count; ++token) {
            for (int stream = 0; stream < 4; ++stream) accum[token][stream] = _mm256_setzero_ps();
        }
        for (int block = 0; block < blocks; ++block) {
            const uint8_t* p = row + static_cast<size_t>(block) * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
            const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
            auto accumulate_quad = [&](int half, int quad, int stream) {
                const int pair = quad + 2;
                const int qlbase = half * 64;
                const int qhbase = half * 32;
                const int scalebase = half * 8;
                const int xbase = block * 256 + half * 128;
                const int qb = qlbase + (quad == 1 ? 32 : 0);
                for (int j = 0; j < 32; j += 16) {
                    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + qb + j));
                    const __m128i low_values = _mm_and_si128(packed, nibble_mask);
                    const __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
                    const __m128i high_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + qhbase + j));
                    const __m128i high0 = _mm_and_si128(_mm_srli_epi16(high_packed, quad * 2), two_bit_mask);
                    const __m128i high2 = _mm_and_si128(_mm_srli_epi16(high_packed, pair * 2), two_bit_mask);
                    const __m128i q0_bytes = _mm_or_si128(low_values, _mm_slli_epi16(high0, 4));
                    const __m128i q2_bytes = _mm_or_si128(high_nibbles, _mm_slli_epi16(high2, 4));
                    const __m256i q0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q0_bytes), _mm256_set1_epi16(32));
                    const __m256i q2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(q2_bytes), _mm256_set1_epi16(32));
                    const int scale0 = scales[scalebase + quad * 2 + j / 16];
                    const int scale2 = scales[scalebase + pair * 2 + j / 16];
                    for (int token = 0; token < token_count; ++token) {
                        const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[token] + xbase + quad * 32 + j));
                        const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx[token] + xbase + pair * 32 + j));
                        const __m256i dot0 = _mm256_madd_epi16(q0, xv0);
                        const __m256i dot2 = _mm256_madd_epi16(q2, xv2);
                        const float factor0 = d * static_cast<float>(scale0) * activation_scales[token][(xbase + quad * 32 + j) / 16];
                        const float factor2 = d * static_cast<float>(scale2) * activation_scales[token][(xbase + pair * 32 + j) / 16];
                        accum[token][stream] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot0), _mm256_set1_ps(factor0), accum[token][stream]);
                        accum[token][stream] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot2), _mm256_set1_ps(factor2), accum[token][stream]);
                    }
                }
            };
            accumulate_quad(0, 0, 0);
            accumulate_quad(0, 1, 1);
            accumulate_quad(1, 0, 2);
            accumulate_quad(1, 1, 3);
        }
        for (int token = 0; token < token_count; ++token) {
            out[token_base + token] = (hsum256(accum[token][0]) + hsum256(accum[token][1])) +
                                     (hsum256(accum[token][2]) + hsum256(accum[token][3]));
        }
    }
}

extern "C" __declspec(dllexport) int32_t localai_q6k_matmul_many_k2_v8(
    const uint8_t* raw, const float* vectors, float* out,
    int32_t rows, int32_t cols, int32_t tokens, int32_t threads) {
    if (!valid_v8_matmul_many_args(raw, vectors, out, rows, cols, tokens, threads, 256, 210)) return 0;
    try {
        std::vector<float> packed = pack_matvec_many(vectors, cols, tokens, 0, 16, false);
        if (packed.empty()) return 0;
        parallel_matmul(raw, packed.data(), out, rows, cols, tokens, (cols / 256) * 210, threads, q6k_matmul_many_k2_row_v8);
        return 1;
    } catch (...) { return 0; }
}

// Full-K Q8_0 path: decode each packed row once into the worker's existing
// float scratch, then reuse those rounded q*d values for every activation row.
static void q8_0_matmul_many_row_v8(const uint8_t* row, const float* vectors, float* out,
                                    int cols, int tokens, float* scratch) {
    float* const decoded = scratch;
    const int blocks = cols / 32;
    for (int block = 0; block < blocks; ++block) {
        const uint8_t* p = row + static_cast<size_t>(block) * 34;
        const float d = half_to_float(*reinterpret_cast<const uint16_t*>(p));
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
        for (int i = 0; i < 32; ++i) decoded[block * 32 + i] = static_cast<float>(q[i]) * d;
    }
    for (int token = 0; token < tokens; ++token) {
        const float* x = vectors + static_cast<size_t>(token) * cols;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (int block = 0; block < blocks; ++block) {
            const float* w = decoded + block * 32;
            const float* a = x + block * 32;
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(w), _mm256_loadu_ps(a), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 8), _mm256_loadu_ps(a + 8), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 16), _mm256_loadu_ps(a + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(w + 24), _mm256_loadu_ps(a + 24), acc3);
        }
        out[token] = (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
    }
}

// Full-K Q6_K path. The worker scratch stores one decoded signed-byte code per
// weight, the original per-16 scale bytes, and one FP32 block multiplier. This
// keeps the expansion below 1.1 bytes/weight and avoids re-unpacking 6-bit
// planes for each token while preserving v7's Q15 activations and FMA order.
static void q6k_matmul_many_row_v8(const uint8_t* row, const float* vectors, float* out,
                                   int cols, int tokens, float* scratch) {
    const int blocks = cols / 256;
    const int quant_groups = cols / 16;
    const size_t vector_stride = static_cast<size_t>(cols) + quant_groups + static_cast<size_t>(cols / 2);
    uint8_t* const scratch_bytes = reinterpret_cast<uint8_t*>(scratch);
    int8_t* const decoded_codes = reinterpret_cast<int8_t*>(scratch_bytes);
    int8_t* const decoded_scales = reinterpret_cast<int8_t*>(scratch_bytes + cols);
    float* const decoded_d = reinterpret_cast<float*>(scratch_bytes + cols + quant_groups);
    const __m128i nibble_mask = _mm_set1_epi8(0x0f);
    const __m128i two_bit_mask = _mm_set1_epi8(0x03);
    const __m128i signed_offset = _mm_set1_epi8(32);

    for (int block = 0; block < blocks; ++block) {
        const uint8_t* p = row + static_cast<size_t>(block) * 210;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(p + 192);
        decoded_d[block] = half_to_float(*reinterpret_cast<const uint16_t*>(p + 208));
        std::memcpy(decoded_scales + block * 16, scales, 16);
        for (int half = 0; half < 2; ++half) {
            const int qlbase = half * 64;
            const int qhbase = half * 32;
            for (int quad = 0; quad < 2; ++quad) {
                const int pair = quad + 2;
                const int qb = qlbase + (quad == 1 ? 32 : 0);
                for (int j = 0; j < 32; j += 16) {
                    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ql + qb + j));
                    const __m128i low_values = _mm_and_si128(packed, nibble_mask);
                    const __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble_mask);
                    const __m128i high_packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qh + qhbase + j));
                    const __m128i high0 = _mm_and_si128(_mm_srli_epi16(high_packed, quad * 2), two_bit_mask);
                    const __m128i high2 = _mm_and_si128(_mm_srli_epi16(high_packed, pair * 2), two_bit_mask);
                    const __m128i q0 = _mm_sub_epi8(_mm_or_si128(low_values, _mm_slli_epi16(high0, 4)), signed_offset);
                    const __m128i q2 = _mm_sub_epi8(_mm_or_si128(high_nibbles, _mm_slli_epi16(high2, 4)), signed_offset);
                    const int base = block * 256 + half * 128;
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(decoded_codes + base + quad * 32 + j), q0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(decoded_codes + base + pair * 32 + j), q2);
                }
            }
        }
    }

    for (int token = 0; token < tokens; ++token) {
        const float* x = vectors + static_cast<size_t>(token) * vector_stride;
        const float* activation_scales = x + cols;
        const int16_t* qx = reinterpret_cast<const int16_t*>(activation_scales + quant_groups);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        for (int block = 0; block < blocks; ++block) {
            const int8_t* codes = decoded_codes + block * 256;
            const int8_t* scales = decoded_scales + block * 16;
            const float d = decoded_d[block];
            auto accumulate_quad = [&](int half, int quad, __m256& acc) {
                const int pair = quad + 2;
                const int scalebase = half * 8;
                const int xbase = block * 256 + half * 128;
                for (int j = 0; j < 32; j += 16) {
                    const __m128i q0_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + half * 128 + quad * 32 + j));
                    const __m128i q2_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + half * 128 + pair * 32 + j));
                    const __m256i q0 = _mm256_cvtepi8_epi16(q0_bytes);
                    const __m256i q2 = _mm256_cvtepi8_epi16(q2_bytes);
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
        out[token] = (hsum256(acc0) + hsum256(acc1)) + (hsum256(acc2) + hsum256(acc3));
    }
}

extern "C" __declspec(dllexport) int32_t localai_q8_0_matmul_many_v8(
    const uint8_t* raw, const float* vectors, float* out,
    int32_t rows, int32_t cols, int32_t tokens, int32_t threads) {
    if (!valid_v8_matmul_many_args(raw, vectors, out, rows, cols, tokens, threads, 32, 34)) return 0;
    try {
        parallel_matmul(raw, vectors, out, rows, cols, tokens, (cols / 32) * 34, threads, q8_0_matmul_many_row_v8);
        return 1;
    } catch (...) { return 0; }
}

extern "C" __declspec(dllexport) int32_t localai_q6k_matmul_many_v8(
    const uint8_t* raw, const float* vectors, float* out,
    int32_t rows, int32_t cols, int32_t tokens, int32_t threads) {
    if (!valid_v8_matmul_many_args(raw, vectors, out, rows, cols, tokens, threads, 256, 210)) return 0;
    try {
        std::vector<float> packed = pack_matvec_many(vectors, cols, tokens, 0, 16, false);
        if (packed.empty()) return 0;
        parallel_matmul(raw, packed.data(), out, rows, cols, tokens, (cols / 256) * 210, threads, q6k_matmul_many_row_v8);
        return 1;
    } catch (...) { return 0; }
}

extern "C" __declspec(dllexport) int32_t localai_q4k_q15_matvec_v8(
    const uint8_t* raw, const float* x, float* out,
    int32_t rows, int32_t cols, int32_t threads) {
    if (!raw || !x || !out || rows < 1 || cols < 256 || cols % 256 != 0 || threads < 1)
        return 0;
    const size_t row_bytes = static_cast<size_t>(cols / 256) * 144u;
    if (row_bytes == 0 || row_bytes > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / row_bytes)
        return 0;
    try {
        const int groups32 = (cols / 256) * 8;
        std::vector<float> augmented = quantize_q4k_q15_compact(x, cols, groups32);
        if (augmented.empty()) return 0;
        parallel_matvec(raw, augmented.data(), out, rows, cols,
                        static_cast<int>(row_bytes), threads, q4k_row_q15_v8);
        return 1;
    } catch (...) { return 0; }
}
