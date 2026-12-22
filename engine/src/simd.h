// Vector kernels of the network, chosen at compile time: AVX-512, AVX2 or plain C++. All of them give
// the same result to the last bit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace remora {

// 32 weights or accumulator values, the unit of every kernel. A std::vector of blocks is always aligned.
struct alignas(64) Block {
    int16_t v[32];
};
using Blocks = std::vector<Block>;

namespace simd {

#if defined(__AVX512BW__)
using Vec = __m512i;
inline Vec load(const int16_t* p) { return _mm512_load_si512(p); }
inline void store(int16_t* p, Vec x) { _mm512_store_si512(p, x); }
inline Vec add(Vec a, Vec b) { return _mm512_add_epi16(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm512_sub_epi16(a, b); }
#elif defined(__AVX2__)
using Vec = __m256i;
inline Vec load(const int16_t* p) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); }
inline void store(int16_t* p, Vec x) { _mm256_store_si256(reinterpret_cast<__m256i*>(p), x); }
inline Vec add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
inline Vec sub(Vec a, Vec b) { return _mm256_sub_epi16(a, b); }
#else
using Vec = int16_t;
inline Vec load(const int16_t* p) { return *p; }
inline void store(int16_t* p, Vec x) { *p = x; }
inline Vec add(Vec a, Vec b) { return int16_t(a + b); }
inline Vec sub(Vec a, Vec b) { return int16_t(a - b); }
#endif
constexpr int LANES = sizeof(Vec) / sizeof(int16_t);

// to = from + the first ADD rows of `added` - the first SUB rows of `removed`.
template <int ADD, int SUB>
inline void update(Block* to, const Block* from, const Block* const* added, const Block* const* removed,
                   int blocks) {
    for (int b = 0; b < blocks; ++b) {
        for (int i = 0; i < 32; i += LANES) {
            Vec x = load(from[b].v + i);
            for (int n = 0; n < ADD; ++n) x = add(x, load(added[n][b].v + i));
            for (int n = 0; n < SUB; ++n) x = sub(x, load(removed[n][b].v + i));
            store(to[b].v + i, x);
        }
    }
}

// Sum of clamp(a, 0, 255)^2 * w. With |w| <= 128 and at most 32 blocks, clamp(a) * w fits 16 bits and every
// 32-bit lane holds its partial sum, but the total needs 64 bits.
inline int64_t screlu_dot(const Block* a, const Block* w, int blocks) {
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi16(255);
    __m512i sum = zero;
    for (int b = 0; b < blocks; ++b) {
        const __m512i c = _mm512_min_epi16(_mm512_max_epi16(load(a[b].v), zero), one);
        const __m512i cw = _mm512_mullo_epi16(c, load(w[b].v));
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(cw, c));
    }
    const __m512i low = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum));
    const __m512i high = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(sum, 1));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(low, high));
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi16(255);
    __m256i sum = zero;
    for (int b = 0; b < blocks; ++b) {
        for (int i = 0; i < 32; i += 16) {
            const __m256i c = _mm256_min_epi16(_mm256_max_epi16(load(a[b].v + i), zero), one);
            const __m256i cw = _mm256_mullo_epi16(c, load(w[b].v + i));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(cw, c));
        }
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    int64_t total = 0;
    for (int32_t lane : lanes) total += lane;
    return total;
#else
    int64_t total = 0;
    for (int b = 0; b < blocks; ++b) {
        int32_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int32_t c = std::clamp<int32_t>(a[b].v[i], 0, 255);
            sum += c * c * w[b].v[i];
        }
        total += sum;
    }
    return total;
#endif
}

}  // namespace simd
}  // namespace remora
