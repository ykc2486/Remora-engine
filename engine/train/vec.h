// Sixteen floats. AVX-512 when the build has it; otherwise plain loops the compiler can vectorise.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace remora::train {

#ifdef __AVX512F__

struct Vec {
    __m512 v;
    static constexpr int SIZE = 16;
    static Vec all(float x) { return {_mm512_set1_ps(x)}; }
    static Vec load(const float* p) { return {_mm512_loadu_ps(p)}; }
    void store(float* p) const { _mm512_storeu_ps(p, v); }
    float sum() const { return _mm512_reduce_add_ps(v); }
};
inline Vec operator+(Vec a, Vec b) { return {_mm512_add_ps(a.v, b.v)}; }
inline Vec operator-(Vec a, Vec b) { return {_mm512_sub_ps(a.v, b.v)}; }
inline Vec operator*(Vec a, Vec b) { return {_mm512_mul_ps(a.v, b.v)}; }
inline Vec operator/(Vec a, Vec b) { return {_mm512_div_ps(a.v, b.v)}; }
inline Vec mul_add(Vec a, Vec b, Vec c) { return {_mm512_fmadd_ps(a.v, b.v, c.v)}; }  // a * b + c
inline Vec sqrt(Vec a) { return {_mm512_sqrt_ps(a.v)}; }
inline Vec round(Vec a) { return {_mm512_roundscale_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)}; }
inline Vec clamp(Vec a, Vec low, Vec high) {
    return {_mm512_min_ps(_mm512_max_ps(a.v, low.v), high.v)};
}
// `a` where x < y, else 0.
inline Vec keep_if_less(Vec a, Vec x, Vec y) {
    return {_mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x.v, y.v, _CMP_LT_OQ), a.v)};
}

#else

struct Vec {
    float v[16];
    static constexpr int SIZE = 16;
    static Vec all(float x) {
        Vec r;
        for (float& e : r.v) e = x;
        return r;
    }
    static Vec load(const float* p) {
        Vec r;
        for (int i = 0; i < 16; ++i) r.v[i] = p[i];
        return r;
    }
    void store(float* p) const {
        for (int i = 0; i < 16; ++i) p[i] = v[i];
    }
    float sum() const {
        float s = 0;
        for (float e : v) s += e;
        return s;
    }
};
template <typename F>
inline Vec each(F f) {
    Vec r;
    for (int i = 0; i < 16; ++i) r.v[i] = f(i);
    return r;
}
inline Vec operator+(const Vec& a, const Vec& b) { return each([&](int i) { return a.v[i] + b.v[i]; }); }
inline Vec operator-(const Vec& a, const Vec& b) { return each([&](int i) { return a.v[i] - b.v[i]; }); }
inline Vec operator*(const Vec& a, const Vec& b) { return each([&](int i) { return a.v[i] * b.v[i]; }); }
inline Vec operator/(const Vec& a, const Vec& b) { return each([&](int i) { return a.v[i] / b.v[i]; }); }
inline Vec mul_add(const Vec& a, const Vec& b, const Vec& c) { return a * b + c; }
inline Vec sqrt(const Vec& a) { return each([&](int i) { return std::sqrt(a.v[i]); }); }
inline Vec round(const Vec& a) { return each([&](int i) { return std::nearbyint(a.v[i]); }); }
inline Vec clamp(const Vec& a, const Vec& low, const Vec& high) {
    return each([&](int i) {
        const float x = a.v[i] > low.v[i] ? a.v[i] : low.v[i];
        return x < high.v[i] ? x : high.v[i];
    });
}
inline Vec keep_if_less(const Vec& a, const Vec& x, const Vec& y) {
    return each([&](int i) { return x.v[i] < y.v[i] ? a.v[i] : 0.0f; });
}

#endif

}  // namespace remora::train
