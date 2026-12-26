// check_cpu.cpp -- runs the add-on's kernels on the CPU emulator and compares them with libr3d's.
//
// For each stored form and a set of shapes: random codes and scales go through libr3d's own layout
// hook, then the same launch runs on libr3d's prefill kernel and on this add-on's. In 4-bit mode
// the expected answer is computed here in plain C++ instead, from the definition.
#include <hip/hip_runtime.h>
#include <algorithm>

#include "r3dh_gemm_iqr.hip"          // libr3d's kernel, from the Radiance source tree
#include "rx_tile.h"
#include "rx_op.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

extern "C" int r3dh_rad_gated_had_quant_i8g(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
extern "C" int r3dh_rad_layout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
extern "C" int r3dh_rad_relayout_iqr(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
extern "C" const RadKernelInfo* rad_kernel_at(int);

namespace {

std::mt19937 rng(7);
float uni(float a, float b) { return a + (b - a) * (float)(rng() >> 8) / 16777216.0f; }

template <class T> struct Aligned {
    std::vector<char> raw;
    T* p = nullptr;
    void size(int64_t bytes) { raw.assign((size_t)bytes + 512, (char)0xA5); p = (T*)(((uintptr_t)raw.data() + 255) & ~(uintptr_t)255); }
};
struct Plane { std::vector<char> data; RadTensor t{}; };
Plane plane(uint32_t dt, int64_t r, int64_t c) {
    Plane p;
    p.data.assign((size_t)(r * rad_dtype_bytes(dt, c)) + 16, 0);
    p.t.dtype = dt; p.t.rank = 2; p.t.shape[0] = r; p.t.shape[1] = c; p.t.stride[0] = c; p.t.stride[1] = 1;
    p.t.data = p.data.data();
    return p;
}
RadTensor dense(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
    return t;
}

struct Case {
    const char* name; int bits; bool trellis; int L; bool rowf; const int8_t* table;
};
const int8_t kPlain[16] = { -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7 };
const int8_t kCurved[32] = { -127, -97, -75, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 75, 97, 127,
                             -120, -110, -90, -80, -70, -50, -20, -1, 1, 20, 50, 70, 80, 90, 110, 120 };

const uint32_t kU[] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7 };

struct Weight {
    int64_t N, K;
    Aligned<uint8_t> w, s;
    uint32_t wd = 0, sd = 0;
    std::vector<int> code;       // table forms only
    std::vector<float> scale;    // likewise, [N, K / 128]
};

bool build(const Case& c, int64_t N, int64_t K, Weight* o) {
    const int64_t nkb = K / 128, rows = c.L == 15 ? 512 : 128;
    o->N = N; o->K = K;
    std::vector<Plane> pl;
    RadEncoding enc;
    rad_enc_clear(&enc);
    rad_enc_copy_str(enc.scheme, c.trellis ? "trellis" : "affine");
    rad_enc_copy_str(enc.transform, "fwht128");
    rad_enc_add_plane(&enc, "codes", kU[c.bits], 1, 1);
    if (c.rowf) rad_enc_add_plane(&enc, "scale", RAD_F32, 1, 0);
    else rad_enc_add_plane(&enc, "scale", RAD_BF16, 1, 128);
    Plane codes = plane(kU[c.bits], N, K);
    for (char& b : codes.data) b = (char)rng();
    if (!c.trellis)
        for (int64_t i = 0; i < N; ++i)
            for (int64_t k = 0; k < K; ++k)
                o->code.push_back((int)rad_load_bits(codes.t.data ? (char*)codes.t.data + i * rad_dtype_bytes(kU[c.bits], K) : nullptr, c.bits, k));
    pl.push_back(std::move(codes));
    if (c.trellis) {
        const long long E = 1ll << c.L;
        Plane t = plane(RAD_I8, E, 1), m = plane(RAD_U32, 2, 1);
        ((uint32_t*)m.t.data)[0] = 0x9E3779u | 1u;
        ((uint32_t*)m.t.data)[1] = 0x7F4A7C15u;
        for (long long st = 0; st < E; ++st) {
            const uint32_t h = (((uint32_t)st & 0xFFFFFFu) * ((uint32_t*)m.t.data)[0] + ((uint32_t*)m.t.data)[1]) & 0x3F3F3F3Fu;
            ((int8_t*)t.t.data)[st] = (int8_t)((int)((h & 255) + (h >> 8 & 255) + (h >> 16 & 255) + (h >> 24)) - 126);
        }
        pl.push_back(std::move(t));
        pl.push_back(std::move(m));
        const int i = rad_enc_add_table(&enc, "trellis", RAD_I8, E, 1);
        enc.plane[i].block[0] = std::min<int64_t>(rows, N);
        enc.plane[i].block[1] = 1;
        rad_enc_add_table(&enc, "trellis.mad", RAD_U32, 2, 1);
    } else {
        const int n = 1 << c.bits;
        Plane t = plane(RAD_I8, 1, n);
        std::memcpy(t.t.data, c.table, (size_t)n);
        pl.push_back(std::move(t));
        rad_enc_add_table(&enc, "table", RAD_I8, 1, n);
    }
    Plane sc = c.rowf ? plane(RAD_F32, N, 1) : plane(RAD_BF16, N, nkb);
    for (int64_t i = 0; i < N; ++i)
        for (int64_t k = 0; k < (c.rowf ? 1 : nkb); ++k) {
            const float v = uni(1e-4f, 9e-4f);
            if (c.rowf) ((float*)sc.t.data)[i] = v;
            else {
                const uint16_t h = rad_f32_to_bf16(v);
                ((uint16_t*)sc.t.data)[i * nkb + k] = h;
                if (!c.trellis) o->scale.push_back(rad_bf16_to_f32(h));
            }
        }
    pl.push_back(std::move(sc));

    if (!rad_enc_valid(&enc)) { std::fprintf(stderr, "%s: not a valid encoding\n", c.name); return false; }
    auto pick = [&](const char* role) { return rad_enc_find(&enc, role); };
    const RadParam p[] = { RAD_INT("N", N), RAD_INT("K", K), RAD_INT("group", 128), RAD_STR("dtype", "i8a8h") };
    RadLayout L{};
    std::vector<int> sel;
    std::vector<RadTensor> pt;
    sel.push_back(pick("codes")); pt.push_back(pl[0].t);
    if (c.trellis) { sel.push_back(pick("trellis")); pt.push_back(pl[1].t); sel.push_back(pick("trellis.mad")); pt.push_back(pl[2].t); }
    else { sel.push_back(pick("table")); pt.push_back(pl[1].t); }
    int rc = r3dh_rad_layout_iqr(p, 4, 2, &enc, sel.data(), pt.data(), (int)pt.size(), &L);
    if (rc != RAD_OK) { std::fprintf(stderr, "%s: weight layout %d\n", c.name, rc); return false; }
    o->w.size(L.bytes); o->wd = L.dtype;
    rc = r3dh_rad_relayout_iqr(p, 4, 2, &enc, sel.data(), pt.data(), (int)pt.size(), o->w.p, L.bytes);
    if (rc != RAD_OK) { std::fprintf(stderr, "weight relayout %d\n", rc); return false; }
    int ss = pick("scale");
    RadTensor st = pl.back().t;
    rc = r3dh_rad_layout_iqr(p, 4, 3, &enc, &ss, &st, 1, &L);
    if (rc != RAD_OK) { std::fprintf(stderr, "scale layout %d\n", rc); return false; }
    o->s.size(L.bytes); o->sd = L.dtype;
    rc = r3dh_rad_relayout_iqr(p, 4, 3, &enc, &ss, &st, 1, o->s.p, L.bytes);
    if (rc != RAD_OK) { std::fprintf(stderr, "scale relayout %d\n", rc); return false; }
    return true;
}

double diff(const uint16_t* a, const uint16_t* b, int64_t n, double* worst) {
    double e = 0, r = 0, mx = 0, rms = 0;
    for (int64_t i = 0; i < n; ++i) rms += (double)rad_bf16_to_f32(b[i]) * rad_bf16_to_f32(b[i]);
    rms = std::sqrt(rms / (double)n);
    for (int64_t i = 0; i < n; ++i) {
        const double x = rad_bf16_to_f32(a[i]), y = rad_bf16_to_f32(b[i]);
        if (!std::isfinite(x)) return 1e9;
        e += (x - y) * (x - y); r += y * y;
        mx = std::max(mx, std::fabs(x - y) / std::max(std::fabs(y), rms));
    }
    *worst = mx;
    return std::sqrt(e / r);
}

int run(const RadKernelInfo* k, const Weight& w, int64_t M, const int8_t* x, int64_t x_ld, const float* xs,
        uint16_t* y, const char* bits, int mi, int buf) {
    const int64_t nkb = w.K / 128;
    RadTensor t[5] = { dense((void*)x, RAD_I8, M, w.K), dense((void*)xs, RAD_F32, M, nkb),
                       dense(w.w.p, w.wd, w.N, w.K), dense(w.s.p, w.sd, w.N, nkb), dense(y, RAD_BF16, M, w.N) };
    t[0].stride[0] = x_ld;
    const RadParam p[] = { RAD_INT("M", M), RAD_INT("N", w.N), RAD_INT("K", w.K), RAD_INT("group", 128),
                           RAD_STR("dtype", "i8a8h"), RAD_INT("mi", mi), RAD_INT("buf", buf), RAD_STR("option.act-bits", bits) };
    RadArgs a{};
    a.t = t; a.n_t = 5; a.p = p; a.n_p = 8; a.kv_used_max_h = -1;
    if (!k) return r3dh_rad_gemm_iqr_tiled(&a, nullptr);
    int rc = k->init(p, 8, 0, 1, &a.instance);
    if (rc != RAD_OK) return rc;
    static Aligned<char> scratch;
    a.scratch_bytes = k->scratch(&a);
    scratch.size(a.scratch_bytes);
    a.scratch = scratch.p;
    rc = k->launch(&a, nullptr);
    // nothing past the scratch it asked for
    for (int64_t i = 0; i < 128; ++i)
        if (((unsigned char*)scratch.p)[a.scratch_bytes + i] != 0xA5) { std::fprintf(stderr, "wrote past its scratch\n"); return RAD_E_SCRATCH; }
    return rc;
}

// The 4-bit answer from its definition: each (token, 128) group on the best of four steps.
void expect4(const Weight& w, int64_t M, const int8_t* x, int64_t x_ld, const float* xs, uint16_t* y) {
    const int64_t nkb = w.K / 128;
    std::vector<int> q((size_t)(M * w.K));
    std::vector<double> qs((size_t)(M * nkb));
    for (int64_t m = 0; m < M; ++m)
        for (int64_t kb = 0; kb < nkb; ++kb) {
            double best = 1e30;
            for (float f : { 0.68f, 0.78f, 0.88f, 1.0f }) {
                const double st = (double)(127.0f / 7.0f * f);
                double e = 0;
                int c[128];
                for (int k = 0; k < 128; ++k) {
                    const double v = x[m * x_ld + kb * 128 + k];
                    c[k] = (int)std::clamp(std::nearbyint(v / st), -7.0, 7.0);
                    e += (v - c[k] * st) * (v - c[k] * st);
                }
                if (e < best) { best = e; std::copy(c, c + 128, &q[(size_t)(m * w.K + kb * 128)]); qs[(size_t)(m * nkb + kb)] = st * xs[m * nkb + kb]; }
            }
        }
    for (int64_t m = 0; m < M; ++m)
        for (int64_t n = 0; n < w.N; ++n) {
            double s = 0;
            for (int64_t kb = 0; kb < nkb; ++kb) {
                int d = 0;
                for (int k = 0; k < 128; ++k) d += (w.code[(size_t)(n * w.K + kb * 128 + k)] - 8) * q[(size_t)(m * w.K + kb * 128 + k)];
                s += d * qs[(size_t)(m * nkb + kb)] * w.scale[(size_t)(n * nkb + kb)];
            }
            y[m * w.N + n] = rad_f32_to_bf16((float)s);
        }
}

}  // namespace

int main(int argc, char** argv) {
    const bool full = argc > 1 && !std::strcmp(argv[1], "--full");
    const RadKernelInfo* k = rad_kernel_at(0);
    const Case cases[] = {
        { "trellis u2 L15 row", 2, true, 15, true, nullptr }, { "trellis u2 row", 2, true, 16, true, nullptr },
        { "trellis u3 row", 3, true, 16, true, nullptr },     { "trellis u4 row", 4, true, 16, true, nullptr },
        { "trellis u5 row", 5, true, 16, true, nullptr },     { "trellis u6 row", 6, true, 16, true, nullptr },
        { "trellis u7 row", 7, true, 16, true, nullptr },     { "trellis u4 group", 4, true, 16, false, nullptr },
        { "trellis u5 group", 5, true, 16, false, nullptr },  { "trellis u6 group", 6, true, 16, false, nullptr },
        { "trellis u7 group", 7, true, 16, false, nullptr },  { "table u2", 2, false, 0, false, kCurved },
        { "table u3", 3, false, 0, false, kCurved },          { "table u4 curved", 4, false, 0, false, kCurved },
        { "table u5", 5, false, 0, false, kCurved },          { "table u4 plain", 4, false, 0, false, kPlain } };
    struct Shape { int64_t M, N, K, pad; };
    const Shape quick[] = { { 70, 128, 512, 0 }, { 200, 128, 768, 64 } };
    const Shape more[] = { { 65, 256, 256, 0 }, { 128, 128, 2560, 0 }, { 129, 128, 1280, 16 }, { 300, 256, 1536, 0 }, { 513, 128, 512, 0 }, { 2100, 128, 256, 0 } };
    std::vector<Shape> shapes(std::begin(quick), std::end(quick));
    if (full) shapes.insert(shapes.end(), std::begin(more), std::end(more));

    int bad = 0, ran = 0;
    for (const Case& c : cases) {
        double worst8 = 0, worst4 = 0, loss4 = 0;
        for (const Shape& sh : shapes) {
            const int64_t N = c.L == 15 ? 512 : sh.N;
            Weight w;
            if (!build(c, N, sh.K, &w)) return 2;
            const int64_t nkb = sh.K / 128, ld = sh.K + sh.pad;
            Aligned<int8_t> x;
            x.size(sh.M * ld);
            std::normal_distribution<float> nd;
            std::vector<float> xs((size_t)(sh.M * nkb));
            for (int64_t m = 0; m < sh.M; ++m)
                for (int64_t kb = 0; kb < nkb; ++kb) {
                    float g[128], mx = 0;
                    for (float& v : g) { v = nd(rng); mx = std::max(mx, std::fabs(v)); }
                    for (int i = 0; i < 128; ++i) x.p[m * ld + kb * 128 + i] = (int8_t)std::nearbyint(g[i] / mx * 127.0f);
                    xs[(size_t)(m * nkb + kb)] = mx / 127.0f * uni(0.5f, 2.0f);
                }
            const int64_t n = sh.M * N;
            std::vector<uint16_t> ref((size_t)n), want((size_t)n), y((size_t)n + 64);
            int rc = run(nullptr, w, sh.M, x.p, ld, xs.data(), ref.data(), "8", 0, 0);
            if (rc != RAD_OK) { std::printf("%s: libr3d's kernel returned %d\n", c.name, rc); return 2; }
            if (c.table == kPlain) expect4(w, sh.M, x.p, ld, xs.data(), want.data());
            for (const char* bits : { "8", "4" })
                for (int mi : { 2, 1 })
                    for (int buf : { 1, 2 }) {
                        emu::m().rng.seed(rng());
                        emu::wmma_count(4) = emu::wmma_count(8) = 0;
                        std::fill(y.begin(), y.end(), (uint16_t)0x7FC1);
                        rc = run(k, w, sh.M, x.p, ld, xs.data(), y.data(), bits, mi, buf);
                        ++ran;
                        const bool four = bits[0] == '4' && c.table == kPlain;
                        double mx = 0;
                        const double e = rc == RAD_OK ? diff(y.data(), four ? want.data() : ref.data(), n, &mx) : 1e9;
                        bool ok = rc == RAD_OK && mx < 0.012;       // two bf16 steps
                        ok = ok && (four ? emu::wmma_count(4) > 0 && !emu::wmma_count(8) : !emu::wmma_count(4) && emu::wmma_count(8) > 0);
                        for (int i = 0; i < 64; ++i) ok = ok && y[(size_t)(n + i)] == 0x7FC1;
                        (four ? worst4 : worst8) = std::max(four ? worst4 : worst8, mx);
                        if (four) { double q; loss4 = std::max(loss4, diff(y.data(), ref.data(), n, &q)); }
                        if (!ok) {
                            ++bad;
                            std::printf("FAIL %s M=%lld N=%lld K=%lld bits=%s mi=%d buf=%d rc=%d rel=%.3g worst=%.3g iu8=%llu iu4=%llu\n",
                                        c.name, (long long)sh.M, (long long)N, (long long)sh.K, bits, mi, buf, rc, e, mx,
                                        (unsigned long long)emu::wmma_count(8), (unsigned long long)emu::wmma_count(4));
                        }
                    }
        }
        if (c.table == kPlain)
            std::printf("%-20s 8-bit worst difference %.4f | 4-bit worst %.4f, distance from the 8-bit answer %.1f%%\n", c.name, worst8, worst4, loss4 * 100);
        else
            std::printf("%-20s worst difference from libr3d %.4f\n", c.name, worst8);
        std::fflush(stdout);
    }
    std::printf("%d runs, %d failed\n", ran, bad);
    return bad ? 1 : 0;
}
