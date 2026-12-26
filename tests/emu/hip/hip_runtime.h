// hip_runtime.h -- a small CPU stand-in for HIP, so the add-on's kernels run without a GPU.
//
// Every lane is a fiber. A block's lanes run one at a time in a random order until each reaches a
// barrier or a wave-wide instruction; the last lane to arrive performs it for all. Two mistakes
// that hang or corrupt a real card stop the run instead: lanes of one wave meeting at different
// instructions, and a block that can no longer make progress. A missing barrier shows as a wrong
// result under some order, which is why the test repeats with several seeds.
//
// Matrix instructions follow the layout both Radiance's libr3d and the llama.cpp rotated-INT4 port
// rely on: a lane holds sixteen consecutive K of row (lane & 15), and accumulator slot t of a lane
// is A's row 2 t + (lane >> 4) against B's row (lane & 15).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <tuple>
#include <vector>

#define __host__
#define __device__
#define __global__ static
#define __constant__ static const
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define amdgpu_waves_per_eu(...)

struct dim3 { uint32_t x, y, z; constexpr dim3(uint32_t a = 1, uint32_t b = 1, uint32_t c = 1) : x(a), y(b), z(c) {} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
inline uint2 make_uint2(uint32_t a, uint32_t b) { return { a, b }; }
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return { a, b, c, d }; }
typedef struct ihipStream_t* hipStream_t;
enum { hipSuccess = 0 };
inline int hipLaunchKernel(const void*, dim3, dim3, void**, size_t, hipStream_t) { return 1; }
inline int hipGetLastError() { return hipSuccess; }

namespace emu {

constexpr size_t kStack = 512 * 1024;
constexpr uint32_t kW = 32;

struct Fiber { void* sp = nullptr; bool done = false; int wait = 0; };   // wait: 0 runnable, 1 wave, 2 block
struct Wave { uint32_t n = 0; const char* what = nullptr; uint64_t in[kW][16]; uint64_t out[kW][16]; };

struct Machine {
    std::vector<char> stacks;
    std::vector<Fiber> f;
    std::vector<Wave> w;
    void* main_sp = nullptr;
    uint32_t cur = 0, lanes = 0, at_barrier = 0, left = 0;
    dim3 block;
    std::function<void()> body;
    std::mt19937 rng{ 1 };
};
inline Machine& m() { static Machine x; return x; }

extern "C" void emu_switch(void** save, void* to);
asm(R"(
.text
.weak emu_switch
emu_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
)");

[[noreturn]] inline void die(const char* why, const char* a = "", const char* b = "") {
    std::fprintf(stderr, "emulator: %s %s %s (lane %u)\n", why, a, b, m().cur);
    std::abort();
}
inline void yield() { Machine& x = m(); emu_switch(&x.f[x.cur].sp, x.main_sp); }
inline void entry() {
    m().body();
    Machine& x = m();
    if (x.w[x.cur / kW].n) die("a lane returned while its wave waits at", x.w[x.cur / kW].what);
    x.f[x.cur].done = true;
    --x.left;
    yield();
    die("a finished lane ran");
}

inline void barrier() {
    Machine& x = m();
    x.f[x.cur].wait = 2;
    ++x.at_barrier;
    yield();
}

// A wave-wide instruction: each lane leaves its operands, the last one runs `op` for the wave.
template <class In, class Out, class Op>
inline Out wave_op(const char* what, const In& in, Op op) {
    static_assert(sizeof(In) <= 128 && sizeof(Out) <= 128);
    Machine& x = m();
    Wave& w = x.w[x.cur / kW];
    const uint32_t l = x.cur % kW;
    if (w.n && std::strcmp(w.what, what)) die("a wave's lanes met at different instructions:", w.what, what);
    w.what = what;
    std::memcpy(w.in[l], &in, sizeof in);
    if (++w.n == kW) {
        In a[kW];
        Out r[kW];
        for (uint32_t i = 0; i < kW; ++i) std::memcpy((void*)&a[i], w.in[i], sizeof(In));
        op(a, r);
        for (uint32_t i = 0; i < kW; ++i) std::memcpy(w.out[i], (const void*)&r[i], sizeof(Out));
        w.n = 0;
        for (uint32_t i = 0; i < kW; ++i) x.f[(x.cur / kW) * kW + i].wait = 0;
    } else {
        x.f[x.cur].wait = 1;
        yield();
    }
    Out o;
    std::memcpy((void*)&o, x.w[x.cur / kW].out[l], sizeof o);
    return o;
}

inline void run_block() {
    Machine& x = m();
    const uint32_t n = x.lanes;
    for (uint32_t i = 0; i < n; ++i) {
        void** top = (void**)(x.stacks.data() + (size_t)(i + 1) * kStack - 64);
        top = (void**)((uintptr_t)top & ~(uintptr_t)63);
        *--top = nullptr;            // entry never returns
        *--top = (void*)&entry;
        for (int k = 0; k < 6; ++k) *--top = nullptr;
        x.f[i] = Fiber{};
        x.f[i].sp = top;
    }
    for (Wave& w : x.w) w.n = 0;
    x.left = n;
    x.at_barrier = 0;
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    // a whole wave in a run, waves and lanes shuffled: one wave can get far ahead of the others
    while (x.left) {
        std::vector<uint32_t> ws(n / kW);
        for (uint32_t i = 0; i < ws.size(); ++i) ws[i] = i;
        std::shuffle(ws.begin(), ws.end(), x.rng);
        bool moved = false;
        for (uint32_t wv : ws) {
            for (bool again = true; again;) {
                again = false;
                const uint32_t rot = x.rng() % kW;
                for (uint32_t i = 0; i < kW; ++i) {
                    const uint32_t l = wv * kW + (i + rot) % kW;
                    if (x.f[l].done || x.f[l].wait) continue;
                    x.cur = l;
                    emu_switch(&x.main_sp, x.f[l].sp);
                    moved = again = true;
                }
            }
        }
        if (x.left && x.at_barrier == x.left) {
            for (Fiber& fb : x.f) if (fb.wait == 2) fb.wait = 0;
            x.at_barrier = 0;
            moved = true;
        }
        if (x.left && !moved) die("a block can make no progress (a barrier or wave instruction some lanes skip)");
    }
}

struct Ids { uint32_t x, y, z; };
inline Ids& block_id() { static Ids b; return b; }

template <class... P, class... A>
int launch(void (*kernel)(P...), dim3 grid, dim3 block, const A&... args) {
    static_assert(sizeof...(P) == sizeof...(A));
    Machine& x = m();
    x.lanes = block.x * block.y * block.z;
    if (x.lanes % kW) die("a block is not whole waves");
    x.block = block;
    x.f.assign(x.lanes, Fiber{});
    x.w.assign(x.lanes / kW, Wave{});
    if (x.stacks.size() < x.lanes * kStack) x.stacks.resize(x.lanes * kStack);
    std::tuple<P...> v(static_cast<P>(args)...);
    x.body = [&] { std::apply(kernel, v); };
    for (uint32_t z = 0; z < grid.z; ++z)
        for (uint32_t y = 0; y < grid.y; ++y)
            for (uint32_t i = 0; i < grid.x; ++i) { block_id() = { i, y, z }; run_block(); }
    return 0;
}
#define R3DH_EMIT(stream, kernel, grid, block, lds, ...) \
    ((void)(stream), (void)(lds), emu::launch(kernel, grid, block, __VA_ARGS__))

struct LaneX { operator uint32_t() const { return m().cur; } };
struct BlkX { operator uint32_t() const { return block_id().x; } };
struct BlkY { operator uint32_t() const { return block_id().y; } };

typedef int v2 __attribute__((ext_vector_type(2)));
typedef int v4 __attribute__((ext_vector_type(4)));
typedef int v8 __attribute__((ext_vector_type(8)));

template <int BITS, class V>
inline int elem(const V& v, uint32_t k) {
    const uint32_t d = (uint32_t)v[k * BITS / 32];
    return (int)(d << (32 - BITS - k * BITS % 32)) >> (32 - BITS);
}
inline uint64_t& wmma_count(int bits) { static uint64_t c[2]; return c[bits == 4]; }
template <int BITS, class V>
inline v8 wmma(bool sa, V a, bool sb, V b, v8 acc, bool) {
    if (!sa || !sb) die("an unsigned matrix operand");
    struct In { V a, b; v8 c; };
    ++wmma_count(BITS);
    return wave_op<In, v8>(BITS == 4 ? "wmma iu4" : "wmma iu8", In{ a, b, acc }, [](const In* x, v8* r) {
        for (uint32_t l = 0; l < 16; ++l)
            if (std::memcmp(&x[l].a, &x[l + 16].a, sizeof(V)) || std::memcmp(&x[l].b, &x[l + 16].b, sizeof(V)))
                die("the two halves of a wave hold different fragments");
        for (uint32_t l = 0; l < kW; ++l)
            for (uint32_t t = 0; t < 8; ++t) {
                const V &ra = x[2 * t + (l >> 4)].a, &rb = x[l & 15].b;
                int64_t s = x[l].c[t];
                for (uint32_t k = 0; k < 16; ++k) s += elem<BITS>(ra, k) * elem<BITS>(rb, k);
                r[l][t] = (int)s;
            }
    });
}
inline uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t s = (uint64_t)hi << 32 | lo;
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (sel >> (8 * i)) & 0xFF;
        if (c > 12) die("a byte selector the emulator does not know");
        r |= (c < 8 ? (uint32_t)(s >> (8 * c)) & 0xFF : 0u) << (8 * i);
    }
    return r;
}
inline int sudot4(bool sa, int a, bool sb, int b, int c, bool) {
    for (int i = 0; i < 4; ++i)
        c += (sa ? (int)(int8_t)(a >> 8 * i) : (int)(uint8_t)(a >> 8 * i)) *
             (sb ? (int)(int8_t)(b >> 8 * i) : (int)(uint8_t)(b >> 8 * i));
    return c;
}
inline int dpp_xor(int v, uint32_t mask) {
    return wave_op<int, int>("dpp", v, [mask](const int* x, int* r) { for (uint32_t l = 0; l < kW; ++l) r[l] = x[l ^ mask]; });
}
inline int permlanex16(int v, uint32_t s0, uint32_t s1) {
    if (s0 != 0x76543210u || s1 != 0xFEDCBA98u) die("a permlanex16 selector the emulator does not know");
    return dpp_xor(v, 16);
}
inline int update_dpp(int v, uint32_t ctrl) {
    if (ctrl < 0x160 || ctrl > 0x16F) die("a dpp control the emulator does not know");
    return dpp_xor(v, ctrl & 15);
}
inline int first(int v) { return wave_op<int, int>("readfirstlane", v, [](const int* x, int* r) { for (uint32_t l = 0; l < kW; ++l) r[l] = x[0]; }); }
inline int readlane(int v, int n) { struct I { int v, n; }; return wave_op<I, int>("readlane", I{ v, n }, [](const I* x, int* r) { for (uint32_t l = 0; l < kW; ++l) r[l] = x[x[l].n & 31].v; }); }
inline void wave_barrier() { (void)wave_op<int, int>("wave_barrier", 0, [](const int*, int* r) { std::memset(r, 0, 4 * kW); }); }

}  // namespace emu

static const struct { emu::LaneX x; uint32_t y = 0, z = 0; } threadIdx;
static const struct { emu::BlkX x; emu::BlkY y; } blockIdx;
inline void __syncthreads() { emu::barrier(); }

#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 emu::wmma<8, emu::v4>
#define __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32 emu::wmma<4, emu::v2>
#define __builtin_amdgcn_perm emu::perm
#define __builtin_amdgcn_alignbit(hi, lo, s) ((uint32_t)((((uint64_t)(uint32_t)(hi) << 32) | (uint32_t)(lo)) >> ((s) & 31u)))
#define __builtin_amdgcn_sudot4 emu::sudot4
#define __builtin_amdgcn_update_dpp(old, v, ctrl, rm, bm, bc) emu::update_dpp((v), (ctrl))
#define __builtin_amdgcn_permlanex16(old, v, s0, s1, a, b) emu::permlanex16((v), (s0), (s1))
#define __builtin_amdgcn_readfirstlane(v) emu::first((int)(v))
#define __builtin_amdgcn_readlane(v, n) emu::readlane((int)(v), (int)(n))
#define __builtin_amdgcn_fence(...) ((void)0)
#define __builtin_amdgcn_s_barrier() emu::barrier()
#define __builtin_amdgcn_wave_barrier() emu::wave_barrier()
#define __builtin_amdgcn_sched_barrier(...) ((void)0)
#define __builtin_amdgcn_s_sleep(...) ((void)0)
// libr3d's chained launches (r3dh_chain.h) are never asked for here.
#define __builtin_amdgcn_kernarg_segment_ptr() (emu::die("a chained launch"), (const char*)nullptr)
enum { __HIP_MEMORY_SCOPE_AGENT = 4 };

inline float __uint_as_float(uint32_t v) { return __builtin_bit_cast(float, v); }
inline float __int_as_float(int v) { return __builtin_bit_cast(float, v); }
inline uint32_t __float_as_uint(float v) { return __builtin_bit_cast(uint32_t, v); }
inline int __float_as_int(float v) { return __builtin_bit_cast(int, v); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline uint32_t __umul24(uint32_t a, uint32_t b) { return (a & 0xffffffu) * (b & 0xffffffu); }
template <class T> inline T __shfl_xor(T v, int o, int = 32) {
    static_assert(sizeof(T) <= 8);
    struct I { T v; };
    return emu::wave_op<I, I>("shfl_xor", I{ v }, [o](const I* x, I* r) { for (uint32_t l = 0; l < emu::kW; ++l) r[l] = x[l ^ (uint32_t)o]; }).v;
}
template <class T> inline T __shfl(T v, int, int = 32) { emu::die("__shfl is not emulated"); return v; }
inline int atomicCAS(int* p, int c, int v) { const int o = *p; if (o == c) *p = v; return o; }
