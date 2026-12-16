// Binary32 square root for the nonnegative second moment. No floating point
// operations or tables. Identical unsigned recurrence in the two callers.
#ifdef __CUDACC__
#include <stdint.h>
#define SQ_FN __device__ __forceinline__
#else
#include "api/dataflow/dataflow_api.h"
#define SQ_FN static inline
#endif

SQ_FN uint32_t sqrt_bits(uint32_t x) {
    if ((x << 1) == 0 || x == 0x7f800000u) return x;
    if (x > 0x7f800000u) return 0x7fc00000u;
    int e = int(x >> 23);
    uint32_t m = x & 0x7fffffu;
    if (e) {
        m |= 0x800000u;
    } else {
        e = 1;
        while (m < 0x800000u) {
            m <<= 1;
            --e;
        }
    }
    // Consume two bits per digit from m << (23 + odd). All 16 low bits
    // are zero, so a left-shifting 32-bit window holds every nonzero bit.
    const uint32_t biased = uint32_t(e + 127);
    uint32_t window = m << (7u + (biased & 1u));
    uint32_t q = 0, rem = 0;
    for (unsigned k = 0; k < 24; ++k) {
        rem = (rem << 2) | (window >> 30);
        window <<= 2;
        const uint32_t trial = (q << 2) + 1u;
        const uint32_t take = rem >= trial;
        rem -= take ? trial : 0u;
        q = (q << 1) | take;
    }
    // A midpoint would require rem == q + 1/4, impossible for integers.
    q += rem > q;
    return (((biased >> 1) - 1u) << 23) + q;
}

// Self-contained software IEEE-754 binary32 arithmetic (RN-even, nonfinite
// handling, NaN canonicalization) and AdamW update shared by TT and CUDA.
#ifdef __CUDACC__
#define A52 __device__ __noinline__
#else
#define A52 static __attribute__((noinline))
#endif

namespace optim52 {
constexpr uint32_t sign = 0x80000000u;
constexpr uint32_t mag = 0x7fffffffu;
constexpr uint32_t inf = 0x7f800000u;
constexpr uint32_t invalid = 0x7fffffffu;
constexpr uint32_t one = 0x3f800000u;
constexpr uint64_t top = uint64_t(1) << 62;

struct Parts { int exponent; uint32_t mant; };

A52 Parts decode(uint32_t x) {
    int e = int((x >> 23) & 255u) - 127;
    uint32_t m = x & 0x7fffffu;
    if (e == -127) {
        e = -126;
        while (m && m < 0x800000u) { m <<= 1; --e; }
    } else {
        m |= 0x800000u;
    }
    return {e, m};
}

A52 uint64_t align_right(uint64_t x, unsigned amount) {
    if (!amount) return x;
    if (amount >= 64) return uint64_t(x != 0);
    return (x >> amount) | uint64_t((x << (64 - amount)) != 0);
}

// Accumulator unit is 2^(exponent-62). Bit zero includes discarded tails.
A52 uint32_t rounded(uint32_t s, int exponent, uint64_t value) {
    if (!value) return s;
    if (value >= (top << 1)) {
        value = align_right(value, 1);
        ++exponent;
    }
    while (value < top) { value <<= 1; --exponent; }
    if (exponent > 127) return s | inf;
    if (exponent < -150) return s;
    const unsigned shift = unsigned(39 + (exponent < -126 ? -126 - exponent : 0));
    const uint64_t midpoint = uint64_t(1) << (shift - 1);
    const uint64_t tail = value & ((midpoint << 1) - 1);
    uint32_t q = uint32_t(value >> shift);
    q += tail > midpoint || (tail == midpoint && (q & 1u));
    const uint32_t base = exponent < -126 ? 0u : uint32_t(exponent + 126) << 23;
    return s | (base + q);
}

A52 uint32_t mac(uint32_t x, uint32_t y, uint32_t z) {
    
    const uint32_t ax=x & mag, ay=y & mag, az=z & mag;
    if (ax > inf || ay > inf || az > inf) return invalid;
    if (ax == inf || ay == inf) {
        if (ax == 0 || ay == 0) return invalid;
        const uint32_t product_sign = (x ^ y) & sign;
        if (az == inf && (z & sign) != product_sign) return invalid;
        return product_sign | inf;
    }
    if (az == inf) return z;

    uint32_t s = (x ^ y) & sign;
    if (!(x & mag) || !(y & mag)) return (z & mag) ? z : (s & z);
    const Parts a = decode(x), b = decode(y);
    uint64_t prod = uint64_t(a.mant) * b.mant;
    int e = a.exponent + b.exponent;
    const bool high = (prod >> 47) != 0;
    prod <<= high ? 15 : 16;
    e += high;
    if (!(z & mag)) return rounded(s, e, prod);
    const Parts c = decode(z);
    uint64_t add = uint64_t(c.mant) << 39;
    if (c.exponent > e) {
        prod = align_right(prod, unsigned(c.exponent - e));
        e = c.exponent;
    } else {
        add = align_right(add, unsigned(e - c.exponent));
    }
    if (s == (z & sign)) return rounded(s, e, prod + add);
    if (prod == add) return 0;
    if (prod < add) return rounded(z & sign, e, add - prod);
    return rounded(s, e, prod - add);
}

A52 uint32_t mul(uint32_t x, uint32_t y) {
    return mac(x, y, (x ^ y) & sign);
}

A52 uint32_t divide(uint32_t x, uint32_t y) {
    
    const uint32_t ax=x & mag, ay=y & mag;
    if (ax > inf || ay > inf || (ax == inf && ay == inf) ||
        (ax == 0 && ay == 0)) return invalid;
    if (ax == inf || ay == 0) return ((x ^ y) & sign) | inf;
    if (ay == inf) return (x ^ y) & sign;

    const uint32_t s = (x ^ y) & sign;
    if (!(x & mag)) return s;
    Parts a = decode(x), b = decode(y);
    int e = a.exponent - b.exponent;
    if (a.mant < b.mant) { a.mant <<= 1; --e; }
    uint32_t rem = a.mant, q = 0;
    // 24 significant bits plus one midpoint bit. Retain a sticky remainder.
    for (unsigned i = 0; i < 25; ++i) {
        const uint32_t take = rem >= b.mant;
        q = (q << 1) | take;
        rem = (rem - (take ? b.mant : 0u)) << 1;
    }
    return rounded(s, e, (uint64_t(q) << 38) | uint64_t(rem != 0));
}

enum PathMode : uint32_t {
    PATH_SINGLE = 0,
    PATH_FOREACH = 1,
};

struct Config {
    uint32_t mix, variance, decay_v, scale, eps, decay_w, rate;
    uint32_t mode;
};
struct State { uint32_t w, m, v; };

A52 State step52(State a, uint32_t g, const Config& k) {
    const uint32_t delta = mac(g, one, a.m ^ sign);
    // Form the interpolation from the closer endpoint to limit cancellation.
    const uint32_t m = k.mix < 0x3f000000u
        ? mac(delta, k.mix, a.m)
        : mac(delta ^ sign, mac(k.mix ^ sign, one, one), g);
    const uint32_t v = mac(mul(g, g), k.variance, mul(a.v, k.decay_v));
    const uint32_t root = sqrt_bits(v);
    const uint32_t scaled = (k.mode == PATH_FOREACH)
        ? divide(root, k.scale)
        : mul(root, k.scale);
    const uint32_t denom = mac(scaled, one, k.eps);
    const uint32_t w = mac(divide(m, denom), k.rate, mul(a.w, k.decay_w));
    return {w, m, v};
}
} // namespace optim52

// One G3 parameter per address tuple. A physical tile contains four 16x16 faces.
namespace tiled66 {
using namespace optim52;
#ifdef __CUDACC__
__device__ __forceinline__
#else
static inline
#endif
State cell(unsigned i, unsigned h, unsigned w, State a, uint32_t g, const Config& cfg) {
    unsigned tile = i >> 10, cols = (w + 31) >> 5;
    unsigned row = (tile / cols) * 32 + ((i >> 9) & 1) * 16 + ((i >> 4) & 15);
    unsigned col = (tile % cols) * 32 + ((i >> 8) & 1) * 16 + (i & 15);
    if (row >= h || col >= w) return {0,0,0};
    return step52(a, g, cfg);
}
}
#ifdef __CUDACC__
__global__ void apply66(const uint32_t *p, uint32_t *out, unsigned h, unsigned w,
                        optim52::Config cfg) {
    unsigned stride = gridDim.x * 1024;
    for (unsigned j=threadIdx.x; j<1024; j+=blockDim.x) {
        unsigned i=blockIdx.x*1024+j;
        auto a=tiled66::cell(i,h,w,{p[i],p[i+stride],p[i+2*stride]},p[i+3*stride],cfg);
        out[i]=a.w; out[i+stride]=a.m; out[i+2*stride]=a.v;
    }
}
extern "C" int tiled_66_mode(const uint32_t *p, uint32_t *out, unsigned h, unsigned w,
                             const uint32_t *k, uint32_t mode, cudaStream_t stream) {
    unsigned count=((h+31)/32)*((w+31)/32);
    apply66<<<count,128,0,stream>>>(p,out,h,w,{k[0],k[1],k[2],k[3],k[4],k[5],k[6],mode});
    return int(cudaGetLastError());
}
extern "C" int tiled_66(const uint32_t *p, uint32_t *out, unsigned h, unsigned w,
                        const uint32_t *k, cudaStream_t stream) {
    return tiled_66_mode(p,out,h,w,k,optim52::PATH_SINGLE,stream);
}
#else
void kernel_main(){
    constexpr auto fmt=TensorAccessorArgs<0>();
    const uint32_t buf=get_arg_val<uint32_t>(7);
    const unsigned start=get_arg_val<uint32_t>(8), stop=get_arg_val<uint32_t>(9);
    const unsigned h=get_arg_val<uint32_t>(10), w=get_arg_val<uint32_t>(11);
    const optim52::Config cfg{get_arg_val<uint32_t>(12),get_arg_val<uint32_t>(13),
        get_arg_val<uint32_t>(14),get_arg_val<uint32_t>(15),get_arg_val<uint32_t>(16),
        get_arg_val<uint32_t>(17),get_arg_val<uint32_t>(18),get_arg_val<uint32_t>(19)};
    auto p=reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    for(unsigned page=start; page<stop; ++page){
        for(unsigned j=0; j<4; ++j){
            const auto src=TensorAccessor(fmt,get_arg_val<uint32_t>(j));
            noc_async_read_page(page,src,buf+4096*j);
        }
        noc_async_read_barrier();
        for(unsigned i=0; i<1024; ++i){
            auto result=tiled66::cell(page*1024+i,h,w,{p[i],p[i+1024],p[i+2048]},p[i+3072],cfg);
            p[i]=result.w; p[i+1024]=result.m; p[i+2048]=result.v;
        }
        for(unsigned j=0; j<3; ++j){
            const auto dst=TensorAccessor(fmt,get_arg_val<uint32_t>(4+j));
            noc_async_write_page(page,dst,buf+4096*j);
        }
        noc_async_write_barrier();
    }
}
#endif
