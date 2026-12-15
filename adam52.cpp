// The build and TT launch both prepend the unchanged sqrt_bits from sqrt51.cpp.
// Everything below through step52 is shared. Finite binary32 operands, RN-even.
// Division by zero and nonfinite operands are rejected by a NaN sentinel.
#ifdef __CUDACC__
#define A52 __device__ __noinline__
#else
#define A52 static __attribute__((noinline))
#endif

namespace optim52 {
constexpr uint32_t sign = 0x80000000u;
constexpr uint32_t mag = 0x7fffffffu;
constexpr uint32_t inf = 0x7f800000u;
constexpr uint32_t invalid = 0x7fc00000u;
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
    if ((x & mag) >= inf || (y & mag) >= inf || (z & mag) >= inf) return invalid;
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
    if ((x & mag) >= inf || (y & mag) >= inf || !(y & mag)) return invalid;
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

struct Config { uint32_t mix, variance, decay_v, scale, eps, decay_w, rate; };
struct State { uint32_t w, m, v; };

A52 State step52(State a, uint32_t g, const Config& k) {
    const uint32_t m = mac(mac(g, one, a.m ^ sign), k.mix, a.m);
    const uint32_t v = mac(mul(g, g), k.variance, mul(a.v, k.decay_v));
    const uint32_t denom = mac(mul(sqrt_bits(v), k.scale), one, k.eps);
    const uint32_t w = mac(divide(m, denom), k.rate, mul(a.w, k.decay_w));
    return {w, m, v};
}
} // namespace optim52

#ifdef __CUDACC__
using namespace optim52;
__global__ void advance52(const uint32_t* w, const uint32_t* m, const uint32_t* v,
    const uint32_t* g, uint32_t* ow, uint32_t* om, uint32_t* ov, unsigned n, Config k) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        const State b = step52({w[i],m[i],v[i]},g[i],k);
        ow[i] = b.w; om[i] = b.m; ov[i] = b.v;
    }
}
extern "C" int update52(const uint32_t* w, const uint32_t* m, const uint32_t* v,
    const uint32_t* g, uint32_t* ow, uint32_t* om, uint32_t* ov, unsigned n,
    const uint32_t* k, cudaStream_t stream) {
    advance52<<<32,128,0,stream>>>(w,m,v,g,ow,om,ov,n,{k[0],k[1],k[2],k[3],k[4],k[5],k[6]});
    return int(cudaGetLastError());
}
__global__ void controls52(const uint32_t* x, const uint32_t* y, const uint32_t* z,
    unsigned n, uint32_t* errors) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float a = __uint_as_float(x[i]), b = __uint_as_float(y[i]), c = __uint_as_float(z[i]);
        uint32_t mask = 0;
        if (mac(x[i],y[i],z[i]) != __float_as_uint(__fmaf_rn(a,b,c))) mask |= 1u;
        if (mul(x[i],y[i]) != __float_as_uint(__fmul_rn(a,b))) mask |= 2u;
        if (divide(x[i],y[i]) != __float_as_uint(__fdiv_rn(a,b))) mask |= 4u;
        if (mac(x[i],one,z[i]) != __float_as_uint(__fadd_rn(a,c))) mask |= 8u;
        errors[i] = mask;
    }
}
extern "C" int compare52(const uint32_t* x, const uint32_t* y, const uint32_t* z,
    unsigned n, uint32_t* errors, cudaStream_t stream) {
    controls52<<<32,128,0,stream>>>(x,y,z,n,errors);
    return int(cudaGetLastError());
}
#else
void kernel_main() {
    using namespace optim52;
    constexpr auto fmt = TensorAccessorArgs<0>();
    const auto w = TensorAccessor(fmt, get_arg_val<uint32_t>(0));
    const auto m = TensorAccessor(fmt, get_arg_val<uint32_t>(1));
    const auto v = TensorAccessor(fmt, get_arg_val<uint32_t>(2));
    const auto g = TensorAccessor(fmt, get_arg_val<uint32_t>(3));
    const auto ow = TensorAccessor(fmt, get_arg_val<uint32_t>(4));
    const auto om = TensorAccessor(fmt, get_arg_val<uint32_t>(5));
    const auto ov = TensorAccessor(fmt, get_arg_val<uint32_t>(6));
    const uint32_t buf = get_arg_val<uint32_t>(7);
    const uint32_t first = get_arg_val<uint32_t>(8);
    const Config k{get_arg_val<uint32_t>(9),get_arg_val<uint32_t>(10),get_arg_val<uint32_t>(11),
        get_arg_val<uint32_t>(12),get_arg_val<uint32_t>(13),get_arg_val<uint32_t>(14),get_arg_val<uint32_t>(15)};
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    for (uint32_t page = first; page < first + 4; ++page) {
        noc_async_read_page(page,w,buf);
        noc_async_read_page(page,m,buf+4096);
        noc_async_read_page(page,v,buf+8192);
        noc_async_read_page(page,g,buf+12288);
        noc_async_read_barrier();
        for (unsigned i = 0; i < 1024; ++i) {
            const auto b = step52({words[i],words[i+1024],words[i+2048]}, words[i+3072], k);
            words[i]=b.w; words[i+1024]=b.m; words[i+2048]=b.v;
        }
        noc_async_write_page(page,ow,buf);
        noc_async_write_page(page,om,buf+4096);
        noc_async_write_page(page,ov,buf+8192);
        noc_async_write_barrier();
    }
}
#endif
