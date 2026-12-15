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

#ifdef __CUDACC__
__global__ void evaluate_sqrt(const uint32_t* src, uint32_t* dst, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < size; i += blockDim.x * gridDim.x) dst[i] = sqrt_bits(src[i]);
}
extern "C" int launch(const uint32_t* src, uint32_t* dst, unsigned size, cudaStream_t stream) {
    evaluate_sqrt<<<32, 128, 0, stream>>>(src, dst, size);
    return int(cudaGetLastError());
}
#else
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto dst = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const uint32_t work = get_arg_val<uint32_t>(2);
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work);
    // 448 x 448, 14 x 14 complete tiles including the zero tail.
    for (uint32_t page = 0; page < 196; ++page) {
        noc_async_read_page(page, src, work);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 1024; ++i) words[i] = sqrt_bits(words[i]);
        noc_async_write_page(page, dst, work);
        noc_async_write_barrier();
    }
}
#endif
