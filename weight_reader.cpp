// Map the packed AdamW weight matrix directly to the consumers' FP32 tiles.
// No arithmetic on the data words. Offsets are checked against the G3 layout.
#include "api/dataflow/dataflow_api.h"

static inline uint32_t face(uint32_t r, uint32_t c) {
    return 256 * (2 * (r / 16) + c / 16) + 16 * (r % 16) + c % 16;
}

static inline uint32_t start(uint32_t p) { return get_arg_val<uint32_t>(2 + p); }

// Return an out-of-range index for output tile padding.
static inline uint32_t index_of(uint32_t view, uint32_t b, uint32_t row, uint32_t col, uint32_t width) {
    if (view < 5) return start(16 + view) + row * width + col;
    if (view == 5) return start(7 + b * 8) + row * 128 + col;
    if (view == 6) {
        // Transposed forward projection. Four full blocks followed by
        // (8,4,8,4) tail rows in the original registration order.
        if (col >= 536) return 199976;
        const uint32_t branch = col < 512 ? col / 256 : (col - 512) / 12;
        const uint32_t pos = col < 512 ? col % 256 : (col - 512) % 12;
        const uint32_t value = col < 512 ? pos / 128 : pos / 8;
        const uint32_t local = col < 512 ? pos % 128 : 128 + pos % 8;
        return start(5 + branch * 8 + value) + local * 128 + row;
    }
    if (view == 7) {
        if (b >= 2 && row >= 132) return 199976;
        return start(5 + b % 2 * 8 + b / 2) + row * 128 + col;
    }
    if (view < 10) return start((view - 8) * 8) + b;
    if (view == 10) return start(3 + b / 4 * 8) + b % 4;
    return start((col == 2 ? 4 : col + 1) + b / 4 * 8) + b % 4;
}

void kernel_main() {
    constexpr auto format = TensorAccessorArgs<0>();
    const auto src = TensorAccessor(format, get_arg_val<uint32_t>(0));
    const uint32_t work = get_arg_val<uint32_t>(1);
    auto in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(work + 4096);
    uint32_t cached = 196;
    for (uint32_t v = 0; v < 12; ++v) {
        const uint32_t arg = 23 + v * 4;
        const auto dst = TensorAccessor(format, get_arg_val<uint32_t>(arg));
        const uint32_t bcount = get_arg_val<uint32_t>(arg+1);
        const uint32_t h = get_arg_val<uint32_t>(arg+2);
        const uint32_t w = get_arg_val<uint32_t>(arg+3);
        const uint32_t ny = (h + 31) / 32, nx = (w + 31) / 32;
        for (uint32_t p = 0; p < bcount * ny * nx; ++p) {
            for (uint32_t j = 0; j < 1024; ++j) {
                // Traverse transposed tiles by column to keep the source page hot.
                const uint32_t r = v == 6 ? j % 32 : j / 32;
                const uint32_t c = v == 6 ? j / 32 : j % 32;
                const uint32_t row = (p / nx % ny) * 32 + r, col = p % nx * 32 + c;
                const uint32_t index = row < h && col < w ?
                    index_of(v, p / (ny * nx), row, col, w) : 199976;
                if (index >= 199976) {
                    out[face(r,c)] = 0;
                    continue;
                }
                const uint32_t y = index / 448, x = index % 448;
                const uint32_t page = y / 32 * 14 + x / 32;
                if (page != cached) {
                    noc_async_read_page(page, src, work);
                    noc_async_read_barrier();
                    cached = page;
                }
                out[face(r,c)] = in[face(y%32,x%32)];
            }
            noc_async_write_page(p, dst, work+4096);
            noc_async_write_barrier();
        }
    }
}
