// One Blackhole data movement core. All DRAM pages are interleaved FP32 tiles.
// Each span starts at a tile boundary in its producer, but can start at any
// word in the packed buffer. Keep the bits unchanged, including negative zero.
#include "api/dataflow/dataflow_api.h"

static inline uint32_t face_index(uint32_t row, uint32_t col) {
    return (row / 16 * 2 + col / 16) * 256 + (row % 16) * 16 + col % 16;
}

void kernel_main() {
    constexpr auto format = TensorAccessorArgs<0>();
    const auto dst = TensorAccessor(format, get_arg_val<uint32_t>(0));
    const uint32_t scratch = get_arg_val<uint32_t>(1);
    auto in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 4096);
    uint32_t cached = 0xffffffffu;
    for (uint32_t tile = 0; tile < 196; ++tile) {
        uint32_t desc = 2;
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t index = (tile / 14 * 32 + r) * 448 + tile % 14 * 32;
            for (uint32_t c = 0; c < 32; ++c, ++index) {
                const uint32_t pos = face_index(r, c);
                if (index >= 199976) {
                    out[pos] = 0;
                    continue;
                }
                while (index >= get_arg_val<uint32_t>(desc + 2)) desc += 5;
                const uint32_t i = index - get_arg_val<uint32_t>(desc + 1);
                const uint32_t width = get_arg_val<uint32_t>(desc + 3);
                const uint32_t y = i / width, x = i % width;
                // A width of one denotes four separate head tiles.
                const uint32_t page = get_arg_val<uint32_t>(desc + 4) +
                    (width == 1 ? i : (y / 32) * (width / 32) + x / 32);
                const uint32_t key = desc * 1024 + page;
                if (key != cached) {
                    const auto src = TensorAccessor(format, get_arg_val<uint32_t>(desc));
                    noc_async_read_page(page, src, scratch);
                    noc_async_read_barrier();
                    cached = key;
                }
                out[pos] = in[width == 1 ? 0 : face_index(y % 32, x % 32)];
            }
        }
        noc_async_write_page(tile, dst, scratch + 4096);
        noc_async_write_barrier();
    }
}
