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
extern "C" int tiled_66(const uint32_t *p, uint32_t *out, unsigned h, unsigned w,
                        const uint32_t *k, cudaStream_t stream) {
    unsigned count=((h+31)/32)*((w+31)/32);
    apply66<<<count,128,0,stream>>>(p,out,h,w,{k[0],k[1],k[2],k[3],k[4],k[5],k[6]});
    return int(cudaGetLastError());
}
#else
void kernel_main(){
    constexpr auto fmt=TensorAccessorArgs<0>();
    const uint32_t buf=get_arg_val<uint32_t>(7);
    const unsigned start=get_arg_val<uint32_t>(8), stop=get_arg_val<uint32_t>(9);
    const unsigned h=get_arg_val<uint32_t>(10), w=get_arg_val<uint32_t>(11);
    const optim52::Config cfg{get_arg_val<uint32_t>(12),get_arg_val<uint32_t>(13),
        get_arg_val<uint32_t>(14),get_arg_val<uint32_t>(15),get_arg_val<uint32_t>(16),
        get_arg_val<uint32_t>(17),get_arg_val<uint32_t>(18)};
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
