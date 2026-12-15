// One CUDA thread runs one complete TT writer. Keep the TT loop over all tile cells.
#include <stdint.h>
#define tt_l1_ptr
template<unsigned I> struct TensorAccessorArgs {};
struct TensorAccessor {
    unsigned id;
    __device__ TensorAccessor(TensorAccessorArgs<0>,unsigned index):id(index){}
};
namespace serial85 {
using U=uint32_t;
__device__ __constant__ unsigned sizes[21]={SIZES85};
struct Core {
    U *state,*grad,*out,*local,*events;
    const U *args;
    unsigned count=0;
    template<class T> __device__ T get_arg_val(unsigned i){
        if(i>=19){events[39]=1;return 0;}
        if(i==7){
            if(args[i]!=84) events[39]=2;
            return 0;
        }
        return args[i];
    }
    __device__ void note(U v){
        if(count>=39){events[39]=3;return;}
        events[count++]=v;
    }
    __device__ void copy(bool write,unsigned page,unsigned slot,unsigned offset){
        if(slot>=148 || (write ? slot<85 : slot>=84) || offset%4096 || offset>=16384){
            events[39]=4;return;
        }
        const unsigned index=write?slot-85:slot;
        const unsigned param=index%21, bank=index/21;
        if(page>=sizes[param]){events[39]=5;return;}
        note((write?0x20000000u:0x10000000u)|(slot<<16)|(page<<8)|(offset/4096));
        unsigned tile=page;
        for(unsigned i=0;i<param;++i) tile+=sizes[i];
        U *dram=(write?out:(bank==3?grad:state))+((bank%3)*226+tile)*1024;
        U *scratch=local+offset/4;
        for(unsigned j=0;j<1024;++j){
            if(write) dram[j]=scratch[j];
            else scratch[j]=dram[j];
        }
    }
    __device__ void noc_async_read_page(unsigned page,TensorAccessor src,unsigned offset){
        copy(false,page,src.id,offset);
    }
    __device__ void noc_async_write_page(unsigned page,TensorAccessor dst,unsigned offset){
        copy(true,page,dst.id,offset);
    }
    __device__ void noc_async_read_barrier(){note(0x30000000u);}
    __device__ void noc_async_write_barrier(){note(0x40000000u);}
    __device__ void kernel_main();
};
__global__ void run(U *state,U *grad,U *out,U *work,U *events,const U *args){
    unsigned i=blockIdx.x;
    Core core{state,grad,out,work+i*4096,events+i*40,args+i*19};
    core.kernel_main();
}
}
extern "C" int update85(uint32_t *state,uint32_t *grad,uint32_t *out,uint32_t *work,
                        uint32_t *events,const uint32_t *args,cudaStream_t stream){
    serial85::run<<<64,1,0,stream>>>(state,grad,out,work,events,args);
    return int(cudaGetLastError());
}
