#include "common.cuh"
#include "marlin.cuh"

namespace bench {
struct Dense4Marlin final: Backend {
    Spec spec;
    Buffer<uint32_t> packed;
    Buffer<half> lut;
    Buffer<int> locks;
    int tile=0,grid=108,lookup=0;
    explicit Dense4Marlin(const Spec& s):spec(s){
        require((s.t==8||s.t==128)&&s.n%256==0&&s.k%128==0,"Dense CoDeQ pilot supports T=8 or 128; N%256=K%128=0");
        auto source=encode_values(*s.weights,s.lut);
        std::vector<int> raw_perm;
        for(int i=0;i<32;++i){
            std::vector<int> one;
            for(int block=0;block<2;++block)
                for(int r:{2*(i%4),2*(i%4)+1,2*(i%4+4),2*(i%4+4)+1})
                    one.push_back(16*r+i/4+8*block);
            for(int j=0;j<4;++j)for(int p:one)raw_perm.push_back(p+256*j);
        }
        std::vector<int> perm;
        for(int i=0;i<1024;i+=8)for(int j:{0,2,4,6,1,3,5,7})perm.push_back(raw_perm[i+j]);
        std::vector<uint32_t> out(size_t(s.n)*s.k/8,0);
        // This is upstream Layer.pack's transpose/tile/permutation applied to
        // unchanged CoDeQ codes, with no requantization or scale approximation.
        for(size_t i=0;i<size_t(s.n)*s.k;++i){
            size_t raw=(i/1024)*1024+perm[i%1024];
            size_t kt=raw/(size_t(s.n)*16),rest=raw%(size_t(s.n)*16);
            size_t col=(rest/256)*16+rest%16;
            size_t row=kt*16+(rest%256)/16;
            size_t src=col*s.k+row;
            uint32_t code=(source[src/2]>>(4*(src%2)))&15;
            out[i/8]|=code<<(4*(i%8));
            require(__half2float(s.lut[code])==__half2float((*s.weights)[src]),"Dense CoDeQ packing changed a value");
        }
        packed.upload(out);lut.upload(s.lut.data(),16);
        configure(0,108,0);
    }
    template<int MB,int NB,int KB,int Mode> void launch(bool configure,cudaStream_t stream,const half* x,half* y){
        // Size the activation pipeline for this batch tile as well as weights.
        constexpr int a_stage=(16*KB/8)*(16*MB);
        constexpr int b_stage=(32*NB/4)*KB;
        constexpr int shared=4*(a_stage+b_stage)*sizeof(int4);
        if(configure){CUDA(cudaFuncSetAttribute(CoDeQMarlin<256,MB,NB,KB,4,-1,Mode>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));return;}
        CoDeQMarlin<256,MB,NB,KB,4,-1,Mode><<<grid,256,shared,stream>>>(
            reinterpret_cast<const int4*>(x),reinterpret_cast<const int4*>(packed.p),
            reinterpret_cast<int4*>(y),reinterpret_cast<const int4*>(lut.p),
            spec.t,spec.n,spec.k,locks.p,lut.p);
    }
    template<int MB> void dispatch_tile(bool set,cudaStream_t stream,const half* x,half* y){
        if(tile%2==0){if(lookup==0)launch<MB,8,8,0>(set,stream,x,y);else launch<MB,8,8,1>(set,stream,x,y);}
        else {if(lookup==0)launch<MB,16,4,0>(set,stream,x,y);else launch<MB,16,4,1>(set,stream,x,y);}
    }
    void dispatch(bool set,cudaStream_t stream,const half* x,half* y){
        if(spec.t==8 || tile>=2)dispatch_tile<1>(set,stream,x,y);
        else dispatch_tile<4>(set,stream,x,y);
    }
    void configure(int t,int blocks,int mode) override {
        require(t>=0&&t<(spec.t==8?2:4)&&(mode==0||mode==1)&&blocks>=1&&blocks<=432,"Unsupported Marlin candidate");
        tile=t;grid=blocks;lookup=mode;
        int batch_tile=spec.t==8||tile>=2?16:64;
        size_t needed=size_t(spec.n/(tile%2==0?128:256))*std::max(1,spec.t/batch_tile);
        // Each concurrently processed batch tile has its own lock slice.
        if(locks.size!=needed){locks.reset(needed);CUDA(cudaMemset(locks.p,0,locks.bytes()));}
        dispatch(true,spec.stream,spec.x,spec.y);
    }
    void compute(cudaStream_t s,const half* x,half* y) override{dispatch(false,s,x,y);}
    size_t stored_bytes() const override{return packed.bytes()+lut.bytes();}
    size_t workspace_bytes() const override{return locks.bytes();}
};
}
extern "C" EXPORT bench::Backend* make_dense4_fused(const bench::Spec& s){return new bench::Dense4Marlin(s);}
