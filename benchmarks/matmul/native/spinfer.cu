#include "common.cuh"
#include "vendor/spinfer/csrc/MatMulUtilities.cuh"
#include "vendor/spinfer/csrc/Reduction_Kernel.cuh"
#include "vendor/spinfer/csrc/packing.hpp"
#include "spinfer.cuh"
namespace bench {
struct SpInferFused final: Backend {
    Spec spec;Buffer<uint8_t> packed;Buffer<half> lut;int mode=0;Buffer<int> global,median,maxnnz;
    Buffer<uint64_t> bitmap;Buffer<half> reduction;int host_max=0;
    explicit SpInferFused(const Spec& s):spec(s) {
        require(s.t==8||s.t==128,"Fused SpInfer pilot supports T=8 or 128 only");
        require(s.n%64==0 && s.k%64==0 && (s.k/64)%s.split_k==0,"Unsupported SpInfer shape/SplitK");
        half* hv=nullptr;int *small=nullptr,*hm=nullptr,*hg=nullptr;uint64_t* hb=nullptr;
        int tiles=InitSparseMatrixA_bitmap(const_cast<half*>(s.weights->data()),s.n,s.k,8,16,64,8,64,64,&hv,&small,&hm,&hg,&hb,host_max);
        require(tiles==s.n/64*(s.k/64),"SpInfer CPU packing failed");
        host_max = ((host_max + 63) / 64) * 64;
        std::vector<half> host;if(hg[tiles])host.assign(hv,hv+hg[tiles]);
        // Verify bitmap traversal, median offsets, values and alignment padding.
        int tile=0,bitmap_index=0;
        for(int gr=0;gr<s.n;gr+=64)for(int gc=0;gc<s.k;gc+=64,++tile){
            int p=hg[tile];
            for(int mr=0;mr<4;++mr){
                require(hm[4*tile+mr]==p-hg[tile],"SpInfer median offset mismatch");
                for(int group=0;group<4;++group)for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                    uint64_t mask=hb[bitmap_index++];
                    for(int r=0;r<8;++r)for(int c=0;c<8;++c){
                        half want=(*s.weights)[size_t(gr+mr*16+i*8+r)*s.k+gc+(group*2+j)*8+c];
                        bool nz=(mask>>(r*8+c))&1;
                        require(nz==(__half2float(want)!=0),"SpInfer bitmap mismatch");
                        if(nz){require(p<hg[tile+1] && bits(hv[p])==bits(want),"SpInfer value mismatch");++p;}
                    }
                }
            }
            for(;p<hg[tile+1];++p)require(__half2float(hv[p])==0,"SpInfer nonzero padding");
        }
        // Upstream prefetch reads two offsets past the final end offset, and
        // evaluates the next median-offset argument even on a disabled load.
        std::vector<int> gp(hg,hg+tiles+1);gp.resize(tiles+3,hg[tiles]);
        std::vector<int> mp(hm,hm+tiles*4);mp.resize(tiles*4+4,0);
        global.upload(gp);median.upload(mp);bitmap.upload(hb,size_t(s.n/8)*(s.k/8));maxnnz.upload(&host_max,1);
        require(__half2float(s.lut[0]) == 0, "Fused SpInfer requires a zero-preserving CoDeQ LUT");
        auto codes=encode_values(host,s.lut);
        for(size_t i=0;i<host.size();++i){
            half decoded=s.lut[nibble(codes,i)];
            require(bits(decoded)==bits(host[i]) || (__half2float(decoded)==0 && __half2float(host[i])==0),"Fused SpInfer packed value mismatch");
        }
        packed.upload(codes);lut.upload(s.lut.data(),16);
        free(hv);free(small);free(hm);free(hg);free(hb);
        if(s.split_k>1)reduction.reset(size_t(s.n)*s.t*s.split_k);
        dispatch(true,s.stream,s.x,s.y);
    }
    template<class Config, int DecodeMode, int LookupMode> void launch(bool configure,cudaStream_t s,const half* x,half* y){
        // Upstream launcher hardcodes 2304 values per tile. Dense and some
        // 50%-sparse tiles exceed that; use the actual padded maximum instead.
        int shared=int(std::max((Config::TILE_N*TILE_K*2+(DecodeMode==0?((host_max+255)/256)*64:host_max))*sizeof(half)
            + Config::TILE_BITMAP_M_V3*Config::TILE_BITMAP_K_V3*sizeof(uint64_t),
            (Config::TILE_M+PADDING_SHARED_MEM_FOR_C)*Config::TILE_N*sizeof(float)));
        if(configure){CUDA(cudaFuncSetAttribute(SpMM_Kernel_codeq_bitmap_v3<Config,DecodeMode,LookupMode>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));return;}
        dim3 grid(std::max(spec.t/Config::TILE_N,1),spec.n*spec.split_k/Config::TILE_M);
        SpMM_Kernel_codeq_bitmap_v3<Config,DecodeMode,LookupMode><<<grid,32*Config::BLOCK_WARPS,shared,s>>>(nullptr,packed.p,lut.p,global.p,median.p,bitmap.p,maxnnz.p,x,spec.split_k==1?y:reduction.p,spec.n,spec.t,spec.k,spec.split_k);
    }
    void configure(int tile,int split,int decode_mode) override {
        require(tile==0,"Unknown fused SpInfer tile");
        require(split>=1 && (spec.k/64)%split==0,"Unsupported SpInfer split");
        require(decode_mode>=0 && decode_mode<4,"Unknown fused SpInfer decode mode");
        mode=decode_mode;spec.split_k=split;
        size_t needed=split>1?size_t(spec.n)*spec.t*split:0;
        if(reduction.size!=needed)reduction.reset(needed);
        dispatch(true,spec.stream,spec.x,spec.y);
    }
    template<class C> void dispatch_mode(bool configure,cudaStream_t s,const half* x,half* y){
        switch(mode){
            case 0:launch<C,0,0>(configure,s,x,y);break;
            case 1:launch<C,0,1>(configure,s,x,y);break;
            case 2:launch<C,1,0>(configure,s,x,y);break;
            case 3:launch<C,1,1>(configure,s,x,y);break;
        }
    }
    void dispatch(bool configure,cudaStream_t s,const half* x,half* y){
        if(spec.t==8)dispatch_mode<TilingConfigBitmapV3<4,1,1,1>>(configure,s,x,y);
        else dispatch_mode<TilingConfigBitmapV3<4,1,4>>(configure,s,x,y);
    }

    void compute(cudaStream_t s,const half* x,half* y) override{
        dispatch(false,s,x,y);
        if(spec.split_k>1)SplitK_Reduction<<<size_t(spec.n)*spec.t/256,32,0,s>>>(y,reduction.p,spec.n,spec.t,spec.split_k);
    }
    size_t stored_bytes() const override{return packed.bytes()+lut.bytes()+global.bytes()+median.bytes()+bitmap.bytes()+maxnnz.bytes();}
    size_t workspace_bytes() const override{return reduction.bytes();}
};
}
extern "C" EXPORT bench::Backend* make_spinfer_fused(const bench::Spec& s){return new bench::SpInferFused(s);}
