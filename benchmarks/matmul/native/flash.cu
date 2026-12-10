#include "common.cuh"
#include "vendor/flash_llm/csrc/MatMulUtilities.cuh"
#include "vendor/flash_llm/csrc/Reduction_Kernel.cuh"
#include "vendor/flash_llm/csrc/packing.hpp"
#include "flash.cuh"
namespace bench {
struct FlashFused final: Backend {
    Spec spec; int decode_stage=0;Buffer<int> offsets;bool wide=false; int tile_choice=0,reg_policy=0,max_entries=0;
    Buffer<uint8_t> packed;Buffer<uint16_t> positions;Buffer<half> lut,reduction;
    explicit FlashFused(const Spec& s):spec(s) {
        require(s.t==8||s.t==128,"Fused Flash pilot supports T=8 or 128 only");
        require(s.n%256==0 && s.k%64==0 && (s.k/64)%s.split_k==0,"Unsupported Flash-LLM shape/SplitK");
        uint32_t* hw=nullptr;int* ho=nullptr;
        int count=InitSparseMatrixA_API(const_cast<half*>(s.weights->data()),s.n,s.t,s.k,&hw,&ho);
        require(count==s.n/128*(s.k/64)+2,"Flash-LLM CPU packing failed");
        size_t entries=size_t(ho[count-1])*4;
        max_entries=0;for(int i=0;i<count-2;++i)max_entries=std::max(max_entries,(ho[i+1]-ho[i])*4);
        wide=max_entries>4096;
        std::vector<uint32_t> host(hw,hw+entries);std::vector<half> decoded(s.weights->size(),__float2half(0));
        int tile=0;
        for(int r=0;r<s.n;r+=128)for(int c=0;c<s.k;c+=64,++tile)
            for(int p=ho[tile]*4;p<ho[tile+1]*4;++p){
                unsigned pos=hw[p]>>16;unsigned row=pos/64,col=(pos%64)^((row%8)<<3);
                require(row<128 && col<64,"Flash-LLM position out of range");
                decoded[size_t(r+row)*s.k+c+col]=from_bits(uint16_t(hw[p]));
            }
        for(size_t i=0;i<decoded.size();++i)require(__half2float(decoded[i])==__half2float((*s.weights)[i]),"Flash-LLM format round trip failed");
        // The pipeline unconditionally prefetches one offset beyond the upstream
        // compressor's sentinel. Supply an additional repeated end offset.
        std::vector<int> padded_offsets(ho,ho+count);padded_offsets.push_back(ho[count-1]);
        offsets.upload(padded_offsets);free(hw);free(ho);
        std::vector<half> vals(entries);std::vector<uint16_t> pos(entries);
        for(size_t i=0;i<entries;++i){vals[i]=from_bits(uint16_t(host[i]));pos[i]=uint16_t(host[i]>>16);}
        auto encoded=encode_values(vals,s.lut);
        for(size_t i=0;i<entries;++i){
            auto h=s.lut[(encoded[i/2]>>(4*(i%2)))&15];
            require(__half2float(h)==__half2float(vals[i]),"Fused Flash codebook round trip failed");
        }
        packed.upload(encoded);positions.upload(pos);lut.upload(s.lut.data(),16);
        if(s.split_k>1)reduction.reset(size_t(s.n)*s.t*s.split_k);
        dispatch(true,s.stream,s.x,s.y);
    }
    template<class Config,class SparseConfig,int Stage> void launch(bool configure,cudaStream_t s,const half* x,half* y){
        int shared=int(std::max((Config::TILE_M*TILE_K+Config::TILE_N*TILE_K)*sizeof(half)*2,
            (Config::TILE_M+PADDING_SHARED_MEM_FOR_C)*Config::TILE_N*sizeof(float)));
        if(configure){CUDA(cudaFuncSetAttribute(SpMM_CodeQ<Config,SparseConfig,Stage>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));return;}
        dim3 grid(std::max(spec.t/Config::TILE_N,1),spec.n*spec.split_k/Config::TILE_M);
        SpMM_CodeQ<Config,SparseConfig,Stage><<<grid,32*Config::BLOCK_WARPS,shared,s>>>(nullptr,packed.p,positions.p,lut.p,offsets.p,x,spec.split_k==1?y:reduction.p,spec.n,spec.t,spec.k,spec.split_k);
    }
    void configure(int tile,int split,int policy) override {
        require(tile==0||tile==1,"Unknown fused Flash tile");
        require(split>=1&&(spec.k/64)%split==0,"Unsupported Flash split");
        require(policy>=0&&policy<6,"Unknown fused decode policy");
        tile_choice=tile;spec.split_k=split;reg_policy=policy%3;decode_stage=policy/3;
        size_t needed=split>1?size_t(spec.n)*spec.t*split:0;
        if(reduction.size!=needed)reduction.reset(needed);
        dispatch(true,spec.stream,spec.x,spec.y);
    }
    template<class C> void registers(bool configure,cudaStream_t s,const half* x,half* y){
        int minimum=C::TILE_M==256?8:4;
        while(C::BLOCK_THREADS*minimum/(C::TILE_M==256?2:1)<max_entries)minimum*=2;
        int regs=minimum;
        if(reg_policy==0)regs=std::max(minimum,wide?128:64);
        if(reg_policy==2)regs=std::min(128,minimum*2);
        require(regs<=128,"Flash packing exceeds register capacity");
        switch(regs){
            case 4:if(decode_stage==0)launch<C,SparseKernelConfig<4>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<4>,1>(configure,s,x,y);break;
            case 8:if(decode_stage==0)launch<C,SparseKernelConfig<8>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<8>,1>(configure,s,x,y);break;
            case 16:if(decode_stage==0)launch<C,SparseKernelConfig<16>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<16>,1>(configure,s,x,y);break;
            case 32:if(decode_stage==0)launch<C,SparseKernelConfig<32>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<32>,1>(configure,s,x,y);break;
            case 64:if(decode_stage==0)launch<C,SparseKernelConfig<64>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<64>,1>(configure,s,x,y);break;
            case 128:if(decode_stage==0)launch<C,SparseKernelConfig<128>,0>(configure,s,x,y);else launch<C,SparseKernelConfig<128>,1>(configure,s,x,y);break;
        }
    }
    void dispatch(bool configure,cudaStream_t s,const half* x,half* y){
        if(spec.t==8){
            if(tile_choice==0)registers<TilingConfig<4,1,1,1>>(configure,s,x,y);
            else registers<TilingConfig<2,1,1,1>>(configure,s,x,y);
        }else{
            // Disable the N8 load/store specialization and cover every token.
            if(tile_choice==0)registers<TilingConfig<2,2,4>>(configure,s,x,y);
            else registers<TilingConfig<4,1,4>>(configure,s,x,y);
        }
    }

    void compute(cudaStream_t s,const half* x,half* y) override{
        dispatch(false,s,x,y);
        if(spec.split_k>1)SplitK_Reduction<<<size_t(spec.n)*spec.t/256,32,0,s>>>(y,reduction.p,spec.n,spec.t,spec.split_k);
    }
    size_t stored_bytes() const override{return offsets.bytes()+packed.bytes()+positions.bytes()+lut.bytes();}
    size_t workspace_bytes() const override{return reduction.bytes();}
};
}
extern "C" EXPORT bench::Backend* make_flash_fused(const bench::Spec& s){return new bench::FlashFused(s);}
