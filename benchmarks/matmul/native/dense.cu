#include "common.cuh"

// An uncompressed FP16 baseline. The only persistent weight allocation is an
// FP16 matrix; there are no codes, codebooks, scales or decode kernels.
struct FP16Plan {
    int layout=0, heuristic=0;
    cublasLtMatmulAlgo_t algo{};
    size_t workspace=0;
};
struct DenseFP16 {
    bench::Spec spec;
    int layout;
    bench::Buffer<half> weights;
    bench::Buffer<uint8_t> workspace;
    cublasLtHandle_t handle=nullptr;
    cublasLtMatmulDesc_t desc=nullptr;
    cublasLtMatrixLayout_t a=nullptr,b=nullptr,c=nullptr;
    FP16Plan plan;
    DenseFP16(const bench::Spec& s,int physical_layout):spec(s),layout(physical_layout) {
        bench::require(layout>=0 && layout<4,"Unknown FP16 weight layout");
        if(layout%2==0)weights.upload(*s.weights);
        else {
            std::vector<half> transposed(s.weights->size());
            for(int rr=0;rr<s.n;rr+=64)for(int kk=0;kk<s.k;kk+=64)
                for(int r=rr;r<std::min(rr+64,s.n);++r)for(int k=kk;k<std::min(kk+64,s.k);++k)
                    transposed[size_t(k)*s.n+r]=(*s.weights)[size_t(r)*s.k+k];
            weights.upload(transposed);
        }
        BLAS(cublasLtCreate(&handle));
        BLAS(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t ta=CUBLAS_OP_N,tb=CUBLAS_OP_N;
        if(layout<2) {
            ta=layout%2?CUBLAS_OP_N:CUBLAS_OP_T;
            BLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,layout%2?s.n:s.k,layout%2?s.k:s.n,layout%2?s.n:s.k));
            BLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,s.k,s.t,s.k));
            BLAS(cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,s.n,s.t,s.n));
        } else {
            tb=layout%2?CUBLAS_OP_N:CUBLAS_OP_T;
            BLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,s.t,s.k,s.k));
            BLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,layout%2?s.k:s.n,layout%2?s.n:s.k,layout%2?s.n:s.k));
            BLAS(cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,s.t,s.n,s.n));
            cublasLtOrder_t order=CUBLASLT_ORDER_ROW;
            for(auto mat:{a,b,c})BLAS(cublasLtMatrixLayoutSetAttribute(mat,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
        }
        BLAS(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        BLAS(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)));
    }
    ~DenseFP16(){
        if(a)cublasLtMatrixLayoutDestroy(a);if(b)cublasLtMatrixLayoutDestroy(b);
        if(c)cublasLtMatrixLayoutDestroy(c);if(desc)cublasLtMatmulDescDestroy(desc);
        if(handle)cublasLtDestroy(handle);
    }
    std::vector<FP16Plan> options() {
        cublasLtMatmulPreference_t pref;
        BLAS(cublasLtMatmulPreferenceCreate(&pref));size_t cap=64u<<20;
        BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
        std::vector<cublasLtMatmulHeuristicResult_t> choices(64);int count=0;
        auto status=cublasLtMatmulAlgoGetHeuristic(handle,desc,a,b,c,c,pref,64,choices.data(),&count);
        BLAS(cublasLtMatmulPreferenceDestroy(pref));
        if(status==CUBLAS_STATUS_NOT_SUPPORTED)return {};
        BLAS(status);std::vector<FP16Plan> out;
        for(int i=0;i<count;++i)if(choices[i].state==CUBLAS_STATUS_SUCCESS && choices[i].workspaceSize<=cap)
            out.push_back({layout,i,choices[i].algo,choices[i].workspaceSize});
        return out;
    }
    void select(const FP16Plan& p) {
        bench::require(layout==p.layout,"FP16 layout/plan mismatch");plan=p;
        // Final accounting reflects the actual selected allocation, not the
        // largest scratch buffer requested by any tuning candidate.
        if(workspace.bytes()!=p.workspace)workspace.reset(p.workspace);
    }
    void compute(cudaStream_t stream,const half* x,half* y) {
        float alpha=1,beta=0;
        BLAS(cublasLtMatmul(handle,desc,&alpha,layout<2?weights.p:x,a,layout<2?x:weights.p,b,
                           &beta,y,c,y,c,&plan.algo,workspace.p,workspace.bytes(),stream));
    }
    size_t stored_bytes()const{return weights.bytes();}
    size_t workspace_bytes()const{return workspace.bytes();}
};

namespace bench {
struct DenseControl final: Backend {
    Spec spec;
    std::unique_ptr<DenseFP16> active;
    std::vector<FP16Plan> plans;
    explicit DenseControl(const Spec& s): spec(s) {
        for (int layout = 0; layout < 4; ++layout) {
            auto candidate = std::make_unique<DenseFP16>(spec, layout);
            auto available = candidate->options();
            plans.insert(plans.end(), available.begin(), available.end());
            if (!active && !available.empty()) {
                candidate->select(available.front());
                active = std::move(candidate);
            }
        }
        require(bool(active), "No FP16 cuBLASLt heuristic is available");
    }
    std::vector<std::array<int, 3>> candidates() const override {
        std::vector<std::array<int, 3>> out;
        for (const auto& p: plans) out.push_back({p.layout, p.heuristic, 0});
        return out;
    }
    void configure(int layout, int heuristic, int) override {
        for (const auto& p: plans) if (p.layout == layout && p.heuristic == heuristic) {
            if (active->layout != layout) active = std::make_unique<DenseFP16>(spec, layout);
            active->select(p);
            return;
        }
        throw std::runtime_error("Unknown FP16 heuristic");
    }
    void compute(cudaStream_t s, const half* x, half* y) override { active->compute(s, x, y); }
    size_t stored_bytes() const override { return active->stored_bytes(); }
    size_t workspace_bytes() const override { return active->workspace_bytes(); }
};
}
extern "C" EXPORT bench::Backend* make_dense(const bench::Spec& s) { return new bench::DenseControl(s); }
