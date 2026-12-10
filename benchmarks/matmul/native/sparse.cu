#include "common.cuh"
namespace bench {
__global__ void transpose(const half* input, half* output, int rows, int cols) {
    __shared__ half tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < cols && y+j < rows) tile[threadIdx.y+j][threadIdx.x] = input[size_t(y+j)*cols+x];
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x; y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8)
        if (x < rows && y+j < cols) output[size_t(y+j)*rows+x] = tile[threadIdx.x][threadIdx.y+j];
}
struct SparseControl final: Backend {
    Spec spec;
    Buffer<int> ptr, col;
    Buffer<half> values, input, output;
    Buffer<uint8_t> workspace;
    cusparseHandle_t handle = nullptr;
    cusparseSpMatDescr_t a = nullptr;
    cusparseDnMatDescr_t b = nullptr, c = nullptr;
    int algorithm = 3, row = 0, preprocess = 0;
    explicit SparseControl(const Spec& s): spec(s) {
        std::vector<int> offsets(s.n+1), columns;
        std::vector<half> nonzero;
        for (int i = 0; i < s.n; ++i) {
            for (int j = 0; j < s.k; ++j) {
                half v = (*s.weights)[size_t(i)*s.k+j];
                if (__half2float(v) != 0) { columns.push_back(j); nonzero.push_back(v); }
            }
            offsets[i+1] = int(nonzero.size());
        }
        ptr.upload(offsets); col.upload(columns); values.upload(nonzero);
        SPARSE(cusparseCreate(&handle));
        SPARSE(cusparseSetStream(handle, s.stream));
        SPARSE(cusparseCreateCsr(&a, s.n, s.k, nonzero.size(), ptr.p, col.p, values.p,
            CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_16F));
    }
    ~SparseControl() {
        if (b) cusparseDestroyDnMat(b);
        if (c) cusparseDestroyDnMat(c);
        if (a) cusparseDestroySpMat(a);
        if (handle) cusparseDestroy(handle);
    }
    cusparseSpMMAlg_t alg() const {
        return algorithm == 1 ? CUSPARSE_SPMM_CSR_ALG1 : algorithm == 2 ? CUSPARSE_SPMM_CSR_ALG2 : CUSPARSE_SPMM_CSR_ALG3;
    }
    void configure(int algorithm_, int row_, int pp) override {
        require(algorithm_ >= 1 && algorithm_ <= 3 && (row_ == 0 || row_ == 1) && (pp == 0 || pp == 1), "Invalid CSR configuration");
        algorithm = algorithm_; row = row_; preprocess = pp;
        if (b) { SPARSE(cusparseDestroyDnMat(b)); b = nullptr; }
        if (c) { SPARSE(cusparseDestroyDnMat(c)); c = nullptr; }
        input.reset(row ? size_t(spec.k)*spec.t : 0);
        output.reset(row ? size_t(spec.n)*spec.t : 0);
        auto order = row ? CUSPARSE_ORDER_ROW : CUSPARSE_ORDER_COL;
        SPARSE(cusparseCreateDnMat(&b, spec.k, spec.t, row ? spec.t : spec.k,
            row ? input.p : const_cast<half*>(spec.x), CUDA_R_16F, order));
        SPARSE(cusparseCreateDnMat(&c, spec.n, spec.t, row ? spec.t : spec.n,
            row ? output.p : spec.y, CUDA_R_16F, order));
        float alpha = 1, beta = 0; size_t bytes = 0;
        SPARSE(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, a, b, &beta, c, CUDA_R_32F, alg(), &bytes));
        workspace.reset(bytes);
        if (preprocess) SPARSE(cusparseSpMM_preprocess(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
            CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, a, b, &beta, c, CUDA_R_32F, alg(), workspace.p));
    }
    void compute(cudaStream_t stream, const half* x, half* y) override {
        SPARSE(cusparseSetStream(handle, stream));
        if (row) transpose<<<dim3((spec.k+31)/32,(spec.t+31)/32),dim3(32,8),0,stream>>>(x,input.p,spec.t,spec.k);
        SPARSE(cusparseDnMatSetValues(b, row ? input.p : const_cast<half*>(x)));
        SPARSE(cusparseDnMatSetValues(c, row ? output.p : y));
        float alpha = 1, beta = 0;
        SPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, a, b, &beta, c, CUDA_R_32F, alg(), workspace.p));
        if (row) transpose<<<dim3((spec.t+31)/32,(spec.n+31)/32),dim3(32,8),0,stream>>>(output.p,y,spec.n,spec.t);
    }
    size_t stored_bytes() const override { return ptr.bytes()+col.bytes()+values.bytes(); }
    size_t workspace_bytes() const override { return workspace.bytes()+input.bytes()+output.bytes(); }
};
}
extern "C" EXPORT bench::Backend* make_sparse(const bench::Spec& s) { return new bench::SparseControl(s); }
