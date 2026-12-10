#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublasLt.h>
#include <cusparse.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define EXPORT __attribute__((visibility("default")))
namespace bench {
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
inline void cuda_check(cudaError_t status, const char* call) {
    require(status == cudaSuccess, std::string(call) + ": " + cudaGetErrorString(status));
}
#define CUDA(call) ::bench::cuda_check((call), #call)
inline void blas_check(cublasStatus_t status, const char* call) {
    require(status == CUBLAS_STATUS_SUCCESS, "cuBLASLt status " + std::to_string(int(status)) + ": " + call);
}
inline void sparse_check(cusparseStatus_t status, const char* call) {
    require(status == CUSPARSE_STATUS_SUCCESS, std::string(cusparseGetErrorString(status)) + ": " + call);
}
#define BLAS(call) ::bench::blas_check((call), #call)
#define SPARSE(call) ::bench::sparse_check((call), #call)
template<class T> struct Buffer {
    T* p = nullptr;
    size_t size = 0;
    Buffer() = default;
    explicit Buffer(size_t n) { reset(n); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void reset(size_t n) {
        if (p) { CUDA(cudaFree(p)); p = nullptr; }
        size = 0;
        if (n) CUDA(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
        size = n;
    }
    size_t bytes() const { return size * sizeof(T); }
    void upload(const T* data, size_t n) {
        reset(n);
        if (n) CUDA(cudaMemcpy(p, data, bytes(), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& data) { upload(data.data(), data.size()); }
};
inline uint16_t bits(half h) { uint16_t v; std::memcpy(&v, &h, 2); return v; }
inline half from_bits(uint16_t v) { half h; std::memcpy(&h, &v, 2); return h; }
inline uint8_t nibble(const std::vector<uint8_t>& data, size_t i) {
    return uint8_t((data.at(i/2) >> (4*(i%2))) & 15);
}
inline std::vector<uint8_t> encode_values(const std::vector<half>& values, const std::array<half, 16>& lut) {
    std::vector<int> inverse(65536, -1);
    for (int q = 14; q >= 0; --q) inverse[bits(lut[q])] = q;
    require(__half2float(lut[0]) == 0, "Code zero must represent zero");
    inverse[0] = inverse[32768] = 0;
    std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        int q = inverse[bits(values[i])];
        require(q >= 0, "Weight is absent from the exact FP16 codebook");
        packed[i / 2] |= uint8_t(q << (4 * (i % 2)));
    }
    return packed;
}
struct Spec {
    int n = 0, k = 0, t = 8, split_k = 1;
    const std::vector<half>* weights = nullptr;
    std::array<half, 16> lut{};
    cudaStream_t stream = nullptr;
    const half* x = nullptr;
    half* y = nullptr;
};
struct Backend {
    virtual ~Backend() = default;
    virtual void configure(int, int, int) { throw std::runtime_error("Configuration unavailable"); }
    virtual std::vector<std::array<int, 3>> candidates() const { return {}; }
    virtual void compute(cudaStream_t, const half*, half*) = 0;
    virtual size_t stored_bytes() const = 0;
    virtual size_t workspace_bytes() const { return 0; }
};
using Factory = Backend*(*)(const Spec&);
}
