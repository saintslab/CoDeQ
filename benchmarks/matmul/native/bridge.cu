#include "common.cuh"
#include <dlfcn.h>
#define API extern "C" EXPORT
namespace {
thread_local std::string error;
struct Handle {
    void* library = nullptr;
    bench::Backend* backend = nullptr;
    std::vector<half> weights;
    ~Handle() { delete backend; if (library) dlclose(library); }
};
}
API const char* cq_error() { return error.c_str(); }
API void* cq_create(const char* library, const char* factory, const uint16_t* weights,
                   const uint16_t* levels, int n, int k, int rows, uintptr_t x, uintptr_t y, uintptr_t stream) {
    try {
        bench::require(n > 0 && k > 0 && n <= 65536 && k <= 65536 && int64_t(n)*k < 2147483616, "Invalid matrix dimensions");
        bench::require(rows == 8 || rows == 128, "Supported input rows are 8 and 128");
        auto h = std::make_unique<Handle>();
        h->library = dlopen(library, RTLD_NOW | RTLD_LOCAL);
        bench::require(h->library != nullptr, "Cannot open backend library");
        auto make = reinterpret_cast<bench::Factory>(dlsym(h->library, factory));
        bench::require(make != nullptr, "Backend factory is absent");
        h->weights.resize(size_t(n)*k);
        std::memcpy(h->weights.data(), weights, h->weights.size()*2);
        bench::Spec spec;
        spec.n=n; spec.k=k; spec.t=rows; spec.weights=&h->weights;
        spec.stream=reinterpret_cast<cudaStream_t>(stream);
        spec.x=reinterpret_cast<const half*>(x); spec.y=reinterpret_cast<half*>(y);
        std::memcpy(spec.lut.data(), levels, 32);
        h->backend=make(spec);
        return h.release();
    } catch (const std::exception& e) { error=e.what(); return nullptr; }
}
API int cq_configure(void* p, int a, int b, int c) {
    try { static_cast<Handle*>(p)->backend->configure(a,b,c); return 0; }
    catch (const std::exception& e) { error=e.what(); return -1; }
}
API int cq_options(void* p, int* output, int capacity) {
    try {
        auto values=static_cast<Handle*>(p)->backend->candidates();
        if (output) { bench::require(capacity >= int(values.size()), "Options buffer is too small");
            for (size_t i=0;i<values.size();++i) std::copy(values[i].begin(),values[i].end(),output+3*i); }
        return int(values.size());
    } catch (const std::exception& e) { error=e.what(); return -1; }
}
API int cq_run(void* p, uintptr_t x, uintptr_t y, uintptr_t stream) {
    try { static_cast<Handle*>(p)->backend->compute(reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const half*>(x),reinterpret_cast<half*>(y)); CUDA(cudaGetLastError()); return 0; }
    catch (const std::exception& e) { error=e.what(); return -1; }
}
API size_t cq_stored(void* p) { return static_cast<Handle*>(p)->backend->stored_bytes(); }
API size_t cq_workspace(void* p) { return static_cast<Handle*>(p)->backend->workspace_bytes(); }
API int cq_versions(int* output) {
    try {
        CUDA(cudaRuntimeGetVersion(output)); CUDA(cudaDriverGetVersion(output+1));
        output[2]=int(cublasLtGetVersion());
        cusparseHandle_t handle=nullptr; SPARSE(cusparseCreate(&handle));
        auto status=cusparseGetVersion(handle,output+3);
        cusparseDestroy(handle); SPARSE(status);
        return 0;
    } catch (const std::exception& e) { error=e.what(); return -1; }
}
API void cq_destroy(void* p) { delete static_cast<Handle*>(p); }
