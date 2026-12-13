// [tightfit-engine] Thin C ABI over HIP: memory, copying, bandwidth, check unpacking. A HIP error is a return code, the text is in tf_error().
#include "tf.h"

template <int T> __global__ void __launch_bounds__(256) k_decode(const uint8_t* src, float* dst, uint64_t n8) {
    constexpr int per = Ty<T>::weights / 8;
    for (uint64_t i = blockIdx.x * 256ull + threadIdx.x; i < n8; i += gridDim.x * 256ull) {
        float y[8]; decode8<T>(src + i / per * Ty<T>::bytes, (int)(i % per), y);
        for (int j = 0; j < 8; j++) dst[i * 8 + j] = y[j];
    }
}
// Each group reads a contiguous 64 KB piece
__global__ void __launch_bounds__(256) k_read(const uint4* p, uint* out, uint chunks) {
    uint4 s = make_uint4(0, 0, 0, 0);
    for (uint c = blockIdx.x; c < chunks; c += gridDim.x) { const uint4* q = p + (size_t)c * 4096 + threadIdx.x; for (int i = 0; i < 16; i++) { uint4 v = q[i * 256]; s.x ^= v.x; s.y ^= v.y; s.z ^= v.z; s.w ^= v.w; } }
    if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345u) out[0] = s.x;
}
extern "C" {
const char* tf_error() { return g_err; }
int tf_name(char* s, int n) { hipDeviceProp_t p; CK(hipGetDeviceProperties(&p, 0)); snprintf(s, n, "%s %s", p.name, p.gcnArchName); return 0; }
int tf_alloc(void** p, size_t n) { CK(hipMalloc(p, n)); return 0; }
// Process memory for the GPU: not counted against the driver limit (GTT). Coarse-grained, otherwise L2 does not cache it
int tf_lock(void* p, size_t n, void** dev) { CK(hipHostRegister(p, n, hipExtHostRegisterCoarseGrained)); CK(hipHostGetDevicePointer(dev, p, 0)); return 0; }
int tf_unlock(void* p) { CK(hipHostUnregister(p)); return 0; }
int tf_alloc_host(void** p, size_t n) { CK(hipHostMalloc(p, n, hipHostMallocCoherent)); return 0; }
int tf_host_dev(void* p, void** dev) { CK(hipHostGetDevicePointer(dev, p, 0)); return 0; }
int tf_sync() { if (aql_wait()) return 1; CK(hipDeviceSynchronize()); return 0; }
int tf_zero(void* p, size_t n) { if (aql_wait()) return 1; CK(hipMemset(p, 0, n)); CK(hipDeviceSynchronize()); return 0; }
int tf_free(void* p) { CK(hipFree(p)); return 0; }
// [tightfit-engine] Virtual memory: addresses for the chat KV are reserved in full, physical chunks are attached as it grows
int tf_va_reserve(void** p, size_t n) { CK(hipMemAddressReserve(p, n, 0, nullptr, 0)); return 0; }
int tf_va_free(void* p, size_t n) { CK(hipMemAddressFree(p, n)); return 0; }
int tf_chunk_new(void** h, size_t n) {
    hipMemAllocationProp pr = {};
    pr.type = hipMemAllocationTypePinned;
    pr.location.type = hipMemLocationTypeDevice;
    CK(hipMemCreate(reinterpret_cast<hipMemGenericAllocationHandle_t*>(h), n, &pr, 0));
    return 0;
}
int tf_chunk_free(void* h) { CK(hipMemRelease(static_cast<hipMemGenericAllocationHandle_t>(h))); return 0; }
// hipMemMap/Unmap change page tables through the graphics driver, and the TLB of compute queues is not flushed.
// Freeing an ordinary buffer goes through KFD and flushes it
static int tlb_flush() { void* t; CK(hipMalloc(&t, (size_t)4 << 20)); CK(hipFree(t)); return 0; }
int tf_va_map(void* at, void* h, size_t n) {
    if (aql_wait()) return 1;
    CK(hipMemMap(at, n, 0, static_cast<hipMemGenericAllocationHandle_t>(h), 0));
    hipMemAccessDesc a = {};
    a.location.type = hipMemLocationTypeDevice;
    a.flags = hipMemAccessFlagsProtReadWrite;
    CK(hipMemSetAccess(at, n, &a, 1));
    // Our kernels run on their own queue: the mapping must finish before them
    CK(hipDeviceSynchronize());
    return tlb_flush();
}
int tf_va_unmap(void* at, size_t n) { if (aql_wait()) return 1; CK(hipDeviceSynchronize()); CK(hipMemUnmap(at, n)); CK(hipDeviceSynchronize()); return tlb_flush(); }
int tf_free_host(void* p) { CK(hipHostFree(p)); return 0; }
int tf_copy(void* d, const void* s, size_t n) { if (aql_wait()) return 1; CK(hipMemcpy(d, s, n, hipMemcpyDefault)); return 0; }
int tf_decode(int ty, const void* src, void* dst, size_t weights) {
    switch (ty) {
#define X(t) case t: k_decode<t><<<512, 256>>>((const uint8_t*)src, (float*)dst, weights / 8); break;
    TIGHTFIT_EACH_TYPE(X)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_decode: type %d is not supported", ty); return 1; }
    CK(hipGetLastError()); CK(hipDeviceSynchronize()); return 0;
}
// No median needed: the caller repeats the measurement itself. The size is rounded down to 64 KB
int tf_read_gbs(const void* p, size_t n, double* gbs) {
    static uint* out = nullptr; if (!out) CK(hipMalloc((void**)&out, 4096));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b)); CK(hipEventRecord(a));
    k_read<<<256, 256>>>((const uint4*)p, out, (uint)(n >> 16)); CK(hipGetLastError());
    CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b)); CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    *gbs = (double)(n >> 16 << 16) / ms / 1e6; return 0;
}
}
