// [tightfit-engine] Kernel launch with AQL packets straight into an HSA queue, past the HIP stream.
// Why: independent kernels run at once (without the barrier bit), and a launch costs microseconds instead of tens of them.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Argument slot in the ring; kernarg holds the filled bytes. 0 is success, otherwise the text is in g_err
int aql_push(const void* stub, uint32_t groups, uint32_t local, const void* kernarg, size_t n);
int aql_wait();                                                // everything sent has been computed
int aql_label(const char* name, int tag);                      // profile name for all packets after the previous label

template <class A> inline void aql_put(uint8_t* b, size_t& at, const A& a) { at = (at + alignof(A) - 1) / alignof(A) * alignof(A); memcpy(b + at, &a, sizeof(A)); at += sizeof(A); }
// run(256, k_mul<T, W>, groups, arguments...)
template <class... A, class... B> inline int run(uint32_t local, void (*k)(A...), uint32_t groups, const B&... b) {
    uint8_t buf[512]; size_t at = 0; (aql_put<std::remove_cv_t<A>>(buf, at, (std::remove_cv_t<A>)b), ...);
    static_assert((sizeof(A) + ... + 0) < 400); return aql_push((const void*)k, groups, local, buf, at);
}
