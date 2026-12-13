// [tightfit-engine] HSA queue: loading kernels from the own file, argument ring, barriers, profile by the GPU clock.
#include "tf.h"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdlib>
#include <unistd.h>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
extern "C" const char* hipKernelNameRefByPtr(const void* hostFunction, hipStream_t stream);

#define HS(x) do { hsa_status_t e_ = (x); if (e_ != HSA_STATUS_SUCCESS && e_ != HSA_STATUS_INFO_BREAK) { const char* m_ = ""; hsa_status_string(e_, &m_); snprintf(g_err, sizeof g_err, "%s: %s", #x, m_); return 1; } } while (0)
static constexpr uint32_t RING = 4096, SLOT = 1024, FLUSH = 32;
struct Kern { uint64_t object; uint32_t arg, group, priv; };
struct Mark { std::string name; hsa_signal_t sig; };
static struct {
    bool ready = false; hsa_agent_t gpu; hsa_queue_t* q; uint8_t* args; hsa_signal_t done; uint64_t next = 0, rung = 0; bool free_run = false, opened = false, first = true, dirty = false;
    std::vector<hsa_executable_t> exe; std::unordered_map<const void*, Kern> kern; std::vector<Mark> marks; size_t labelled = 0; std::vector<hsa_signal_t> pool; uint64_t hz = 1;
} S;
struct Stat { double ms = 0; int n = 0; };
static std::map<std::string, Stat> g_times; static std::string g_report; static double g_span = 0, g_busy = 0;

static hsa_status_t find_gpu(hsa_agent_t a, void* out) { hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t); if (t != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS; *(hsa_agent_t*)out = a; return HSA_STATUS_INFO_BREAK; }
static void on_error(hsa_status_t s, hsa_queue_t*, void*) { const char* m = ""; hsa_status_string(s, &m); fprintf(stderr, "[tightfit-engine] GPU queue error: %s%c", m, 10); _exit(3); }
// Kernels lie in the executable itself as clang-offload-bundler bundles
static int load_code() {
    static std::vector<char> f; std::ifstream in("/proc/self/exe", std::ios::binary | std::ios::ate); f.resize((size_t)in.tellg()); in.seekg(0); in.read(f.data(), (std::streamsize)f.size());
    const std::string magic = std::string("__CLANG_OFFLOAD") + "_BUNDLE__"; hsa_profile_t pr; HS(hsa_agent_get_info(S.gpu, HSA_AGENT_INFO_PROFILE, &pr));
    const char *p = f.data(), *end = p + f.size();
    while ((p = (const char*)memmem(p, end - p, magic.data(), magic.size()))) {
        uint64_t n; memcpy(&n, p + 24, 8); const char* e = p + 32; if (n == 0 || n > 8) { p += 24; continue; }
        for (uint64_t i = 0; i < n; i++) {
            uint64_t h[3]; memcpy(h, e, 24); if (h[2] > 256 || p + h[0] + h[1] > end) break; const std::string t(e + 24, h[2]); e += 24 + h[2];
            if (t.find("gfx90c") == std::string::npos || !h[1]) continue;
            hsa_code_object_reader_t r; hsa_executable_t x; HS(hsa_code_object_reader_create_from_memory(p + h[0], h[1], &r)); HS(hsa_executable_create_alt(pr, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &x));
            HS(hsa_executable_load_agent_code_object(x, S.gpu, r, nullptr, nullptr)); HS(hsa_executable_freeze(x, nullptr)); S.exe.push_back(x);
        }
        p += 24;
    }
    if (S.exe.empty()) { snprintf(g_err, sizeof g_err, "the executable has no gfx90c kernels"); return 1; } return 0;
}
static int init() {
    int n; CK(hipGetDeviceCount(&n)); HS(hsa_init()); HS(hsa_iterate_agents(find_gpu, &S.gpu)); if (load_code()) return 1;
    HS(hsa_queue_create(S.gpu, RING, HSA_QUEUE_TYPE_SINGLE, on_error, nullptr, 16384, UINT32_MAX, &S.q)); HS(hsa_signal_create(1, 0, nullptr, &S.done));
    CK(hipHostMalloc((void**)&S.args, (size_t)RING * SLOT, hipHostMallocCoherent)); HS(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &S.hz)); S.ready = true; return 0;
}
static int lookup(const void* stub, Kern& k) {
    auto it = S.kern.find(stub); if (it != S.kern.end()) { k = it->second; return 0; }
    const char* nm = hipKernelNameRefByPtr(stub, nullptr); if (!nm) { snprintf(g_err, sizeof g_err, "a kernel without a name"); return 1; } const std::string s = std::string(nm) + ".kd"; hsa_executable_symbol_t y;
    for (auto& x : S.exe) if (hsa_executable_get_symbol_by_name(x, s.c_str(), &S.gpu, &y) == HSA_STATUS_SUCCESS) {
        HS(hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object)); HS(hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.arg));
        HS(hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group)); HS(hsa_executable_symbol_get_info(y, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.priv));
        if (k.arg > SLOT) { snprintf(g_err, sizeof g_err, "%.180s: arguments %u B", nm, k.arg); return 1; } if (k.priv) fprintf(stderr, "[tightfit-engine] %s: spill %u B%c", nm, k.priv, 10);
        S.kern[stub] = k; return 0;
    }
    snprintf(g_err, sizeof g_err, "kernel %.200s not found", nm); return 1;
}
static void ring() { if (S.next != S.rung) { hsa_signal_store_screlease(S.q->doorbell_signal, (hsa_signal_value_t)S.next - 1); S.rung = S.next; S.first = true; } }
// The ring is full: sleep. CPU and GPU share a power limit, busy waiting takes clock away from the GPU
static uint64_t slot() { while (S.next - hsa_queue_load_read_index_scacquire(S.q) >= RING - 1) { ring(); usleep(200); } hsa_queue_store_write_index_relaxed(S.q, S.next + 1); return S.next++ % RING; }
static void head(void* pkt, int type, bool barrier, int acq, int rel, uint16_t rest) {
    const uint16_t h = type << HSA_PACKET_HEADER_TYPE | barrier << HSA_PACKET_HEADER_BARRIER | acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE | rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    __atomic_store_n((uint32_t*)pkt, h | (uint32_t)rest << 16, __ATOMIC_RELEASE);
}
int aql_push(const void* stub, uint32_t groups, uint32_t local, const void* kernarg, size_t n) {
    if (!S.ready && init()) return 1;
    Kern k; if (lookup(stub, k)) return 1; if (!groups) return 0;
    const uint64_t i = slot(); uint8_t* a = S.args + i * SLOT; memcpy(a, kernarg, n); if (k.arg > n) memset(a + n, 0, k.arg - n);
    auto* p = (hsa_kernel_dispatch_packet_t*)S.q->base_address + i;
    p->workgroup_size_x = local; p->workgroup_size_y = p->workgroup_size_z = 1; p->grid_size_x = groups * local; p->grid_size_y = p->grid_size_z = 1;
    p->private_segment_size = k.priv; p->group_segment_size = k.group; p->kernel_object = k.object; p->kernarg_address = a; p->completion_signal.handle = 0;
    if (g_prof) { hsa_signal_t s; if (S.pool.empty()) HS(hsa_signal_create(1, 0, nullptr, &s)); else { s = S.pool.back(); S.pool.pop_back(); hsa_signal_store_relaxed(s, 1); } p->completion_signal = s; S.marks.push_back({"?", s}); }
    // free_run: 0 means a barrier always; 1 means a barrier on the first packet of a group, none after it
    const bool barrier = !S.free_run || !S.opened; S.opened = S.free_run;
    head(p, HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, S.first ? HSA_FENCE_SCOPE_SYSTEM : barrier ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_NONE, getenv("TIGHTFIT_REL_AGENT") ? HSA_FENCE_SCOPE_AGENT : HSA_FENCE_SCOPE_NONE, 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    S.first = false; S.dirty = true; if (S.next - S.rung >= FLUSH) ring(); return 0;
}
int aql_label(const char* name, int tag) { if (g_prof) for (; S.labelled < S.marks.size(); S.labelled++) S.marks[S.labelled].name = tag ? std::string(name) + " type " + std::to_string(tag) : name; return 0; }
int aql_wait() {
    if (!S.dirty) return 0;
    hsa_signal_store_relaxed(S.done, 1); auto* p = (hsa_barrier_and_packet_t*)S.q->base_address + slot(); memset((char*)p + 4, 0, sizeof *p - 4); p->completion_signal = S.done;
    head(p, HSA_PACKET_TYPE_BARRIER_AND, true, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, 0); ring();
    if (hsa_signal_wait_scacquire(S.done, HSA_SIGNAL_CONDITION_LT, 1, (uint64_t)30 * S.hz, HSA_WAIT_STATE_BLOCKED) >= 1) { snprintf(g_err, sizeof g_err, "the GPU did not answer within 30 s"); return 1; }
    S.dirty = false;
    if (!S.marks.empty()) {                                    // packets go in start order, so the union of intervals is computed in one pass
        uint64_t lo = 0, hi = 0; double busy = 0;
        for (auto& m : S.marks) { hsa_amd_profiling_dispatch_time_t t; HS(hsa_amd_profiling_get_dispatch_time(S.gpu, m.sig, &t)); auto& e = g_times[m.name]; e.ms += (t.end - t.start) * 1e3 / S.hz; e.n++; if (!lo) lo = hi = t.start; if (t.end > hi) { busy += t.end - (t.start > hi ? t.start : hi); hi = t.end; } S.pool.push_back(m.sig); }
        if (getenv("TIGHTFIT_TRACE")) { static int once = 0; if (once++ == 3) { uint64_t t0 = 0; int k = 0; for (auto& m : S.marks) { hsa_amd_profiling_dispatch_time_t t; hsa_amd_profiling_get_dispatch_time(S.gpu, m.sig, &t); if (!t0) t0 = t.start; if (k++ < 60) fprintf(stderr, "%8.1f %8.1f %s%c", (t.start - t0) * 1e6 / S.hz, (t.end - t0) * 1e6 / S.hz, m.name.c_str(), 10); } } }
        g_span += (hi - lo) * 1e3 / S.hz; g_busy += busy * 1e3 / S.hz; S.marks.clear(); S.labelled = 0;
    }
    return 0;
}
extern "C" {
int tf_par(int on) { S.free_run = on; if (!on) S.opened = false; return 0; }   // a closed group is always separated by a barrier, even if the next one opens at once
int tf_flush() { if (!S.ready && init()) return 1; ring(); return 0; }           // send the accumulated packets to the GPU without waiting for completion
int tf_prof(int on) { if (!S.ready && init()) return 1; if (aql_wait()) return 1; HS(hsa_amd_profiling_set_profiler_enabled(S.q, on)); g_prof = on; return 0; }
// Lines "ms launches name", counters are reset after reading. With kernels running at once the sum is larger than GPU busy time
const char* tf_prof_report() {
    g_report.clear(); char s[256]; g_times["= GPU busy"] = {g_busy, 0}; g_times["= first to last"] = {g_span, 0};
    for (auto& [k, v] : g_times) { snprintf(s, sizeof s, "%10.2f %6d %s", v.ms, v.n, k.c_str()); g_report += s; g_report += (char)10; } g_times.clear(); g_busy = g_span = 0; return g_report.c_str();
}
}
