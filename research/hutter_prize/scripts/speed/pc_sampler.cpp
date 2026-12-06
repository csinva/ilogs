// Sampling profiler for the static cmix binary (perf is not available on the cluster: perf_event_paranoid=4).
// Linked only into the profiling build (make EXTRA_OBJ=pc_sampler.oo). ITIMER_PROF (tick-based: one sample per 4 ms of
// CPU time on our 250 Hz kernels, whatever interval is requested); the SIGPROF handler stores
// the interrupted PC relative to __executable_start; at exit the samples go to $PC_SAMPLER_OUT (uint64 offsets), which
// symbolize.py turns into a per-function / per-inlined-frame table with addr2line -i. Does not change code generation
// of the other objects.
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>
extern char __executable_start;
namespace {
const size_t kMax = 1u << 25;  // 37 h of CPU time at 250 Hz
uint64_t* g_buf = nullptr;
size_t g_n = 0;
void handler(int, siginfo_t*, void* uc) {
  if (g_n < kMax)
    g_buf[g_n++] = (uint64_t)((ucontext_t*)uc)->uc_mcontext.gregs[REG_RIP] - (uint64_t)&__executable_start;
}
void dump() {
  struct itimerval z = {};
  setitimer(ITIMER_PROF, &z, nullptr);
  const char* out = getenv("PC_SAMPLER_OUT");
  if (!out || !g_buf) return;
  FILE* f = fopen(out, "wb");
  if (!f) return;
  fwrite(g_buf, 8, g_n, f);
  fclose(f);
}
void on_term(int) { dump(); _exit(0); }
struct Init {
  Init() {
    if (!getenv("PC_SAMPLER_OUT")) return;
    g_buf = (uint64_t*)malloc(kMax * 8);
    struct sigaction sa = {};
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigaction(SIGPROF, &sa, nullptr);
    struct itimerval it = {{0, 1000}, {0, 1000}};
    setitimer(ITIMER_PROF, &it, nullptr);
    atexit(dump);
    signal(SIGTERM, on_term);  // a run cut short (scancel, timeout -s TERM) still writes its samples
  }
} g_init;
}  // namespace
