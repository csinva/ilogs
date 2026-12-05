// Stage 2: sort all suffixes of the whole symbol stream by their first LMAX symbols (own code, no external library),
// enumerate every repeated substring (suffix-tree internal node) with length 2..LMAX, count >= CMIN and
// count*(len-1) >= MINCOV, and sum the shipped model's nats over all its occurrences.
//   U = sum over occurrences of nats on symbols 2..len (upper bound of what a perfect code saves)
//   B = same but only symbols after the phrase's identity is clear: offsets >= j*, where j* = 1 + length of the longest
//       prefix whose corpus count exceeds 1.01 x the phrase count (after j* symbols the phrase follows >= 99% of the time)
// Writes sa.i32 and cands.bin. usage: 02_candidates <sym> <nats.f32> <outdir>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <parallel/algorithm>
#include <omp.h>
struct Cand { uint32_t l, c; uint16_t d, j; float U, B; };
static const int LMAX = 200, CMIN = 4; static const long MINCOV = 200;
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  std::vector<uint8_t> T(n + LMAX + 8, 0); if (fread(T.data(), 1, n, f) != (size_t)n) return 1; fclose(f);
  std::vector<double> C(n + 1); { std::vector<float> x(n); f = fopen(argv[2], "rb"); if (fread(x.data(), 4, n, f) != (size_t)n) return 1; fclose(f);
    C[0] = 0; for (long i = 0; i < n; i++) C[i + 1] = C[i] + x[i]; }
  fprintf(stderr, "n=%ld total nats=%.0f\n", n, C[n]);
  const uint8_t* t = T.data();
  auto lim = [&](long p) { return (int)std::min<long>(LMAX, n - p); };
  std::vector<uint32_t> SA(n);
  #pragma omp parallel for num_threads(64)
  for (long i = 0; i < n; i++) SA[i] = (uint32_t)i;
  omp_set_num_threads(96);
  __gnu_parallel::sort(SA.begin(), SA.end(), [&](uint32_t a, uint32_t b) {
    int la = lim(a), lb = lim(b); int r = memcmp(t + a, t + b, std::min(la, lb));
    if (r) return r < 0; if (la != lb) return la < lb; return a < b; });
  fprintf(stderr, "sort done\n");
  std::vector<int32_t> LCP(n + 1);
  #pragma omp parallel for schedule(static) num_threads(64)
  for (long i = 1; i < n; i++) {
    long a = SA[i - 1], b = SA[i]; int m = std::min(lim(a), lim(b)), k = 0;
    while (k < m && t[a + k] == t[b + k]) k++; LCP[i] = k; }
  LCP[0] = 0; LCP[n] = 0;
  std::string od = argv[3]; double THR = argc > 4 ? atof(argv[4]) : 1.01;  // argv[4]: identity-clear threshold (then sa.i32 is not rewritten)
  if (argc <= 4) { f = fopen((od + "/sa.i32").c_str(), "wb"); fwrite(SA.data(), 4, n, f); fclose(f); }
  // suffix-tree internal nodes: id assigned at push
  std::vector<uint32_t> nl, nc, np; std::vector<uint16_t> nd;
  auto newnode = [&](int d, uint32_t l) { nl.push_back(l); nc.push_back(0); np.push_back(0); nd.push_back((uint16_t)d); return (uint32_t)(nl.size() - 1); };
  std::vector<uint32_t> st; st.push_back(newnode(0, 0));
  for (long i = 1; i <= n; i++) {
    int l = LCP[i]; uint32_t lb = i - 1; uint32_t pending = UINT32_MAX;
    while (nd[st.back()] > l) {
      uint32_t id = st.back(); st.pop_back(); nc[id] = (uint32_t)(i - nl[id]); lb = nl[id];
      if (pending != UINT32_MAX) np[pending] = id;
      pending = id;
    }
    if (nd[st.back()] < l) st.push_back(newnode(l, lb));
    if (pending != UINT32_MAX) np[pending] = st.back();
  }
  nc[0] = (uint32_t)n;
  long N = nl.size(); fprintf(stderr, "internal nodes %ld\n", N);
  std::vector<Cand> cands;
  for (long id = 1; id < N; id++) {
    long c = nc[id]; int d = nd[id]; if (d < 2 || c < CMIN || c * (d - 1) < MINCOV) continue;
    uint32_t a = np[id]; while (a != 0 && (double)nc[a] <= THR * c) a = np[a];
    cands.push_back({nl[id], (uint32_t)c, (uint16_t)d, (uint16_t)(nd[a] + 1), 0, 0});
  }
  long M = cands.size(); fprintf(stderr, "candidates %ld\n", M);
  #pragma omp parallel for schedule(dynamic, 4096) num_threads(64)
  for (long k = 0; k < M; k++) {
    Cand& x = cands[k]; double u = 0, b = 0;
    for (uint32_t i = x.l; i < x.l + x.c; i++) { long p = SA[i]; double e = C[p + x.d]; u += e - C[p + 1]; b += e - C[p + x.j]; }
    x.U = (float)u; x.B = (float)b;
  }
  f = fopen((od + "/cands.bin").c_str(), "wb"); fwrite(cands.data(), sizeof(Cand), M, f); fclose(f);
  fprintf(stderr, "done\n"); return 0;
}
