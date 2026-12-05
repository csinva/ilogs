// Stage 3: lazy greedy selection of a phrase table with non-overlapping occurrences (replace-all, applied best first).
// Net value of a phrase (bytes of S) = CONV * sum over its still-uncovered, non-self-overlapping occurrences of gain
//   - (EA + EB*len) bytes of dictionary;  gain = nats on symbols 2..len (mode U) or on symbols after j* (mode B).
// CONV = 0.76 / (8 ln 2) bytes of S per transformer nat (pass-through 0.76).
// usage: 03_greedy <sym> <nats.f32> <dir with sa.i32, cands.bin> <mode U|B> <Lmin> <Kmax> <out prefix>
// writes <out>.tsv (rank len jstar occ U B F, F = nats on the first symbol) and <out>.phr (len byte + phrase symbols)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <queue>
#include <tuple>
#include <omp.h>
#include <algorithm>
struct Cand { uint32_t l, c; uint16_t d, j; float U, B; };
static const double CONV = 0.76 / (8 * 0.6931471805599453), EA = 1.0, EB = 0.5;
int main(int argc, char** argv) {
  FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  std::vector<uint8_t> T(n); if (fread(T.data(), 1, n, f) != (size_t)n) return 1; fclose(f);
  std::vector<double> C(n + 1); { std::vector<float> x(n); f = fopen(argv[2], "rb"); if (fread(x.data(), 4, n, f) != (size_t)n) return 1; fclose(f);
    C[0] = 0; for (long i = 0; i < n; i++) C[i + 1] = C[i] + x[i]; }
  std::string dir = argv[3]; bool modeB = argv[4][0] == 'B'; int Lmin = atoi(argv[5]); long Kmax = atol(argv[6]); std::string out = argv[7];
  std::vector<uint32_t> SA(n); f = fopen((dir + "/sa.i32").c_str(), "rb"); if (fread(SA.data(), 4, n, f) != (size_t)n) return 1; fclose(f);
  f = fopen((dir + "/cands.bin").c_str(), "rb"); fseek(f, 0, SEEK_END); long M = ftell(f) / sizeof(Cand); rewind(f);
  std::vector<Cand> cd(M); if (fread(cd.data(), sizeof(Cand), M, f) != (size_t)M) return 1; fclose(f);
  auto dict = [&](int d) { return EA + EB * d; };
  std::vector<std::pair<float, uint32_t>> init;
  for (long k = 0; k < M; k++) { if (cd[k].d < Lmin) continue; double s = CONV * (modeB ? cd[k].B : cd[k].U) - dict(cd[k].d); if (s > 0) init.push_back({(float)s, (uint32_t)k}); }
  fprintf(stderr, "heap %zu\n", init.size());
  std::vector<uint8_t> cov(n, 0);
  struct Res { double U, B, F, s; long occ; };
  // evaluate candidate k against the current coverage; keeps the accepted occurrence starts in pos
  auto eval = [&](uint32_t k, std::vector<uint32_t>& pos) {
    const Cand& x = cd[k]; int d = x.d; pos.clear();
    for (uint32_t i = x.l; i < x.l + x.c; i++) { uint32_t p = SA[i]; bool ok = true; for (int q = 0; q < d; q++) if (cov[p + q]) { ok = false; break; } if (ok) pos.push_back(p); }
    std::sort(pos.begin(), pos.end());
    Res r = {0, 0, 0, 0, 0}; long last = -1000; size_t w = 0;
    for (uint32_t p : pos) { if ((long)p < last + d) continue; last = p; pos[w++] = p; r.occ++; r.U += C[p + d] - C[p + 1]; r.B += C[p + d] - C[p + x.j]; r.F += C[p + 1] - C[p]; }
    pos.resize(w); r.s = CONV * (modeB ? r.B : r.U) - dict(d); return r; };
  FILE* ft = fopen((out + ".tsv").c_str(), "w"); FILE* fp = fopen((out + ".phr").c_str(), "wb");
  fprintf(ft, "rank\tlen\tjstar\tocc\tU\tB\tF\n");
  // lazy greedy; heap entries (score, stamp, cand): a score is exact if stamp == K (number of phrases accepted so far)
  typedef std::tuple<float, long, uint32_t> E; std::priority_queue<E> pq;
  for (auto& e : init) pq.push(E(e.first, -1, e.second));
  long K = 0, evals = 0; const int W = 48; std::vector<uint32_t> pos; std::vector<E> batch;
  while (K < Kmax && !pq.empty()) {
    E top = pq.top();
    if (std::get<1>(top) == K) {
      pq.pop(); uint32_t k = std::get<2>(top); const Cand& x = cd[k]; int d = x.d; Res r = eval(k, pos);
      for (uint32_t p : pos) for (int q = 0; q < d; q++) cov[p + q] = 1;
      K++; fprintf(ft, "%ld\t%d\t%d\t%ld\t%.1f\t%.1f\t%.1f\n", K, d, (int)x.j, r.occ, r.U, r.B, r.F);
      uint8_t dl = (uint8_t)d; fwrite(&dl, 1, 1, fp); fwrite(T.data() + SA[x.l], 1, d, fp);
      if ((K & (K - 1)) == 0) { fprintf(stderr, "K=%ld evals=%ld score=%.0f\n", K, evals, r.s); fflush(ft); fflush(fp); }
      continue;
    }
    batch.clear(); while (!pq.empty() && (int)batch.size() < W && std::get<1>(pq.top()) != K) { batch.push_back(pq.top()); pq.pop(); }
    int nb = batch.size(); evals += nb;
    #pragma omp parallel num_threads(24)
    { std::vector<uint32_t> mypos;
      #pragma omp for schedule(dynamic, 1)
      for (int b = 0; b < nb; b++) { Res r = eval(std::get<2>(batch[b]), mypos); batch[b] = E((float)r.s, K, std::get<2>(batch[b])); } }
    for (auto& e : batch) if (std::get<0>(e) > 0) pq.push(e);
  }
  fclose(ft); fclose(fp); fprintf(stderr, "selected %ld evals %ld\n", K, evals); return 0;
}
