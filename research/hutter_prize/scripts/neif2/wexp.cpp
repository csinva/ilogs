// wexp: ideal code length of the int4 weights of a decoded cmix-neif-2.0 container
// (raw FX2TFW01 file from `np2_container.py read <container> <out.raw>`) under
//   (a) the shipped v5 model (ENC_INT4W: 24 counting trees chosen by the width bucket, 11-bit probabilities)
//   (b) a candidate context-mixing model (several contexts per tree node, logistic mixing, optional APM).
// An ESTIMATE tool (double arithmetic); a shipped coder needs the same model in integers.
// build: g++ -O2 -std=c++17 wexp.cpp -o wexp ; run: wexp <file.raw> [variant flags]
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct T { std::string name, cn; int blk = -1; uint8_t dt; std::vector<uint32_t> shape; std::vector<uint8_t> data; };

static std::vector<T> load(const char* p) {
  FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  char m[8]; uint32_t n; fread(m, 1, 8, f); fread(&n, 4, 1, f);
  std::vector<T> v(n);
  for (auto& t : v) {
    uint32_t l; fread(&l, 4, 1, f); t.name.resize(l); fread(&t.name[0], 1, l, f);
    fread(&t.dt, 1, 1, f); uint32_t nd; fread(&nd, 4, 1, f); t.shape.resize(nd);
    size_t cnt = 1; for (auto& s : t.shape) { fread(&s, 4, 1, f); cnt *= s; }
    static const int w[4] = {1, 2, 4, 4};
    t.data.resize(cnt * w[t.dt]); fread(t.data.data(), 1, t.data.size(), f);
    t.cn = t.name;
    if (t.name.rfind("blocks.", 0) == 0) {
      size_t j = 7; while (j < t.name.size() && isdigit(t.name[j])) j++;
      t.blk = atoi(t.name.substr(7, j - 7).c_str()); t.cn = "blocks.#" + t.name.substr(j);
    }
  }
  fclose(f); return v;
}

// ---- (a) the shipped model -------------------------------------------------
static const int W_NB = 24, W_M0 = 190054, W_AROW = 64, W_ACOL = 64, LIM = 4095;
static int width_bucket(int64_t Tt, int64_t N, int64_t rs, int64_t j, int64_t csj, int64_t n) {
  int64_t M = (Tt * 65536 + 64 * (int64_t)W_M0) / (N + 64); if (M < 1) M = 1;
  int64_t r = (rs * 65536 + W_AROW * M) / (j + W_AROW);
  int64_t c = (csj * 65536 + W_ACOL * M) / (n + W_ACOL);
  int64_t b = (8 * r * c) / (M * 65536) - 8;
  return b < 0 ? 0 : (b > W_NB - 1 ? W_NB - 1 : (int)b);
}
struct CTree { int n0[16], n1[16]; CTree() { for (int i = 0; i < 16; i++) n0[i] = n1[i] = 1; } };

// ---- (b) candidate ---------------------------------------------------------
static inline double st(double p) { return std::log(p / (1 - p)); }
static inline double sq(double x) { return 1 / (1 + std::exp(-x)); }
struct Cnt { float p = 0.5f; uint16_t n = 0; };
struct Opt { int lim = 255; double lr = 0.002; int apm = 1; int mask = 0xFFFF; int wsel = 1; };

int main(int argc, char** argv) {
  auto ts = load(argv[1]);
  Opt o;
  for (int i = 2; i < argc; i++) {
    if (!strncmp(argv[i], "lim=", 4)) o.lim = atoi(argv[i] + 4);
    if (!strncmp(argv[i], "lr=", 3)) o.lr = atof(argv[i] + 3);
    if (!strncmp(argv[i], "apm=", 4)) o.apm = atoi(argv[i] + 4);
    if (!strncmp(argv[i], "mask=", 5)) o.mask = strtol(argv[i] + 5, 0, 0);
    if (!strncmp(argv[i], "wsel=", 5)) o.wsel = atoi(argv[i] + 5);
  }
  std::map<std::string, int> kinds;
  std::map<std::string, const T*> byname;
  for (auto& t : ts) byname[t.name] = &t;
  const int NI = 12;                       // inputs
  std::vector<std::vector<Cnt>> tab(NI);
  const int TS = 1 << 22;
  for (auto& x : tab) x.assign(TS, Cnt());
  std::vector<double> W((size_t)16 * 64 * (NI + 1), 0.3);
  std::vector<Cnt> apm1(16 * 33 * 32), apm2(16 * 33 * 64);
  CTree trees[W_NB];
  double base_bits = 0, cm_bits = 0; size_t nval = 0, zrows = 0;
  std::map<std::string, std::pair<double, double>> per;
  std::map<std::string, size_t> pern;
  for (auto& t : ts) {
    if (t.dt != 0) continue;
    int kind = kinds.emplace(t.cn, (int)kinds.size()).first->second;
    size_t rows = t.shape.size() > 1 ? t.shape[0] : 1, cols = t.data.size() / rows;
    const int8_t* q = (const int8_t*)t.data.data();
    // row scales (bf16) of this tensor, if the file holds them: a context of the candidate
    std::vector<int> sc(rows, 0);
    { std::string sn = t.name.substr(0, t.name.size() - 1) + "scale";
      auto it = byname.find(sn);
      if (it != byname.end() && it->second->data.size() == rows * 2) {
        const uint16_t* s = (const uint16_t*)it->second->data.data();
        for (size_t r = 0; r < rows; r++) sc[r] = (s[r] >> 5) & 0x3FF;   // exponent + 2 mantissa bits
      } }
    std::vector<int64_t> cs(cols, 0); std::vector<int> csq(cols, 0);
    int64_t n = 0, Tt = 0, N = 0;
    double b0 = base_bits, c0 = cm_bits;
    for (size_t r = 0; r < rows; r++) {
      const int8_t* row = q + r * cols;
      bool zero = true; for (size_t j = 0; j < cols; j++) if (row[j]) { zero = false; break; }
      if (zero) { zrows++; continue; }
      int64_t rs = 0; int rnz = 0;
      for (size_t j = 0; j < cols; j++) {
        int v = row[j] + 7, a = abs(row[j]);
        int b = width_bucket(Tt, N, rs, j, cs[j], n);
        // finer separate estimates
        double M = (Tt + 64 * 2.9) / (N + 64.0);
        double re = (rs + 16 * M) / (j + 16.0) / M, ce = (cs[j] + 16 * M) / (n + 16.0) / M;
        int rb = (int)std::min(47.0, std::max(0.0, std::log2(re) * 12 + 24));
        int cb = (int)std::min(47.0, std::max(0.0, std::log2(ce) * 12 + 24));
        int left = j ? row[j - 1] + 7 : 15, left2 = j > 1 ? row[j - 2] + 7 : 15;
        int up = r ? row[(long)j - (long)cols] + 7 : 15;   // row above in file order (may be a zero row)
        int Mb = (int)std::min(31.0, M * 6);
        // contexts (hashed into the tables together with the node)
        uint32_t cx[NI] = {
          (uint32_t)b, (uint32_t)(rb * 48 + cb), (uint32_t)(kind * 32 + (t.blk < 0 ? 31 : t.blk)) * 24 + b,
          (uint32_t)left * 16 + up, (uint32_t)(left * 16 + left2) * 24 + b, (uint32_t)up * 24 + b,
          (uint32_t)kind * 64 + Mb, (uint32_t)rb, (uint32_t)cb,
          (uint32_t)sc[r] * 24 + b, (uint32_t)(j * 1024 / cols) * 64 + kind, (uint32_t)(kind * 48 + rb) * 48 + cb };
        int node = 1;
        for (int k = 3; k >= 0; k--) {
          int bit = (v >> k) & 1;
          // (a)
          { CTree& tr = trees[b]; int p = 2048 * tr.n0[node] / (tr.n0[node] + tr.n1[node]);
            p = p < 1 ? 1 : (p > 2047 ? 2047 : p);
            base_bits -= std::log2((bit ? 2048 - p : p) / 2048.0);
            (bit ? tr.n1 : tr.n0)[node]++;
            if (tr.n0[node] + tr.n1[node] > LIM) { tr.n0[node] = std::max(1, tr.n0[node] >> 1); tr.n1[node] = std::max(1, tr.n1[node] >> 1); } }
          // (b)
          Cnt* c[NI]; double x[NI + 1]; double dot = 0;
          int ws = o.wsel == 0 ? 0 : (o.wsel == 1 ? std::min(63, b * 2 + (kind % 2)) : std::min(63, rb));
          double* w = &W[((size_t)node * 64 + ws) * (NI + 1)];
          for (int i = 0; i < NI; i++) {
            uint32_t h = (cx[i] * 16 + node) * 2654435761u + i * 0x9E3779B9u;
            c[i] = &tab[i][(cx[i] * 16 + node) % TS]; (void)h;
            double p = std::min(0.9999, std::max(0.0001, (double)c[i]->p));
            x[i] = (o.mask >> i) & 1 ? st(p) : 0; dot += w[i] * x[i];
          }
          x[NI] = 0.3; dot += w[NI] * x[NI];
          double pm = sq(dot); pm = std::min(0.99995, std::max(0.00005, pm));
          double pf = pm;
          Cnt *a1 = 0, *a2 = 0; int i1 = 0, i2 = 0; double f1 = 0, f2 = 0;
          if (o.apm) {
            double s = std::min(7.999, std::max(-7.999, st(pm))); double pos = (s + 8) * 2; i1 = (int)pos; f1 = pos - i1;
            a1 = &apm1[(node * 33 + i1) * 32 + std::min(31, b)]; Cnt* a1b = a1 + 32;
            if (a1->n == 0) { a1->p = sq((i1 / 2.0) - 8); a1->n = 1; } if (a1b->n == 0) { a1b->p = sq(((i1 + 1) / 2.0) - 8); a1b->n = 1; }
            double p1 = a1->p * (1 - f1) + a1b->p * f1;
            pf = 0.5 * pm + 0.5 * p1; pf = std::min(0.99995, std::max(0.00005, pf));
          }
          cm_bits -= std::log2(bit ? 1 - pf : pf);
          // updates (p = probability of bit 0)
          double err = (bit ? 0.0 : 1.0) - pm;
          for (int i = 0; i <= NI; i++) w[i] += o.lr * err * x[i];
          for (int i = 0; i < NI; i++) {
            Cnt* cc = c[i]; if (cc->n < o.lim) cc->n++;
            cc->p += ((bit ? 0.0f : 1.0f) - cc->p) / (cc->n + 0.5f);
          }
          if (o.apm) { Cnt* a1b = a1 + 32; a1->p += ((bit ? 0 : 1) - a1->p) * (1 - f1) * 0.02; a1b->p += ((bit ? 0 : 1) - a1b->p) * f1 * 0.02; }
          (void)a2; (void)i2; (void)f2;
          node = node * 2 + bit;
        }
        rs += a; cs[j] += a; Tt += a; N++; nval++; rnz += a != 0;
      }
      n++;
    }
    per[t.cn].first += base_bits - b0; per[t.cn].second += cm_bits - c0; pern[t.cn] += rows * cols;
  }
  for (auto& kv : per)
    printf("%-58s n %8zu  v5 %9.0f B (%.3f b/w)  cm %9.0f B (%.3f b/w)  diff %+8.0f B\n", kv.first.c_str(), pern[kv.first],
           kv.second.first / 8, kv.second.first / pern[kv.first], kv.second.second / 8, kv.second.second / pern[kv.first],
           (kv.second.second - kv.second.first) / 8);
  printf("TOTAL int4 values %zu (zero rows %zu): v5 model %.0f B, candidate %.0f B, diff %+.0f B (%.2f%%)\n", nval, zrows,
         base_bits / 8, cm_bits / 8, (cm_bits - base_bits) / 8, 100 * (cm_bits - base_bits) / base_bits);
}
