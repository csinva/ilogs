// Feed dumped training rows through neif2's C++ transformer engine (fx2::opt::TransformerOpt, int8 KV, the
// engine the coder runs) and write the probability rows, for comparison with the GPU scorer (nt/score.py).
// usage: tf1_harness <container> <in.bin> <out.f32>
//   in.bin : int32 n_docs; per doc: int32 L; L x int32[5] (tok, prev1, prev2, match_byte, match_class); L x 208 uint16 priors
//   out.f32: per doc, L x 208 float32 (the distribution over the next token after each row)
#include "tf1/opt/model_opt.h"
#include <cstdio>
#include <cstdint>
#include <vector>
#include <chrono>
int main(int argc, char** argv) {
  if (argc != 4) { fprintf(stderr, "usage: tf1_harness <container> <in.bin> <out.f32>\n"); return 2; }
  fx2::opt::TransformerOpt m(argv[1], fx2::opt::AttnKind::KVI8);
  FILE* f = fopen(argv[2], "rb"); FILE* o = fopen(argv[3], "wb");
  if (!f || !o) { fprintf(stderr, "cannot open files\n"); return 1; }
  int32_t nd = 0; if (fread(&nd, 4, 1, f) != 1) return 1;
  float probs[208];
  long total = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int d = 0; d < nd; d++) {
    int32_t L = 0; if (fread(&L, 4, 1, f) != 1) return 1;
    std::vector<int32_t> rows(size_t(L) * 5); std::vector<uint16_t> pri(size_t(L) * 208);
    if (fread(rows.data(), 4, rows.size(), f) != rows.size()) return 1;
    if (fread(pri.data(), 2, pri.size(), f) != pri.size()) return 1;
    m.begin_article(0);
    for (int i = 0; i < L; i++) {
      fx2::PaketChannels ch; ch.prev1 = rows[i*5+1]; ch.prev2 = rows[i*5+2]; ch.match_byte = rows[i*5+3]; ch.match_class = rows[i*5+4];
      m.step((uint8_t)rows[i*5], pri.data() + size_t(i) * 208, probs, ch);
      fwrite(probs, 4, 208, o);
    }
    total += L;
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "harness: %d docs, %ld rows, %.1f s, %.0f rows/s, paket_head %d\n", nd, total, s, total / s, (int)m.paket_head());
  fclose(o); fclose(f);
  return 0;
}
