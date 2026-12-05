// dump_probs: stream the first N tokens of a cpp_infer test set (testdata.h format: real enwik9 article tokens and
// PPMd priors) through the optimized TransformerOpt that cmix links, and write for every step the 205 fp32
// probabilities followed by the 205 fp32 post-softcap logits, raw bytes, to <out>. Used to byte-compare two weight files.
// usage: dump_probs <weights file> <test data dir> <max tokens> <out file>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../testdata.h"
#include "model_opt.h"

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s <weights> <data dir> <max tokens> <out>\n", argv[0]);
    return 2;
  }
  long max_tokens = std::atol(argv[3]);
  fx2::TestData td;
  td.load(argv[2], /*with_ref_probs=*/false);
  fx2::opt::TransformerOpt model(argv[1]);
  FILE* f = std::fopen(argv[4], "wb");
  if (!f) return 1;
  std::vector<float> probs(205);
  long count = 0;
  double loss = 0;
  for (int a = 0; a < td.n_articles && count < max_tokens; a++) {
    long g0 = td.bounds[a], len = td.bounds[a + 1] - g0;
    if (len < 2) continue;
    model.begin_article(td.rope_offsets[a]);
    for (long t = 0; t < len - 1 && count < max_tokens; t++, count++) {
      model.step(td.tokens[g0 + t], td.prior_row(g0 + t), probs.data());
      std::fwrite(probs.data(), 4, 205, f);
      std::fwrite(model.last_logits(), 4, 205, f);
      loss -= std::log(double(probs[td.tokens[g0 + t + 1]]));
    }
  }
  std::fclose(f);
  std::printf("%s: %ld tokens, mean loss %.10f nats/token\n", argv[1], count, loss / double(count));
  return 0;
}
