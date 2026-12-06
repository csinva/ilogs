// tfprobs_par (track B, eval only, never part of the submission): the transformer's output distributions for a whole
// token stream, computed with the C++ TransformerOpt that cmix links, on many cores (worker processes), bit-identical to what a sequential
// `cmix --transformer W --save-transformer-probs OUT` writes.
// Why it is exact: Predictor::TransformerByteUpdate (src/predictor.cpp) feeds the transformer one piece at a time
// (pieces end at the 15-token article separator or after 2^17 tokens), calls begin_article() at each piece's first
// token, and passes only the float16-rounded PPMd prior and the token. Pieces are therefore independent, and the PPMd
// priors depend only on the data (saved once with `cmix --ppmd-only --save-ppmd-bytes T --save-ppmd-probs P`).
// Row k of OUT: float16(transformer output after token k), or the PPMd row k if token k is the last of its piece.
// The kernels must be compiled with the makefile's CPPFLAGS_TRANSFORMER (see Makefile), so the floating-point code is
// the same machine code as in cmix.
// usage: tfprobs_par WEIGHTS TOKENS.uint8 PPMD_PROBS.f16 OUT.f16 THREADS [FIRST_TOKENS]
#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "model_opt.h"

namespace {
const int V = 205;
const unsigned char kSep[15] = {0x08, 0x08, 0x25, 0xac, 0x65, 0x27, 0x05, 0x08, 0x08, 0x08, 0x08, 0x25, 0xac, 0x68, 0x27};
const long kMaxPiece = 1L << 17;

const void* map_file(const char* path, size_t* size) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror(path); exit(1); }
  struct stat st; fstat(fd, &st); *size = st.st_size;
  void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  close(fd);
  return p;
}
// predictor.cpp FloatsToHalves: F16C round-to-nearest-even in the vector part and the same rounding in its scalar tail
void floats_to_halves(const float* src, uint16_t* dst, int n) {
  int i = 0;
  for (; i + 8 <= n; i += 8)
    _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  for (; i < n; ++i) dst[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: %s WEIGHTS TOKENS.uint8 PPMD_PROBS.f16 OUT.f16 THREADS [FIRST_TOKENS]\n", argv[0]); return 2; }
  size_t ntok, psize;
  const uint8_t* tok = (const uint8_t*)map_file(argv[2], &ntok);
  const uint16_t* prior = (const uint16_t*)map_file(argv[3], &psize);
  if (argc > 6) ntok = std::min<size_t>(ntok, atol(argv[6]));
  if (psize < ntok * V * 2) { fprintf(stderr, "prior file too short\n"); return 1; }
  int nthreads = atoi(argv[5]);
  // pieces, exactly as TransformerByteUpdate cuts them
  std::vector<long> start;  // first token of each piece; piece i = [start[i], start[i+1]), its last token is not fed
  unsigned char win[15]; memset(win, 0xFF, 15);
  long in_piece = 0;
  for (size_t k = 0; k < ntok; k++) {
    if (in_piece == 0) start.push_back(k);
    memmove(win, win + 1, 14); win[14] = tok[k]; ++in_piece;
    if (memcmp(win, kSep, 15) == 0 || in_piece >= kMaxPiece) in_piece = 0;
  }
  const bool open_tail = in_piece != 0;  // the stream ends inside a piece: its last token IS fed (no separator seen)
  start.push_back(ntok);
  const long npieces = (long)start.size() - 1;
  int fd = open(argv[4], O_RDWR | O_CREAT, 0664);
  if (fd < 0 || ftruncate(fd, ntok * V * 2) != 0) { perror(argv[4]); return 1; }
  // Worker PROCESSES, not threads: the attention kernel keeps its score buffers in globals (attn.cpp g_sc / g_eb).
  // The model is loaded once before fork(), so the weight arenas are shared read-only pages (one copy in the shared
  // L3); each worker's KV rings and KDA states become private on first write.
  struct Shared { std::atomic<long> next, done_tokens; };
  Shared* sh = (Shared*)mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  new (sh) Shared();
  fx2::opt::TransformerOpt model(argv[1], fx2::opt::AttnKind::KVI8);  // as predictor.cpp constructs it
  auto work = [&]() {
    std::vector<float> probs(V);
    const long kBuf = 4096;
    std::vector<uint16_t> buf(kBuf * V);
    for (;;) {
      long i = sh->next.fetch_add(1);  // pieces in stream order, one at a time
      if (i >= npieces) break;
      const long a = start[i], b = start[i + 1];
      const bool feed_last = open_tail && i == npieces - 1;
      long nb = 0, row0 = a;
      for (long k = a; k < b; k++) {
        uint16_t* out = buf.data() + nb * V;
        if (k == b - 1 && !feed_last) {
          memcpy(out, prior + k * V, V * 2);
        } else {
          if (k == a) model.begin_article();
          model.step(tok[k], prior + k * V, probs.data());
          floats_to_halves(probs.data(), out, V);
        }
        if (++nb == kBuf || k == b - 1) {
          if (pwrite(fd, buf.data(), nb * V * 2, row0 * V * 2) != nb * V * 2) { perror("pwrite"); _exit(1); }
          row0 += nb; nb = 0;
        }
      }
      sh->done_tokens += b - a;
    }
  };
  std::vector<pid_t> pids;
  for (int t = 0; t < nthreads; t++) {
    pid_t p = fork();
    if (p == 0) { work(); _exit(0); }
    pids.push_back(p);
  }
  int bad = 0;
  for (long s = 0;; s += 30) {
    int st, live = 0;
    for (auto& p : pids) if (p > 0) { if (waitpid(p, &st, WNOHANG) == p) { bad |= !(WIFEXITED(st) && WEXITSTATUS(st) == 0); p = -1; } else live++; }
    if (!live) break;
    if (s % 600 == 0) { fprintf(stderr, "%ld s: %ld / %zu tokens\n", s, sh->done_tokens.load(), ntok); fflush(stderr); }
    for (int k = 0; k < 30 && live; k++) { usleep(100000); if (sh->done_tokens.load() >= (long)ntok) break; }
  }
  if (bad || sh->done_tokens.load() != (long)ntok) { fprintf(stderr, "a worker failed\n"); return 1; }
  close(fd);
  printf("%zu tokens, %ld pieces, %d processes\n", ntok, npieces, nthreads);
  return 0;
}
