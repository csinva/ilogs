// C++ decoder of the article-order column written by order_coder.py (the encoder stays in python: the column is built
// once, at build time). As it would sit in the compressor's self-extraction instead of "./cmix -d .new_article_order.comp".
// Standalone check: ./order_decode order.bin present.txt out.txt ; cmp out.txt new_article_order
// The coder (bit()) is the one of scripts/fail/ts_column.cpp, so the two transforms can share it in the binary.
// Build: g++ -Os -std=c++17 order_decode.cpp -o order_decode
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
typedef uint32_t U32;
struct Dec {
  const unsigned char *d; size_t n, i = 0; U32 x1 = 0, x2 = 0xffffffff, x = 0;
  uint16_t p[20 * 20 * 13 + 40]; unsigned char c[20 * 20 * 13 + 40];
  Dec(const unsigned char *d_, size_t n_) : d(d_), n(n_) {
    for (auto &q : p) q = 32768; memset(c, 0, sizeof c);
    for (int k = 0; k < 4; k++) x = x << 8 | byte();
  }
  U32 byte() { return i < n ? d[i++] : (i++, 0); }
  int bit(int cx) {
    int pr = 2048;
    if (cx >= 0) { pr = p[cx] >> 4; if (pr < 1) pr = 1; if (pr > 4095) pr = 4095; }
    U32 xm = x1 + ((x2 - x1) >> 12) * pr; int b = x <= xm;
    if (b) x2 = xm; else x1 = xm + 1;
    if (cx >= 0) {
      int t = (b ? 65535 : 0) - p[cx], a = abs(t) * 2 / (2 * c[cx] + 3);
      p[cx] += t > 0 ? a : -a; if (c[cx] < 255) c[cx]++;
    }
    while (((x1 ^ x2) & 0xff000000) == 0) { x1 <<= 8; x2 = x2 << 8 | 255; x = x << 8 | byte(); }
    return b;
  }
};
// present: sorted article indices that occur (all of 0..M-1 except a few); out: the order
std::vector<int> decode_order(const unsigned char *buf, size_t len, const std::vector<int> &present) {
  int n = present.size(), M = present.back() + 1, lg = 0; while ((1 << (lg + 1)) <= M) lg++;
  std::vector<int> t(M + 1, 0), out;
  auto add = [&](int i, int v) { for (i++; i <= M; i += i & -i) t[i] += v; };
  auto below = [&](int i) { int r = 0; for (; i > 0; i -= i & -i) r += t[i]; return r; };
  auto kth = [&](int k) { int pos = 0; for (int b = lg; b >= 0; b--) { int q = pos + (1 << b); if (q <= M && t[q] <= k) pos = q, k -= t[q]; } return pos; };
  for (int x : present) add(x, 1);
  Dec D(buf, len); int prev = -1, c1 = 0, c2 = 0;
  for (int left = n; left; left--) {
    int g = 0;
    if (prev >= 0) {
      int e = 0;
      while (D.bit((c1 * 20 + c2) * 13 + (e < 12 ? e : 12))) e++;
      if (e) { g = 1; if (e >= 2) { g = 2 + D.bit(20 * 20 * 13 + e); for (int k = e - 2; k > 0; k--) g = g * 2 + D.bit(-1); } }
      c2 = c1; c1 = e;
    }
    int x;
    if (g) x = kth(below(prev) - g);
    else { int v = 0, nb = 0; while ((1u << nb) < (unsigned)left) nb++; for (int k = 0; k < nb; k++) v = v * 2 + D.bit(-1); x = kth(v); }
    out.push_back(x); add(x, -1); prev = x;
  }
  return out;
}
int main(int argc, char **argv) {
  FILE *f = fopen(argv[1], "rb"); std::vector<unsigned char> b(1 << 20); size_t n = fread(b.data(), 1, b.size(), f); fclose(f);
  std::vector<int> present; f = fopen(argv[2], "r"); int v; while (fscanf(f, "%d", &v) == 1) present.push_back(v); fclose(f);
  std::vector<int> o = decode_order(b.data(), n, present);
  f = fopen(argv[3], "w"); for (int x : o) fprintf(f, "%d\n", x); fclose(f);
}
