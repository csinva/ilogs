// Report 02: C++ decoder of the timestamp side column (ts_transform.py, mode del), as it would sit in the record's
// decompressor (phda9_preprocess.h decode_txt_wit): restore_header() puts the timestamp line back after id>REV of every
// record with REV >= R0 that has none. Standalone check: ./ts_column hdr_edited side.bin hdr_restored
// Build: g++ -Os -std=c++17 ts_column.cpp -o ts_column      (decoder only: the encoder lives in the compressor)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
typedef uint32_t U32; typedef int64_t I64;
static const U32 R0 = 17000000;
struct TsDec {
  const unsigned char *d; size_t n, i = 0; U32 x1 = 0, x2 = 0xffffffff, x = 0;
  uint16_t p[3 * 34 * 34]; unsigned char c[3 * 34 * 34];
  TsDec(const unsigned char *d_, size_t n_) : d(d_), n(n_) {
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
  I64 res(int w) {
    int e = 0;
    while (e < 33 && bit(w * 34 + e)) e++;
    if (!e) return 0;
    int neg = bit(34 * 34 + (e < 15 ? e : 15)), pre = 1; I64 a = 1;
    for (int k = e - 2; k >= 0; k--) {
      int b;
      if (e - 2 - k < 2) { b = bit(2 * 34 * 34 + e * 8 + pre); pre = pre * 2 + b; } else b = bit(-1);
      a = a * 2 + b;
    }
    return neg ? -a : a;
  }
};
static int ydays(int y) { return (2001 + y) % 4 == 0 ? 366 : 365; }
static void ts_line(I64 t, char *o) {
  static const int md[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
  int days = t / 86400, s = t % 86400, y = 0, mo = 0;
  while (days >= ydays(y)) days -= ydays(y), y++;
  for (;; mo++) { int n = md[mo] + (mo == 1 && ydays(y) == 366); if (days < n) break; days -= n; }
  sprintf(o, "timestamp>%02d%d:%d\n", y, mo * 31 + days, s);
}
struct Slot { U32 rev; int idx; size_t pos; };
// in: edited header block; out: restored header block
std::string restore_header(const std::string &in, const unsigned char *side, size_t side_n) {
  std::vector<Slot> sl; std::vector<size_t> ls;  // line starts
  for (size_t p = 0; p < in.size(); p = in.find('\n', p) + 1) ls.push_back(p);
  int st = 0; U32 rev = 0;
  for (size_t k = 0; k < ls.size(); k++) {
    const char *l = in.c_str() + ls[k];
    if (st == 2) { st = 0; if (rev >= R0 && memcmp(l, "timestamp>", 10)) sl.push_back({rev, (int)sl.size(), ls[k]}); }
    if (l[0] == '>') st = 1;
    else if (st == 1 && !memcmp(l, "id>", 3)) rev = atoi(l + 3), st = 2;
  }
  std::vector<Slot> so = sl;
  std::sort(so.begin(), so.end(), [](const Slot &a, const Slot &b) { return a.rev != b.rev ? a.rev < b.rev : a.idx < b.idx; });
  int n = so.size(); std::vector<I64> T(n); TsDec D(side, side_n);
  for (int i = 0; i < n; i += n > 1 ? n - 1 : 1) { I64 v = 0; for (int k = 0; k < 32; k++) v = v * 2 + D.bit(-1); T[i] = v; }
  std::vector<std::pair<int, int>> stk; stk.push_back({0, n - 1});
  while (!stk.empty()) {
    int lo = stk.back().first, hi = stk.back().second; stk.pop_back();
    if (hi - lo < 2) continue;
    int mid = (lo + hi) >> 1; I64 dr = (I64)so[hi].rev - so[lo].rev, dt = T[hi] - T[lo], q = 0;
    if (dr) { I64 num = dt * ((I64)so[mid].rev - so[lo].rev); q = num / dr; if (num % dr && num < 0) q--; }  // floor
    int w = 25; if (dt >= 0) { w = 0; while (w < 24 && (dt >> w)) w++; }
    T[mid] = T[lo] + q + D.res(w);
    stk.push_back({mid, hi}); stk.push_back({lo, mid});
  }
  std::vector<I64> byidx(n); for (int i = 0; i < n; i++) byidx[so[i].idx] = T[i];
  std::string out; size_t prev = 0; char buf[40];
  for (int i = 0; i < n; i++) { out.append(in, prev, sl[i].pos - prev); ts_line(byidx[i], buf); out += buf; prev = sl[i].pos; }
  out.append(in, prev, std::string::npos);
  return out;
}
static std::string slurp(const char *f) { FILE *p = fopen(f, "rb"); std::string s; char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, p))) s.append(b, n); fclose(p); return s; }
int main(int argc, char **argv) {
  std::string in = slurp(argv[1]), side = slurp(argv[2]);
  std::string out = restore_header(in, (const unsigned char *)side.data(), side.size());
  FILE *o = fopen(argv[3], "wb"); fwrite(out.data(), 1, out.size(), o); fclose(o);
  return 0;
}
