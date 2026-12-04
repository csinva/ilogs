/* Shape-invariant CPU kernels (AVX-512, OpenMP).
 *
 * Every output element is computed by one thread with a fixed sequence of IEEE operations that depends only on the
 * element's own inputs (never on M, N, the sequence length or the thread count). So row i of an N-row call equals the
 * same row computed alone, bitwise. Transcendentals (exp) use our own lane-wise polynomial, identical in every lane.
 * Build: see logpile/invariant/build.py (gcc -O3 -mavx512f -mfma -fopenmp -ffp-contract=off).
 */
#include <immintrin.h>
#include <omp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NR 48 /* panel width: 3 zmm */

/* ---------------------------------------------------------------- exp (lane-wise, ~1 ulp) */
static inline __m512 exp512(__m512 x) {
    const __m512 hi = _mm512_set1_ps(88.3762626647949f), lo = _mm512_set1_ps(-103.972084045410f);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500E-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073E-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894E-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459E-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201E-1f));
    __m512 r2 = _mm512_mul_ps(r, r);
    p = _mm512_fmadd_ps(p, r2, _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}
static inline __m512 silu512(__m512 x) { /* x / (1 + exp(-x)) */
    __m512 e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), x));
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}
static inline __mmask16 tailmask(int n) { return n >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << n) - 1u); }

static inline __m512 log512(__m512 x) { /* natural log for x > 0 (Cephes logf), lane-wise */
    __m512 e = _mm512_getexp_ps(x);                                    /* floor(log2 x) */
    __m512 m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src); /* [1, 2) */
    __mmask16 big = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.41421356237f), _CMP_GT_OQ);
    m = _mm512_mask_mul_ps(m, big, m, _mm512_set1_ps(0.5f));
    e = _mm512_mask_add_ps(e, big, e, _mm512_set1_ps(1.0f));
    __m512 f = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 p = _mm512_set1_ps(7.0376836292E-2f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.1514610310E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.1676998740E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.2420140846E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.4249322787E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-1.6668057665E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.0000714765E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(-2.4999993993E-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(3.3333331174E-1f));
    __m512 f2 = _mm512_mul_ps(f, f);
    p = _mm512_mul_ps(_mm512_mul_ps(p, f), f2);
    p = _mm512_fmadd_ps(e, _mm512_set1_ps(-2.12194440e-4f), p);
    p = _mm512_fnmadd_ps(f2, _mm512_set1_ps(0.5f), p);
    __m512 r = _mm512_add_ps(f, p);
    return _mm512_fmadd_ps(e, _mm512_set1_ps(0.693359375f), r);
}
static inline __m512 sigmoid512(__m512 x) {
    __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
static inline __m512 softplus512(__m512 x) { /* torch: x > 20 -> x, else log1p(exp(x)); here max(x,0)+log1p(exp(-|x|)) */
    __m512 ax = _mm512_abs_ps(x), one = _mm512_set1_ps(1.0f);
    __m512 y = exp512(_mm512_sub_ps(_mm512_setzero_ps(), ax));
    __m512 u = _mm512_add_ps(one, y);
    __m512 l = _mm512_div_ps(_mm512_mul_ps(log512(u), y), _mm512_sub_ps(u, one)); /* log1p(y), Goldberg */
    l = _mm512_mask_mov_ps(l, _mm512_cmp_ps_mask(u, one, _CMP_EQ_OQ), y);
    __m512 r = _mm512_add_ps(_mm512_max_ps(x, _mm512_setzero_ps()), l);
    return _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(x, _mm512_set1_ps(20.0f), _CMP_GT_OQ), x);
}
static inline __m512 gelu_tanh512(__m512 x) { /* 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) */
    __m512 one = _mm512_set1_ps(1.0f), x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
    __m512 u = _mm512_mul_ps(_mm512_set1_ps(0.7978845608028654f), _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), x3, x));
    /* 1 + tanh(u) = 2 / (1 + exp(-2u)) */
    __m512 t = _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(one, exp512(_mm512_mul_ps(_mm512_set1_ps(-2.0f), u))));
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), t);
}
static inline __m512 act512(int kind, __m512 x) {
    switch (kind) {
    case 0: return silu512(x);
    case 1: return sigmoid512(x);
    case 2: return gelu_tanh512(x);
    case 3: return softplus512(x);
    default: return exp512(x);
    }
}

/* Elementwise activation on n floats: 0 silu, 1 sigmoid, 2 gelu (tanh form), 3 softplus, 4 exp. Lane-wise, so the
 * value of an element never depends on n or its position. */
void inv_act(const float *x, float *y, long n, int kind) {
#pragma omp parallel for schedule(static) if (n > 65536)
    for (long i = 0; i < n; i += 16) {
        __mmask16 m = tailmask((int)(n - i < 16 ? n - i : 16));
        _mm512_mask_storeu_ps(y + i, m, act512(kind, _mm512_maskz_loadu_ps(m, x + i)));
    }
}

/* Row norms over D (rows of stride D): RMSNorm y = (x * 1/sqrt(mean(x^2) + eps)) * w' with w' = w or 1 + w
 * (add_one), times silu(gate) if gate; LayerNorm (ln=1): y = ((x - mean) * 1/sqrt(var + eps)) * w + b.
 * Sums use 16 lanes over d in order, then a fixed horizontal reduction. w/b may be NULL (1 / 0). */
static inline float rowsum(const float *x, long D, float sub, int sq) {
    __m512 acc = _mm512_setzero_ps(), vs = _mm512_set1_ps(sub);
    for (long i = 0; i < D; i += 16) {
        __mmask16 m = tailmask((int)(D - i < 16 ? D - i : 16));
        __m512 a = _mm512_maskz_sub_ps(m, _mm512_maskz_loadu_ps(m, x + i), vs);
        acc = sq ? _mm512_fmadd_ps(a, a, acc) : _mm512_add_ps(acc, a);
    }
    return _mm512_reduce_add_ps(acc);
}
void inv_norm(const float *x, long M, long D, const float *w, const float *b, float eps, int add_one, int ln,
              const float *gate, float *y) {
#pragma omp parallel for schedule(static) if (M * D > 65536)
    for (long r = 0; r < M; r++) {
        const float *xr = x + r * D;
        float mean = ln ? rowsum(xr, D, 0.0f, 0) / (float)D : 0.0f;
        float var = rowsum(xr, D, mean, 1) / (float)D;
        __m512 vr = _mm512_set1_ps(1.0f / sqrtf(var + eps)), vm = _mm512_set1_ps(mean), one = _mm512_set1_ps(1.0f);
        for (long i = 0; i < D; i += 16) {
            __mmask16 m = tailmask((int)(D - i < 16 ? D - i : 16));
            __m512 a = _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, xr + i), vm), vr);
            if (w) {
                __m512 wv = _mm512_maskz_loadu_ps(m, w + i);
                if (add_one) wv = _mm512_add_ps(one, wv);
                a = _mm512_mul_ps(a, wv);
            }
            if (b) a = _mm512_add_ps(a, _mm512_maskz_loadu_ps(m, b + i));
            if (gate) a = _mm512_mul_ps(a, silu512(_mm512_maskz_loadu_ps(m, gate + r * D + i)));
            _mm512_mask_storeu_ps(y + r * D + i, m, a);
        }
    }
}

/* ---------------------------------------------------------------- GEMM: C[M,N] = A[M,K] @ W^T (+ bias)
 * W is pre-packed into panels P[ceil(N/48)][K][48] (zero padded). Each C element is defined as
 *   blk_b = fma chain over k in [b*KB, (b+1)*KB) starting from 0,   tot = ((blk_0 + blk_1) + blk_2) + ...,
 *   C = tot (+ bias[n])
 * for every M and thread count. The micro-kernel row count and the work split (rows, panels, 16-column strips,
 * K blocks) only change which thread does an element and how many rows share a weight load. */
#define KB 256

void inv_pack(const float *W, long N, long K, int nk, float *P) {
    long np = (N + NR - 1) / NR;
#pragma omp parallel for schedule(static)
    for (long p = 0; p < np; p++)
        for (long k = 0; k < K; k++)
            for (int j = 0; j < NR; j++) {
                long n = p * NR + j;
                P[(p * K + k) * NR + j] = n < N ? (nk ? W[n * K + k] : W[k * N + n]) : 0.0f;
            }
}

/* MR rows x 48 columns, all K blocks; block totals accumulate in C */
static inline __attribute__((always_inline)) void ukernel(const int MR, const float *A, long lda, const float *Pp,
                                                         long K, float *C, long ldc, long n0, long N) {
    for (long k0 = 0; k0 < K; k0 += KB) {
        long k1 = k0 + KB < K ? k0 + KB : K;
        __m512 acc[8][3];
        for (int r = 0; r < MR; r++)
            for (int v = 0; v < 3; v++) acc[r][v] = _mm512_setzero_ps();
        for (long k = k0; k < k1; k++) {
            const float *b = Pp + k * NR;
            __m512 b0 = _mm512_loadu_ps(b), b1 = _mm512_loadu_ps(b + 16), b2 = _mm512_loadu_ps(b + 32);
            for (int r = 0; r < MR; r++) {
                __m512 a = _mm512_set1_ps(A[r * lda + k]);
                acc[r][0] = _mm512_fmadd_ps(a, b0, acc[r][0]);
                acc[r][1] = _mm512_fmadd_ps(a, b1, acc[r][1]);
                acc[r][2] = _mm512_fmadd_ps(a, b2, acc[r][2]);
            }
        }
        for (int v = 0; v < 3; v++) {
            long c0 = n0 + v * 16;
            if (c0 >= N) break;
            __mmask16 m = tailmask((int)(N - c0 < 16 ? N - c0 : 16));
            for (int r = 0; r < MR; r++) {
                float *cp = C + r * ldc + c0;
                __m512 o = k0 == 0 ? acc[r][v] : _mm512_add_ps(_mm512_maskz_loadu_ps(m, cp), acc[r][v]);
                _mm512_mask_storeu_ps(cp, m, o);
            }
        }
    }
}

static void ublock(int mr, const float *A, long lda, const float *Pp, long K, float *C, long ldc, long n0, long N) {
    switch (mr) {
    case 8: ukernel(8, A, lda, Pp, K, C, ldc, n0, N); break;
    case 7: ukernel(7, A, lda, Pp, K, C, ldc, n0, N); break;
    case 6: ukernel(6, A, lda, Pp, K, C, ldc, n0, N); break;
    case 5: ukernel(5, A, lda, Pp, K, C, ldc, n0, N); break;
    case 4: ukernel(4, A, lda, Pp, K, C, ldc, n0, N); break;
    case 3: ukernel(3, A, lda, Pp, K, C, ldc, n0, N); break;
    case 2: ukernel(2, A, lda, Pp, K, C, ldc, n0, N); break;
    default: ukernel(1, A, lda, Pp, K, C, ldc, n0, N); break;
    }
}

static void add_bias(long M, long N, const float *bias, float *C, long ldc) {
#pragma omp parallel for schedule(static) if (M * N > 65536)
    for (long r = 0; r < M; r++)
        for (long c = 0; c < N; c += 16) {
            __mmask16 m = tailmask((int)(N - c < 16 ? N - c : 16));
            _mm512_mask_storeu_ps(C + r * ldc + c, m,
                                  _mm512_add_ps(_mm512_maskz_loadu_ps(m, C + r * ldc + c), _mm512_maskz_loadu_ps(m, bias + c)));
        }
}

void inv_gemm(const float *A, long M, long K, long lda, const float *P, long N, const float *bias, float *C,
              long ldc) {
    long np = (N + NR - 1) / NR, nkb = (K + KB - 1) / KB;
    if (M == 1) {
        /* decode: work units are (panel, K block): partial block sums, then the in-order combine */
        long Np = np * NR;
        static float *part = NULL; /* grow-only scratch (calls from several host threads at once are not supported) */
        static long cap = 0;
        if (nkb * Np > cap) {
            free(part);
            cap = nkb * Np;
            part = (float *)aligned_alloc(64, (sizeof(float) * cap + 63) / 64 * 64);
        }
#pragma omp parallel if (N * K > 65536)
        {
            /* panel pairs (two weight streams per unit) when there are enough units, else single panels */
            long w = (np + 1) / 2 * nkb >= 4L * omp_get_num_threads() ? 2 : 1, npp = (np + w - 1) / w;
#pragma omp for schedule(static)
            for (long u = 0; u < npp * nkb; u++) { /* pair-major: a thread streams consecutive memory */
                long pp0 = (u / nkb) * w, kb = u % nkb, k0 = kb * KB, k1 = k0 + KB < K ? k0 + KB : K;
                int two = w == 2 && pp0 + 1 < np;
                const float *b = P + pp0 * K * NR, *c = b + K * NR;
                __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, c0 = a0, c1 = a0, c2 = a0;
                if (two) {
                    for (long k = k0; k < k1; k++) {
                        __m512 a = _mm512_set1_ps(A[k]);
                        const float *bk = b + k * NR, *ck = c + k * NR;
                        a0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk), a0);
                        a1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk + 16), a1);
                        a2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk + 32), a2);
                        c0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(ck), c0);
                        c1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(ck + 16), c1);
                        c2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(ck + 32), c2);
                    }
                } else {
                    for (long k = k0; k < k1; k++) {
                        __m512 a = _mm512_set1_ps(A[k]);
                        const float *bk = b + k * NR;
                        a0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk), a0);
                        a1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk + 16), a1);
                        a2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(bk + 32), a2);
                    }
                }
                float *pp = part + kb * Np + pp0 * NR;
                _mm512_storeu_ps(pp, a0);
                _mm512_storeu_ps(pp + 16, a1);
                _mm512_storeu_ps(pp + 32, a2);
                if (two) {
                    _mm512_storeu_ps(pp + 48, c0);
                    _mm512_storeu_ps(pp + 64, c1);
                    _mm512_storeu_ps(pp + 80, c2);
                }
            }
#pragma omp for schedule(static)
            for (long c = 0; c < N; c += 16) {
                __mmask16 m = tailmask((int)(N - c < 16 ? N - c : 16));
                __m512 t = _mm512_loadu_ps(part + c);
                for (long kb = 1; kb < nkb; kb++) t = _mm512_add_ps(t, _mm512_loadu_ps(part + kb * Np + c));
                if (bias) t = _mm512_add_ps(t, _mm512_maskz_loadu_ps(m, bias + c));
                _mm512_mask_storeu_ps(C + c, m, t);
            }
        }
        return;
    }
    if (M <= 8) {
#pragma omp parallel for schedule(static)
        for (long p = 0; p < np; p++) ublock((int)M, A, lda, P + p * K * NR, K, C, ldc, p * NR, N);
    } else {
        const long MC = 96, NCP = 8; /* row chunk, panels per column group */
        long nmc = (M + MC - 1) / MC, ncg = (np + NCP - 1) / NCP;
#pragma omp parallel for collapse(2) schedule(dynamic)
        for (long mc = 0; mc < nmc; mc++)
            for (long cg = 0; cg < ncg; cg++) {
                long m_end = (mc + 1) * MC < M ? (mc + 1) * MC : M;
                long p_end = (cg + 1) * NCP < np ? (cg + 1) * NCP : np;
                for (long p = cg * NCP; p < p_end; p++)
                    for (long m = mc * MC; m < m_end; m += 8) {
                        int mr = (int)(m_end - m < 8 ? m_end - m : 8);
                        ublock(mr, A + m * lda, lda, P + p * K * NR, K, C + m * ldc, ldc, p * NR, N);
                    }
            }
    }
    if (bias) add_bias(M, N, bias, C, ldc);
}

/* ---------------------------------------------------------------- causal attention
 * q[H][Lq][d] (contiguous), k[Hkv][Lk][d], v[Hkv][Lk][dv] (row strides given), out[Lq][H][dv]. Query i sits at
 * absolute position Lk - Lq + i and attends keys 0..that position (or a window of `window` keys if window > 0).
 * Per (head, query): s_j = dot(q, k_j) * scale with a fixed 16-lane order, max, p_j = exp(s_j - max) summed in
 * 16-lane groups of j, out = sum_j p_j v_j sequentially over j, then out / sum. Depends only on that row's keys. */
static inline float dot16(const float *a, const float *b, int d) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < d; i += 16) {
        __mmask16 m = tailmask(d - i);
        acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), acc);
    }
    return _mm512_reduce_add_ps(acc);
}

/* 16 accumulators -> one vector of their horizontal sums (a fixed shuffle/add tree per lane; `perm` restores order) */
static inline __m512 hsum16(__m512 *a) {
    __m512 t[8], u[4], v[2];
    for (int i = 0; i < 8; i++)
        t[i] = _mm512_add_ps(_mm512_shuffle_f32x4(a[2 * i], a[2 * i + 1], 0x44),
                             _mm512_shuffle_f32x4(a[2 * i], a[2 * i + 1], 0xEE));
    for (int i = 0; i < 4; i++)
        u[i] = _mm512_add_ps(_mm512_shuffle_f32x4(t[2 * i], t[2 * i + 1], 0x88),
                             _mm512_shuffle_f32x4(t[2 * i], t[2 * i + 1], 0xDD));
    for (int i = 0; i < 2; i++)
        v[i] = _mm512_add_ps(_mm512_shuffle_ps(u[2 * i], u[2 * i + 1], 0x44), _mm512_shuffle_ps(u[2 * i], u[2 * i + 1], 0xEE));
    return _mm512_add_ps(_mm512_shuffle_ps(v[0], v[1], 0x88), _mm512_shuffle_ps(v[0], v[1], 0xDD));
}
static __m512i hsum_perm(void) { /* lane holding key t's sum, found by summing a[t] = t */
    __m512 a[16];
    for (int t = 0; t < 16; t++) a[t] = _mm512_set1_ps((float)t);
    float out[16];
    int perm[16];
    _mm512_storeu_ps(out, hsum16(a));
    for (int l = 0; l < 16; l++) perm[(int)(out[l] / 16.0f)] = l;
    return _mm512_loadu_si512(perm);
}

/* scores s[j] = dot(q, k_j) * scale for j < L: per key, 16-lane fma over d, then the hsum16 tree. Keys are taken in
 * groups of 16 from the first key, so key j always sits at lane j % 16 of its group. */
static const float zero_key[256] __attribute__((aligned(64))) = {0};
static inline __attribute__((always_inline)) void scores_nd(const int ND, const float *q, const float *k, long ks,
                                                            long L, float scale, __m512i perm, float *s) {
    __m512 vs = _mm512_set1_ps(scale), qv[16];
    for (int c = 0; c < ND; c++) qv[c] = _mm512_loadu_ps(q + 16 * c);
    for (long j = 0; j < L; j += 16) {
        int nk = (int)(L - j < 16 ? L - j : 16);
        __m512 acc[16];
        for (int t = 0; t < 16; t++) {
            const float *kt = t < nk ? k + (j + t) * ks : zero_key;
            __m512 a = _mm512_mul_ps(qv[0], _mm512_loadu_ps(kt));
            for (int c = 1; c < ND; c++) a = _mm512_fmadd_ps(qv[c], _mm512_loadu_ps(kt + 16 * c), a);
            acc[t] = a;
        }
        __m512 r = _mm512_mul_ps(_mm512_permutexvar_ps(perm, hsum16(acc)), vs);
        _mm512_mask_storeu_ps(s + j, tailmask(nk), r);
    }
}
/* scores s[j] = dot(q, k_j) * scale for j < L: per key, 16-lane products over d (first a multiply, then fma), then
 * the hsum16 tree. Keys are taken in groups of 16 from the first key, so key j always sits at lane j % 16. */
static void scores(const float *q, const float *k, long ks, long L, int d, float scale, __m512i perm, float *s) {
    switch (d) {
    case 64: scores_nd(4, q, k, ks, L, scale, perm, s); return;
    case 128: scores_nd(8, q, k, ks, L, scale, perm, s); return;
    case 256: scores_nd(16, q, k, ks, L, scale, perm, s); return;
    default: break;
    }
    __m512 vs = _mm512_set1_ps(scale);
    for (long j = 0; j < L; j += 16) {
        int nk = (int)(L - j < 16 ? L - j : 16);
        __m512 acc[16];
        for (int t = 0; t < 16; t++) {
            acc[t] = _mm512_setzero_ps();
            if (t >= nk) continue;
            const float *kt = k + (j + t) * ks;
            for (int c = 0; c < d; c += 16) {
                __mmask16 m = tailmask(d - c);
                __m512 qc = _mm512_maskz_loadu_ps(m, q + c), kc = _mm512_maskz_loadu_ps(m, kt + c);
                acc[t] = c == 0 ? _mm512_mul_ps(qc, kc) : _mm512_fmadd_ps(qc, kc, acc[t]);
            }
        }
        __m512 r = _mm512_mul_ps(_mm512_permutexvar_ps(perm, hsum16(acc)), vs);
        _mm512_mask_storeu_ps(s + j, tailmask(nk), r);
    }
}

/* o = sum_j p_j v_j (fma over j in order), accumulators in registers for NV vectors */
static inline __attribute__((always_inline)) void pv_reg(const int NV, const float *p, const float *v, long vs, long L,
                                                         float inv, float *out) {
    __m512 o[16];
    for (int c = 0; c < NV; c++) o[c] = _mm512_setzero_ps();
    for (long j = 0; j < L; j++) {
        __m512 pj = _mm512_set1_ps(p[j]);
        const float *vj = v + j * vs;
        for (int c = 0; c < NV; c++) o[c] = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vj + 16 * c), o[c]);
    }
    __m512 vi = _mm512_set1_ps(inv);
    for (int c = 0; c < NV; c++) _mm512_storeu_ps(out + 16 * c, _mm512_mul_ps(o[c], vi));
}
static void pv(const float *p, const float *v, long vs, long L, int dv, float inv, float *out, float *o) {
    switch (dv) {
    case 64: pv_reg(4, p, v, vs, L, inv, out); return;
    case 128: pv_reg(8, p, v, vs, L, inv, out); return;
    case 256: pv_reg(16, p, v, vs, L, inv, out); return;
    default: break;
    }
    /* generic dv: same per-element sequence (fma over j, then * inv) with accumulators in memory */
    for (int c = 0; c < dv; c += 16) _mm512_storeu_ps(o + c, _mm512_setzero_ps());
    for (long j = 0; j < L; j++) {
        __m512 pj = _mm512_set1_ps(p[j]);
        const float *vj = v + j * vs;
        for (int c = 0; c < dv; c += 16) {
            __mmask16 m = tailmask(dv - c);
            _mm512_storeu_ps(o + c, _mm512_fmadd_ps(pj, _mm512_maskz_loadu_ps(m, vj + c), _mm512_loadu_ps(o + c)));
        }
    }
    __m512 vi = _mm512_set1_ps(inv);
    for (int c = 0; c < dv; c += 16) _mm512_mask_storeu_ps(out + c, tailmask(dv - c), _mm512_mul_ps(_mm512_loadu_ps(o + c), vi));
}

#define SEG 512 /* keys per softmax segment (fixed by key index, not by thread count or query count) */

/* One segment of keys [0, L) of a row: scores, segment max m, p = exp(s - m), l = sum p (16 lanes then a fixed
 * reduction), O = sum_j p_j v_j unnormalised. */
static void attend_seg(const float *qi, const float *kh, const float *vh, long ks, long vs, long L, int d, int dv,
                       float scale, __m512i perm, float *s, float *O, float *m, float *l, float *tmp) {
    scores(qi, kh, ks, L, d, scale, perm, s);
    __m512 vmx = _mm512_set1_ps(-INFINITY);
    for (long j = 0; j < L; j += 16)
        vmx = _mm512_mask_max_ps(vmx, tailmask((int)(L - j < 16 ? L - j : 16)), vmx, _mm512_loadu_ps(s + j));
    float mx = _mm512_reduce_max_ps(vmx);
    __m512 vm = _mm512_set1_ps(mx), sum = _mm512_setzero_ps();
    for (long j = 0; j < L; j += 16) {
        __mmask16 mk = tailmask((int)(L - j < 16 ? L - j : 16));
        __m512 e = _mm512_maskz_mov_ps(mk, exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(mk, s + j), vm)));
        _mm512_mask_storeu_ps(s + j, mk, e);
        sum = _mm512_add_ps(sum, e);
    }
    *m = mx;
    *l = _mm512_reduce_add_ps(sum);
    pv(s, vh, vs, L, dv, 1.0f, O, tmp);
}

/* Combine segments in order: M = max m_s, w_s = exp(m_s - M), out = (sum_s w_s O_s) * 1 / (sum_s w_s l_s). */
static void combine(int nseg, const float *O, const float *m, const float *l, int dv, float *out) {
    float M = m[0];
    for (int g = 1; g < nseg; g++) M = m[g] > M ? m[g] : M;
    float den = 0.0f;
    for (int c = 0; c < dv; c += 16) {
        __mmask16 mk = tailmask(dv - c);
        __m512 acc = _mm512_setzero_ps();
        for (int g = 0; g < nseg; g++) {
            __m512 w = exp512(_mm512_set1_ps(m[g] - M));
            acc = _mm512_fmadd_ps(w, _mm512_maskz_loadu_ps(mk, O + (long)g * dv + c), acc);
        }
        _mm512_mask_storeu_ps(out + c, mk, acc);
    }
    for (int g = 0; g < nseg; g++) den = fmaf(_mm512_cvtss_f32(exp512(_mm512_set1_ps(m[g] - M))), l[g], den);
    __m512 vi = _mm512_set1_ps(1.0f / den);
    for (int c = 0; c < dv; c += 16) {
        __mmask16 mk = tailmask(dv - c);
        _mm512_mask_storeu_ps(out + c, mk, _mm512_mul_ps(_mm512_maskz_loadu_ps(mk, out + c), vi));
    }
}

/* Causal attention. q[H][Lq][d] (contiguous); k, v with key-row strides ks/vs and head strides khs/vhs;
 * out[Lq][H][dv]. Query i sits at absolute position Lk - Lq + i and attends keys j0..pos (j0 = 0, or the start of
 * a `window`-key sliding window). Keys are split into SEG-key segments counted from j0; each segment is reduced on
 * its own (attend_seg) and the segments are combined in order (combine). The arithmetic per row depends only on that
 * row's keys; only the work split changes: per row for prefill, per (row, segment) for few-row calls (decode). */
void inv_attention(const float *q, const float *k, const float *v, float *out, int H, int Hkv, long Lq, long Lk,
                   int d, int dv, long ks, long vs, long khs, long vhs, float scale, long window, float *work) {
    (void)work;
    long rows = (long)H * Lq;
    int group = H / Hkv;
    long maxseg = (Lk + SEG - 1) / SEG;
    __m512i perm = hsum_perm();
    int split = rows < 8L * omp_get_max_threads() && maxseg > 1;
    float *Obuf = NULL, *mbuf = NULL, *lbuf = NULL;
    if (split) {
        Obuf = (float *)malloc(sizeof(float) * rows * maxseg * (dv + 16));
        mbuf = (float *)malloc(sizeof(float) * rows * maxseg);
        lbuf = (float *)malloc(sizeof(float) * rows * maxseg);
    }
#pragma omp parallel
    {
        float *s = (float *)aligned_alloc(64, (SEG + 32) * sizeof(float));
        float *tmp = (float *)aligned_alloc(64, ((dv + 16) * sizeof(float) + 63) / 64 * 64);
        float *O = split ? NULL : (float *)malloc(sizeof(float) * maxseg * (dv + 16));
        float ml[2 * 4096];
        if (!split) {
#pragma omp for schedule(dynamic, 1)
            for (long t = 0; t < rows; t++) { /* t = (kv head, query, head within the group): K/V reuse in cache */
                int hk = (int)(t / (Lq * group));
                long i = (t / group) % Lq;
                int h = hk * group + (int)(t % group);
                long pos = Lk - Lq + i, j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
                long L = pos + 1 - j0;
                int nseg = (int)((L + SEG - 1) / SEG);
                const float *qi = q + ((long)h * Lq + i) * d;
                for (int g = 0; g < nseg; g++) {
                    long st = j0 + (long)g * SEG, n = L - (long)g * SEG < SEG ? L - (long)g * SEG : SEG;
                    attend_seg(qi, k + (long)hk * khs + st * ks, v + (long)hk * vhs + st * vs, ks, vs, n, d, dv, scale,
                               perm, s, O + (long)g * dv, ml + g, ml + 4096 + g, tmp);
                }
                combine(nseg, O, ml, ml + 4096, dv, out + (i * H + h) * (long)dv);
            }
        } else {
#pragma omp for schedule(dynamic, 1)
            for (long u = 0; u < rows * maxseg; u++) { /* u = (kv head, query, segment, head within the group) */
                int hk = (int)(u / (Lq * maxseg * group));
                long i = (u / (maxseg * group)) % Lq;
                int g = (int)((u / group) % maxseg);
                int h = hk * group + (int)(u % group);
                long t = (long)h * Lq + i;
                long pos = Lk - Lq + i, j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
                long L = pos + 1 - j0;
                if ((long)g * SEG >= L) continue;
                long st = j0 + (long)g * SEG, n = L - (long)g * SEG < SEG ? L - (long)g * SEG : SEG;
                attend_seg(q + ((long)h * Lq + i) * d, k + (long)hk * khs + st * ks, v + (long)hk * vhs + st * vs, ks,
                           vs, n, d, dv, scale, perm, s, Obuf + (t * maxseg + g) * (dv + 16), mbuf + t * maxseg + g,
                           lbuf + t * maxseg + g, tmp);
            }
#pragma omp for schedule(static)
            for (long t = 0; t < rows; t++) {
                long i = t % Lq;
                int h = (int)(t / Lq);
                long pos = Lk - Lq + i, j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
                int nseg = (int)((pos + 1 - j0 + SEG - 1) / SEG);
                /* gather this row's segments contiguously (stride dv) for combine */
                float *Orow = Obuf + t * maxseg * (dv + 16);
                for (int g = 1; g < nseg; g++) memmove(Orow + (long)g * dv, Orow + (long)g * (dv + 16), sizeof(float) * dv);
                combine(nseg, Orow, mbuf + t * maxseg, lbuf + t * maxseg, dv, out + (i * H + h) * (long)dv);
            }
        }
        free(s);
        free(tmp);
        free(O);
    }
    free(Obuf);
    free(mbuf);
    free(lbuf);
}

/* ---------------------------------------------------------------- causal depthwise conv1d + optional silu
 * x: [C][L] with strides (xs_c, xs_t); output the last T positions: out[t][c] = act(sum_j w[c][j] x[c][L-T+t-Kw+1+j])
 * (fma chain over j = 0..Kw-1, missing inputs are 0). */
void inv_conv1d(const float *x, long C, long L, long xs_c, long xs_t, const float *w, int Kw, long T, float *out,
                int act) {
#pragma omp parallel for schedule(static) if (C * T > 65536)
    for (long t = 0; t < T; t++) {
        long tt = L - T + t;
        for (long c = 0; c < C; c += 16) {
            __mmask16 m = tailmask((int)(C - c < 16 ? C - c : 16));
            __m512 acc = _mm512_setzero_ps();
            __m512i idx = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
                                             _mm512_set1_epi32((int)Kw));
            for (int j = 0; j < Kw; j++) {
                long src = tt - Kw + 1 + j;
                __m512 wj = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, idx, w + c * Kw + j, 4);
                __m512 xv;
                if (src < 0) xv = _mm512_setzero_ps();
                else if (xs_c == 1) xv = _mm512_maskz_loadu_ps(m, x + c + src * xs_t);
                else {
                    __m512i xi = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
                                                    _mm512_set1_epi32((int)xs_c));
                    xv = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), m, xi, x + c * xs_c + src * xs_t, 4);
                }
                acc = _mm512_fmadd_ps(wj, xv, acc);
            }
            if (act) acc = silu512(acc);
            _mm512_mask_storeu_ps(out + t * C + c, m, acc);
        }
    }
}

/* ---------------------------------------------------------------- gated delta rule, recurrent form
 * qkv: [T][*] rows of stride rs with q at column qo, k at ko (Hk heads of dk), v at vo (Hv heads of dv);
 * g, beta: [T][Hv]; state: [Hv][dk][dv] updated in place; out: [T][Hv][dv]. q and k are l2-normalised
 * (x * 1/sqrt(sum x^2 + 1e-6)), q is scaled by 1/sqrt(dk). Per token, per head:
 *   S *= exp(g); kv = sum_k S[k,:] k[k]; delta = (v - kv) * beta; S[k,:] += k[k] delta; o = sum_k S[k,:] q[k].
 * Heads run in parallel; tokens run in order. dv must be a multiple of 16 and <= 256, dk <= 256. */
static inline void l2n(const float *x, float *y, int n, float extra) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        __mmask16 m = tailmask(n - i);
        __m512 a = _mm512_maskz_loadu_ps(m, x + i);
        acc = _mm512_fmadd_ps(a, a, acc);
    }
    float inv = 1.0f / sqrtf(_mm512_reduce_add_ps(acc) + 1e-6f);
    __m512 vi = _mm512_set1_ps(inv), ve = _mm512_set1_ps(extra);
    for (int i = 0; i < n; i += 16) {
        __mmask16 m = tailmask(n - i);
        __m512 a = _mm512_mul_ps(_mm512_maskz_loadu_ps(m, x + i), vi);
        if (extra != 1.0f) a = _mm512_mul_ps(a, ve);
        _mm512_mask_storeu_ps(y + i, m, a);
    }
}

void inv_gdn(const float *qkv, long T, long rs, long qo, long ko, long vo, int Hk, int Hv, int dk, int dv,
             const float *g, const float *beta, float *state, float *out) {
    int rep = Hv / Hk;
    float qscale = 1.0f / sqrtf((float)dk);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < Hv; h++) {
        float qn[256 + 16], kn[256 + 16];
        __m512 kv[16], o[16];
        float *S = state + (long)h * dk * dv;
        int nv = dv / 16, hk = h / rep;
        for (long t = 0; t < T; t++) {
            const float *row = qkv + t * rs;
            l2n(row + qo + (long)hk * dk, qn, dk, 1.0f);
            for (int i = 0; i < dk; i++) qn[i] = qn[i] * qscale;
            l2n(row + ko + (long)hk * dk, kn, dk, 1.0f);
            const float *vt = row + vo + (long)h * dv;
            float dec = _mm512_cvtss_f32(exp512(_mm512_set1_ps(g[t * Hv + h])));
            __m512 vd = _mm512_set1_ps(dec), vb = _mm512_set1_ps(beta[t * Hv + h]);
            for (int c = 0; c < nv; c++) kv[c] = _mm512_setzero_ps();
            for (int i = 0; i < dk; i++) {
                __m512 ki = _mm512_set1_ps(kn[i]);
                for (int c = 0; c < nv; c++) {
                    __m512 s = _mm512_mul_ps(_mm512_loadu_ps(S + i * dv + c * 16), vd);
                    _mm512_storeu_ps(S + i * dv + c * 16, s);
                    kv[c] = _mm512_fmadd_ps(s, ki, kv[c]);
                }
            }
            for (int c = 0; c < nv; c++) {
                kv[c] = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vt + c * 16), kv[c]), vb); /* delta */
                o[c] = _mm512_setzero_ps();
            }
            for (int i = 0; i < dk; i++) {
                __m512 ki = _mm512_set1_ps(kn[i]), qi = _mm512_set1_ps(qn[i]);
                for (int c = 0; c < nv; c++) {
                    __m512 s = _mm512_fmadd_ps(ki, kv[c], _mm512_loadu_ps(S + i * dv + c * 16));
                    _mm512_storeu_ps(S + i * dv + c * 16, s);
                    o[c] = _mm512_fmadd_ps(s, qi, o[c]);
                }
            }
            float *ot = out + (t * Hv + h) * (long)dv;
            for (int c = 0; c < nv; c++) _mm512_storeu_ps(ot + c * 16, o[c]);
        }
    }
}
