/* dedup (ilogs v4): the greedy left-to-right parse of ilogs/dedup.py in C (the same decisions, about 100x faster).

   A copy of ids[j:j + L] at i (j < i, original coordinates, overlap allowed) is removed when L >= m_far and the source is
   far, or L >= m_near and the source is near: near = the source's first m_far tokens are kept literals inside the residual
   segment (uniform S residual tokens) that the target would start in and, when window W > 0, within the last W residual
   tokens before the target (what a sliding-window model still sees). Candidates come from a table mapping the hash of
   every m_far-token window (polynomial, base 1000003, mod 2^64, as the drafter) to its latest position, verified against
   the tokens. Only zip runs this: the format stores the copies, so unzip never needs the parse rules. */
#include "core.h"
#include <string.h>

#define DBASE UINT64_C(1000003)

typedef struct { uint64_t key; int64_t pos; } DSlot;

static size_t dslot(DSlot *t, size_t mask, uint64_t key) {
    size_t s = (size_t)((key * UINT64_C(0x9E3779B97F4A7C15)) >> 20) & mask;
    while (t[s].pos >= 0 && t[s].key != key) s = (s + 1) & mask;
    return s;
}

/* dedup_parse(ids int32[n], S, m_far, m_near, keep uint8[n] (out), copies int64[3 * cap] (out)[, W]) -> number of copies.
   keep[i] = 1 for residual tokens; copies[3c:3c + 3] = (i, j, L). */
PyObject *lp_py_dedup_parse(PyObject *module, PyObject *args) {
    (void)module;
    Py_buffer ib, kb, cb;
    long long S, mf, mn, W = 0;
    if (!PyArg_ParseTuple(args, "y*LLLw*w*|L", &ib, &S, &mf, &mn, &kb, &cb, &W)) return NULL;
    PyObject *res = NULL;
    Py_ssize_t n = ib.len / 4, cap = cb.len / 24;
    const int32_t *ids = ib.buf;
    uint8_t *keep = kb.buf;
    int64_t *cp = cb.buf;
    uint64_t *P = NULL;
    int64_t *ridx = NULL;
    DSlot *t = NULL;
    if (kb.len != n || S < 1 || mf < 1 || mn < mf) { PyErr_SetString(PyExc_ValueError, "bad dedup arguments"); goto done; }
    P = PyMem_RawMalloc(((size_t)n + 1) * sizeof(uint64_t));
    ridx = PyMem_RawMalloc(((size_t)n + 1) * sizeof(int64_t));
    size_t tcap = 1024;
    while (tcap < 2 * (size_t)n) tcap <<= 1;
    t = PyMem_RawMalloc(tcap * sizeof(DSlot));
    if (!P || !ridx || !t) { PyErr_NoMemory(); goto done; }
    for (size_t s = 0; s < tcap; s++) t[s].pos = -1;
    for (Py_ssize_t q = 0; q <= n; q++) ridx[q] = -1;  /* an overlapping source can reach positions not parsed yet */
    P[0] = 0;
    for (Py_ssize_t i = 0; i < n; i++) P[i + 1] = P[i] * DBASE + (uint64_t)(uint32_t)ids[i] + 1;
    uint64_t BM = 1;
    for (long long q = 0; q < mf; q++) BM *= DBASE;
    memset(keep, 0, (size_t)n);
    Py_ssize_t nc = 0, r = 0, i = 0, M = (Py_ssize_t)mf;
#define H(p) (P[(p) + M] - P[(p)] * BM)
    while (i < n) {
        int took = 0;
        if (i + M <= n) {
            uint64_t k = H(i);
            size_t s = dslot(t, tcap - 1, k);
            int64_t j = t[s].pos;
            if (j >= 0 && memcmp(ids + j, ids + i, (size_t)M * 4) == 0) {
                Py_ssize_t L = M;
                while (i + L < n && ids[j + L] == ids[i + L]) L++;
                int64_t seg0 = (r / S) * S;
                if (W > 0 && r - W > seg0) seg0 = r - W;
                int near = 1;
                for (Py_ssize_t q = 0; q < M; q++) if (ridx[j + q] < seg0) { near = 0; break; }
                if (L >= (near ? mn : mf)) {
                    if (nc >= cap) { PyErr_SetString(PyExc_ValueError, "copies buffer too small"); goto done; }
                    cp[3 * nc] = i; cp[3 * nc + 1] = j; cp[3 * nc + 2] = L; nc++;
                    Py_ssize_t e = i + L < n - M + 1 ? i + L : n - M + 1;
                    for (Py_ssize_t p = i; p < e; p++) {
                        uint64_t kp = H(p);
                        size_t sp = dslot(t, tcap - 1, kp);
                        t[sp].key = kp; t[sp].pos = p;
                    }
                    for (Py_ssize_t p = i; p < i + L; p++) ridx[p] = -1;
                    i += L; took = 1;
                }
            }
            if (!took) { t[s].key = k; t[s].pos = i; }
        }
        if (!took) { ridx[i] = r++; keep[i] = 1; i++; }
    }
#undef H
    res = PyLong_FromSsize_t(nc);
done:
    PyMem_RawFree(P); PyMem_RawFree(ridx); PyMem_RawFree(t);
    PyBuffer_Release(&ib); PyBuffer_Release(&kb); PyBuffer_Release(&cb);
    return res;
}
