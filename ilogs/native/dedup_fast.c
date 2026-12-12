/* dedup_fast (prep speed, 2026-12-12): ilogs/native/dedup.c's greedy parse with the same decisions, faster.

   The parse is unchanged: the same hash of every m_far-token window, a table mapping each hash to its latest position
   (verified against the tokens), the same near / far rule and the same order of table updates. Only the memory work
   changes:
     - the table has 8-byte slots (32-bit key fingerprint + position + 1, 0 = empty; a fingerprint match is confirmed on the
       full key) and at least 1.5 n of them (was 16 bytes, at least 2 n), zero-filled by calloc;
     - the slot of the window D positions ahead is prefetched (the lookups are random over a table of 2n slots);
     - ridx (residual index of each kept token) is int32.
   A hash table that is never full answers "latest position with this key" whatever its size or probe order, so the copies,
   keep mask and their order equal dedup.c's (checked on 256 MB enwik9 and agenttrove, data/benchmarks/prep_speed_probe.py).
   Built as its own extension ilogs._dedupf (setup.py), used by gb_archive.parse when ILOGS_PARSE_FAST=1. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define DBASE UINT64_C(1000003)
#ifndef PF_D
#define PF_D 16
#endif

/* a slot: high 32 bits = fingerprint (key >> 32), low 32 bits = position + 1 (0 = empty). A fingerprint match is confirmed
   on the full 64-bit key, recomputed from the prefix hashes P, so the table behaves as one keyed on the full key. */
typedef uint64_t FSlot;

static inline size_t fslot0(uint64_t key, size_t mask) { return (size_t)((key * UINT64_C(0x9E3779B97F4A7C15)) >> 20) & mask; }

static PyObject *py_dedup_parse(PyObject *module, PyObject *args) {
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
    int32_t *ridx = NULL;
    FSlot *t = NULL;
    if (kb.len != n || S < 1 || mf < 1 || mn < mf || n >= INT32_MAX - 1) { PyErr_SetString(PyExc_ValueError, "bad dedup arguments"); goto done; }
    Py_ssize_t nc = 0;
    Py_BEGIN_ALLOW_THREADS
    P = malloc(((size_t)n + 1) * sizeof(uint64_t));
    ridx = malloc(((size_t)n + 1) * sizeof(int32_t));
    size_t tcap = 1024;
    while (tcap < (size_t)n + (size_t)n / 2 + 1) tcap <<= 1;  /* never full: at most n keys, load <= 2/3 */
    t = calloc(tcap, sizeof(FSlot));
    if (P && ridx && t) {
        size_t mask = tcap - 1;
        for (Py_ssize_t q = 0; q <= n; q++) ridx[q] = -1;
        P[0] = 0;
        for (Py_ssize_t i = 0; i < n; i++) P[i + 1] = P[i] * DBASE + (uint64_t)(uint32_t)ids[i] + 1;
        uint64_t BM = 1;
        for (long long q = 0; q < mf; q++) BM *= DBASE;
        memset(keep, 0, (size_t)n);
        Py_ssize_t r = 0, i = 0, M = (Py_ssize_t)mf, last = n - M;  /* windows start at 0 .. last */
#define H(p) (P[(p) + M] - P[(p)] * BM)
#define FIND(k, s) do { uint32_t fp_ = (uint32_t)((k) >> 32); s = fslot0((k), mask); \
            while (t[s] && ((uint32_t)(t[s] >> 32) != fp_ || H((Py_ssize_t)(uint32_t)t[s] - 1) != (k))) s = (s + 1) & mask; } while (0)
#define PUT(s, k, p) (t[s] = ((uint64_t)(uint32_t)((k) >> 32) << 32) | (uint64_t)(uint32_t)((p) + 1))
#define PF(p) do { if ((p) <= last) __builtin_prefetch(&t[fslot0(H(p), mask)], 1, 1); } while (0)
        for (Py_ssize_t q = 0; q < PF_D && q <= last; q++) PF(q);
        while (i < n) {
            int took = 0;
            PF(i + PF_D);
            if (i <= last) {
                uint64_t k = H(i);
                size_t s; FIND(k, s);
                int64_t j = (int64_t)(uint32_t)t[s] - 1;
                if (j >= 0 && memcmp(ids + j, ids + i, (size_t)M * 4) == 0) {
                    Py_ssize_t L = M;
                    while (i + L < n && ids[j + L] == ids[i + L]) L++;
                    int64_t seg0 = (r / S) * S;
                    if (W > 0 && r - W > seg0) seg0 = r - W;
                    int near = 1;
                    for (Py_ssize_t q = 0; q < M; q++) if (ridx[j + q] < seg0) { near = 0; break; }
                    if (L >= (near ? mn : mf)) {
                        if (nc >= cap) { nc = -1; break; }
                        cp[3 * nc] = i; cp[3 * nc + 1] = j; cp[3 * nc + 2] = L; nc++;
                        Py_ssize_t e = i + L < last + 1 ? i + L : last + 1;
                        for (Py_ssize_t p = i; p < e; p++) {
                            PF(p + PF_D);
                            uint64_t kp = H(p);
                            size_t sp; FIND(kp, sp);
                            PUT(sp, kp, p);
                        }
                        for (Py_ssize_t p = i; p < i + L; p++) ridx[p] = -1;
                        i += L; took = 1;
                        for (Py_ssize_t q = i; q < i + PF_D; q++) PF(q);
                    }
                }
                if (!took) PUT(s, k, i);
            }
            if (!took) { ridx[i] = (int32_t)r++; keep[i] = 1; i++; }
        }
#undef PF
#undef FIND
#undef PUT
#undef H
    }
    Py_END_ALLOW_THREADS
    if (!P || !ridx || !t) { PyErr_NoMemory(); goto done; }
    if (nc < 0) { PyErr_SetString(PyExc_ValueError, "copies buffer too small"); goto done; }
    res = PyLong_FromSsize_t(nc);
done:
    free(P); free(ridx); free(t);
    PyBuffer_Release(&ib); PyBuffer_Release(&kb); PyBuffer_Release(&cb);
    return res;
}

static PyMethodDef methods[] = {
    {"dedup_parse", py_dedup_parse, METH_VARARGS, "dedup.c's dedup_parse (same arguments and results), faster"},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_dedupf", NULL, -1, methods, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit__dedupf(void) { return PyModule_Create(&mod); }
