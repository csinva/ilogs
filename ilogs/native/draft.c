/* N-gram drafter for speculative unzip (ilogs v2) and the lockstep simulator that predicts its unzip rounds (N3).

   Streams (one per segment) hold their decoded tokens and prefix hashes H[i + 1] = H[i] * BASE + tok[i] + 1 (mod 2^64),
   the same hash as ilogs.vllm_coder._NgramDrafter. For each order n, a table maps the hash of every window tok[q - n, q)
   to (stream, q), the most recent insertion winning; a draft for a stream with i tokens is the continuation tok[q, q + k)
   of the longest order whose last-n-tokens window is found, cut at the source stream's decoded length. One step first
   appends every stream's new tokens, then drafts for every stream, in the order given. Drafts never change the decoded
   bytes (they only decide how many positions one forward verifies), so none of this is part of the format. */
#include "core.h"
#include <string.h>

#define DCAPSULE "ilogs.draft.v1"
#define BASE UINT64_C(1000003)
#define MAXORD 16

typedef struct { uint64_t key; int32_t sid, pos; } Slot;
typedef struct { Slot *s; size_t cap, used; } Table;
typedef struct { int32_t *tok; uint64_t *H; int32_t n, cap, done; } Stream;
typedef struct {
    int k, norders, orders[MAXORD];
    uint64_t pw[MAXORD];
    Table tab[MAXORD];
    Stream *st;
    int32_t nst, capst;
    long long rounds, proposed;
} Drafter;

static uint64_t mix(uint64_t x) {  /* slot index only; the stored key is the raw hash (0 remapped to 1) */
    x ^= x >> 33; x *= UINT64_C(0xff51afd7ed558ccd); x ^= x >> 33;
    return x;
}

static int tab_grow(Table *t) {
    size_t cap = t->cap ? t->cap * 2 : 1024;
    Slot *s = PyMem_RawCalloc(cap, sizeof(Slot));
    if (s == NULL) return -1;
    for (size_t i = 0; i < t->cap; i++)
        if (t->s[i].key) {
            size_t j = mix(t->s[i].key) & (cap - 1);
            while (s[j].key) j = (j + 1) & (cap - 1);
            s[j] = t->s[i];
        }
    PyMem_RawFree(t->s);
    t->s = s; t->cap = cap;
    return 0;
}

static int tab_put(Table *t, uint64_t key, int32_t sid, int32_t pos) {
    if (!key) key = 1;
    if (2 * (t->used + 1) > t->cap && tab_grow(t) < 0) return -1;
    size_t j = mix(key) & (t->cap - 1);
    while (t->s[j].key && t->s[j].key != key) j = (j + 1) & (t->cap - 1);
    if (!t->s[j].key) t->used++;
    t->s[j].key = key; t->s[j].sid = sid; t->s[j].pos = pos;
    return 0;
}

static const Slot *tab_get(const Table *t, uint64_t key) {
    if (!key) key = 1;
    if (!t->cap) return NULL;
    size_t j = mix(key) & (t->cap - 1);
    while (t->s[j].key) {
        if (t->s[j].key == key) return &t->s[j];
        j = (j + 1) & (t->cap - 1);
    }
    return NULL;
}

static void drafter_free(Drafter *d) {
    for (int o = 0; o < d->norders; o++) PyMem_RawFree(d->tab[o].s);
    for (int32_t i = 0; i < d->nst; i++) { PyMem_RawFree(d->st[i].tok); PyMem_RawFree(d->st[i].H); }
    PyMem_RawFree(d->st);
    PyMem_Free(d);
}

static void destroy(PyObject *cap) {
    Drafter *d = PyCapsule_GetPointer(cap, DCAPSULE);
    if (d) drafter_free(d);
}

static Drafter *drafter_make(int k, const int32_t *orders, int norders) {
    if (k < 1 || norders < 1 || norders > MAXORD) {
        PyErr_SetString(PyExc_ValueError, "k >= 1 and 1 to 16 orders");
        return NULL;
    }
    Drafter *d = PyMem_Calloc(1, sizeof(Drafter));
    if (d == NULL) { PyErr_NoMemory(); return NULL; }
    d->k = k; d->norders = norders;
    for (int o = 0; o < norders; o++) {
        uint64_t p = 1;
        for (int j = 0; j < orders[o]; j++) p *= BASE;
        d->orders[o] = orders[o]; d->pw[o] = p;
    }
    return d;
}

static Stream *stream_at(Drafter *d, int32_t sid) {
    if (sid < 0) { PyErr_SetString(PyExc_ValueError, "negative stream id"); return NULL; }
    if (sid >= d->capst) {
        int32_t cap = d->capst ? d->capst : 64;
        while (cap <= sid) cap *= 2;
        Stream *s = PyMem_RawRealloc(d->st, (size_t)cap * sizeof(Stream));
        if (s == NULL) { PyErr_NoMemory(); return NULL; }
        memset(s + d->capst, 0, (size_t)(cap - d->capst) * sizeof(Stream));
        d->st = s; d->capst = cap;
    }
    if (sid >= d->nst) d->nst = sid + 1;
    return &d->st[sid];
}

static int push(Drafter *d, int32_t sid, const int32_t *x, int32_t m) {
    Stream *s = stream_at(d, sid);
    if (s == NULL) return -1;
    if (s->n + m + 1 > s->cap) {
        int32_t cap = s->cap ? s->cap : 256;
        while (cap < s->n + m + 1) cap *= 2;
        int32_t *t = PyMem_RawRealloc(s->tok, (size_t)cap * sizeof(int32_t));
        if (t == NULL) { PyErr_NoMemory(); return -1; }
        s->tok = t;
        uint64_t *h = PyMem_RawRealloc(s->H, (size_t)(cap + 1) * sizeof(uint64_t));
        if (h == NULL) { PyErr_NoMemory(); return -1; }
        if (s->cap == 0) h[0] = 0;
        s->H = h; s->cap = cap;
    }
    for (int32_t j = 0; j < m; j++, s->n++) {
        s->tok[s->n] = x[j];
        s->H[s->n + 1] = s->H[s->n] * BASE + (uint64_t)(uint32_t)x[j] + 1;
    }
    for (int o = 0; o < d->norders; o++) {
        int32_t n = d->orders[o];
        for (int32_t q = s->done > n ? s->done : n; q < s->n; q++)
            if (tab_put(&d->tab[o], s->H[q] - s->H[q - n] * d->pw[o], sid, q) < 0) { PyErr_NoMemory(); return -1; }
    }
    s->done = s->n;
    return 0;
}

/* Up to k drafts for stream sid into out; returns the number found (0 if none). */
static int draft(Drafter *d, int32_t sid, int64_t *out) {
    Stream *s = &d->st[sid];
    int32_t i = s->n;
    d->rounds++;
    for (int o = 0; o < d->norders; o++) {
        int32_t n = d->orders[o];
        if (n > i) continue;
        const Slot *h = tab_get(&d->tab[o], s->H[i] - s->H[i - n] * d->pw[o]);
        if (h == NULL) continue;
        const Stream *src = &d->st[h->sid];
        int32_t len = src->n - h->pos;
        if (len > d->k) len = d->k;
        for (int32_t j = 0; j < len; j++) out[j] = src->tok[h->pos + j];
        if (len > 0) { d->proposed += len; return len; }
    }
    return 0;
}

PyObject *lp_py_drafter_new(PyObject *module, PyObject *args) {
    (void)module;
    int k;
    Py_buffer ord;
    if (!PyArg_ParseTuple(args, "iy*", &k, &ord)) return NULL;
    Drafter *d = drafter_make(k, ord.buf, (int)(ord.len / 4));
    PyBuffer_Release(&ord);
    if (d == NULL) return NULL;
    PyObject *cap = PyCapsule_New(d, DCAPSULE, destroy);
    if (cap == NULL) drafter_free(d);
    return cap;
}

/* drafter_step(drafter, sids int32[n], toks int32[], offs int64[n + 1], out int64[n, k], nreal int32[n]):
   stream sids[i] gets the new tokens toks[offs[i]:offs[i + 1]]; then out[i] = its drafts, padded with the last draft
   (or the stream's last token, or 0) so every entry is a valid id; nreal[i] = the number of real drafts. */
PyObject *lp_py_drafter_step(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *cap, *res = NULL;
    Py_buffer sids, toks, offs, out, nreal;
    if (!PyArg_ParseTuple(args, "Oy*y*y*w*w*", &cap, &sids, &toks, &offs, &out, &nreal)) return NULL;
    Drafter *d = PyCapsule_GetPointer(cap, DCAPSULE);
    Py_ssize_t n = sids.len / 4, i = 0;
    if (d != NULL) {
        if (offs.len != (n + 1) * 8 || out.len != n * d->k * 8 || nreal.len != n * 4) {
            PyErr_SetString(PyExc_ValueError, "bad buffer sizes");
        } else {
            const int32_t *sid = sids.buf, *tok = toks.buf;
            const int64_t *off = offs.buf;
            int64_t *o = out.buf;
            int32_t *nr = nreal.buf;
            Py_ssize_t ntok = toks.len / 4;
            for (; i < n; i++) {
                if (off[i] < 0 || off[i] > off[i + 1] || off[i + 1] > ntok) { PyErr_SetString(PyExc_ValueError, "bad offsets"); break; }
                if (push(d, sid[i], tok + off[i], (int32_t)(off[i + 1] - off[i])) < 0) break;
            }
            if (i == n) {
                for (i = 0; i < n; i++) {
                    int64_t *row = o + i * d->k;
                    int len = draft(d, sid[i], row);
                    const Stream *s = &d->st[sid[i]];
                    int64_t pad = len ? row[len - 1] : (s->n ? s->tok[s->n - 1] : 0);
                    for (int j = len; j < d->k; j++) row[j] = pad;
                    nr[i] = len;
                }
                res = Py_NewRef(Py_None);
            }
        }
    }
    PyBuffer_Release(&sids); PyBuffer_Release(&toks); PyBuffer_Release(&offs);
    PyBuffer_Release(&out); PyBuffer_Release(&nreal);
    return res;
}

PyObject *lp_py_drafter_stats(PyObject *module, PyObject *cap) {
    (void)module;
    Drafter *d = PyCapsule_GetPointer(cap, DCAPSULE);
    if (d == NULL) return NULL;
    return Py_BuildValue("LL", d->rounds, d->proposed);
}

/* simulate(toks int32[T], starts int64[S + 1], k, orders int32[], rounds int32[S] (out), marks uint8[T] (out)) -> steps.
   Lockstep unzip of segments toks[starts[s]:starts[s + 1]] with the drafter above: each step, every unfinished segment
   advances by its accepted drafts plus one token (rounds[s] += 1, marks[first token of the round] = 1), then the drafter
   takes the new tokens of every segment and drafts for each. Returns the number of steps (the slowest segment's rounds). */
PyObject *lp_py_simulate(PyObject *module, PyObject *args) {
    (void)module;
    Py_buffer toks, starts, ord, rnd, mk;
    int k;
    if (!PyArg_ParseTuple(args, "y*y*iy*w*w*", &toks, &starts, &k, &ord, &rnd, &mk)) return NULL;
    PyObject *res = NULL;
    Py_ssize_t T = toks.len / 4, S = starts.len / 8 - 1;
    const int32_t *tok = toks.buf;
    const int64_t *st = starts.buf;
    Drafter *d = NULL;
    int64_t *pos = NULL, *drafts = NULL;
    int32_t *nd = NULL, *act = NULL;
    if (S < 0 || rnd.len != S * 4 || mk.len != T) { PyErr_SetString(PyExc_ValueError, "bad buffer sizes"); goto done; }
    for (Py_ssize_t s = 0; s < S; s++)
        if (st[s] < 0 || st[s] > st[s + 1] || st[s + 1] > T) { PyErr_SetString(PyExc_ValueError, "bad starts"); goto done; }
    d = drafter_make(k, ord.buf, (int)(ord.len / 4));
    if (d == NULL) goto done;
    pos = PyMem_RawCalloc((size_t)S + 1, sizeof(int64_t));
    drafts = PyMem_RawCalloc(((size_t)S + 1) * (size_t)k, sizeof(int64_t));
    nd = PyMem_RawCalloc((size_t)S + 1, sizeof(int32_t));
    act = PyMem_RawCalloc((size_t)S + 1, sizeof(int32_t));
    if (!pos || !drafts || !nd || !act) { PyErr_NoMemory(); goto done; }
    int32_t *rounds = rnd.buf;
    uint8_t *marks = mk.buf;
    memset(rounds, 0, (size_t)S * 4); memset(marks, 0, (size_t)T);
    Py_ssize_t na = 0;
    for (Py_ssize_t s = 0; s < S; s++) { pos[s] = st[s]; if (st[s + 1] > st[s]) act[na++] = (int32_t)s; }
    long long steps = 0;
    while (na) {
        steps++;
        for (Py_ssize_t a = 0; a < na; a++) {  /* verify: accepted drafts + one decoded token */
            int32_t s = act[a];
            int64_t p = pos[s], e = st[s + 1];
            int32_t j = 0;
            while (j < nd[s] && p + j < e && drafts[(size_t)s * k + j] == tok[p + j]) j++;
            marks[p] = 1; rounds[s]++;
            int64_t q = p + j + 1;
            pos[s] = q < e ? q : e;
        }
        for (Py_ssize_t a = 0; a < na; a++) {  /* the drafter takes the new tokens of every segment */
            int32_t s = act[a];
            Stream *x = stream_at(d, s);
            if (x == NULL) goto done;
            int64_t have = st[s] + x->n;
            if (push(d, s, tok + have, (int32_t)(pos[s] - have)) < 0) goto done;
        }
        Py_ssize_t m = 0;
        for (Py_ssize_t a = 0; a < na; a++) {  /* then drafts for the unfinished ones */
            int32_t s = act[a];
            if (pos[s] < st[s + 1]) { nd[s] = draft(d, s, drafts + (size_t)s * k); act[m++] = s; }
        }
        na = m;
    }
    res = PyLong_FromLongLong(steps);
done:
    if (d) drafter_free(d);
    PyMem_RawFree(pos); PyMem_RawFree(drafts); PyMem_RawFree(nd); PyMem_RawFree(act);
    PyBuffer_Release(&toks); PyBuffer_Release(&starts); PyBuffer_Release(&ord);
    PyBuffer_Release(&rnd); PyBuffer_Release(&mk);
    return res;
}
