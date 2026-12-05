#include "core.h"
#include "bits.h"
#include <string.h>

#define HALF UINT64_C(2147483648)
#define QUARTER UINT64_C(1073741824)
#define MAXIMUM UINT64_C(4294967295)
#define CAPSULE "ilogs.range.v1"

typedef struct {
    uint64_t low, high, code;
    size_t carry;
    int decoding, ended;
    PyObject *input;
    GZWriter writer;
    GZReader reader;
    uint32_t *cdf;
    Py_ssize_t cdf_size;
} Range;

static void destroy(PyObject *capsule) {
    Range *state = PyCapsule_GetPointer(capsule, CAPSULE);
    if (state != NULL) {
        Py_XDECREF(state->input);
        PyMem_RawFree(state->writer.data);
        PyMem_RawFree(state->cdf);
        PyMem_Free(state);
    }
}

static int write_bit(Range *state, unsigned bit) {
    if (lp_write_bit(&state->writer, bit) < 0) {
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

static int read_bit(Range *state, uint64_t *bit) {
    if (lp_read_bit(&state->reader, bit) < 0) {
        PyErr_SetNone(PyExc_StopIteration);
        state->ended = 1;
        return -1;
    }
    return 0;
}

static PyObject *create(PyObject *data, unsigned padding) {
    Range *state = PyMem_Calloc(1, sizeof(Range));
    if (state == NULL) return PyErr_NoMemory();
    state->high = MAXIMUM;
    state->decoding = data != NULL;
    PyObject *capsule = PyCapsule_New(state, CAPSULE, destroy);
    if (capsule == NULL) {
        PyMem_RawFree(state->cdf);
        PyMem_Free(state);
        return NULL;
    }
    if (data != NULL) {
        state->input = Py_NewRef(data);
        state->reader.data = (const unsigned char *)PyBytes_AS_STRING(data);
        state->reader.position = padding;
        state->reader.end = (size_t)PyBytes_GET_SIZE(data) * 8;
        state->reader.trailing = 31;
        for (unsigned i = 0; i < 32; ++i) {
            uint64_t bit;
            if (read_bit(state, &bit) < 0) {
                Py_DECREF(capsule);
                return NULL;
            }
            state->code = state->code * 2 + bit;
        }
    }
    return capsule;
}

PyObject *lp_py_encoder_new(PyObject *module, PyObject *unused) {
    (void)module; (void)unused;
    return create(NULL, 0);
}

PyObject *lp_py_decoder_new(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *data;
    int padding;
    if (!PyArg_ParseTuple(args, "Si", &data, &padding)) return NULL;
    Py_ssize_t size = PyBytes_GET_SIZE(data);
    if (size < 1 || (size_t)size > SIZE_MAX / 8 || padding < 0 || padding > 7) {
        PyErr_SetString(PyExc_ValueError, "Invalid bitstream or padding");
        return NULL;
    }
    return create(data, (unsigned)padding);
}

/* Match NumPy's float64 scaling, including its rounding before conversion.
   An integer product followed by a shift is NOT bit-identical at every bound. */
static uint64_t scaled(uint32_t bound, uint64_t width) {
    double fraction = (double)bound / (double)LP_TOTAL;
    return (uint64_t)(fraction * (double)width);
}

static int normalize_range(Range *state, uint64_t old_low) {
    while ((state->low >> 31) == (state->high >> 31)) {
        if (!state->decoding) {
            unsigned bit = (unsigned)(state->low >> 31);
            if (write_bit(state, bit) < 0) return -1;
            unsigned carry = (1 + bit - (unsigned)(old_low >> 31)) & 1;
            while (state->carry) {
                if (write_bit(state, carry) < 0) return -1;
                --state->carry;
            }
        } else {
            uint64_t bit;
            if (read_bit(state, &bit) < 0) return -1;
            state->code = (state->code & (HALF - 1)) * 2 + bit;
        }
        state->low = (state->low & (HALF - 1)) * 2;
        state->high = (state->high & (HALF - 1)) * 2 + 1;
    }
    while (state->low / QUARTER + 1 == state->high / QUARTER) {
        if (!state->decoding) {
            ++state->carry;
        } else {
            uint64_t bit;
            if (read_bit(state, &bit) < 0) return -1;
            state->code = (state->code & HALF) + (state->code & (QUARTER - 1)) * 2 + bit;
        }
        state->low = (state->low & HALF) + (state->low & (QUARTER - 1)) * 2;
        state->high = (state->high & HALF) + (state->high & (QUARTER - 1)) * 2 + 1;
    }
    return 0;
}

static int process(Range *state, const uint32_t *cdf, size_t size, Py_ssize_t *symbol) {
    uint64_t width = state->high - state->low + 1;
    if (state->decoding) {
        size_t left = 0, right = size;
        uint64_t position = state->code - state->low;
        while (left < right) {
            size_t middle = left + (right - left) / 2;
            if (scaled(cdf[middle], width) <= position) left = middle + 1;
            else right = middle;
        }
        *symbol = (Py_ssize_t)left - 1;
    }
    if (*symbol < 0 || (size_t)*symbol >= size - 1 ||
        cdf[*symbol] >= cdf[*symbol + 1] || cdf[*symbol + 1] > LP_TOTAL) {
        PyErr_SetString(PyExc_ValueError, "Invalid CDF interval or symbol");
        return -1;
    }
    uint64_t lower = scaled(cdf[*symbol], width);
    uint64_t upper = scaled(cdf[*symbol + 1], width);
    if (lower >= upper || upper > width) {
        PyErr_SetString(PyExc_ValueError, "Quantized interval collapsed");
        return -1;
    }
    uint64_t old_low = state->low;
    state->low = old_low + lower;
    state->high = old_low + upper - 1;
    return normalize_range(state, old_low);
}

static PyObject *step(PyObject *args, int decoding) {
    PyObject *capsule, *array;
    Py_ssize_t symbol = -1;
    if (decoding) {
        if (!PyArg_ParseTuple(args, "OO", &capsule, &array)) return NULL;
    } else {
        if (!PyArg_ParseTuple(args, "OOn", &capsule, &array, &symbol)) return NULL;
    }
    Range *state = PyCapsule_GetPointer(capsule, CAPSULE);
    if (state == NULL) return NULL;
    if (state->decoding != decoding) {
        PyErr_SetString(PyExc_ValueError, "Encoder/decoder state mismatch");
        return NULL;
    }
    if (state->ended) {
        PyErr_SetString(decoding ? PyExc_StopIteration : PyExc_ValueError, "Coder is terminated");
        return NULL;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(array, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0)
        return NULL;
    if (view.ndim != 1 || view.itemsize != sizeof(uint32_t) || view.format == NULL ||
        strcmp(view.format, "I") != 0 || view.len < 2 * (Py_ssize_t)sizeof(uint32_t) ||
        (uintptr_t)view.buf % _Alignof(uint32_t) != 0) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Expected aligned contiguous uint32 CDF");
        return NULL;
    }
    const uint32_t *cdf = (const uint32_t *)view.buf;
    size_t size = (size_t)view.len / sizeof(uint32_t);
    if (cdf[0] != 0 || cdf[size - 1] != LP_TOTAL) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Invalid CDF endpoints");
        return NULL;
    }
    int status = process(state, cdf, size, &symbol);
    PyBuffer_Release(&view);
    if (status < 0) return NULL;
    if (decoding) return PyLong_FromSsize_t(symbol);
    Py_RETURN_NONE;
}

PyObject *lp_py_encode(PyObject *module, PyObject *args) {
    (void)module;
    return step(args, 0);
}

PyObject *lp_py_decode(PyObject *module, PyObject *args) {
    (void)module;
    return step(args, 1);
}

PyObject *lp_py_terminate(PyObject *module, PyObject *capsule) {
    (void)module;
    Range *state = PyCapsule_GetPointer(capsule, CAPSULE);
    if (state == NULL) return NULL;
    if (state->decoding || state->ended) {
        PyErr_SetString(PyExc_ValueError, "Encoder is terminated or state is a decoder");
        return NULL;
    }
    if (write_bit(state, (unsigned)(state->low >> 31)) < 0) return NULL;
    while (state->carry) {
        if (write_bit(state, 1) < 0) return NULL;
        --state->carry;
    }
    state->ended = 1;
    return lp_pack_writer(&state->writer);
}

static PyObject *step_pdf(PyObject *args, int decoding) {
    PyObject *capsule, *array;
    Py_ssize_t symbol = -1;
    if (decoding) {
        if (!PyArg_ParseTuple(args, "OO", &capsule, &array)) return NULL;
    } else {
        if (!PyArg_ParseTuple(args, "OOn", &capsule, &array, &symbol)) return NULL;
    }
    Range *state = PyCapsule_GetPointer(capsule, CAPSULE);
    if (state == NULL) return NULL;
    if (state->decoding != decoding) {
        PyErr_SetString(PyExc_ValueError, "Encoder/decoder state mismatch");
        return NULL;
    }
    if (state->ended) {
        PyErr_SetString(decoding ? PyExc_StopIteration : PyExc_ValueError, "Coder is terminated");
        return NULL;
    }
    Py_buffer view;
    if (PyObject_GetBuffer(array, &view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) return NULL;
    Py_ssize_t size = view.len / sizeof(float);
    if (view.ndim != 1 || view.itemsize != sizeof(float) || view.format == NULL ||
        strcmp(view.format, "f") != 0 || size < 1 || size >= LP_TOTAL / 2 ||
        (uintptr_t)view.buf % _Alignof(float) != 0 ||
        (!decoding && (symbol < 0 || symbol >= size))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Invalid float32 probabilities or symbol");
        return NULL;
    }
    if (decoding && state->cdf_size < size + 1) {
        uint32_t *buffer = PyMem_RawRealloc(state->cdf, (size_t)(size + 1) * sizeof(uint32_t));
        if (buffer == NULL) {
            PyBuffer_Release(&view);
            return PyErr_NoMemory();
        }
        state->cdf = buffer;
        state->cdf_size = size + 1;
    }
    uint32_t bounds[2];
    int status;
    /* Retain the GIL: this operation mutates coder-owned scratch space. Input
       buffers must not be mutated by another native thread during the call. */
    if (decoding) status = lp_build_cdf((const float *)view.buf, size, state->cdf);
    else status = lp_encode_bounds((const float *)view.buf, size, symbol, bounds);
    PyBuffer_Release(&view);
    if (status < 0) {
        PyErr_SetString(PyExc_ValueError, "Probabilities must be finite, nonnegative, and nonzero");
        return NULL;
    }
    if (decoding) status = process(state, state->cdf, (size_t)size + 1, &symbol);
    else {
        Py_ssize_t local_symbol = 0;
        status = process(state, bounds, 2, &local_symbol);
    }
    if (status < 0) return NULL;
    if (decoding) return PyLong_FromSsize_t(symbol);
    Py_RETURN_NONE;
}

PyObject *lp_py_encode_pdf(PyObject *module, PyObject *args) {
    (void)module;
    return step_pdf(args, 0);
}

PyObject *lp_py_decode_pdf(PyObject *module, PyObject *args) {
    (void)module;
    return step_pdf(args, 1);
}

/* Read-only view of a decoder's interval for callers that search the CDF themselves (ilogs/vllm_coder.py searches
   on the GPU with the same float64 scaling as process()): (width, position) = (high - low + 1, code - low). */
PyObject *lp_py_decoder_window(PyObject *module, PyObject *capsule) {
    (void)module;
    Range *state = PyCapsule_GetPointer(capsule, CAPSULE);
    if (state == NULL) return NULL;
    if (!state->decoding) {
        PyErr_SetString(PyExc_ValueError, "State is an encoder");
        return NULL;
    }
    return Py_BuildValue("KK", (unsigned long long)(state->high - state->low + 1),
                         (unsigned long long)(state->code - state->low));
}

/* ---- batched interval calls (ilogs v2): the same arithmetic as process() with cdf {0, lo, hi, 2^30} and symbol 1 ---- */

/* Narrow the range to [a, b) of LP_TOTAL. test: decoder only, apply only if the code value lies inside (returns 0 if not).
   Returns 1 applied, 0 outside (test only), -1 error (Python exception set). */
static int narrow(Range *s, int64_t a, int64_t b, int test) {
    if (a < 0 || a >= b || b > (int64_t)LP_TOTAL) {
        if (test) return 0;
        PyErr_SetString(PyExc_ValueError, "Invalid interval");
        return -1;
    }
    uint64_t width = s->high - s->low + 1;
    uint64_t lower = scaled((uint32_t)a, width), upper = scaled((uint32_t)b, width);
    if (test) {
        uint64_t pos = s->code - s->low;
        if (!(lower <= pos && pos < upper)) return 0;
    }
    if (lower >= upper || upper > width) {
        PyErr_SetString(PyExc_ValueError, "Quantized interval collapsed");
        return -1;
    }
    uint64_t old = s->low;
    s->low = old + lower;
    s->high = old + upper - 1;
    return normalize_range(s, old) < 0 ? -1 : 1;
}

static int int64_buffers(Py_buffer *x, Py_buffer *y) {
    if (x->len != y->len || x->len % 8) {
        PyErr_SetString(PyExc_ValueError, "Expected two int64 buffers of equal length");
        return -1;
    }
    return 0;
}

/* encode_bounds(encoder, lo, hi): encode len(lo) intervals [lo[i], hi[i]) (int64 buffers) in one call. */
PyObject *lp_py_encode_bounds(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *cap, *res = NULL;
    Py_buffer lo, hi;
    if (!PyArg_ParseTuple(args, "Oy*y*", &cap, &lo, &hi)) return NULL;
    Range *s = PyCapsule_GetPointer(cap, CAPSULE);
    if (s != NULL && int64_buffers(&lo, &hi) == 0) {
        if (s->decoding || s->ended) {
            PyErr_SetString(PyExc_ValueError, "Encoder is terminated or state is a decoder");
        } else {
            const int64_t *a = lo.buf, *b = hi.buf;
            Py_ssize_t n = lo.len / 8, i = 0;
            for (; i < n; i++)
                if (narrow(s, a[i], b[i], 0) < 0) break;
            if (i == n) res = Py_NewRef(Py_None);
        }
    }
    PyBuffer_Release(&lo);
    PyBuffer_Release(&hi);
    return res;
}

static Range *decoder_at(PyObject *list, Py_ssize_t i) {
    Range *s = PyCapsule_GetPointer(PyList_GET_ITEM(list, i), CAPSULE);
    if (s != NULL && (!s->decoding || s->ended)) {
        PyErr_SetString(PyExc_ValueError, "Not a live decoder");
        return NULL;
    }
    return s;
}

/* decoders_window(decoders, out): out float64[n, 2] = (width, position) of each decoder (as decoder_window). */
PyObject *lp_py_decoders_window(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *caps, *res = NULL;
    Py_buffer out;
    if (!PyArg_ParseTuple(args, "O!w*", &PyList_Type, &caps, &out)) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(caps), i = 0;
    if (out.len != n * 2 * (Py_ssize_t)sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Expected float64 out of shape [n, 2]");
    } else {
        double *o = out.buf;
        for (; i < n; i++) {
            Range *s = decoder_at(caps, i);
            if (s == NULL) break;
            o[2 * i] = (double)(s->high - s->low + 1);
            o[2 * i + 1] = (double)(s->code - s->low);
        }
        if (i == n) res = Py_NewRef(Py_None);
    }
    PyBuffer_Release(&out);
    return res;
}

/* decoders_accept(decoders, cnt, lo, hi): decoder i takes its cnt[i] intervals (consecutive in lo / hi) in order while
   the code value lies inside each; cnt[i] is overwritten with the number taken. int32 cnt (writable), int64 lo / hi. */
PyObject *lp_py_decoders_accept(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *caps, *res = NULL;
    Py_buffer cnt, lo, hi;
    if (!PyArg_ParseTuple(args, "O!w*y*y*", &PyList_Type, &caps, &cnt, &lo, &hi)) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(caps), i = 0, o = 0, total = lo.len / 8;
    if (int64_buffers(&lo, &hi) == 0) {
        if (cnt.len != n * (Py_ssize_t)sizeof(int32_t)) {
            PyErr_SetString(PyExc_ValueError, "Expected int32 cnt of length n");
        } else {
            int32_t *c = cnt.buf;
            const int64_t *a = lo.buf, *b = hi.buf;
            for (; i < n; i++) {
                Range *s = decoder_at(caps, i);
                if (s == NULL) break;
                if (c[i] < 0 || o + c[i] > total) {
                    PyErr_SetString(PyExc_ValueError, "cnt exceeds the intervals given");
                    break;
                }
                int j = 0, r = 1;
                for (; j < c[i] && (r = narrow(s, a[o + j], b[o + j], 1)) == 1; j++);
                if (r < 0) break;
                o += c[i];
                c[i] = j;
            }
            if (i == n) res = Py_NewRef(Py_None);
        }
    }
    PyBuffer_Release(&cnt);
    PyBuffer_Release(&lo);
    PyBuffer_Release(&hi);
    return res;
}
