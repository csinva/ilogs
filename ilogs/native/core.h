#ifndef GPTZIP_CORE_H
#define GPTZIP_CORE_H
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

#define LP_TOTAL UINT32_C(1073741824)

/* Keep arithmetic order identical to the frozen float64 NumPy profile. */
PyObject *lp_py_build_cdf(PyObject *module, PyObject *arg);

PyObject *lp_py_encoder_new(PyObject *module, PyObject *arg);
PyObject *lp_py_decoder_new(PyObject *module, PyObject *arg);
PyObject *lp_py_encode(PyObject *module, PyObject *args);
PyObject *lp_py_decode(PyObject *module, PyObject *args);
PyObject *lp_py_terminate(PyObject *module, PyObject *arg);

int lp_build_cdf(const float *pdf, Py_ssize_t size, uint32_t *cdf);
int lp_encode_bounds(const float *pdf, Py_ssize_t size, Py_ssize_t symbol, uint32_t *bounds);
PyObject *lp_py_encode_pdf(PyObject *module, PyObject *args);
PyObject *lp_py_decode_pdf(PyObject *module, PyObject *args);
PyObject *lp_py_decoder_window(PyObject *module, PyObject *capsule);
PyObject *lp_py_encode_bounds(PyObject *module, PyObject *args);
PyObject *lp_py_decoders_window(PyObject *module, PyObject *args);
PyObject *lp_py_decoders_accept(PyObject *module, PyObject *args);
PyObject *lp_py_drafter_new(PyObject *module, PyObject *args);
PyObject *lp_py_drafter_step(PyObject *module, PyObject *args);
PyObject *lp_py_drafter_stats(PyObject *module, PyObject *capsule);
PyObject *lp_py_simulate(PyObject *module, PyObject *args);
PyObject *lp_py_dedup_parse(PyObject *module, PyObject *args);

#endif
