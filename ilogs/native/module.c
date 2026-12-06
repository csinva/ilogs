#include "core.h"

static PyMethodDef methods[] = {
    {"build_cdf", lp_py_build_cdf, METH_O,
     "Construct immutable native-endian uint32 cumulative probabilities."},
    {"encoder_new", lp_py_encoder_new, METH_NOARGS, "Create a binary 32-bit encoder."},
    {"decoder_new", lp_py_decoder_new, METH_VARARGS, "Create a binary 32-bit decoder."},
    {"encode", lp_py_encode, METH_VARARGS, "Encode one symbol under an integer CDF."},
    {"decode", lp_py_decode, METH_VARARGS, "Decode one symbol under an integer CDF."},
    {"encode_pdf", lp_py_encode_pdf, METH_VARARGS, "Encode directly from float32 probabilities."},
    {"decode_pdf", lp_py_decode_pdf, METH_VARARGS, "Decode using reusable CDF storage."},
    {"terminate", lp_py_terminate, METH_O, "Terminate the encoder."},
    {"decoder_window", lp_py_decoder_window, METH_O, "Decoder (width, position) for an external CDF search."},
    {"encode_bounds", lp_py_encode_bounds, METH_VARARGS, "Encode many [lo, hi) intervals (int64 buffers) in one call."},
    {"decoders_window", lp_py_decoders_window, METH_VARARGS, "(width, position) of many decoders into a float64 [n, 2] buffer."},
    {"decoders_accept", lp_py_decoders_accept, METH_VARARGS, "Each decoder takes its intervals while the code lies inside."},
    {"drafter_new", lp_py_drafter_new, METH_VARARGS, "N-gram drafter for speculative unzip (k, int32 orders)."},
    {"drafter_step", lp_py_drafter_step, METH_VARARGS, "Append new tokens to streams, then draft for each."},
    {"drafter_stats", lp_py_drafter_stats, METH_O, "(rounds, proposed) of a drafter."},
    {"simulate", lp_py_simulate, METH_VARARGS, "Lockstep speculative-unzip rounds per segment with the drafter."},
    {"dedup_parse", lp_py_dedup_parse, METH_VARARGS, "Greedy token-level dedup parse (ilogs.dedup)."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_native",
    .m_doc = "Exact CPU arithmetic coding kernels; fast-math is forbidden.",
    .m_size = -1,
    .m_methods = methods
};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&module);
}
