#ifndef GPTZIP_BITS_H
#define GPTZIP_BITS_H
#include "core.h"

typedef struct {
    unsigned char *data;
    size_t capacity, count;
} GZWriter;

typedef struct {
    const unsigned char *data;
    size_t position, end;
    unsigned trailing;
} GZReader;

int lp_write_bit(GZWriter *writer, unsigned bit);
int lp_read_bit(GZReader *reader, uint64_t *bit);
PyObject *lp_pack_writer(const GZWriter *writer);
#endif
