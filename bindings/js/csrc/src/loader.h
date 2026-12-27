#ifndef FTE_LOADER_H
#define FTE_LOADER_H
#include "fte_format.h"
#include <stddef.h>

typedef struct {
    void *map;
    size_t map_size;
    const fte_header *hdr;
    const fte_tensor_entry *table;
} fte_weights;

/* returns 0 ok, -1 io, -2 malformed file, -3 arch mismatch.
 *
 * The whole file structure is validated here: the header and tensor table must lie inside
 * the file, and every tensor must have a sane shape and a byte range that lies inside the
 * file. A truncated or corrupt file is therefore an error, never an out-of-bounds read. */
int  fte_weights_open(const char *path, fte_weights *w);
void fte_weights_close(fte_weights *w);

/* Returns a pointer into the mmap, or NULL if the name is missing. The caller must know the
 * tensor's dtype; prefer fte_weight_checked. */
const void *fte_weight(const fte_weights *w, const char *name);

/* Same, but also NULL unless the tensor has exactly this dtype and shape.
 * Pass cols = 0 for a 1-D tensor. */
const void *fte_weight_checked(const fte_weights *w, const char *name, int dtype,
                               int rows, int cols);

#endif
