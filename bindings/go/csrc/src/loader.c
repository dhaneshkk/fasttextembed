#include "loader.h"
#include "config.h"
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define FTE_MAX_TENSORS 4096u
#define FTE_MAX_FILE    (UINT64_C(1) << 32)

/* 1 if [off, off+len) lies inside a file of `size` bytes (written to avoid overflow). */
static int in_file(uint64_t off, uint64_t len, uint64_t size) {
    return off <= size && len <= size - off;
}

static int entry_ok(const fte_tensor_entry *e, uint64_t size) {
    if (!memchr(e->name, 0, FTE_NAME_MAX)) return 0;
    if (e->ndim < 1 || e->ndim > 4) return 0;
    if (e->dtype != FTE_DT_F32 && e->dtype != FTE_DT_F16) return 0;
    uint64_t n = e->dtype == FTE_DT_F32 ? 4 : 2;
    if (e->offset % 4 != 0) return 0;
    for (int d = 0; d < e->ndim; d++) {
        if (e->shape[d] <= 0) return 0;
        n *= (uint64_t)e->shape[d];     /* no overflow: n <= size <= 2^32, shape < 2^31 */
        if (n > size) return 0;
    }
    return n == e->nbytes && in_file(e->offset, e->nbytes, size);
}

int fte_weights_open(const char *path, fte_weights *w) {
    memset(w, 0, sizeof *w);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) { close(fd); return -1; }
    if (st.st_size < (off_t)sizeof(fte_header)) { close(fd); return -2; }
    if ((uint64_t)st.st_size > FTE_MAX_FILE) { close(fd); return -2; }
    size_t size = (size_t)st.st_size;
    void *m = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return -1;

    const fte_header *h = (const fte_header *)m;
    int rc = 0;
    if (h->magic != FTE_MAGIC || h->version != FTE_VERSION) {
        rc = -2;
    } else if (h->hidden != FTE_HIDDEN || h->layers != FTE_LAYERS || h->heads != FTE_HEADS ||
               h->intermediate != FTE_INTERMEDIATE || h->vocab != FTE_VOCAB ||
               h->max_pos != FTE_MAX_POS || h->type_vocab != FTE_TYPE_VOCAB) {
        rc = -3;
    } else if (h->n_tensors == 0 || h->n_tensors > FTE_MAX_TENSORS || h->table_offset % 8 != 0 ||
               !in_file(h->table_offset, (uint64_t)h->n_tensors * sizeof(fte_tensor_entry), size)) {
        rc = -2;
    } else {
        const fte_tensor_entry *t = (const fte_tensor_entry *)((const char *)m + h->table_offset);
        for (uint32_t i = 0; i < h->n_tensors && rc == 0; i++)
            if (!entry_ok(&t[i], size)) rc = -2;
        w->table = t;
    }
    if (rc != 0) {
        munmap(m, size);
        memset(w, 0, sizeof *w);
        return rc;
    }
    w->map = m;
    w->map_size = size;
    w->hdr = h;
    return 0;
}

void fte_weights_close(fte_weights *w) {
    if (w->map) munmap(w->map, w->map_size);
    memset(w, 0, sizeof *w);
}

static const fte_tensor_entry *find(const fte_weights *w, const char *name) {
    for (uint32_t i = 0; i < w->hdr->n_tensors; i++)
        if (strncmp(w->table[i].name, name, FTE_NAME_MAX) == 0) return &w->table[i];
    return NULL;
}

const void *fte_weight(const fte_weights *w, const char *name) {
    const fte_tensor_entry *e = find(w, name);
    return e ? (const char *)w->map + e->offset : NULL;
}

const void *fte_weight_checked(const fte_weights *w, const char *name, int dtype,
                               int rows, int cols) {
    const fte_tensor_entry *e = find(w, name);
    if (!e || e->dtype != dtype || e->shape[0] != rows) return NULL;
    if (cols == 0 ? e->ndim != 1 : (e->ndim != 2 || e->shape[1] != cols)) return NULL;
    return (const char *)w->map + e->offset;
}
