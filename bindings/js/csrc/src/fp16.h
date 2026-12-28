#ifndef FTE_FP16_H
#define FTE_FP16_H
#include <stdint.h>
#include <string.h>

/* Raw IEEE-754 half stored as 16 bits. */
typedef unsigned short fte_f16;

#if defined(__aarch64__)
/* Hardware conversion is baseline on arm64. */
static inline float fte_h2f(fte_f16 h) {
    __fp16 v;
    memcpy(&v, &h, sizeof v);
    return (float)v;
}
#else
/* Software IEEE half -> float (WebAssembly, and x86 without F16C). Branch-free, so that
 * compilers can vectorize loops over it. */
static inline float fte_h2f(fte_f16 h) {
    uint32_t bits = (uint32_t)(h & 0x7fffu) << 13;
    float f;
    memcpy(&f, &bits, 4);
    f *= 0x1p112f;                                /* rebias the exponent; exact, also for subnormals */
    memcpy(&bits, &f, 4);
    bits |= f >= 65536.0f ? 0x7f800000u : 0u;     /* inf / nan */
    bits |= (uint32_t)(h & 0x8000u) << 16;
    memcpy(&f, &bits, 4);
    return f;
}
#endif

#endif
