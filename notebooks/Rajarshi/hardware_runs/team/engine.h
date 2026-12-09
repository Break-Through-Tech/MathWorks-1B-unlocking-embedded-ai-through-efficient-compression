/* A small INT8 inference engine: 2D convolution (1D is height 1), linear, max pool, global average
 * pool. Weights are int8 (per-channel or per-tensor scale), activations uint8, biases int32. */
#ifndef ENGINE_H
#define ENGINE_H

#include <stdint.h>

enum { L_CONV, L_LINEAR, L_MAXPOOL, L_AVGPOOL };

typedef struct {
    uint8_t kind, relu;
    uint16_t in_c, in_h, in_w, out_c, out_h, out_w;
    uint8_t kh, kw, sh, sw, ph, pw;
    int32_t in_zero, out_zero;
    const int8_t *weight;       /* [out_c][in_c][kh][kw] */
    const int32_t *bias;        /* [out_c] */
    const float *mult;          /* [out_c], requantization multipliers */
} layer_t;

/* samples: the 5000 raw readings. Returns the class index (in that model's own class order). */
int model_predict(const float *samples);

#endif
