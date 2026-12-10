/* INT8 layers. Tensors are CHW uint8, weights int8 (zero point 0), biases int32. */
#ifndef NN_H
#define NN_H
#include <stdint.h>

void nn_quantize(const float *in, uint8_t *out, int n, float scale, int32_t zp);

/* 3x3, stride 1, no padding.
 * mult = input_scale * weight_scale / output_scale */
void nn_conv3x3(const uint8_t *in, int in_ch, int in_h, int in_w, int32_t in_zp,
                const int8_t *weights, const int32_t *bias,
                uint8_t *out, int out_ch, float mult, int32_t out_zp);

/* In place. zp stands for 0.0. */
void nn_relu(uint8_t *x, int n, int32_t zp);

/* 2x2, stride 2. */
void nn_maxpool2x2(const uint8_t *in, int ch, int in_h, int in_w, uint8_t *out);

/* Average of each channel. mult = scale / (h * w * scale), not 1 / (h * w),
 * so that .5 values round like PyTorch. */
void nn_global_avgpool(const uint8_t *in, int ch, int h, int w, int32_t zp, float mult,
                       uint8_t *out);

void nn_linear(const uint8_t *in, int in_n, int32_t in_zp,
               const int8_t *weights, const int32_t *bias,
               uint8_t *out, int out_n, float mult, int32_t out_zp);

#endif
