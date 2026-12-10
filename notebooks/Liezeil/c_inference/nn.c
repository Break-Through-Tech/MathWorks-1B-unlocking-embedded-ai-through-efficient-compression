#include <math.h>
#include "nn.h"

/* Round (ties to even), add the zero point, clamp to 0..255. */
static uint8_t to_u8(float value, int32_t zp)
{
    float lo = (float)(0 - zp);
    float hi = (float)(255 - zp);
    if (value < lo) value = lo;
    if (value > hi) value = hi;
    return (uint8_t)(lrintf(value) + zp);
}

void nn_quantize(const float *in, uint8_t *out, int n, float scale, int32_t zp)
{
    const float inv_scale = 1.0f / scale;
    for (int i = 0; i < n; i++)
        out[i] = to_u8(in[i] * inv_scale, zp);
}

void nn_conv3x3(const uint8_t *in, int in_ch, int in_h, int in_w, int32_t in_zp,
                const int8_t *weights, const int32_t *bias,
                uint8_t *out, int out_ch, float mult, int32_t out_zp)
{
    const int out_h = in_h - 2;
    const int out_w = in_w - 2;

    for (int oc = 0; oc < out_ch; oc++) {
        for (int y = 0; y < out_h; y++) {
            for (int x = 0; x < out_w; x++) {
                int32_t acc = bias[oc];
                const int8_t *w = weights + oc * in_ch * 9;
                for (int ic = 0; ic < in_ch; ic++) {
                    const uint8_t *row = in + (ic * in_h + y) * in_w + x;
                    for (int ky = 0; ky < 3; ky++, row += in_w)
                        for (int kx = 0; kx < 3; kx++)
                            acc += ((int32_t)row[kx] - in_zp) * *w++;
                }
                *out++ = to_u8((float)acc * mult, out_zp);
            }
        }
    }
}

void nn_relu(uint8_t *x, int n, int32_t zp)
{
    for (int i = 0; i < n; i++)
        if (x[i] < zp)
            x[i] = (uint8_t)zp;
}

void nn_maxpool2x2(const uint8_t *in, int ch, int in_h, int in_w, uint8_t *out)
{
    for (int c = 0; c < ch; c++) {
        for (int y = 0; y + 1 < in_h; y += 2) {
            const uint8_t *top = in + (c * in_h + y) * in_w;
            const uint8_t *bottom = top + in_w;
            for (int x = 0; x + 1 < in_w; x += 2) {
                uint8_t m = top[x];
                if (top[x + 1] > m) m = top[x + 1];
                if (bottom[x] > m) m = bottom[x];
                if (bottom[x + 1] > m) m = bottom[x + 1];
                *out++ = m;
            }
        }
    }
}

void nn_global_avgpool(const uint8_t *in, int ch, int h, int w, int32_t zp, float mult,
                       uint8_t *out)
{
    const int n = h * w;
    for (int c = 0; c < ch; c++) {
        int32_t sum = 0;
        for (int i = 0; i < n; i++)
            sum += (int32_t)*in++ - zp;
        out[c] = to_u8((float)sum * mult, zp);
    }
}

void nn_linear(const uint8_t *in, int in_n, int32_t in_zp,
               const int8_t *weights, const int32_t *bias,
               uint8_t *out, int out_n, float mult, int32_t out_zp)
{
    for (int o = 0; o < out_n; o++) {
        int32_t acc = bias[o];
        for (int i = 0; i < in_n; i++)
            acc += ((int32_t)in[i] - in_zp) * *weights++;
        out[o] = to_u8((float)acc * mult, out_zp);
    }
}
