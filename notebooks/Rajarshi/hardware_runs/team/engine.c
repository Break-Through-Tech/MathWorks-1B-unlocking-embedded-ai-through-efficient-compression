/* The same file is compiled for the Mac check and for the STM32. model.h is generated per model. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "engine.h"
#include "model.h"

#define SIGNAL_LEN 5000

/* All activations live here. Each conv/linear layer writes to the opposite end from its input. */
static uint8_t arena[ARENA_BYTES];

static uint8_t to_uint8(float value, int32_t zero, int32_t lowest)
{
    long q = lrintf(value) + zero;
    if (q < lowest) q = lowest;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

#ifdef PREP_SPECTROGRAM
/* 128-point frames, hop 64, as scipy.signal.spectrogram(mode="magnitude") with its defaults.
 * Only one frame is held in floating point at a time. */
#define FRAME 128
#define HOP 64
#define BINS (FRAME / 2 + 1)
#define FRAMES ((SIGNAL_LEN - FRAME) / HOP + 1)

static void fft128(float *d)
{
    for (int i = 1, j = 0; i < FRAME; i++) {
        int bit = FRAME >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float re = d[2 * i], im = d[2 * i + 1];
            d[2 * i] = d[2 * j];  d[2 * i + 1] = d[2 * j + 1];
            d[2 * j] = re;        d[2 * j + 1] = im;
        }
    }
    for (int len = 2; len <= FRAME; len <<= 1) {
        int step = FRAME / len;
        for (int start = 0; start < FRAME; start += len) {
            for (int k = 0; k < len / 2; k++) {
                float wr = spec_twiddle[2 * k * step], wi = spec_twiddle[2 * k * step + 1];
                float *a = &d[2 * (start + k)], *b = &d[2 * (start + k + len / 2)];
                float tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
                b[0] = a[0] - tr;  b[1] = a[1] - ti;
                a[0] += tr;        a[1] += ti;
            }
        }
    }
}

static int prepare_input(const float *samples)
{
    float frame[2 * FRAME];
    for (int t = 0; t < FRAMES; t++) {
        float mean = 0.0f;
        for (int i = 0; i < FRAME; i++) {
            frame[2 * i] = (samples[t * HOP + i] - SIG_MEAN) / SIG_STD;
            frame[2 * i + 1] = 0.0f;
            mean += frame[2 * i];
        }
        mean /= FRAME;
        for (int i = 0; i < FRAME; i++) frame[2 * i] = (frame[2 * i] - mean) * spec_window[i];
        fft128(frame);
        for (int f = 0; f < BINS; f++) {
            float mag = sqrtf(frame[2 * f] * frame[2 * f] + frame[2 * f + 1] * frame[2 * f + 1]) * SPEC_SCALE;
            float value = (log1pf(mag) - SPEC_MEAN) / SPEC_STD;
            arena[f * FRAMES + t] = to_uint8(value / INPUT_SCALE, INPUT_ZERO, 0);
        }
    }
    return BINS * FRAMES;
}
#else
static int prepare_input(const float *samples)
{
    for (int i = 0; i < SIGNAL_LEN; i++)
        arena[i] = to_uint8((samples[i] - SIG_MEAN) / SIG_STD / INPUT_SCALE, INPUT_ZERO, 0);
    return SIGNAL_LEN;
}
#endif

static void convolve(const layer_t *l, const uint8_t *in, uint8_t *out)
{
    int plane = l->in_h * l->in_w, kernel = l->kh * l->kw;
    for (int oc = 0; oc < l->out_c; oc++) {
        const int8_t *w = l->weight + oc * l->in_c * kernel;
        for (int oy = 0; oy < l->out_h; oy++) {
            int y0 = oy * l->sh - l->ph;
            int ky_from = y0 < 0 ? -y0 : 0;
            int ky_to = l->in_h - y0 < l->kh ? l->in_h - y0 : l->kh;
            for (int ox = 0; ox < l->out_w; ox++) {
                int x0 = ox * l->sw - l->pw;
                int kx_from = x0 < 0 ? -x0 : 0;
                int kx_to = l->in_w - x0 < l->kw ? l->in_w - x0 : l->kw;
                int32_t acc = l->bias[oc];
                for (int ic = 0; ic < l->in_c; ic++) {
                    for (int ky = ky_from; ky < ky_to; ky++) {
                        const uint8_t *row = in + ic * plane + (y0 + ky) * l->in_w + x0;
                        const int8_t *wr = w + (ic * l->kh + ky) * l->kw;
                        for (int kx = kx_from; kx < kx_to; kx++)
                            acc += ((int32_t)row[kx] - l->in_zero) * wr[kx];
                    }
                }
                *out++ = to_uint8((float)acc * l->mult[oc], l->out_zero, l->relu ? l->out_zero : 0);
            }
        }
    }
}

static void full(const layer_t *l, const uint8_t *in, uint8_t *out)
{
    for (int o = 0; o < l->out_c; o++) {
        int32_t acc = l->bias[o];
        for (int i = 0; i < l->in_c; i++) acc += ((int32_t)in[i] - l->in_zero) * l->weight[o * l->in_c + i];
        out[o] = to_uint8((float)acc * l->mult[o], l->out_zero, l->relu ? l->out_zero : 0);
    }
}

/* Both pooling layers may run in place: an output is never written ahead of the inputs still needed */
static void max_pool(const layer_t *l, const uint8_t *in, uint8_t *out)
{
    for (int c = 0; c < l->out_c; c++)
        for (int oy = 0; oy < l->out_h; oy++)
            for (int ox = 0; ox < l->out_w; ox++) {
                uint8_t best = 0;
                for (int ky = 0; ky < l->kh; ky++)
                    for (int kx = 0; kx < l->kw; kx++) {
                        uint8_t v = in[(c * l->in_h + oy * l->sh + ky) * l->in_w + ox * l->sw + kx];
                        if (v > best) best = v;
                    }
                *out++ = best;
            }
}

static void global_average(const layer_t *l, const uint8_t *in, uint8_t *out)
{
    int plane = l->in_h * l->in_w;
    for (int c = 0; c < l->in_c; c++) {
        uint32_t sum = 0;
        for (int i = 0; i < plane; i++) sum += in[c * plane + i];
        out[c] = (uint8_t)lrintf((float)sum / (float)plane);
    }
}

int model_predict(const float *samples)
{
    uint8_t *data = arena;
    prepare_input(samples);

    for (int n = 0; n < N_LAYERS; n++) {
        const layer_t *l = &layers[n];
        int out_size = l->out_c * l->out_h * l->out_w;
        if (l->kind == L_MAXPOOL || l->kind == L_AVGPOOL) {
            if (l->kind == L_MAXPOOL) max_pool(l, data, data);
            else global_average(l, data, data);
            /* data held at the far end must stay flush with the end after shrinking, otherwise the
             * next layer's output (written from the start) could overwrite it */
            if (data != arena) {
                memmove(arena + ARENA_BYTES - out_size, data, (size_t)out_size);
                data = arena + ARENA_BYTES - out_size;
            }
            continue;
        }
        uint8_t *next = (data == arena) ? arena + ARENA_BYTES - out_size : arena;
        if (l->kind == L_CONV) convolve(l, data, next);
        else full(l, data, next);
        data = next;
    }

    int best = 0;
    for (int c = 1; c < N_CLASSES; c++) if (data[c] > data[best]) best = c;
    return best;
}
