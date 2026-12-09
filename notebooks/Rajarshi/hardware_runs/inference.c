/* Preprocessing (float32) and INT8 inference. The same file is compiled for the Mac check and
 * for the STM32. */
#include <math.h>
#include <stdint.h>
#include "inference.h"
#include "model.h"        /* weights of one model, generated */

_Static_assert(N_BINS == FEATURES, "feature count mismatch");

/* In-place radix-2 FFT of WINDOW complex values */
static void fft(float *d)
{
    for (int i = 1, j = 0; i < WINDOW; i++) {             /* bit-reversal reordering */
        int bit = WINDOW >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float re = d[2 * i], im = d[2 * i + 1];
            d[2 * i] = d[2 * j];  d[2 * i + 1] = d[2 * j + 1];
            d[2 * j] = re;        d[2 * j + 1] = im;
        }
    }
    for (int len = 2; len <= WINDOW; len <<= 1) {
        int step = WINDOW / len;
        for (int start = 0; start < WINDOW; start += len) {
            for (int k = 0; k < len / 2; k++) {
                float wr = twiddle[2 * k * step], wi = twiddle[2 * k * step + 1];
                float *a = &d[2 * (start + k)], *b = &d[2 * (start + k + len / 2)];
                float tr = b[0] * wr - b[1] * wi, ti = b[0] * wi + b[1] * wr;
                b[0] = a[0] - tr;  b[1] = a[1] - ti;
                a[0] += tr;        a[1] += ti;
            }
        }
    }
}

static float mean_of_real(const float *d)
{
    float sum = 0.0f;
    for (int i = 0; i < WINDOW; i++) sum += d[2 * i];
    return sum / WINDOW;
}

void envelope_features(float *work, float *features)
{
    /* 1. z-score */
    float mean = mean_of_real(work), var = 0.0f;
    for (int i = 0; i < WINDOW; i++) var += (work[2 * i] - mean) * (work[2 * i] - mean);
    float std = sqrtf(var / WINDOW);
    for (int i = 0; i < WINDOW; i++) {
        work[2 * i] = (work[2 * i] - mean) / std;
        work[2 * i + 1] = 0.0f;
    }

    /* 2. envelope = |Hilbert transform|: FFT, zero the negative frequencies, inverse FFT */
    fft(work);
    for (int i = 1; i < WINDOW / 2; i++) { work[2 * i] *= 2.0f; work[2 * i + 1] *= 2.0f; }
    for (int i = WINDOW / 2 + 1; i < WINDOW; i++) { work[2 * i] = 0.0f; work[2 * i + 1] = 0.0f; }
    for (int i = 0; i < WINDOW; i++) work[2 * i + 1] = -work[2 * i + 1];   /* inverse = conj, FFT, /N */
    fft(work);
    for (int i = 0; i < WINDOW; i++) {                       /* magnitude ignores the final conj */
        work[2 * i] = sqrtf(work[2 * i] * work[2 * i] + work[2 * i + 1] * work[2 * i + 1]) / WINDOW;
        work[2 * i + 1] = 0.0f;
    }

    /* 3. spectrum of the envelope, 4. bins 1..100, log(1 + x), scale with training statistics */
    mean = mean_of_real(work);
    for (int i = 0; i < WINDOW; i++) work[2 * i] -= mean;
    fft(work);
    for (int k = 0; k < FEATURES; k++) {
        float re = work[2 * (k + 1)], im = work[2 * (k + 1) + 1];
        features[k] = (log1pf(sqrtf(re * re + im * im)) - FEATURE_MEAN) / FEATURE_STD;
    }
}

static uint8_t to_uint8(float value, int zero, int lowest)
{
    long q = lrintf(value) + zero;
    if (q < lowest) q = lowest;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

/* One fully connected layer with integer accumulation. lowest = zero point applies ReLU. */
static void dense(const uint8_t *in, int n_in, int in_zero, const int8_t *w, const int32_t *b,
                  uint8_t *out, int n_out, float mult, int out_zero, int lowest)
{
    for (int o = 0; o < n_out; o++) {
        int32_t acc = b[o];
        for (int i = 0; i < n_in; i++) acc += ((int32_t)in[i] - in_zero) * w[o * n_in + i];
        out[o] = to_uint8((float)acc * mult, out_zero, lowest);
    }
}

int classify(const float *features)
{
    uint8_t x[N_BINS], hidden[N_HIDDEN], code[N_LATENT], logits[N_CLASSES];

    for (int i = 0; i < N_BINS; i++) x[i] = to_uint8(features[i] / INPUT_SCALE, INPUT_ZERO, 0);
    dense(x, N_BINS, INPUT_ZERO, w1, b1, hidden, N_HIDDEN, L1_MULT, L1_ZERO, L1_ZERO);
    dense(hidden, N_HIDDEN, L1_ZERO, w2, b2, code, N_LATENT, L2_MULT, L2_ZERO, 0);
    dense(code, N_LATENT, L2_ZERO, w3, b3, logits, N_CLASSES, L3_MULT, L3_ZERO, 0);

    int best = 0;
    for (int c = 1; c < N_CLASSES; c++) if (logits[c] > logits[best]) best = c;
    return best;
}
