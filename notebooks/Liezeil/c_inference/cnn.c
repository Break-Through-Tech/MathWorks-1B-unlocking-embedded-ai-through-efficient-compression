#include <stddef.h>
#include "cnn.h"
#include "nn.h"

#define TRACE(ptr, n) do { if (trace) trace((ptr), (n), ctx); } while (0)

#define MULT(layer) (layer##_IN_SCALE * layer##_W_SCALE / layer##_OUT_SCALE)

#define GAP_MULT \
    (CONV3_OUT_SCALE / ((float)(CONV3_OUT_H * CONV3_OUT_W) * CONV3_OUT_SCALE))

#define CONV1_N (CONV1_OUT_CH * CONV1_OUT_H * CONV1_OUT_W)
#define POOL1_N (CONV1_OUT_CH * POOL1_OUT_H * POOL1_OUT_W)
#define CONV2_N (CONV2_OUT_CH * CONV2_OUT_H * CONV2_OUT_W)
#define POOL2_N (CONV2_OUT_CH * POOL2_OUT_H * POOL2_OUT_W)
#define CONV3_N (CONV3_OUT_CH * CONV3_OUT_H * CONV3_OUT_W)

/* Layers take turns writing to these two buffers. */
static uint8_t small_buf[CNN_INPUT_VALUES];
static uint8_t large_buf[CONV1_N];

_Static_assert(POOL1_N <= CNN_INPUT_VALUES && POOL2_N <= CNN_INPUT_VALUES &&
               FC_IN <= CNN_INPUT_VALUES, "small_buf too small");
_Static_assert(CONV2_N <= CONV1_N && CONV3_N <= CONV1_N, "large_buf too small");
_Static_assert(FC_IN == CONV3_OUT_CH, "linear layer does not match conv3");

int cnn_predict(const float *input, uint8_t scores[CNN_CLASSES],
                cnn_trace_fn trace, void *ctx)
{
    nn_quantize(input, small_buf, CNN_INPUT_VALUES, INPUT_SCALE, INPUT_ZP);
    TRACE(small_buf, CNN_INPUT_VALUES);

    nn_conv3x3(small_buf, CONV1_IN_CH, INPUT_H, INPUT_W, CONV1_IN_ZP,
               conv1_weight, conv1_bias,
               large_buf, CONV1_OUT_CH, MULT(CONV1), CONV1_OUT_ZP);
    nn_relu(large_buf, CONV1_N, CONV1_OUT_ZP);
    TRACE(large_buf, CONV1_N);

    nn_maxpool2x2(large_buf, CONV1_OUT_CH, CONV1_OUT_H, CONV1_OUT_W, small_buf);
    TRACE(small_buf, POOL1_N);

    nn_conv3x3(small_buf, CONV2_IN_CH, POOL1_OUT_H, POOL1_OUT_W, CONV2_IN_ZP,
               conv2_weight, conv2_bias,
               large_buf, CONV2_OUT_CH, MULT(CONV2), CONV2_OUT_ZP);
    nn_relu(large_buf, CONV2_N, CONV2_OUT_ZP);
    TRACE(large_buf, CONV2_N);

    nn_maxpool2x2(large_buf, CONV2_OUT_CH, CONV2_OUT_H, CONV2_OUT_W, small_buf);
    TRACE(small_buf, POOL2_N);

    nn_conv3x3(small_buf, CONV3_IN_CH, POOL2_OUT_H, POOL2_OUT_W, CONV3_IN_ZP,
               conv3_weight, conv3_bias,
               large_buf, CONV3_OUT_CH, MULT(CONV3), CONV3_OUT_ZP);
    nn_relu(large_buf, CONV3_N, CONV3_OUT_ZP);
    TRACE(large_buf, CONV3_N);

    nn_global_avgpool(large_buf, CONV3_OUT_CH, CONV3_OUT_H, CONV3_OUT_W,
                      CONV3_OUT_ZP, GAP_MULT, small_buf);
    TRACE(small_buf, FC_IN);

    nn_linear(small_buf, FC_IN, FC_IN_ZP, fc_weight, fc_bias,
              scores, FC_OUT, MULT(FC), FC_OUT_ZP);
    TRACE(scores, FC_OUT);

    /* Pick the highest score. Ties go to the first, as in PyTorch. */
    int best = 0;
    for (int i = 1; i < CNN_CLASSES; i++)
        if (scores[i] > scores[best])
            best = i;
    return best;
}
