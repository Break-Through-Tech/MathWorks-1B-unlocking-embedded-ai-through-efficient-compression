/* The pruned 4/4 spectrogram CNN. */
#ifndef CNN_H
#define CNN_H
#include <stdint.h>
#include "model_data.h"

#define CNN_INPUT_VALUES (INPUT_H * INPUT_W)
#define CNN_CLASSES FC_OUT

/* Receives each layer's output. Only the host test uses it. */
typedef void (*cnn_trace_fn)(const uint8_t *data, int n, void *ctx);

/* Returns the predicted class and fills scores. input is a standardized
 * spectrogram, row by row. trace may be NULL. Not reentrant. */
int cnn_predict(const float *input, uint8_t scores[CNN_CLASSES],
                cnn_trace_fn trace, void *ctx);

#endif
