#ifndef INFERENCE_H
#define INFERENCE_H

#include "twiddle.h"      /* WINDOW and the FFT table, generated */

#define FEATURES 100

/* work holds 2*WINDOW floats as (real, imaginary) pairs. Put the WINDOW readings in the real
 * parts (work[0], work[2], ...); the buffer is overwritten. */
void envelope_features(float *work, float *features);

/* Returns the class: 0 InnerRaceFault, 1 Normal, 2 OuterRaceFault */
int classify(const float *features);

#endif
