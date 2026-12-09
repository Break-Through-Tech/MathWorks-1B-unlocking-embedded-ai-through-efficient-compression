/* Mac-side check: runs the C pipeline on every test window.
 * Prints one line per window: predicted class, largest feature difference from Python. */
#include <math.h>
#include <stdio.h>
#include "inference.h"

int main(void)
{
    static float samples[WINDOW], work[2 * WINDOW];
    float features[FEATURES], expected[FEATURES];
    FILE *windows = fopen("build/test_windows.bin", "rb");
    FILE *reference = fopen("build/test_features.bin", "rb");
    if (!windows || !reference) return 1;

    while (fread(samples, sizeof(float), WINDOW, windows) == WINDOW) {
        if (fread(expected, sizeof(float), FEATURES, reference) != FEATURES) return 1;
        for (int i = 0; i < WINDOW; i++) work[2 * i] = samples[i];
        envelope_features(work, features);
        float worst = 0.0f;
        for (int i = 0; i < FEATURES; i++) worst = fmaxf(worst, fabsf(features[i] - expected[i]));
        printf("%d %.6f\n", classify(features), worst);
    }
    return 0;
}
