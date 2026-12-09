/* Mac-side check: prints the predicted class for every test window. */
#include <stdio.h>
#include "engine.h"

int main(void)
{
    static float samples[5000];
    FILE *windows = fopen("build/test_windows.bin", "rb");
    if (!windows) return 1;
    while (fread(samples, sizeof(float), 5000, windows) == 5000) printf("%d\n", model_predict(samples));
    return 0;
}
