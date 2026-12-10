/* Usage: host INPUTS.bin OUTPUTS.bin
 * Writes every layer output and the predicted class for each float32 input. */
#include <stdio.h>
#include "cnn.h"

static void dump(const uint8_t *data, int n, void *ctx)
{
    fwrite(data, 1, (size_t)n, (FILE *)ctx);
}

int main(int argc, char **argv)
{
    static float input[CNN_INPUT_VALUES];
    uint8_t scores[CNN_CLASSES];

    if (argc != 3)
        return 2;
    FILE *in = fopen(argv[1], "rb");
    FILE *out = fopen(argv[2], "wb");
    if (!in || !out)
        return 2;
    while (fread(input, sizeof(float), CNN_INPUT_VALUES, in) == CNN_INPUT_VALUES) {
        uint8_t pred = (uint8_t)cnn_predict(input, scores, dump, out);
        fwrite(&pred, 1, 1, out);
    }
    fclose(in);
    return fclose(out) ? 1 : 0;
}
