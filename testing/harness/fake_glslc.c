/*
 * A stand-in for `glslc`, for testing/scripts/vk-gen-diff.
 *
 * **Not a port.** It writes its own argument list, one per line, as the
 * "SPIR-V" at `-o`, so the generated `.cpp` embeds the exact command line
 * each generator ran; with `-MF` it writes a make-style dependency line
 * naming the output, which the generators rewrite. `FAKE_GLSLC_FAIL`, when
 * set, makes every output whose path contains it fail: exit 2 with a line
 * on stderr. Deterministic, unlike `glslc -O`.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *out = NULL;
    const char *mf = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out = argv[++i];
        } else if (strcmp(argv[i], "-MF") == 0 && i + 1 < argc) {
            mf = argv[++i];
        }
    }
    if (out == NULL || argc < 4) {
        fprintf(stderr, "fake glslc: no -o\n");
        return 1;
    }

    const char *fail = getenv("FAKE_GLSLC_FAIL");
    if (fail != NULL && fail[0] != '\0' && strstr(out, fail) != NULL) {
        fprintf(stderr, "fake glslc: refusing %s\n", out);
        return 2;
    }

    FILE *f = fopen(out, "wb");
    if (f == NULL) {
        fprintf(stderr, "fake glslc: cannot write %s\n", out);
        return 1;
    }
    for (int i = 0; i < argc; i++) {
        fprintf(f, "%s\n", argv[i]);
    }
    fclose(f);

    if (mf != NULL) {
        FILE *d = fopen(mf, "wb");
        if (d == NULL) {
            fprintf(stderr, "fake glslc: cannot write %s\n", mf);
            return 1;
        }
        /* argv[3] is the input path in both generators' command lines */
        fprintf(d, "%s: %s\n", out, argv[3]);
        fclose(d);
    }
    return 0;
}
