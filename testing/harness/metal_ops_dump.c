/* Executes Metal op encoders on fixed inputs and prints the output bits.
 *
 * Built twice by testing/scripts/metal-ops-diff -- once against the ported library,
 * once against `llama.cpp.zmake`'s -- and the two outputs are diffed: the
 * same driver, the same `.m` files and the same embedded kernels on both
 * sides, so the host layer in `src/ggml/metal/` is the only variable.
 *
 * Why this is needed
 * ------------------
 * `make backend-ops` runs Metal against the CPU with a tolerance, so it
 * cannot tell a reduction split over the wrong thread count from a right
 * one, and its largest ARGMAX row takes two parts of the 256 the
 * two-stage kernel can use. `make node-diff ARGS=--gpu` is exact but reaches
 * only what one decode reaches: nothing there calls TOP_K_MASK, POOL_1D or
 * a MUL_MAT_ID with `-1` ids. `make metal-diff` compares the vtables and
 * dispatches nothing. It covers FLASH_ATTN_EXT over K/V row lists, the contiguous unary and
 * binary kernels' and GLU's threadgroup shapes, MXFP4's `mul_mv`, CONV_2D's
 * implicit GEMM and its split reduction, GATED_DELTA_NET's replay, the
 * `_prec_f32`/`_prec_bf16` mat-mul kernels, NVFP4's `mul_mv` and few-row
 * MMA, NORM + MUL (+ ADD) fused with the norm as the MUL's `src1`,
 * SOFT_MAX/SUM_ROWS/MEAN's one-thread-per-row kernels for rows of at most
 * N_SHORT_ROW_NCOLS, ELU/EXPM1/XIELU's Taylor range, MUL_MAT and
 * MUL_MAT_ID with weight scales (the scale pass after the matmul, skipped
 * MoE slots, a scaled MUL_MAT that must not fuse its ADD), and a fused
 * group whose middle node reads what the node before it writes.
 *
 * Run with the argument `simdgroup` it runs only the cases whose kernel the
 * tensor API decides, for a pass with GGML_METAL_TENSOR_DISABLE set.
 *
 * What a line means
 * -----------------
 * Every `dst` is filled with a sentinel before the graph runs. A fresh
 * buffer is all zeros, and that is the answer `kernel_mul_mm_id_zero` gives
 * -- without the sentinel, dropping its dispatch passes. `untouched=` counts
 * what survived, and the script requires zero of the reference; `supported=`
 * must be 1. A case the backend refuses or a kernel that wrote nothing is a
 * failed gate, not a pass.
 *
 * Quantized weights are block bytes made here, not `ggml_quantize_chunk`'s:
 * the two builds' quantizers do not agree in the last bit, and that would be
 * a difference in the quantizers. See testing/harness/ops_dump.c.
 */

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ggml_backend_t backend;
static struct ggml_context * ctx;
static ggml_backend_buffer_t buffer;

/* The same LCG as testing/harness/vec_golden.c, re-seeded per case. */
static uint64_t rng;

static uint32_t rnd(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (rng >> 33);
}

static float frnd(void) {
    return (float) rnd() / (float) (1u << 30) - 1.0f;
}

static void begin(uint64_t seed) {
    struct ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), NULL, true };
    ctx = ggml_init(ip);
    rng = seed * 2654435761u + 1;
}

static void alloc_all(void) {
    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { fprintf(stderr, "allocation failed\n"); exit(1); }
}

static void fill_floats(struct ggml_tensor * t, float amp) {
    const int64_t n = ggml_nelements(t);
    float * f = malloc(n * sizeof(float));
    for (int64_t i = 0; i < n; i++) f[i] = amp * frnd();
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f, 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_t * h = malloc(n * sizeof(ggml_fp16_t));
        ggml_fp32_to_fp16_row(f, h, n);
        ggml_backend_tensor_set(t, h, 0, n * sizeof(ggml_fp16_t));
        free(h);
    } else if (t->type == GGML_TYPE_BF16) {
        ggml_bf16_t * h = malloc(n * sizeof(ggml_bf16_t));
        ggml_fp32_to_bf16_row(f, h, n);
        ggml_backend_tensor_set(t, h, 0, n * sizeof(ggml_bf16_t));
        free(h);
    } else if (t->type == GGML_TYPE_MXFP4) {
        /* an e8m0 exponent near 2^0, then sixteen bytes of e2m1 pairs */
        const size_t bs = ggml_type_size(t->type);
        const size_t nb = ggml_nbytes(t);
        uint8_t * q = malloc(nb);
        for (size_t i = 0; i < nb; i++) q[i] = (uint8_t) rnd();
        for (size_t i = 0; i + bs <= nb; i += bs) q[i] = (uint8_t) (120 + rnd() % 8);
        ggml_backend_tensor_set(t, q, 0, nb);
        free(q);
    } else if (t->type == GGML_TYPE_NVFP4) {
        /* four UE4M3 sub-block scales near 2^0, then thirty-two bytes of e2m1 pairs */
        const size_t bs = ggml_type_size(t->type);
        const size_t nb = ggml_nbytes(t);
        uint8_t * q = malloc(nb);
        for (size_t i = 0; i < nb; i++) q[i] = (uint8_t) rnd();
        for (size_t i = 0; i + bs <= nb; i += bs) {
            for (size_t j = 0; j < 4; j++) q[i + j] = (uint8_t) (0x30 + rnd() % 16);
        }
        ggml_backend_tensor_set(t, q, 0, nb);
        free(q);
    } else {
        /* q4_0 and q8_0 both open on an fp16 scale */
        const size_t bs = ggml_type_size(t->type);
        const size_t nb = ggml_nbytes(t);
        uint8_t * q = malloc(nb);
        for (size_t i = 0; i < nb; i++) q[i] = (uint8_t) rnd();
        for (size_t i = 0; i + bs <= nb; i += bs) { q[i] = 0x00; q[i + 1] = 0x20; } /* 2^-7 */
        ggml_backend_tensor_set(t, q, 0, nb);
        free(q);
    }
    free(f);
}

static void fill_i32(struct ggml_tensor * t, const int32_t * v) {
    ggml_backend_tensor_set(t, v, 0, ggml_nbytes(t));
}

/* Positive F32 scales near 1, so the scaled product stays in range. */
static void fill_scale(struct ggml_tensor * t) {
    const int64_t n = ggml_nelements(t);
    float * v = malloc(n * sizeof(float));
    for (int64_t i = 0; i < n; i++) v[i] = 0.75f + 0.5f * (float) (rnd() % 1024) / 1024.0f;
    ggml_backend_tensor_set(t, v, 0, n * sizeof(float));
    free(v);
}

/* Cells and picks sometimes out of range, as test_top_k_mask's are: the op skips them. */
static void fill_cells(struct ggml_tensor * t, int32_t range) {
    const int64_t n = ggml_nelements(t);
    int32_t * v = malloc(n * sizeof(int32_t));
    for (int64_t i = 0; i < n; i++) {
        const uint32_t r = rnd() % 16;
        v[i] = r == 0 ? range : r == 1 ? -1 : (int32_t) (rnd() % (uint32_t) range);
    }
    fill_i32(t, v);
    free(v);
}

static uint64_t fnv(const uint8_t * p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 0x100000001b3ull; }
    return h;
}

static void finish(const char * label, struct ggml_tensor * out) {
    const int supported = ggml_backend_supports_op(backend, out);
    const size_t nbytes = ggml_nbytes(out);
    const size_t ts = ggml_type_size(out->type);

    /* The scratch after `dst`, read through the host pointer of a shared
     * buffer. Two-stage ARGMAX sized this region and nothing else says it
     * used it: with the parts written over `dst` instead, the answer only
     * goes wrong if a row's final pass loses a race. */
    const size_t alloc = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(out->buffer), out);
    const size_t extra = alloc - nbytes;
    const int shared = strstr(ggml_backend_buffer_name(out->buffer), "Private") == NULL;
    uint8_t * scratch = shared ? (uint8_t *) out->data + nbytes : NULL;
    if (scratch) memset(scratch, 0xAB, extra);

    uint8_t * sent = malloc(nbytes);
    memset(sent, 0xAB, nbytes);
    uint8_t * got = malloc(nbytes);
    memset(got, 0xAB, nbytes);

    int status = -1;
    if (supported) {
        ggml_backend_tensor_set(out, sent, 0, nbytes);

        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        status = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);

        ggml_backend_tensor_get(out, got, 0, nbytes);
    }

    const uint64_t h = fnv(got, nbytes, 0xcbf29ce484222325ull);
    const uint64_t hs = scratch ? fnv(scratch, extra, 0xcbf29ce484222325ull) : 0;

    size_t untouched = 0;
    for (size_t i = 0; i + ts <= nbytes; i += ts) untouched += memcmp(got + i, sent, ts) == 0;

    printf("%-52s supported=%d status=%d type=%-4s ne=[%lld,%lld,%lld,%lld] untouched=%zu hash=%016llx extra=%zu shash=%016llx",
           label, supported, status, ggml_type_name(out->type),
           (long long) out->ne[0], (long long) out->ne[1], (long long) out->ne[2], (long long) out->ne[3],
           untouched, (unsigned long long) h, extra, (unsigned long long) hs);
    for (size_t i = 0; i < 4 && (i + 1) * ts <= nbytes; i++) {
        uint32_t w = 0;
        memcpy(&w, got + i * ts, ts);
        printf(" %0*x", (int) ts * 2, w);
    }
    printf("\n");

    free(sent);
    free(got);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    buffer = NULL;
    ctx = NULL;
}

/* A row either side of N_ARGMAX_CHUNK, of every part count's edge, and of
 * N_ARGMAX_NPART_MAX (past 256 parts, a part is more than one chunk). */
static void argmax_cases(void) {
    const int64_t ne00s[] = { 100, 4095, 4096, 4097, 5438, 8192, 8193, 65536, 1048576, 1048577, 1228800 };
    const int64_t ne01s[] = { 1, 3, 7 };
    char label[128];

    for (size_t a = 0; a < sizeof ne00s / sizeof *ne00s; a++) {
        for (size_t b = 0; b < sizeof ne01s / sizeof *ne01s; b++) {
            const int64_t ne00 = ne00s[a], ne01 = ne01s[b];

            /* tie 0 is plain, 1 has every row's maximum twice, in two parts */
            for (int tie = 0; tie < 2; tie++) {
                begin(1000 + a * 10 + b * 2 + tie);
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00, ne01);
                struct ggml_tensor * out = ggml_argmax(ctx, x);
                alloc_all();

                float * v = malloc(ne00 * ne01 * sizeof(float));
                for (int64_t i = 0; i < ne00 * ne01; i++) v[i] = frnd();
                if (tie) {
                    for (int64_t r = 0; r < ne01; r++) {
                        v[r * ne00 + (ne00 - 1 - r)] = 2.0f;
                        v[r * ne00 + ne00 / 3 + r] = 2.0f;
                    }
                }
                ggml_backend_tensor_set(x, v, 0, ggml_nbytes(x));
                free(v);

                snprintf(label, sizeof label, "ARGMAX ne00=%lld ne01=%lld tie=%d", (long long) ne00, (long long) ne01, tie);
                finish(label, out);
            }
        }
    }

    /* rows padded apart: `nb01` is not `ne00*4`, and only the kargs say so */
    for (int i = 0; i < 2; i++) {
        const int64_t ne00 = i ? 40000 : 3000, ne01 = 3, pad = 72;
        begin(1500 + i);
        struct ggml_tensor * p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne00 + pad, ne01);
        struct ggml_tensor * x = ggml_view_2d(ctx, p, ne00, ne01, p->nb[1], 0);
        struct ggml_tensor * out = ggml_argmax(ctx, x);
        alloc_all();
        fill_floats(p, 1.0f);
        snprintf(label, sizeof label, "ARGMAX padded rows ne00=%lld", (long long) ne00);
        finish(label, out);
    }
}

struct tkm {
    int64_t n_kv, n_blk, n_pick, n_top, n_extra, nb, nh, ns;
    int score, bcast;
    int64_t mh; /* mask heads: 0 is one, broadcast over `nh` */
};

/* `dst_offs` places `dst` that many bytes into its buffer: nothing but a
 * hand-placed tensor reaches the scalar fill of an even element count. */
static void top_k_mask_case(enum ggml_type type, struct tkm c, size_t dst_offs, uint64_t seed) {
    char label[128];
    begin(seed);

    const int64_t n_pick = c.n_blk ? c.n_pick : c.n_kv;

    struct ggml_tensor * m = c.bcast ? ggml_new_tensor_1d(ctx, type, c.n_kv)
                                     : ggml_new_tensor_4d(ctx, type, c.n_kv, c.nb, c.mh ? c.mh : 1, c.ns);
    struct ggml_tensor * top_k = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, c.n_top, c.nb, c.nh, c.ns);
    struct ggml_tensor * s = c.score ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_pick, c.nb, c.nh, c.ns) : NULL;
    struct ggml_tensor * blocks = c.n_blk ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_blk, n_pick) : NULL;
    struct ggml_tensor * extra = c.n_extra ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, c.n_extra, c.nb, c.nh, c.ns) : NULL;
    struct ggml_tensor * out = ggml_top_k_mask(ctx, m, top_k, s, blocks, extra);

    if (dst_offs) {
        struct ggml_tensor * ins[] = { m, top_k, s, blocks, extra };
        size_t need = 4096 + ggml_nbytes(out);
        for (int i = 0; i < 5; i++) if (ins[i]) need += ggml_nbytes(ins[i]) + 256;
        buffer = ggml_backend_alloc_buffer(backend, need);

        struct ggml_tallocr ta = ggml_tallocr_new(buffer);
        for (int i = 0; i < 5; i++) if (ins[i]) ggml_tallocr_alloc(&ta, ins[i]);

        char * at = (char *) ggml_backend_buffer_get_base(buffer) + ta.offset + dst_offs;
        ggml_backend_tensor_alloc(buffer, out, at);
    } else {
        alloc_all();
    }

    fill_floats(m, 1.0f);
    fill_cells(top_k, (int32_t) n_pick);
    if (s) {
        const int64_t n = ggml_nelements(s);
        float * v = malloc(n * sizeof(float));
        for (int64_t i = 0; i < n; i++) v[i] = rnd() % 4 == 0 ? -INFINITY : frnd();
        ggml_backend_tensor_set(s, v, 0, n * sizeof(float));
        free(v);
    }
    if (blocks) fill_cells(blocks, (int32_t) c.n_kv);
    if (extra) fill_cells(extra, (int32_t) c.n_kv);

    snprintf(label, sizeof label, "TOP_K_MASK %s kv=%lld blk=%lld top=%lld ex=%lld sc=%d %lldx%lldx%lld bc=%d offs=%zu",
             ggml_type_name(type), (long long) c.n_kv, (long long) c.n_blk, (long long) c.n_top, (long long) c.n_extra,
             c.score, (long long) c.nb, (long long) c.nh, (long long) c.ns, c.bcast, dst_offs);
    finish(label, out);
}

static void top_k_mask_cases(void) {
    const enum ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_F32 };
    uint64_t seed = 2000;

    for (int t = 0; t < 2; t++) {
        /* each of the scatter's eight specialisations, even and odd sizes */
        for (int bits = 0; bits < 8; bits++) {
            const int score = bits & 1, has_blk = (bits >> 1) & 1, has_extra = (bits >> 2) & 1;
            struct tkm even = { 256, has_blk ? 4 : 0, 64, 16, has_extra ? 3 : 0, 5, 1, 1, score, 0 };
            struct tkm odd  = { 1001, has_blk ? 3 : 0, 70, 13, has_extra ? 7 : 0, 7, 1, 1, score, 0 };
            top_k_mask_case(types[t], even, 0, seed++);
            top_k_mask_case(types[t], odd, 0, seed++);
        }

        /* the head and stream dimensions, broadcast mask rows */
        struct tkm heads   = { 512, 8, 16, 32, 7, 5, 4, 2, 1, 0 };
        struct tkm bcast   = { 512, 4, 32, 16, 2, 6, 2, 3, 1, 1 };
        /* more kept cells than one threadgroup has threads */
        struct tkm wide    = { 4096, 0, 0, 1500, 300, 3, 1, 1, 0, 0 };
        struct tkm widebl  = { 4096, 4, 1024, 1100, 3, 2, 1, 2, 1, 0 };
        /* one element short of a whole vector, and exactly one */
        struct tkm tiny    = { 3, 0, 0, 2, 0, 1, 1, 1, 0, 0 };
        struct tkm tiny4   = { 4, 0, 0, 2, 1, 1, 1, 1, 1, 0 };
        /* one mask per head, then a mask for each pair of heads */
        struct tkm mheads  = { 512, 8, 16, 32, 7, 5, 4, 2, 1, 0, 4 };
        struct tkm mpairs  = { 512, 0, 0, 32, 0, 5, 4, 2, 0, 0, 2 };
        top_k_mask_case(types[t], mheads, 0, seed++);
        top_k_mask_case(types[t], mpairs, 0, seed++);
        top_k_mask_case(types[t], heads, 0, seed++);
        top_k_mask_case(types[t], bcast, 0, seed++);
        top_k_mask_case(types[t], wide, 0, seed++);
        top_k_mask_case(types[t], widebl, 0, seed++);
        top_k_mask_case(types[t], tiny, 0, seed++);
        top_k_mask_case(types[t], tiny4, 0, seed++);

        /* a fill long enough to still be running when the scatter starts,
         * if nothing holds it back */
        struct tkm big     = { 262144, 0, 0, 64, 16, 48, 1, 1, 0, 0 };
        top_k_mask_case(types[t], big, 0, seed++);

        /* a `dst` off the vector store's alignment, by one element */
        struct tkm even = { 256, 4, 64, 16, 3, 5, 1, 1, 1, 0 };
        top_k_mask_case(types[t], even, ggml_type_size(types[t]), seed++);
        top_k_mask_case(types[t], even, 2 * ggml_type_size(types[t]), seed++);
        top_k_mask_case(types[t], even, 4 * ggml_type_size(types[t]), seed++);
    }
}

/* A threadgroup per output and a window split over its
 * threads: AVG sums in a different order at any other thread count. */
static void pool_1d_cases(void) {
    const int k0s[] = { 1, 2, 3, 31, 32, 33, 255, 256, 257, 700 };
    const int s0s[] = { 1, 2, 5 };
    char label[128];
    uint64_t seed = 3000;

    for (int op = 0; op < 2; op++) {
        for (size_t a = 0; a < sizeof k0s / sizeof *k0s; a++) {
            for (size_t b = 0; b < sizeof s0s / sizeof *s0s; b++) {
                for (int p0 = 0; p0 < 2; p0++) {
                    const int k0 = k0s[a], s0 = s0s[b];
                    if (p0 > k0 / 2) continue;
                    begin(seed++);
                    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k0 + 37, 3, 2);
                    struct ggml_tensor * out = ggml_pool_1d(ctx, x, op == 0 ? GGML_OP_POOL_AVG : GGML_OP_POOL_MAX, k0, s0, p0);
                    alloc_all();
                    fill_floats(x, 1.0f);
                    snprintf(label, sizeof label, "POOL_1D %s k0=%d s0=%d p0=%d", op == 0 ? "avg" : "max", k0, s0, p0);
                    finish(label, out);
                }
            }
        }
    }
}

/* ids with `-1` slots, on the map path (many tokens) and the mul_mv path
 * (one or two), with a token that has no expert at all. `n_used` 9 is the
 * map kernel. */
static void fill_ids(struct ggml_tensor * ids, int n_mats, int skip) {
    const int64_t n_used = ids->ne[0], n_tokens = ids->ne[1];
    int32_t * v = malloc(n_used * n_tokens * sizeof(int32_t));
    for (int64_t t = 0; t < n_tokens; t++) {
        for (int64_t u = 0; u < n_used; u++) {
            int32_t id = (int32_t) (rnd() % (uint32_t) n_mats);
            if (skip && (rnd() % 4 == 0 || t == n_tokens / 2)) id = -1;
            v[t * n_used + u] = id;
        }
    }
    fill_i32(ids, v);
    free(v);
}

static void mul_mat_id_cases(void) {
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 };
    const int n_useds[] = { 1, 2, 4, 9 };
    const int n_tokenss[] = { 1, 2, 7, 33, 130 };
    char label[128];
    uint64_t seed = 4000;

    for (int t = 0; t < 4; t++) {
        for (int u = 0; u < 4; u++) {
            for (int n = 0; n < 5; n++) {
                for (int bcast = 0; bcast < 2; bcast++) {
                    for (int skip = 0; skip < 2; skip++) {
                        const int n_mats = 16, n_used = n_useds[u], n_tokens = n_tokenss[n];
                        begin(seed++);
                        struct ggml_tensor * w = ggml_new_tensor_3d(ctx, types[t], 128, 96, n_mats);
                        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, bcast ? 1 : n_used, n_tokens);
                        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
                        struct ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                        alloc_all();
                        fill_floats(w, 0.5f);
                        fill_floats(x, 1.0f);
                        fill_ids(ids, n_mats, skip);
                        snprintf(label, sizeof label, "MUL_MAT_ID %s used=%d tokens=%d bcast=%d skip=%d",
                                 ggml_type_name(types[t]), n_used, n_tokens, bcast, skip);
                        finish(label, out);
                    }
                }
            }
        }
    }

    /* a row off the 32-element block: its own pipeline, and with a key
     * that drops `bci` the aligned case's would answer */
    for (int t = 0; t < 2; t++) {
        begin(seed++);
        struct ggml_tensor * w = ggml_new_tensor_3d(ctx, types[t], 100, 96, 16);
        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 100, 4, 64);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 64);
        struct ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
        alloc_all();
        fill_floats(w, 0.5f);
        fill_floats(x, 1.0f);
        fill_ids(ids, 16, 1);
        snprintf(label, sizeof label, "MUL_MAT_ID %s k=100", ggml_type_name(types[t]));
        finish(label, out);
    }

    /* `src[1]` precision on the map path: `_prec_f32` takes the simdgroup
     * kernel even where the tensor API is on, `_prec_bf16` rounds `src1`
     * to BF16 (never for MXFP4 or NVFP4 weights, which take the plain
     * kernel). See prec_cases for MUL_MAT. */
    {
        const enum ggml_type ptypes[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_NVFP4 };
        const enum ggml_prec precs[] = { GGML_PREC_F32, GGML_PREC_BF16 };
        for (int t = 0; t < 4; t++) {
            for (int p = 0; p < 2; p++) {
                begin(seed++);
                struct ggml_tensor * w = ggml_new_tensor_3d(ctx, ptypes[t], 128, 96, 8);
                struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 2, 48);
                struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 48);
                /* NVFP4 needs a weight scale (`ggml_needs_scale`) */
                struct ggml_tensor * sa = ggml_needs_scale(ptypes[t]) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : NULL;
                struct ggml_tensor * out = ggml_mul_mat_id_ext(ctx, w, x, ids, sa, NULL);
                ggml_prec_set_src(out, precs[p], 1);
                alloc_all();
                fill_floats(w, 0.5f);
                fill_floats(x, 1.0f);
                fill_ids(ids, 8, 0);
                if (sa) fill_scale(sa);
                snprintf(label, sizeof label, "MUL_MAT_ID %s prec=%s", ggml_type_name(ptypes[t]), p ? "bf16" : "f32");
                finish(label, out);
            }
        }
    }

    for (int skip = 0; skip < 2; skip++) {
        begin(seed++);
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 96, 4, 9);
        struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 96, 16);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 9);
        struct ggml_tensor * out = ggml_add_id(ctx, a, b, ids);
        alloc_all();
        fill_floats(a, 1.0f);
        fill_floats(b, 1.0f);
        fill_ids(ids, 16, skip);
        snprintf(label, sizeof label, "ADD_ID skip=%d", skip);
        finish(label, out);
    }
}

/* The constructor takes F16 and BF16, and `supports_op` says so. */
static void scale_cases(void) {
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    char label[128];

    for (int t = 0; t < 3; t++) {
        for (int n = 0; n < 2; n++) {
            begin(5000 + t * 2 + n);
            struct ggml_tensor * x = ggml_new_tensor_2d(ctx, types[t], n ? 1001 : 1024, 3);
            struct ggml_tensor * out = ggml_scale_bias(ctx, x, 1.5f, 0.25f);
            alloc_all();
            fill_floats(x, 1.0f);
            snprintf(label, sizeof label, "SCALE %s ne0=%lld", ggml_type_name(types[t]), (long long) x->ne[0]);
            finish(label, out);
        }
    }
}

/* FLASH_ATTN_EXT over K/V row lists (`ggml_flash_attn_ext_rows`):
 * each stream attends to its own list of cache rows, `-1` entries padding
 * with a `-inf` mask column. Every path the encoder has for it -- the vec
 * kernel reading rows through the list, the half8x8 and tensor kernels over
 * rows gathered into F16 scratch (quantized KV dequantized first), V a view
 * of K on both -- and the gathered rows themselves, which sit in the hashed
 * scratch. */
struct far {
    enum ggml_type kv;
    int64_t dk, dv, n_batch, n_head, n_head_kv, ne3, n_cache, n_rows;
    int vview, sinks;
};

static void fa_rows_case(struct far c, uint64_t seed) {
    char label[160];
    begin(seed);

    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.dk, c.n_batch, c.n_head, c.ne3);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, c.kv, c.dk, c.n_cache, c.n_head_kv, 1);
    struct ggml_tensor * v = c.vview
        ? ggml_view_4d(ctx, k, c.dv, c.n_cache, c.n_head_kv, 1, k->nb[1], k->nb[2], k->nb[3], 0)
        : ggml_new_tensor_4d(ctx, c.kv, c.dv, c.n_cache, c.n_head_kv, 1);
    struct ggml_tensor * m  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.n_rows, c.n_batch, 1, c.ne3);
    struct ggml_tensor * kr = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_rows, c.ne3);
    struct ggml_tensor * sk = c.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.n_head) : NULL;
    struct ggml_tensor * out = ggml_flash_attn_ext_rows(ctx, q, k, v, m, kr, 1.0f/sqrtf((float) c.dk), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sk);
    alloc_all();

    fill_floats(q, 1.0f);
    fill_floats(k, 1.0f);
    if (!c.vview) fill_floats(v, 1.0f);
    if (sk) fill_floats(sk, 1.0f);

    /* each stream's list: distinct rows, the last eighth padding */
    const int64_t n_pad = c.n_rows / 8;
    int32_t * rows = malloc(c.n_rows * c.ne3 * sizeof(int32_t));
    for (int64_t s = 0; s < c.ne3; s++) {
        for (int64_t i = 0; i < c.n_rows; i++) {
            rows[s * c.n_rows + i] = i < c.n_rows - n_pad ? (int32_t) ((i * 7 + s * 13 + rnd() % 3) % c.n_cache) : -1;
        }
    }
    fill_i32(kr, rows);

    const int64_t nm = ggml_nelements(m);
    float * mf = malloc(nm * sizeof(float));
    for (int64_t s = 0; s < c.ne3; s++) {
        for (int64_t b = 0; b < c.n_batch; b++) {
            for (int64_t i = 0; i < c.n_rows; i++) {
                const int64_t at = (s * c.n_batch + b) * c.n_rows + i;
                mf[at] = rows[s * c.n_rows + i] < 0 || rnd() % 16 == 0 ? -INFINITY : 0.5f * frnd();
            }
        }
    }
    ggml_fp16_t * mh = malloc(nm * sizeof(ggml_fp16_t));
    ggml_fp32_to_fp16_row(mf, mh, nm);
    ggml_backend_tensor_set(m, mh, 0, nm * sizeof(ggml_fp16_t));
    free(mh);
    free(mf);
    free(rows);

    snprintf(label, sizeof label, "FA_ROWS %s dk=%lld dv=%lld b=%lld h=%lld/%lld ne3=%lld rows=%lld vview=%d sinks=%d",
             ggml_type_name(c.kv), (long long) c.dk, (long long) c.dv, (long long) c.n_batch, (long long) c.n_head,
             (long long) c.n_head_kv, (long long) c.ne3, (long long) c.n_rows, c.vview, c.sinks);
    finish(label, out);
}

static void fa_rows_cases(void) {
    const struct far cs[] = {
        /* vec: one query, several, two streams; quantized KV read inline */
        { GGML_TYPE_F16,  128, 128,  1,  8, 2, 1, 1000, 256, 0, 0 },
        { GGML_TYPE_F16,  128, 128,  4,  8, 2, 2, 1000, 512, 0, 0 },
        { GGML_TYPE_Q4_0,  64,  64,  1,  4, 4, 3,  700, 256, 0, 1 },
        { GGML_TYPE_Q8_0, 128, 128,  2,  8, 1, 2, 2000, 768, 0, 0 },
        { GGML_TYPE_F16,  576, 512,  1, 16, 1, 2,  900, 256, 1, 0 },
        /* half8x8 over the gathered rows; quantized KV dequantized first */
        { GGML_TYPE_F16,  128, 128, 32,  8, 2, 1, 1000, 256, 0, 0 },
        { GGML_TYPE_F16,   64,  64, 24,  4, 4, 3,  600, 512, 0, 1 },
        { GGML_TYPE_Q8_0, 128, 128, 20,  8, 2, 2, 1500, 256, 0, 0 },
        { GGML_TYPE_Q4_0,  96,  96, 32,  4, 2, 1,  800, 256, 0, 0 },
        { GGML_TYPE_Q5_0, 128,  96, 21,  4, 2, 1,  800, 256, 0, 0 },
        { GGML_TYPE_F16,  576, 512, 24,  4, 1, 2,  700, 256, 1, 0 },
        { GGML_TYPE_Q8_0, 576, 512, 24,  4, 1, 1,  700, 256, 1, 0 },
        /* the tensor kernel over the gathered rows */
        { GGML_TYPE_F16,  128, 128, 64, 16, 4, 2, 1200, 512, 0, 0 },
        { GGML_TYPE_Q8_0, 128, 128, 33, 32, 8, 1, 1200, 256, 0, 1 },
        { GGML_TYPE_F16,  576, 512, 32, 16, 1, 1,  700, 256, 1, 0 },
    };
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) {
        fa_rows_case(cs[i], 6000 + i);
    }
}

/* The contiguous unary and binary kernels and GLU: a threadgroup
 * of up to 256 threads, and GLU's rows split over
 * several threadgroups. Sizes either side of 256, of the vector width, and
 * of the contiguous kernels' element limits (32768 for unary, 65536 for a
 * one-row broadcast). */
static void elementwise_cases(void) {
    char label[128];
    uint64_t seed = 7000;
    const int64_t ne0s[] = { 1, 3, 4, 100, 255, 256, 257, 1000, 1024, 4099, 16384 };
    const int64_t ne1s[] = { 1, 3 };

    for (size_t a = 0; a < sizeof ne0s / sizeof *ne0s; a++) {
        for (size_t b = 0; b < sizeof ne1s / sizeof *ne1s; b++) {
            const int64_t ne0 = ne0s[a], ne1 = ne1s[b];
            for (int u = 0; u < 3; u++) {
                begin(seed++);
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, u == 2 ? GGML_TYPE_F16 : GGML_TYPE_F32, ne0, ne1);
                struct ggml_tensor * out = u == 0 ? ggml_gelu(ctx, x) : u == 1 ? ggml_neg(ctx, x) : ggml_silu(ctx, x);
                alloc_all();
                fill_floats(x, 3.0f);
                snprintf(label, sizeof label, "UNARY %s %s ne=%lldx%lld", u == 0 ? "gelu" : u == 1 ? "neg" : "silu",
                         ggml_type_name(x->type), (long long) ne0, (long long) ne1);
                finish(label, out);
            }

            /* a one-row broadcast (the contiguous kernel), and a full one */
            for (int bc = 0; bc < 2; bc++) {
                for (int o = 0; o < 2; o++) {
                    begin(seed++);
                    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
                    struct ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bc ? ne0 : ne0, bc ? 1 : ne1);
                    struct ggml_tensor * out = o ? ggml_mul(ctx, x, y) : ggml_add(ctx, x, y);
                    alloc_all();
                    fill_floats(x, 1.0f);
                    fill_floats(y, 1.0f);
                    snprintf(label, sizeof label, "BIN %s bc=%d ne=%lldx%lld", o ? "mul" : "add", bc, (long long) ne0, (long long) ne1);
                    finish(label, out);
                }
            }
            /* a single-element src1 repeated over the row */
            {
                begin(seed++);
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
                struct ggml_tensor * y = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                struct ggml_tensor * out = ggml_add(ctx, x, y);
                alloc_all();
                fill_floats(x, 1.0f);
                fill_floats(y, 1.0f);
                snprintf(label, sizeof label, "BIN add scalar ne=%lldx%lld", (long long) ne0, (long long) ne1);
                finish(label, out);
            }

            /* GLU, fused (one tensor, halves swapped or not) and split */
            for (int g = 0; g < 4; g++) {
                begin(seed++);
                struct ggml_tensor * out;
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g < 2 ? 2 * ne0 : ne0, ne1);
                struct ggml_tensor * y = g >= 2 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : NULL;
                if (g == 0)      out = ggml_swiglu(ctx, x);
                else if (g == 1) out = ggml_geglu_swapped(ctx, x);
                else if (g == 2) out = ggml_swiglu_split(ctx, x, y);
                else             out = ggml_swiglu_oai(ctx, x, y, 1.702f, 7.0f);
                alloc_all();
                fill_floats(x, 2.0f);
                if (y) fill_floats(y, 2.0f);
                snprintf(label, sizeof label, "GLU %s ne=%lldx%lld",
                         g == 0 ? "swiglu" : g == 1 ? "geglu_swapped" : g == 2 ? "swiglu_split" : "swiglu_oai",
                         (long long) ne0, (long long) ne1);
                finish(label, out);
            }
        }
    }

    /* GLU over many rows, so a row split shows across rows too */
    for (int r = 0; r < 2; r++) {
        begin(seed++);
        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * (r ? 6000 : 300), 7, 3);
        struct ggml_tensor * out = ggml_swiglu(ctx, x);
        alloc_all();
        fill_floats(x, 2.0f);
        snprintf(label, sizeof label, "GLU swiglu rows ne0=%d", r ? 6000 : 300);
        finish(label, out);
    }
}

/* MXFP4 `mul_mv` and `mul_mv_id` (no shared memory). */
static void mxfp4_cases(void) {
    char label[128];
    uint64_t seed = 8000;
    const int64_t n_toks[] = { 1, 2, 5, 8 };
    for (size_t i = 0; i < sizeof n_toks / sizeof *n_toks; i++) {
        begin(seed++);
        struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP4, 256, 70);
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, n_toks[i]);
        struct ggml_tensor * out = ggml_mul_mat(ctx, w, x);
        alloc_all();
        fill_floats(w, 1.0f);
        fill_floats(x, 1.0f);
        snprintf(label, sizeof label, "MUL_MAT mxfp4 tokens=%lld", (long long) n_toks[i]);
        finish(label, out);
    }
    for (int skip = 0; skip < 2; skip++) {
        for (int n = 0; n < 2; n++) {
            begin(seed++);
            struct ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 256, 64, 8);
            struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, n ? 2 : 1);
            struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n ? 2 : 1);
            struct ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
            alloc_all();
            fill_floats(w, 1.0f);
            fill_floats(x, 1.0f);
            fill_ids(ids, 8, skip);
            snprintf(label, sizeof label, "MUL_MAT_ID mxfp4 tokens=%d skip=%d", n ? 2 : 1, skip);
            finish(label, out);
        }
    }
}

/* GROUP_NORM (#31852): one threadgroup row per ne03 and the
 * `_strided` kernel for a source whose rows are contiguous but whose planes
 * are not, beside the flat case. */
static void group_norm_cases(void) {
    char label[128];
    uint64_t seed = 9000;
    for (int strided = 0; strided < 2; strided++) {
        for (int ne3 = 1; ne3 <= 3; ne3 += 2) {
            begin(seed++);
            struct ggml_tensor * x = strided
                ? ggml_permute(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 40, 12, 8, ne3), 0, 2, 1, 3)
                : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 40, 8, 12, ne3);
            struct ggml_tensor * out = ggml_group_norm(ctx, x, 4, 1e-6f);
            alloc_all();
            fill_floats(strided ? x->view_src : x, 2.0f);
            snprintf(label, sizeof label, "GROUP_NORM %s ne3=%d", strided ? "strided" : "flat", ne3);
            finish(label, out);
        }
    }
}

/* The unary-gated MoE routing (#31615), fused into one kernel: the
 * sigmoid (GLM) and sqrt(softplus) (DeepSeek-V4) gates, ranked with a
 * selection bias, the weights renormalised by a sum offset by a SCALE's
 * bias or clamped, optionally scaled; and the softmax chain with the
 * SCALE-bias norm. The weights are hashed; the ids are the fused kernel's
 * other output. */
static void topk_moe_gate_cases(void) {
    char label[128];
    uint64_t seed = 9100;
    for (int gate = 0; gate < 3; gate++) {
        for (int norm = 0; norm < 3; norm++) {
            for (int scale = 0; scale < 2; scale++) {
                if (gate == 0 && norm != 2) continue;
                begin(seed++);
                const int64_t n_expert = 64, n_tokens = 5, k = 6;
                struct ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tokens);
                struct ggml_tensor * bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
                struct ggml_tensor * probs  = gate == 0 ? ggml_soft_max(ctx, logits)
                                            : gate == 1 ? ggml_sqrt(ctx, ggml_softplus(ctx, logits))
                                            :             ggml_sigmoid(ctx, logits);
                struct ggml_tensor * scores = gate == 0 ? probs : ggml_add(ctx, probs, bias);
                struct ggml_tensor * sel    = ggml_argsort_top_k(ctx, scores, k);
                struct ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), sel);
                if (norm) {
                    struct ggml_tensor * wr  = ggml_reshape_2d(ctx, w, k, n_tokens);
                    struct ggml_tensor * sum = ggml_sum_rows(ctx, wr);
                    sum = norm == 1 ? ggml_clamp(ctx, sum, 6.103515625e-5f, INFINITY) : ggml_scale_bias(ctx, sum, 1.0f, 1e-20f);
                    w = ggml_reshape_3d(ctx, ggml_div(ctx, wr, sum), 1, k, n_tokens);
                }
                if (scale) w = ggml_scale(ctx, w, 2.5f);
                alloc_all();
                fill_floats(logits, 3.0f);
                fill_floats(bias, 0.5f);
                snprintf(label, sizeof label, "TOPK_MOE gate=%d norm=%d scale=%d", gate, norm, scale);
                finish(label, w);
            }
        }
    }
}

/* CONV_2D's implicit GEMM: the reduction over KW*KH*IC split across
 * threadgroups into the scratch past `dst` (hashed) and summed by a second
 * kernel when the output is small, `nsplit` 1 when it is large or the
 * reduction short. The split count is recomputed from the steps per split,
 * so 20 steps asked for 6 splits take 5, and 144 capped at 32 take 29.
 * Batched images (the tensor kernel's `z` is `N*nsplit`), strides, padding,
 * dilation, F16 and F32 weights, and output channels either side of the
 * simdgroup kernel's 32. */
struct c2d {
    enum ggml_type type;
    int64_t KW, KH, IC, OC, IW, IH, N;
    int s0, s1, p0, p1, d0, d1;
};

static void conv_2d_cases(void) {
    char label[160];
    uint64_t seed = 9200;
    const struct c2d cs[] = {
        /* nsplit 1: a short reduction, then a large output */
        { GGML_TYPE_F16, 3, 3,   3,  16, 33, 29, 1, 1, 1, 1, 1, 1, 1 },
        { GGML_TYPE_F32, 3, 3,   8,  40, 20, 18, 2, 1, 1, 1, 1, 1, 1 },
        { GGML_TYPE_F16, 3, 3,  32,  64, 96, 96, 2, 1, 1, 1, 1, 1, 1 },
        /* nsplit 6, 5 (20 steps), 29 (144 steps, capped at 32) */
        { GGML_TYPE_F16, 3, 3,  64,  40, 16, 16, 1, 1, 1, 1, 1, 1, 1 },
        { GGML_TYPE_F32, 1, 1, 640,  24, 12, 10, 2, 1, 1, 0, 0, 1, 1 },
        { GGML_TYPE_F16, 3, 3, 512,  48,  8,  8, 1, 1, 1, 1, 1, 1, 1 },
        { GGML_TYPE_F32, 3, 3, 512,  20,  9,  7, 3, 1, 1, 1, 1, 1, 1 },
        /* strided, dilated, uneven padding, under both splits */
        { GGML_TYPE_F16, 5, 3,  96,  72, 31, 23, 2, 2, 1, 2, 0, 1, 2 },
        { GGML_TYPE_F32, 3, 5,   7,  33, 40, 37, 1, 2, 3, 1, 2, 2, 1 },
    };
    for (size_t i = 0; i < sizeof cs / sizeof *cs; i++) {
        const struct c2d c = cs[i];
        begin(seed++);
        struct ggml_tensor * k = ggml_new_tensor_4d(ctx, c.type, c.KW, c.KH, c.IC, c.OC);
        struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.IW, c.IH, c.IC, c.N);
        struct ggml_tensor * out = ggml_conv_2d_direct(ctx, k, x, c.s0, c.s1, c.p0, c.p1, c.d0, c.d1);
        alloc_all();
        fill_floats(k, 0.25f);
        fill_floats(x, 1.0f);
        snprintf(label, sizeof label, "CONV_2D %s k=%lldx%lldx%lldx%lld in=%lldx%lldx%lld s=%d,%d p=%d,%d d=%d,%d",
                 ggml_type_name(c.type), (long long) c.KW, (long long) c.KH, (long long) c.IC, (long long) c.OC,
                 (long long) c.IW, (long long) c.IH, (long long) c.N, c.s0, c.s1, c.p0, c.p1, c.d0, c.d1);
        finish(label, out);
    }
}

/* GATED_DELTA_NET's replay (`ggml_gated_delta_net_ext`): the pending
 * tokens of the previous ubatch run first, `n_rep` of them per sequence
 * (none, some, all), and the state written is the one after the replay
 * when `keep`, else the final one. A scalar gate and KDA's per-channel
 * one; K heads shared by pairs of V heads; and the plain op beside it. */
static void gdn_case(int64_t S, int64_t H_k, int64_t H_v, int64_t n_tok, int64_t n_seq, int64_t n_pend,
                     int replay, int keep, int kda, uint64_t seed) {
    char label[160];
    begin(seed);

    const int64_t G = kda ? S : 1;
    struct ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_tok, n_seq);
    struct ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_tok, n_seq);
    struct ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, n_tok, n_seq);
    struct ggml_tensor * g  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G, H_v, n_tok, n_seq);
    struct ggml_tensor * b  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H_v, n_tok, n_seq);
    struct ggml_tensor * s  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H_v, n_seq);
    struct ggml_tensor * pk = replay ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_k, n_pend, n_seq) : NULL;
    struct ggml_tensor * pv = replay ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H_v, n_pend, n_seq) : NULL;
    struct ggml_tensor * pg = replay ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, G, H_v, 2*n_pend, n_seq) : NULL;
    struct ggml_tensor * nr = replay ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seq) : NULL;
    struct ggml_tensor * out = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, pk, pv, pg, nr, keep);
    alloc_all();

    fill_floats(q, 0.5f);
    fill_floats(k, 0.5f);
    fill_floats(v, 1.0f);
    fill_floats(s, 0.5f);

    /* gates in (-0.5, 0], so exp(g) decays; betas in (0, 1) */
    struct ggml_tensor * gates[] = { g, b, pg };
    for (int i = 0; i < 3; i++) {
        if (!gates[i]) continue;
        const int64_t n = ggml_nelements(gates[i]);
        float * f = malloc(n * sizeof(float));
        for (int64_t j = 0; j < n; j++) f[j] = gates[i] == b ? 0.5f + 0.45f * frnd() : -0.25f * (frnd() + 1.0f);
        if (gates[i] == pg) {
            /* the second half of each sequence's rows are betas, in element 0 */
            for (int64_t sq = 0; sq < n_seq; sq++) {
                for (int64_t t = n_pend; t < 2*n_pend; t++) {
                    for (int64_t h = 0; h < H_v; h++) {
                        f[((sq*2*n_pend + t)*H_v + h)*G] = 0.5f + 0.45f * frnd();
                    }
                }
            }
        }
        ggml_backend_tensor_set(gates[i], f, 0, n * sizeof(float));
        free(f);
    }
    if (replay) {
        fill_floats(pk, 0.5f);
        fill_floats(pv, 1.0f);
        int32_t * r = malloc(n_seq * sizeof(int32_t));
        for (int64_t sq = 0; sq < n_seq; sq++) r[sq] = (int32_t) ((sq + seed) % (n_pend + 1));
        fill_i32(nr, r);
        free(r);
    }

    snprintf(label, sizeof label, "GDN S=%lld h=%lld/%lld tok=%lld seq=%lld pend=%lld rep=%d keep=%d kda=%d",
             (long long) S, (long long) H_k, (long long) H_v, (long long) n_tok, (long long) n_seq,
             (long long) n_pend, replay, keep, kda);
    finish(label, out);
}

static void gdn_cases(void) {
    uint64_t seed = 9300;
    const int64_t Ss[] = { 64, 128 };
    for (int a = 0; a < 2; a++) {
        for (int kda = 0; kda < 2; kda++) {
            gdn_case(Ss[a], 2, 4, 5, 3, 0, 0, 0, kda, seed++);
            for (int keep = 0; keep < 2; keep++) {
                gdn_case(Ss[a], 2, 4, 5, 3, 3, 1, keep, kda, seed++);
                gdn_case(Ss[a], 4, 4, 1, 4, 2, 1, keep, kda, seed++);
            }
        }
    }
}

/* MUL_MAT's `src[1]` precision (`ggml_prec_set_src`): `_prec_f32` keeps
 * `src1` in F32 on the simdgroup kernel even where the tensor API is on;
 * `_prec_bf16` rounds it to BF16 -- with the tensor API only for F32
 * weights, without it for all but BF16. Past the few-row MMA kernels' 16
 * rows, either side of the output tile and the 32-element input block. */
static void prec_cases(void) {
    char label[128];
    uint64_t seed = 9400;
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_0 };
    const enum ggml_prec precs[] = { GGML_PREC_F32, GGML_PREC_BF16 };
    /* `bco` is 0 only for the last: the tensor API's tile is 64x128 and
     * decides it even for the simdgroup kernel when the API is on */
    const int64_t shapes[][3] = { { 128, 96, 33 }, { 128, 128, 64 }, { 100, 70, 40 }, { 256, 64, 128 } };
    for (int t = 0; t < 4; t++) {
        for (int p = 0; p < 2; p++) {
            for (int s = 0; s < 4; s++) {
                if (types[t] == GGML_TYPE_Q4_0 && shapes[s][0] % 32 != 0) continue;
                begin(seed++);
                struct ggml_tensor * w = ggml_new_tensor_2d(ctx, types[t], shapes[s][0], shapes[s][1]);
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shapes[s][0], shapes[s][2]);
                struct ggml_tensor * out = ggml_mul_mat(ctx, w, x);
                ggml_prec_set_src(out, precs[p], 1);
                alloc_all();
                fill_floats(w, 0.5f);
                fill_floats(x, 1.0f);
                snprintf(label, sizeof label, "MUL_MAT %s prec=%s %lldx%lldx%lld", ggml_type_name(types[t]),
                         p ? "bf16" : "f32", (long long) shapes[s][0], (long long) shapes[s][1], (long long) shapes[s][2]);
                finish(label, out);
            }
        }
    }
}

/* NVFP4 `mul_mv` (one and two rows), the few-row MMA kernels (3 to 8
 * rows one tile, 9 to 16 two), and `mul_mm` past them; few and many
 * weight rows, so the MMA tiling takes different simdgroup and tile
 * counts, and a broadcast batch. */
static void nvfp4_cases(void) {
    char label[128];
    uint64_t seed = 9500;
    const int64_t n_toks[] = { 1, 2, 3, 8, 9, 16, 17 };
    const int64_t shapes[][2] = { { 256, 70 }, { 1024, 2100 } };
    for (int s = 0; s < 2; s++) {
        for (size_t i = 0; i < sizeof n_toks / sizeof *n_toks; i++) {
            begin(seed++);
            struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, shapes[s][0], shapes[s][1]);
            struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shapes[s][0], n_toks[i]);
            struct ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            struct ggml_tensor * out = ggml_mul_mat_ext(ctx, w, x, sa, NULL);
            alloc_all();
            fill_floats(w, 1.0f);
            fill_floats(x, 1.0f);
            fill_scale(sa);
            snprintf(label, sizeof label, "MUL_MAT nvfp4 %lldx%lld tokens=%lld",
                     (long long) shapes[s][0], (long long) shapes[s][1], (long long) n_toks[i]);
            finish(label, out);
        }
    }
    for (int i = 0; i < 3; i++) {
        const int64_t nt = i == 0 ? 1 : i == 1 ? 2 : 5;
        begin(seed++);
        struct ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, 192, 40, 2);
        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 192, nt, 4);
        struct ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        struct ggml_tensor * out = ggml_mul_mat_ext(ctx, w, x, sa, NULL);
        alloc_all();
        fill_floats(w, 1.0f);
        fill_floats(x, 1.0f);
        fill_scale(sa);
        snprintf(label, sizeof label, "MUL_MAT nvfp4 bcast tokens=%lld", (long long) nt);
        finish(label, out);
    }
}

/* NORM and RMS_NORM fused with the MUL (and ADD) after them where the
 * norm is the MUL's `src1`, and the MUL the ADD's: the encoder must take
 * the fused operand from the other side. A weight the full shape of the
 * norm (it is the MUL's `src0`, so it sets the shape), rows a multiple of
 * four and not. */
static void norm_mul_cases(void) {
    char label[128];
    uint64_t seed = 9600;
    for (int rms = 0; rms < 2; rms++) {
        for (int add = 0; add < 3; add++) {
            for (int odd = 0; odd < 2; odd++) {
                const int64_t ne0 = odd ? 1001 : 512;
                begin(seed++);
                struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, 3, 2);
                struct ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, 3, 2);
                struct ggml_tensor * c = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, 3, 2);
                struct ggml_tensor * n = rms ? ggml_rms_norm(ctx, x, 1e-5f) : ggml_norm(ctx, x, 1e-5f);
                struct ggml_tensor * out = ggml_mul(ctx, w, n);
                /* add 1: the MUL is the ADD's src1 as well; add 2: its src0 */
                if (add == 1) out = ggml_add(ctx, c, out);
                if (add == 2) out = ggml_add(ctx, out, c);
                alloc_all();
                fill_floats(x, 2.0f);
                fill_floats(w, 1.0f);
                fill_floats(c, 1.0f);
                snprintf(label, sizeof label, "NORM_MUL %s src1 add=%d ne0=%lld", rms ? "rms" : "norm", add, (long long) ne0);
                finish(label, out);
            }
        }
    }
}

/* SOFT_MAX, SUM_ROWS and MEAN on rows of at most N_SHORT_ROW_NCOLS (8):
 * one thread per row, 256 rows to a threadgroup, the grid
 * ceil(ne01*ne02/256) x 1 x ne03, and no threadgroup memory; 9 and 12
 * columns are the threadgroup-per-row kernels either side. Row counts
 * either side of 256, heads and streams, an F16 and an F32 mask broadcast
 * over heads, sinks, and ALiBi slopes. */
static void short_row_cases(void) {
    char label[160];
    uint64_t seed = 9700;
    const int64_t ne00s[] = { 1, 2, 3, 4, 5, 7, 8, 9, 12 };
    const int64_t shapes[][3] = { { 1, 1, 1 }, { 255, 1, 1 }, { 256, 1, 1 }, { 257, 1, 2 }, { 37, 7, 3 }, { 300, 4, 1 } };

    for (size_t a = 0; a < sizeof ne00s / sizeof *ne00s; a++) {
        for (size_t b = 0; b < sizeof shapes / sizeof *shapes; b++) {
            const int64_t ne00 = ne00s[a], ne01 = shapes[b][0], ne02 = shapes[b][1], ne03 = shapes[b][2];

            /* 0 plain, 1 F16 mask, 2 F32 mask + sinks, 3 F16 mask + ALiBi */
            for (int v = 0; v < 4; v++) {
                begin(seed++);
                struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne00, ne01, ne02, ne03);
                struct ggml_tensor * m = v == 0 ? NULL
                                       : ggml_new_tensor_4d(ctx, v == 2 ? GGML_TYPE_F32 : GGML_TYPE_F16, ne00, ne01, 1, ne03);
                struct ggml_tensor * sk = v == 2 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne02) : NULL;
                struct ggml_tensor * out = v == 0 ? ggml_soft_max(ctx, x)
                                         : ggml_soft_max_ext(ctx, x, m, 0.75f, v == 3 ? 8.0f : 0.0f);
                if (sk) ggml_soft_max_add_sinks(out, sk);
                alloc_all();
                fill_floats(x, 4.0f);
                if (m) fill_floats(m, 2.0f);
                if (sk) fill_floats(sk, 1.0f);
                snprintf(label, sizeof label, "SOFT_MAX v=%d ne=%lldx%lldx%lldx%lld", v,
                         (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne03);
                finish(label, out);
            }

            for (int mean = 0; mean < 2; mean++) {
                begin(seed++);
                struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne00, ne01, ne02, ne03);
                struct ggml_tensor * out = mean ? ggml_mean(ctx, x) : ggml_sum_rows(ctx, x);
                alloc_all();
                fill_floats(x, 3.0f);
                snprintf(label, sizeof label, "%s ne=%lldx%lldx%lldx%lld", mean ? "MEAN" : "SUM_ROWS",
                         (long long) ne00, (long long) ne01, (long long) ne02, (long long) ne03);
                finish(label, out);
            }
        }
    }

    /* rows padded apart: `nb01` is not `ne00*4` */
    for (int mean = 0; mean < 3; mean++) {
        begin(seed++);
        struct ggml_tensor * p = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 11, 300, 3);
        struct ggml_tensor * x = ggml_view_3d(ctx, p, 5, 300, 3, p->nb[1], p->nb[2], 0);
        struct ggml_tensor * out = mean == 2 ? ggml_soft_max(ctx, ggml_cont(ctx, x)) : mean ? ggml_mean(ctx, x) : ggml_sum_rows(ctx, x);
        alloc_all();
        fill_floats(p, 3.0f);
        snprintf(label, sizeof label, "SHORT padded rows %s", mean == 2 ? "soft_max" : mean ? "mean" : "sum_rows");
        finish(label, out);
    }
}

/* ELU, EXPM1 and XIELU, which the kernels evaluate by a Taylor series
 * near 0 and by `exp` past it: amplitudes inside the series' range, across
 * its edge, and well past it; F32 and F16, contiguous and a row off the
 * vector width. */
static void taylor_unary_cases(void) {
    char label[128];
    uint64_t seed = 9800;
    const float amps[] = { 1e-5f, 0.3f, 0.6f, 4.0f };
    const int64_t ne0s[] = { 1000, 1024 };

    for (int u = 0; u < 3; u++) {
        for (int t = 0; t < 2; t++) {
            if (u == 2 && t == 1) continue; /* XIELU is F32 only */
            for (size_t a = 0; a < sizeof amps / sizeof *amps; a++) {
                for (size_t n = 0; n < sizeof ne0s / sizeof *ne0s; n++) {
                    begin(seed++);
                    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, t ? GGML_TYPE_F16 : GGML_TYPE_F32, ne0s[n], 3);
                    struct ggml_tensor * out = u == 0 ? ggml_elu(ctx, x)
                                             : u == 1 ? ggml_expm1(ctx, x)
                                             :          ggml_xielu(ctx, x, 0.8f, 0.6f, 0.5f, -1e-6f);
                    alloc_all();
                    {
                        /* An F16 input near -0.0611 gives -0.0593, the sentinel's
                         * 0xabab, and would count as untouched: mirror it. */
                        const int64_t ne = ggml_nelements(x);
                        float * f = malloc(ne * sizeof(float));
                        for (int64_t i = 0; i < ne; i++) {
                            f[i] = amps[a] * frnd();
                            if (t && fabsf(f[i] + 0.0611f) < 0.01f) f[i] = -f[i];
                        }
                        if (t) {
                            ggml_fp16_t * h = malloc(ne * sizeof(ggml_fp16_t));
                            ggml_fp32_to_fp16_row(f, h, ne);
                            ggml_backend_tensor_set(x, h, 0, ne * sizeof(ggml_fp16_t));
                            free(h);
                        } else {
                            ggml_backend_tensor_set(x, f, 0, ne * sizeof(float));
                        }
                        free(f);
                    }
                    snprintf(label, sizeof label, "UNARY %s %s amp=%g ne0=%lld", u == 0 ? "elu" : u == 1 ? "expm1" : "xielu",
                             ggml_type_name(x->type), (double) amps[a], (long long) ne0s[n]);
                    finish(label, out);
                }
            }
        }
    }
}

/* MUL_MAT and MUL_MAT_ID with a weight scale (`ggml_mul_mat_ext`,
 * `ggml_mul_mat_id_ext`): a second pass after the matmul multiplies each
 * output by a scalar or a per-channel scale, per expert or per channel
 * and expert for MUL_MAT_ID, leaving skipped (`-1`) slots at zero. Tokens
 * on `mul_mv`, the few-row MMA and `mul_mm` paths, and on MUL_MAT_ID's
 * map path; F32, Q4_0 and NVFP4 weights. A residual ADD after a scaled
 * MUL_MAT is the MUL_MAT + ADD pattern, which must not fuse. */
static void mul_mat_scale_cases(void) {
    char label[160];
    uint64_t seed = 9900;
    const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_NVFP4 };
    const int64_t n_toks[] = { 1, 4, 33 };

    for (int t = 0; t < 3; t++) {
        for (size_t i = 0; i < sizeof n_toks / sizeof *n_toks; i++) {
            /* 0 scalar, 1 per channel, 2 per channel + an F32 scale_b, 3 scalar + residual ADD */
            for (int v = 0; v < 4; v++) {
                begin(seed++);
                struct ggml_tensor * w = ggml_new_tensor_2d(ctx, types[t], 256, 70);
                struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, n_toks[i]);
                struct ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (v == 1 || v == 2) ? 70 : 1);
                struct ggml_tensor * sb = v == 2 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : NULL;
                struct ggml_tensor * r = v == 3 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 70, n_toks[i]) : NULL;
                struct ggml_tensor * out = ggml_mul_mat_ext(ctx, w, x, sa, sb);
                if (r) out = ggml_add(ctx, out, r);
                alloc_all();
                fill_floats(w, 0.5f);
                fill_floats(x, 1.0f);
                fill_scale(sa);
                if (sb) fill_scale(sb);
                if (r) fill_floats(r, 1.0f);
                snprintf(label, sizeof label, "MUL_MAT scaled %s v=%d tokens=%lld", ggml_type_name(types[t]), v, (long long) n_toks[i]);
                finish(label, out);
            }
        }
    }

    /* broadcast batch: the scale pass walks ne[2]*ne[3] */
    for (int i = 0; i < 2; i++) {
        begin(seed++);
        struct ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, 192, 40, 2);
        struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 192, i ? 5 : 1, 4, 3);
        struct ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 40);
        struct ggml_tensor * out = ggml_mul_mat_ext(ctx, w, x, sa, NULL);
        alloc_all();
        fill_floats(w, 1.0f);
        fill_floats(x, 1.0f);
        fill_scale(sa);
        snprintf(label, sizeof label, "MUL_MAT scaled nvfp4 bcast tokens=%d", i ? 5 : 1);
        finish(label, out);
    }

    const int n_useds[] = { 1, 4 };
    const int n_tokenss[] = { 1, 2, 33 };
    for (int t = 0; t < 3; t++) {
        for (int u = 0; u < 2; u++) {
            for (int n = 0; n < 3; n++) {
                /* 0 per tensor, 1 per expert, 2 per channel and expert; skipping or not */
                for (int v = 0; v < 3; v++) {
                    for (int skip = 0; skip < 2; skip++) {
                        const int n_mats = 8, n_used = n_useds[u], n_tokens = n_tokenss[n];
                        begin(seed++);
                        struct ggml_tensor * w = ggml_new_tensor_3d(ctx, types[t], 128, 96, n_mats);
                        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, n_used, n_tokens);
                        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
                        struct ggml_tensor * sa = v == 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1)
                                                : v == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_mats)
                                                :          ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 96, n_mats);
                        struct ggml_tensor * out = ggml_mul_mat_id_ext(ctx, w, x, ids, sa, NULL);
                        alloc_all();
                        fill_floats(w, 0.5f);
                        fill_floats(x, 1.0f);
                        fill_ids(ids, n_mats, skip);
                        fill_scale(sa);
                        snprintf(label, sizeof label, "MUL_MAT_ID scaled %s v=%d used=%d tokens=%d skip=%d",
                                 ggml_type_name(types[t]), v, n_used, n_tokens, skip);
                        finish(label, out);
                    }
                }
            }
        }
    }
}

/* The encoder's per-node debug lines, captured while `capture_graph` is
 * set: "(concurrent)" says no barrier went before the node. */
static int capture_graph = 0;

static void log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level; (void) user_data;
    if (capture_graph && strstr(text, "ggml_metal_op_encode_impl: node[") == text) {
        printf("  graph %s", text + strlen("ggml_metal_op_encode_impl: "));
        return;
    }
    fputs(text, stderr);
}

/* A fused group whose middle node reads what the node before it writes:
 * `w` is a SOFT_MAX's output, and RMS_NORM + MUL(w) + ADD fuses into one
 * kernel. Only the MUL reads `w`; checking the group's last node alone
 * lets the fused kernel run concurrently with the SOFT_MAX still writing
 * it. Measured: that race never showed in the output bits, so the case
 * also prints the encoder's per-node debug lines (GGML_METAL_GRAPH_DEBUG,
 * read when a backend is made), where the missing barrier is a
 * "(concurrent)" on the RMS_NORM. */
static void fused_concurrency_cases(void) {
    char label[128];
    uint64_t seed = 9950;

    ggml_backend_t main_backend = backend;
    setenv("GGML_METAL_GRAPH_DEBUG", "1", 1);
    backend = ggml_backend_metal_init();
    unsetenv("GGML_METAL_GRAPH_DEBUG");
    if (!backend) { fprintf(stderr, "no Metal backend\n"); exit(1); }

    for (int i = 0; i < 4; i++) {
        const int64_t ne0 = i & 1 ? 262144 : 65536, rows = i & 2 ? 8 : 2;
        begin(seed++);
        struct ggml_tensor * z = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
        struct ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
        /* The norm is made first and a spacer after it: the ranges count
         * touching as overlapping, and the norm placed right before the
         * SOFT_MAX's output would serialize the group on its own. */
        struct ggml_tensor * n = ggml_rms_norm(ctx, x, 1e-5f);
        ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
        struct ggml_tensor * w = ggml_soft_max(ctx, z);
        /* the norm as the MUL's src1, so the SOFT_MAX comes first in the graph */
        struct ggml_tensor * out = ggml_add(ctx, ggml_mul(ctx, w, n), c);
        alloc_all();
        fill_floats(z, 4.0f);
        fill_floats(x, 2.0f);
        fill_floats(c, 1.0f);
        snprintf(label, sizeof label, "FUSED_CONCURRENCY ne0=%lld rows=%lld", (long long) ne0, (long long) rows);
        capture_graph = 1;
        finish(label, out);
        capture_graph = 0;
    }

    ggml_backend_free(backend);
    backend = main_backend;
}

int main(int argc, char ** argv) {
    /* line-buffered, so the backend's pipeline log on stderr interleaves with the cases */
    setvbuf(stdout, NULL, _IOLBF, 0);

    ggml_log_set(log_cb, NULL);

    backend = ggml_backend_metal_init();
    if (!backend) { fprintf(stderr, "no Metal backend\n"); return 1; }

    /* `simdgroup`: only the cases whose kernel choice depends on the tensor
     * API, for a run with GGML_METAL_TENSOR_DISABLE set */
    if (argc > 1 && strcmp(argv[1], "simdgroup") == 0) {
        conv_2d_cases();
        prec_cases();
        nvfp4_cases();
        mul_mat_scale_cases();
        ggml_backend_free(backend);
        return 0;
    }

    argmax_cases();
    top_k_mask_cases();
    pool_1d_cases();
    mul_mat_id_cases();
    scale_cases();
    fa_rows_cases();
    elementwise_cases();
    mxfp4_cases();
    group_norm_cases();
    topk_moe_gate_cases();
    conv_2d_cases();
    gdn_cases();
    prec_cases();
    nvfp4_cases();
    norm_mul_cases();
    short_row_cases();
    taylor_unary_cases();
    mul_mat_scale_cases();
    fused_concurrency_cases();

    ggml_backend_free(backend);
    return 0;
}
