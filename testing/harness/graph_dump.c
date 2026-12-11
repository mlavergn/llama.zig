/* Dumps the structure a ggml op constructor produces, for diffing two builds.
 *
 * Token parity says "the model answered differently" and nothing more. This
 * says "node 47, ggml_rope_ext, op_params[5] differs" -- before any arithmetic
 * runs, so a shape or parameter mistake is named rather than inferred.
 *
 * Built twice by testing/scripts/graph-diff: once against the ported libraries, once
 * against the reference. Identical output means the ported constructors build
 * the same graphs the C ones do.
 *
 * Scope is the constructors that *compute* something -- a shape, a stride, an
 * op_params slot. Pure getters are covered by unit tests against golden values
 * taken from the C, which is a cross-check this cannot improve on.
 */

#include "ggml.h"

#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static struct ggml_context * ctx;

/* Declared in ggml-impl.h (#30206), which is not a public
 * header; both libraries export them. Copied from ggml-impl.h:138, 141. */
void ggml_rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow,
                              bool truncate, float dims[2]);
bool ggml_rope_get_truncate(const struct ggml_tensor * a);

/* Prints everything a backend reads off a node. op_params is dumped whole
 * because slot *position* is what goes wrong -- a value in the wrong index
 * looks fine in isolation. */
static void dump(const char * label, const struct ggml_tensor * t) {
    printf("%-28s op=%-22s type=%-8s ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu]",
           label, ggml_op_name(t->op), ggml_type_name(t->type),
           (long long) t->ne[0], (long long) t->ne[1],
           (long long) t->ne[2], (long long) t->ne[3],
           t->nb[0], t->nb[1], t->nb[2], t->nb[3]);

    printf(" params=");
    for (size_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        printf("%08x", ((const int32_t *) t->op_params)[i]);
    }

    /* Which inputs are wired, and in which slot. ggml_set_rows deliberately
     * uses an unusual order, so the pattern itself is worth recording. */
    printf(" src=");
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        printf("%c", t->src[i] ? '1' : '0');
    }

    printf(" view=%c flags=%d\n", t->view_src ? '1' : '0', t->flags);
}

#define D(expr) dump(#expr, (expr))

/* Runs `fn` in a forked child and reports whether it aborted: the C's
 * GGML_ASSERTs are part of what a constructor does, and an assertion the port
 * dropped would let it build a node the C refuses. */
static void dies(const char * label, void (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        freopen("/dev/null", "w", stderr);
        fn();
        _exit(0);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    printf("%-28s %s\n", label, WIFSIGNALED(st) ? "aborted" : "returned");
}

/* Which of `cand` sits in each source slot: `dump` records only whether a
 * slot is set, so two same-shaped inputs swapped between slots would pass.
 * '-' is an empty slot, '?' a tensor not in `cand`. */
static void wiring(const char * label, const struct ggml_tensor * t, const struct ggml_tensor * const * cand, int n) {
    printf("%-28s wiring=", label);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        int k = -1;
        for (int j = 0; j < n; j++) {
            if (t->src[i] == cand[j]) { k = j; break; }
        }
        if (!t->src[i]) printf("-");
        else if (k < 0) printf("?");
        else printf("%c", 'a' + k);
    }
    printf("\n");
}

/* (#30135): a negative offset passed through `size_t` would wrap
 * into an out-of-bounds `int32_t` slot; `ggml_acc_impl` asserts it. */
static void acc_negative_offset(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_acc(ctx, a, b, 32, 128, 128, (size_t) -4);
}
static void acc_offset_limit(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_acc(ctx, a, b, 32, 128, 128, (size_t) 1 << 30);
}
static void acc_offset_below_limit(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    ggml_acc_inplace(ctx, a, b, 32, 128, 128, ((size_t) 1 << 30) - 4);
}

/* `ggml_scale_impl` asserts `ggml_is_contiguous_rows`. A permutation that keeps dim 0 builds; one
 * that moves it does not. */
static void scale_permuted_rows(void) {
    ggml_scale(ctx, ggml_permute(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 2), 0, 2, 1, 3), 2.0f);
}
static void scale_transposed(void) {
    ggml_scale(ctx, ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4)), 2.0f);
}

/* Every GGML_ASSERT of `ggml_top_k_mask`, each from a call that is otherwise
 * valid. */
#define TKM_MASK(t)  ggml_new_tensor_4d(ctx, (t), 64, 2, 1, 1)
#define TKM_TOP()    ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 8, 4, 3, 2)
#define TKM_SCORE(t) ggml_new_tensor_4d(ctx, (t), 16, 4, 3, 2)
#define TKM_BLOCKS() ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 16)
#define TKM_EXTRA()  ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 4, 3, 2)
static void tkm_ok(void)            { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), TKM_SCORE(GGML_TYPE_F32), TKM_BLOCKS(), TKM_EXTRA()); }
static void tkm_mask_type(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_BF16), TKM_TOP(), NULL, NULL, NULL); }
static void tkm_mask_strided(void)  { ggml_top_k_mask(ctx, ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 64)), TKM_TOP(), NULL, NULL, NULL); }
static void tkm_top_type(void)      { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 4, 3, 2), NULL, NULL, NULL); }
static void tkm_bcast1(void)        { ggml_top_k_mask(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 1, 1), TKM_TOP(), NULL, NULL, NULL); }
static void tkm_bcast2(void)        { ggml_top_k_mask(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 1, 2, 1), TKM_TOP(), NULL, NULL, NULL); }
static void tkm_bcast3(void)        { ggml_top_k_mask(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 1, 1, 3), TKM_TOP(), NULL, NULL, NULL); }
static void tkm_score_type(void)    { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), TKM_SCORE(GGML_TYPE_F16), NULL, NULL); }
static void tkm_score_ne1(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 5, 3, 2), NULL, NULL); }
static void tkm_score_ne2(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 4, 1, 2), NULL, NULL); }
static void tkm_score_ne3(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 4, 3, 1), NULL, NULL); }
static void tkm_blocks_type(void)   { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16), NULL); }
static void tkm_blocks_ne2(void)    { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 4, 16, 2), NULL); }
static void tkm_blocks_ne3(void)    { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 4, 16, 1, 2), NULL); }
static void tkm_blocks_score(void)  { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), TKM_SCORE(GGML_TYPE_F32), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 15), NULL); }
static void tkm_extra_type(void)    { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, NULL, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 4, 3, 2)); }
static void tkm_extra_ne1(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, NULL, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 5, 3, 2)); }
static void tkm_extra_ne2(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, NULL, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 4, 1, 2)); }
static void tkm_extra_ne3(void)     { ggml_top_k_mask(ctx, TKM_MASK(GGML_TYPE_F32), TKM_TOP(), NULL, NULL, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, 4, 3, 1)); }

/* `ggml_prec_get_src` asserts its index; `idx` is out of range on each side. */
static struct ggml_tensor * prec_node;
static void prec_idx_negative(void) { ggml_prec_get_src(prec_node, -1); }
static void prec_idx_past_end(void) { ggml_prec_get_src(prec_node, GGML_MAX_SRC); }

/* `ggml_new_tensor_impl` takes a view's strides and bounds the view by
 * the bytes those strides reach (`ggml_nbytes`), not by
 * its element count. Overlapping rows near the end of the source build;
 * gapped rows that run past it, and an element count that fits while the
 * strides do not, no longer do. `ggml_view_impl` also refuses strides over a
 * source that is not contiguous along dim 0. */
static void view_overlap_tail(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    /* 4 rows of 8 at a 4-float stride: 128 bytes of elements, 80 reached */
    ggml_view_2d(ctx, a, 8, 4, 16, 32);
}
static void view_gap_past_end(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    /* 2 rows of 8 at a 112-byte stride: 64 bytes of elements, 144 reached */
    ggml_view_2d(ctx, a, 8, 2, 112, 0);
}
static void view_gap_fits(void) {
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_view_2d(ctx, a, 8, 2, 64, 0);
}
static void view_transposed_src(void) {
    struct ggml_tensor * a = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4));
    ggml_view_2d(ctx, a, 2, 2, 8, 0);
}
static void view_1d_transposed_src(void) {
    struct ggml_tensor * a = ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4));
    ggml_view_1d(ctx, a, 4, 0);
}
static void view_4d_past_end(void) {
    struct ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 4, 4, 2, 2);
    ggml_view_4d(ctx, a, 4, 4, 2, 2, 8, 32, 72, 0);
}

/* `ggml_roll` bounds each shift on both sides instead of through
 * `abs`, which is undefined for INT_MIN. */
static void roll_int_min(void) {
    ggml_roll(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4), -2147483647 - 1, 0, 0, 0);
}
static void roll_neg_edge(void) {
    ggml_roll(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4), -7, -3, 0, 0);
}
static void roll_neg_ne(void) {
    ggml_roll(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4), 0, -4, 0, 0);
}

/* Every GGML_ASSERT `ggml_flash_attn_ext_impl` adds for `kv_rows`,
 * each from a call that is otherwise valid. */
#define FAR_Q()    ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 3)
#define FAR_KV()   ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 1)
#define FAR_MASK() ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 4, 1, 3)
#define FAR_ROWS() ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 3)
static void far_ok(void)         { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), FAR_ROWS(), 0.125f, 0.0f, 0.0f); }
static void far_no_mask(void)    { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), NULL, FAR_ROWS(), 0.125f, 0.0f, 0.0f); }
static void far_mask_ne0(void)   { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 3), 0.125f, 0.0f, 0.0f); }
static void far_rows_type(void)  { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 3), 0.125f, 0.0f, 0.0f); }
static void far_rows_strided(void) { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_transpose(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 32)), 0.125f, 0.0f, 0.0f); }
static void far_rows_ne1(void)   { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 2), 0.125f, 0.0f, 0.0f); }
static void far_rows_ne2(void)   { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 32, 3, 2), 0.125f, 0.0f, 0.0f); }
static void far_rows_ne3(void)   { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), FAR_KV(), FAR_MASK(), ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 32, 3, 1, 2), 0.125f, 0.0f, 0.0f); }
static void far_k_ne3(void)      { ggml_flash_attn_ext_rows(ctx, FAR_Q(), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 3), FAR_KV(), FAR_MASK(), FAR_ROWS(), 0.125f, 0.0f, 0.0f); }
static void far_v_ne3(void)      { ggml_flash_attn_ext_rows(ctx, FAR_Q(), FAR_KV(), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 3), FAR_MASK(), FAR_ROWS(), 0.125f, 0.0f, 0.0f); }
/* without kv_rows the q/k ne[3] check stays as it was */
static void fa_k_ne3(void)       { ggml_flash_attn_ext(ctx, FAR_Q(), FAR_KV(), FAR_KV(), NULL, 0.125f, 0.0f, 0.0f); }

/* v1.1.0's constructors: each GGML_ASSERT the port must keep. */
static void sleep_negative(void) { ggml_sleep(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4), -1); }
static void tri_i32(void) { ggml_tri(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, 4), GGML_TRI_TYPE_LOWER); }
static void set_rows_q8(void) {
    ggml_set_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 16), ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 4),
                  ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4));
}

/* A flash attention the indexed bias may attach to: 4 queries, 2 streams. */
static struct ggml_tensor * fab_node(void) {
    struct ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 2);
    struct ggml_tensor * kk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 2);
    struct ggml_tensor * vv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 2);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 4, 1, 2);
    return ggml_flash_attn_ext(ctx, q, kk, vv, mask, 0.125f, 0.0f, 0.0f);
}
static void fab_ok(void)         { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fab_one_null(void)   { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), NULL); }
static void fab_table_f16(void)  { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fab_table_ne2(void)  { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 4), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 4)); }
static void fab_idx_ne0(void)    { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 16, 8)); }
static void fab_idx_i64(void)    { ggml_flash_attn_ext_add_indexed_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I64, 32, 8)); }
static void fab_no_mask(void) {
    struct ggml_tensor * fa = ggml_flash_attn_ext(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 2),
        ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 2), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 2), NULL, 0.125f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_indexed_bias(fa, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8));
}

/* The gated delta net's replay inputs: S_v = 16, H = 4, 3 tokens, 2 sequences, 5 pending. */
#define GDN_Q()  ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 4, 3, 2)
#define GDN_G()  ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 4, 3, 2)
#define GDN_S()  ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 2)
#define GDN_PK() ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 4, 5, 2)
#define GDN_PG() ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 4, 10, 2)
#define GDN_NR() ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2)
static void gdn_replay_ok(void)   { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), GDN_NR(), true); }
static void gdn_keep_alone(void)  { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), NULL, NULL, NULL, NULL, true); }
static void gdn_partial(void)     { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), NULL, GDN_NR(), false); }
/* pend_gb's ne[0] matches g's, so only its ne[2] (n_pend, not 2*n_pend) is wrong. */
static void gdn_pend_gb_ne2(void) { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 4, 5, 2), GDN_NR(), false); }
static void gdn_n_rep_f32(void)   { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2), false); }
static void gdn_n_rep_ne(void)    { ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3), false); }

/* v1.1.1's constructors: the scaled matmuls, the FA sink and bias setters,
 * internal ops. Each GGML_ASSERT (and GGML_ABORT) the port must keep. */
#define MM_W(t)  ggml_new_tensor_2d(ctx, (t), 64, 16)
#define MM_X()   ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 5)
#define MM_S1()  ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1)
static void mm_f8_plain(void)       { ggml_mul_mat(ctx, MM_W(GGML_TYPE_F8_E4M3), MM_X()); }
static void mm_nvfp4_plain(void)    { ggml_mul_mat(ctx, MM_W(GGML_TYPE_NVFP4), MM_X()); }
static void mm_ext_f8_noscale(void) { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F8_E4M3), MM_X(), NULL, MM_S1()); }
static void mm_ext_ok(void)         { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F8_E4M3), MM_X(), MM_S1(), NULL); }
static void mm_ext_b_f8(void)       { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 64, 5), NULL, NULL); }
static void mm_ext_sa_f16(void)     { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), MM_X(), ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1), NULL); }
static void mm_ext_sb_f16(void)     { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), MM_X(), NULL, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1)); }
static void mm_ext_sa_len(void)     { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), MM_X(), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 15), NULL); }
static void mm_ext_sa_2d(void)      { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), MM_X(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 2), NULL); }
static void mm_ext_sb_vec(void)     { ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), MM_X(), NULL, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5)); }
#define MMID_AS(t) ggml_new_tensor_3d(ctx, (t), 64, 16, 4)
#define MMID_B()   ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, 3)
#define MMID_IDS() ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3)
static void mmid_f8_plain(void)     { ggml_mul_mat_id(ctx, MMID_AS(GGML_TYPE_F8_E4M3), MMID_B(), MMID_IDS()); }
static void mmid_ext_noscale(void)  { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F8_E4M3), MMID_B(), MMID_IDS(), NULL, NULL); }
static void mmid_ext_ok(void)       { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F8_E4M3), MMID_B(), MMID_IDS(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4), MM_S1()); }
static void mmid_ext_b_f8(void)     { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 64, 2, 3), MMID_IDS(), NULL, NULL); }
static void mmid_ext_sa_i32(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1), NULL); }
static void mmid_ext_sb_f16(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), NULL, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 1)); }
static void mmid_ext_sa_len(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3), NULL); }
static void mmid_ext_sa_ch3(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 16, 4, 2), NULL); }
static void mmid_ext_sa_ch1(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 15, 4), NULL); }
static void mmid_ext_sb_ch(void)    { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), NULL, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4)); }
static void mmid_ext_sb_len(void)   { ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), MMID_B(), MMID_IDS(), NULL, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5)); }

/* FA: q must have contiguous rows and 16-byte-aligned outer strides. */
static void fa_q_rows(void) {
    ggml_flash_attn_ext(ctx, ggml_permute(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 64, 8, 1), 1, 0, 2, 3),
                        FAR_KV(), FAR_KV(), NULL, 0.125f, 0.0f, 0.0f);
}
static void fa_q_nb1(void) {
    ggml_flash_attn_ext(ctx, ggml_view_4d(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64*4*8*3), 64, 4, 8, 1, 66*4, 66*4*4, 66*4*4*8, 0),
                        FAR_KV(), FAR_KV(), NULL, 0.125f, 0.0f, 0.0f);
}
static void fa_q_nb2(void) {
    ggml_flash_attn_ext(ctx, ggml_view_4d(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64*4*8*3), 64, 4, 8, 1, 64*4, 64*4*4 + 4, (64*4*4 + 4)*8, 0),
                        FAR_KV(), FAR_KV(), NULL, 0.125f, 0.0f, 0.0f);
}
static void fa_q_nb3(void) {
    ggml_flash_attn_ext(ctx, ggml_view_4d(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64*4*8*3*2), 64, 4, 8, 2, 64*4, 64*4*4, 64*4*4*8 + 4, 0),
                        ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 2), ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 2), NULL, 0.125f, 0.0f, 0.0f);
}
static void fa_sinks_twice(void) {
    struct ggml_tensor * fa = fab_node();
    ggml_flash_attn_ext_set_sinks(fa, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8));
    ggml_flash_attn_ext_set_sinks(fa, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8));
}
static void fa_sinks_ne(void)       { ggml_flash_attn_ext_set_sinks(fab_node(), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4)); }
static void fa_sinks_f16(void)      { ggml_flash_attn_ext_set_sinks(fab_node(), ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 8)); }
static void fa_sinks_null_add(void) { ggml_flash_attn_ext_set_sinks(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), NULL); }
static void fa_sinks_not_fa(void)   { ggml_flash_attn_ext_set_sinks(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8)); }
static void fsb_ok(void)            { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fsb_clear(void)         { ggml_flash_attn_ext_set_bias(fab_node(), NULL, NULL); }
static void fsb_dense(void)         { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4, 2, 2), NULL); }
static void fsb_idx_only(void)      { ggml_flash_attn_ext_set_bias(fab_node(), NULL, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fsb_bins0(void)         { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 0, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fsb_heads(void)         { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 4, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fsb_ne3(void)           { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 5, 8, 8, 2), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8)); }
static void fsb_idx_3d(void)        { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 32, 4, 2)); }
static void fsb_idx_ne1(void)       { ggml_flash_attn_ext_set_bias(fab_node(), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 4)); }
static void fsb_not_fa(void)        { ggml_flash_attn_ext_set_bias(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), NULL, NULL); }
static void fsb_bias_strided(void) {
    ggml_flash_attn_ext_set_bias(fab_node(), ggml_view_3d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 6, 8, 8), 5, 8, 8, 6*4, 6*4*8, 0),
                                 ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8));
}
static void fsb_mask_f32(void) {
    struct ggml_tensor * fa = fab_node();
    fa->src[3] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4, 1, 2);
    ggml_flash_attn_ext_set_bias(fa, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8));
}
static void fsb_no_v(void) {
    struct ggml_tensor * fa = fab_node();
    fa->src[2] = NULL;
    ggml_flash_attn_ext_set_bias(fa, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8));
}
/* With kv_rows the mask (and the indices) run over the rows. */
static struct ggml_tensor * fsb_rows_node(struct ggml_tensor * rows) {
    struct ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 2);
    struct ggml_tensor * kk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 1);
    struct ggml_tensor * vv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 1);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 24, 4, 1, 2);
    return ggml_flash_attn_ext_rows(ctx, q, kk, vv, mask, rows, 0.125f, 0.0f, 0.0f);
}
static void fsb_rows_ok(void) {
    ggml_flash_attn_ext_set_bias(fsb_rows_node(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 2)),
                                 ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 8));
}
static void fsb_rows_idx_kv(void) {
    ggml_flash_attn_ext_set_bias(fsb_rows_node(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 2)),
                                 ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 40, 8));
}
static void fsb_rows_mutated(void) {
    struct ggml_tensor * fa = fsb_rows_node(ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 2));
    fa->src[5] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 1);
    ggml_flash_attn_ext_set_bias(fa, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 24, 8));
}

/* Internal ops: a custom op with no function, its id in userdata. */
static void custom_no_id(void) {
    struct ggml_tensor * args[1] = { ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8) };
    ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 1, 1, 1, args, 1, NULL, 1, NULL);
}
static void custom_inplace_no_id(void) {
    struct ggml_tensor * args[1] = { ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8) };
    ggml_custom_inplace(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8), args, 1, NULL, 1, NULL);
}
static void custom_fn(struct ggml_tensor * dst, int ith, int nth, void * userdata) { (void) dst; (void) ith; (void) nth; (void) userdata; }

/* ggml-backend-impl.h: which ops `get_alloc_size` may size past `ggml_nbytes`. */
bool ggml_op_alloc_size_may_expand(enum ggml_op op);

int main(void) {
    /* Line-buffered, so a constructor that aborts leaves every line before it
     * in the file and graph-diff can name the one that died. */
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct ggml_init_params p = { 256u * 1024u * 1024u, NULL, true /*no_alloc*/ };
    ctx = ggml_init(p);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return 1; }

    /* Fixed shapes, chosen to satisfy each constructor's assertions and to make
     * a wrong dimension visible rather than coincidentally right. */
    struct ggml_tensor * a2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * b2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    struct ggml_tensor * row  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 1);
    struct ggml_tensor * a3   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 2);
    struct ggml_tensor * a4   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 8, 2);
    struct ggml_tensor * sq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 8);
    struct ggml_tensor * vec  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
    struct ggml_tensor * scal = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    puts("=== tensor creation ===");
    D(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 32));
    D(ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 4));
    D(ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 8, 4, 2));
    D(ggml_new_tensor_4d(ctx, GGML_TYPE_Q6_K, 256, 4, 2, 1));
    D(ggml_dup_tensor(ctx, a2));
    D(ggml_view_tensor(ctx, a2));

    puts("=== elementwise ===");
    D(ggml_add(ctx, a2, b2));
    D(ggml_add(ctx, a2, row));          /* broadcast */
    D(ggml_add_inplace(ctx, a2, b2));
    D(ggml_acc(ctx, a2, vec, 32, 64, 96, 16));
    dies("ggml_acc offset -4", acc_negative_offset);
    dies("ggml_acc offset 1<<30", acc_offset_limit);
    dies("ggml_acc offset (1<<30)-4", acc_offset_below_limit);
    D(ggml_sub(ctx, a2, b2));
    D(ggml_mul(ctx, a2, b2));
    D(ggml_div(ctx, a2, b2));
    D(ggml_sqr(ctx, a2));
    D(ggml_sqrt(ctx, a2));
    D(ggml_log(ctx, a2));
    D(ggml_sin(ctx, a2));
    D(ggml_cos(ctx, a2));

    puts("=== reductions ===");
    D(ggml_sum(ctx, a3));
    D(ggml_sum_rows(ctx, a3));
    D(ggml_mean(ctx, a3));
    D(ggml_argmax(ctx, a2));
    D(ggml_count_equal(ctx, a2, b2));
    D(ggml_cumsum(ctx, a2));

    puts("=== broadcast and concat ===");
    D(ggml_repeat(ctx, row, a2));
    D(ggml_repeat_4d(ctx, a2, 16, 8, 1, 1));
    D(ggml_repeat_back(ctx, a2, row));
    D(ggml_concat(ctx, a3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 3), 2));

    puts("=== activations ===");
    D(ggml_relu(ctx, a2));
    D(ggml_gelu(ctx, a2));
    D(ggml_silu(ctx, a2));
    D(ggml_tanh(ctx, a2));
    D(ggml_sigmoid(ctx, a2));
    D(ggml_hardswish(ctx, a2));
    D(ggml_relu_inplace(ctx, a2));
    D(ggml_xielu(ctx, a2, 0.5f, 1.5f, 0.25f, 1e-6f));
    D(ggml_leaky_relu(ctx, a2, 0.01f, false));
    D(ggml_silu_back(ctx, a2, b2));
    D(ggml_sigmoid_back(ctx, a2, b2));
    {
        const struct ggml_tensor * c[] = { a2, b2 };
        wiring("ggml_sigmoid_back(a2, b2)", ggml_sigmoid_back(ctx, a2, b2), c, 2);
    }

    puts("=== gated linear units ===");
    D(ggml_swiglu(ctx, a2));
    D(ggml_swiglu_swapped(ctx, a2));
    D(ggml_swiglu_split(ctx, a2, b2));
    D(ggml_geglu(ctx, a2));
    D(ggml_reglu(ctx, a2));
    D(ggml_geglu_erf(ctx, a2));
    D(ggml_geglu_quick(ctx, a2));
    D(ggml_swiglu_oai(ctx, a2, b2, 1.702f, 7.0f));

    puts("=== normalisation ===");
    D(ggml_norm(ctx, a2, 1e-5f));
    D(ggml_rms_norm(ctx, a2, 1e-5f));
    D(ggml_rms_norm_back(ctx, a2, b2, 1e-5f));
    D(ggml_group_norm(ctx, a4, 4, 1e-6f));
    D(ggml_l2_norm(ctx, a2, 1e-5f));

    puts("=== matmul and scale ===");
    D(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16), a2));
    D(ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 16),
                        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4)));
    D(ggml_out_prod(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8),
                         ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6, 8)));
    D(ggml_scale(ctx, a2, 2.5f));
    D(ggml_scale_bias(ctx, a2, 2.5f, -1.25f));
    D(ggml_scale(ctx, ggml_permute(ctx, a3, 0, 2, 1, 3), 2.5f));
    dies("scale permuted rows", scale_permuted_rows);
    dies("scale transposed", scale_transposed);

    puts("=== layout ===");
    D(ggml_reshape_1d(ctx, a2, 32));
    D(ggml_reshape_2d(ctx, a2, 4, 8));
    D(ggml_reshape_3d(ctx, a2, 4, 4, 2));
    D(ggml_reshape_4d(ctx, a2, 2, 2, 2, 4));
    D(ggml_cont(ctx, a2));
    D(ggml_cont_2d(ctx, a2, 4, 8));
    D(ggml_cast(ctx, a2, GGML_TYPE_F16));
    D(ggml_cpy(ctx, a2, b2));
    D(ggml_view_1d(ctx, a2, 8, 32));
    D(ggml_view_2d(ctx, a2, 8, 2, a2->nb[1], a2->nb[1]));
    D(ggml_view_3d(ctx, a3, 8, 2, 2, a3->nb[1], a3->nb[2], 0));
    D(ggml_view_4d(ctx, a4, 16, 8, 4, 1, a4->nb[1], a4->nb[2], a4->nb[3], 0));
    D(ggml_permute(ctx, a4, 1, 2, 0, 3));
    D(ggml_transpose(ctx, a2));
    D(ggml_set(ctx, a2, vec, 32, 64, 96, 16));
    D(ggml_set_1d(ctx, a2, vec, 16));
    D(ggml_set_2d(ctx, a2, vec, 32, 16));

    puts("=== gather and mask ===");
    {
        struct ggml_tensor * tbl = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 100);
        struct ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 7);
        D(ggml_get_rows(ctx, tbl, ids));
        struct ggml_tensor * dst  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 100);
        struct ggml_tensor * data = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
        struct ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        D(ggml_set_rows(ctx, dst, data, idx));
    }
    D(ggml_diag(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8)));
    D(ggml_clamp(ctx, a2, -1.5f, 2.5f));

    puts("=== softmax ===");
    {
        struct ggml_tensor * logits = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 8, 4);
        struct ggml_tensor * mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 32);
        D(ggml_soft_max(ctx, logits));
        D(ggml_soft_max_ext(ctx, logits, mask, 0.125f, 8.0f));
        D(ggml_soft_max_ext_back(ctx, logits, logits, 0.125f, 8.0f));
    }

    puts("=== rope ===");
    {
        struct ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 32, 6);
        struct ggml_tensor * pos   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6);
        struct ggml_tensor * freqs = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        int sections[4] = { 16, 24, 24, 0 };
        D(ggml_rope(ctx, q, pos, 128, GGML_ROPE_TYPE_NEOX));
        D(ggml_rope_ext(ctx, q, pos, freqs, 128, GGML_ROPE_TYPE_NEOX, 4096,
                        500000.0f, 0.5f, 1.0f, 0.75f, 32.0f, 1.0f));
        D(ggml_rope_ext_back(ctx, q, pos, NULL, 128, GGML_ROPE_TYPE_NEOX, 4096,
                             10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
        struct ggml_tensor * mpos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 24);
        D(ggml_rope_multi(ctx, q, mpos, NULL, 128, sections, GGML_ROPE_TYPE_MROPE,
                          4096, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f));
        struct ggml_tensor * r = ggml_rope(ctx, q, pos, 128, GGML_ROPE_TYPE_NEOX);
        ggml_rope_set_offset(r, 17);
        dump("ggml_rope_set_offset", r);

        struct ggml_tensor * rt = ggml_rope_ext(ctx, q, pos, NULL, 128, GGML_ROPE_TYPE_NEOX, 4096,
                                                10000.0f, 0.5f, 1.0f, 1.0f, 32.0f, 1.0f);
        printf("%-28s truncate=%d\n", "ggml_rope_get_truncate", (int) ggml_rope_get_truncate(rt));
        ggml_rope_set_truncate(rt, false);
        dump("ggml_rope_set_truncate(0)", rt);
        printf("%-28s truncate=%d\n", "ggml_rope_get_truncate", (int) ggml_rope_get_truncate(rt));
        ggml_rope_set_truncate(rt, true);
        dump("ggml_rope_set_truncate(1)", rt);

        float dims[2];
        ggml_rope_yarn_corr_dims(128, 4096, 10000.0f, 32.0f, 1.0f, true, dims);
        printf("%-28s dims=[%.6f,%.6f]\n", "ggml_rope_yarn_corr_dims", dims[0], dims[1]);
        ggml_rope_yarn_corr_dims(128, 4096, 10000.0f, 32.0f, 1.0f, false, dims);
        printf("%-28s dims=[%.9g,%.9g]\n", "ggml_rope_yarn_corr_dims(0)", dims[0], dims[1]);
        ggml_rope_yarn_corr_dims(64, 2048, 500000.0f, 24.0f, 1.5f, false, dims);
        printf("%-28s dims=[%.9g,%.9g]\n", "ggml_rope_yarn_corr_dims(0)", dims[0], dims[1]);
    }

    puts("=== convolution and pooling ===");
    {
        struct ggml_tensor * k2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 4, 8);
        struct ggml_tensor * im = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 2);
        struct ggml_tensor * k1 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 4, 8);
        struct ggml_tensor * sg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 1);
        D(ggml_im2col(ctx, k2, im, 1, 1, 1, 1, 1, 1, true, GGML_TYPE_F16));
        D(ggml_im2col(ctx, k2, im, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F16));
        D(ggml_conv_1d(ctx, k1, sg, 1, 1, 1));
        D(ggml_conv_1d_ph(ctx, k1, sg, 1, 1));
        /* batched (#28738): the matmul's rows are [OC, N, OL] and a
         * permute plus a cont bring them to [N, OC, OL]; the permute's
         * strides are what a wrong axis order would change */
        struct ggml_tensor * sg3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 3);
        D(ggml_conv_1d(ctx, k1, sg3, 1, 1, 1));
        D(ggml_conv_1d(ctx, k1, sg3, 2, 0, 1)->src[0]);
        D(ggml_conv_1d(ctx, k1, sg3, 1, 2, 2)->src[0]->src[0]);
        D(ggml_conv_1d_ph(ctx, k1, sg3, 1, 1));
        /* depthwise: one kernel per channel, so ne[1] must be 1 */
        struct ggml_tensor * k1dw = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3, 1, 4);
        D(ggml_conv_1d_dw(ctx, k1dw, sg, 1, 1, 1));
        D(ggml_conv_1d_dw_ph(ctx, k1dw, sg, 1, 1));
        D(ggml_conv_2d(ctx, k2, im, 1, 1, 1, 1, 1, 1));
        D(ggml_conv_2d_direct(ctx, k2, im, 1, 1, 1, 1, 1, 1));
        D(ggml_conv_2d_sk_p0(ctx, k2, im));
        D(ggml_conv_2d_s1_ph(ctx, k2, im));
        /* depthwise 2d: kernel [KW,KH,1,C] over an image with C channels */
        struct ggml_tensor * k2dw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 1, 8);
        struct ggml_tensor * im8  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 8, 1);
        D(ggml_conv_2d_dw(ctx, k2dw, im8, 1, 1, 1, 1, 1, 1));
        D(ggml_conv_2d_dw_direct(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, 8),
                                      ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 8, 1),
                                 1, 1, 1, 1, 1, 1));
        D(ggml_col2im_1d(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 24, 10), 2, 8, 1));
        D(ggml_conv_transpose_1d(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 8, 4),
                                      ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 10, 4), 2, 0, 1));
        D(ggml_conv_transpose_2d_p0(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 4, 4, 8, 16),
                                         ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 8, 8, 16, 1), 2));
        D(ggml_im2col_3d(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, 8),
                              ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 16, 2),
                         2, 1, 1, 1, 1, 1, 1, 1, 1, 1, GGML_TYPE_F16));
        D(ggml_pool_1d(ctx, a4, GGML_OP_POOL_AVG, 4, 4, 0));
        D(ggml_pool_2d(ctx, a4, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0));
        D(ggml_pool_2d_back(ctx, ggml_pool_2d(ctx, a4, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0),
                            a4, GGML_OP_POOL_MAX, 2, 2, 2, 2, 0, 0));
    }

    puts("=== resampling and padding ===");
    D(ggml_upscale(ctx, a4, 2, GGML_SCALE_MODE_NEAREST));
    D(ggml_interpolate(ctx, a4, 24, 20, 8, 2, GGML_SCALE_MODE_BILINEAR));
    D(ggml_interpolate(ctx, a4, 8, 8, 8, 2,
                       GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS));
    D(ggml_pad(ctx, a4, 2, 3, 0, 0));
    D(ggml_pad_ext(ctx, a4, 1, 2, 3, 4, 0, 0, 0, 0));
    D(ggml_pad_circular(ctx, a4, 1, 0, 0, 0));
    D(ggml_pad_ext_circular(ctx, a4, 1, 1, 0, 0, 0, 0, 0, 0));
    D(ggml_pad_reflect_1d(ctx, a2, 3, 5));

    puts("=== sorting, generation, windows ===");
    D(ggml_argsort(ctx, a2, GGML_SORT_ORDER_DESC));
    D(ggml_argsort_top_k(ctx, a2, 4));
    D(ggml_top_k(ctx, a2, 4));

    puts("=== top_k_mask ===");
    {
        /* Each optional source present and absent, over both mask types and a
         * mask that broadcasts: `src=` is the pattern to read. */
        static const enum ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16 };
        for (int ti = 0; ti < 2; ti++) {
            for (int bits = 0; bits < 8; bits++) {
                struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, types[ti], 64, bits & 1 ? 4 : 2, bits & 1 ? 3 : 1, 1);
                char label[64];
                snprintf(label, sizeof(label), "top_k_mask %s score=%d blocks=%d extra=%d",
                         ggml_type_name(types[ti]), bits & 1, !!(bits & 2), !!(bits & 4));
                dump(label, ggml_top_k_mask(ctx, mask, TKM_TOP(),
                                            bits & 1 ? TKM_SCORE(GGML_TYPE_F32) : NULL,
                                            bits & 2 ? TKM_BLOCKS() : NULL,
                                            bits & 4 ? TKM_EXTRA() : NULL));
            }
        }
        dies("top_k_mask valid", tkm_ok);
        dies("top_k_mask mask type", tkm_mask_type);
        dies("top_k_mask mask strided", tkm_mask_strided);
        dies("top_k_mask top_k type", tkm_top_type);
        dies("top_k_mask mask ne1", tkm_bcast1);
        dies("top_k_mask mask ne2", tkm_bcast2);
        dies("top_k_mask mask ne3", tkm_bcast3);
        dies("top_k_mask score type", tkm_score_type);
        dies("top_k_mask score ne1", tkm_score_ne1);
        dies("top_k_mask score ne2", tkm_score_ne2);
        dies("top_k_mask score ne3", tkm_score_ne3);
        dies("top_k_mask blocks type", tkm_blocks_type);
        dies("top_k_mask blocks ne2", tkm_blocks_ne2);
        dies("top_k_mask blocks ne3", tkm_blocks_ne3);
        dies("top_k_mask blocks score", tkm_blocks_score);
        dies("top_k_mask extra type", tkm_extra_type);
        dies("top_k_mask extra ne1", tkm_extra_ne1);
        dies("top_k_mask extra ne2", tkm_extra_ne2);
        dies("top_k_mask extra ne3", tkm_extra_ne3);
    }
    D(ggml_arange(ctx, 0.0f, 10.0f, 2.5f));
    D(ggml_timestep_embedding(ctx, vec, 64, 10000));
    D(ggml_roll(ctx, a2, 3, -2, 0, 0));
    D(ggml_tri(ctx, sq, GGML_TRI_TYPE_LOWER));
    D(ggml_fill(ctx, a2, -1.5f));
    D(ggml_win_part(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 14, 14, 1), 8));
    D(ggml_win_unpart(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 8, 8, 4), 14, 14, 8));
    D(ggml_get_rel_pos(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 15), 8, 8));

    puts("=== hyper-connections (dsv4) ===");
    {
        /* hc_pre's two forms share GGML_OP_DSV4_HC_PRE and differ only in
         * op_params -- scale in slot 0, gated in slot 1 -- and in the
         * weights' shape; hc_post's comb may be NULL, which
         * shows in src=. The scales are chosen so a slot swap or a dropped
         * sign is visible: 1.0 is what the plain form writes. */
        const int hc = 4, nt = 5, ne = 8;
        struct ggml_tensor * x3 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne, hc, nt);
        D(ggml_dsv4_hc_comb(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (2 + hc) * hc, nt), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3),
                            ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (2 + hc) * hc), 1e-6f, 4));
        D(ggml_dsv4_hc_pre(ctx, x3, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt)));
        D(ggml_dsv4_hc_pre_gated(ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne, hc, nt), 0.75f));
        D(ggml_dsv4_hc_pre_gated(ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne, hc, nt), -2.5f));
        D(ggml_dsv4_hc_pre_gated(ctx, x3, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne, hc, nt), 1.0f));
        D(ggml_dsv4_hc_post(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, nt), x3,
                            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, nt)));
        D(ggml_dsv4_hc_post(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne, nt), x3,
                            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt), NULL));
    }

    puts("=== flags ===");
    {
        struct ggml_tensor * f = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_set_input(f);   dump("ggml_set_input", f);
        struct ggml_tensor * v = ggml_reshape_2d(ctx, f, 4, 8);
        ggml_set_output(v);  dump("ggml_set_output(view)", v);
        dump("ggml_set_output(base)", f);
        struct ggml_tensor * leaf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        ggml_set_param(leaf); dump("ggml_set_param", leaf);
        struct ggml_tensor * loss = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_loss(loss);  dump("ggml_set_loss", loss);
    }

    puts("=== precision (ggml_prec_set_acc, ggml_prec_set_src) ===");
    {
        /* Each op gets a fresh node; every return value is printed beside the
         * node, so a refusal arm that writes anyway shows in the params and a
         * refusal reported as success shows in the return. */
        const enum ggml_prec precs[] = { GGML_PREC_UNDEFINED, GGML_PREC_F32, GGML_PREC_BF16,
                                         GGML_PREC_F16, GGML_PREC_Q8, GGML_PREC_Q4 };
        struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16);
        struct ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 16, 4);
        struct ggml_tensor * bid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 3);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 3);
        struct ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 1);
        struct ggml_tensor * kk  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 1);
        struct ggml_tensor * vv  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 2, 1);
        for (int p = 0; p < (int) (sizeof(precs) / sizeof(precs[0])); p++) {
            struct ggml_tensor * nodes[4] = {
                ggml_mul_mat(ctx, w, a2),
                ggml_mul_mat_id(ctx, as, bid, ids),
                ggml_flash_attn_ext(ctx, q, kk, vv, NULL, 0.125f, 0.0f, 0.0f),
                ggml_add(ctx, a2, b2),
            };
            for (int n = 0; n < 4; n++) {
                char label[64];
                const bool acc = ggml_prec_set_acc(nodes[n], precs[p]);
                snprintf(label, sizeof(label), "prec_set_acc(%d)=%d", (int) precs[p], acc);
                dump(label, nodes[n]);
                for (int idx = 0; idx < GGML_MAX_SRC; idx += 3) {
                    const bool src = ggml_prec_set_src(nodes[n], precs[p], idx);
                    snprintf(label, sizeof(label), "prec_set_src(%d,%d)=%d", (int) precs[p], idx, src);
                    dump(label, nodes[n]);
                }
                const bool src1 = ggml_prec_set_src(nodes[n], precs[p], 1);
                snprintf(label, sizeof(label), "prec_set_src(%d,1)=%d", (int) precs[p], src1);
                dump(label, nodes[n]);

                /* The getters read back what the setters above left. */
                printf("prec_get_acc=%d prec_get_src=", (int) ggml_prec_get_acc(nodes[n]));
                for (int idx = 0; idx < GGML_MAX_SRC; idx++) {
                    printf("%d,", (int) ggml_prec_get_src(nodes[n], idx));
                }
                printf("\n");
            }
        }
        prec_node = ggml_mul_mat(ctx, w, a2);
        dies("prec_get_src(-1)", prec_idx_negative);
        dies("prec_get_src(GGML_MAX_SRC)", prec_idx_past_end);
    }

    puts("=== strided views ===");
    {
        struct ggml_tensor * v4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 4, 4, 2, 2);
        D(ggml_view_2d(ctx, a2, 8, 4, 16, 32));
        D(ggml_view_2d(ctx, a2, 4, 2, 64, 16));
        D(ggml_view_3d(ctx, a3, 4, 2, 2, 64, 128, 8));
        D(ggml_view_4d(ctx, v4, 2, 4, 2, 1, 8, 32, 64, 64));
        D(ggml_view_4d(ctx, v4, 4, 2, 2, 2, 8, 64, 32, 0));
        D(ggml_view_tensor(ctx, ggml_permute(ctx, a3, 1, 0, 2, 3)));
        D(ggml_view_1d(ctx, ggml_transpose(ctx, a2), 3, 4));
        D(ggml_reshape_2d(ctx, a3, 16, 4));
        dies("view overlap tail", view_overlap_tail);
        dies("view gap past end", view_gap_past_end);
        dies("view gap fits", view_gap_fits);
        dies("view of transposed src", view_transposed_src);
        dies("view_1d of transposed src", view_1d_transposed_src);
        dies("view_4d past end", view_4d_past_end);
    }

    puts("=== roll bounds ===");
    dies("roll INT_MIN", roll_int_min);
    dies("roll -7,-3", roll_neg_edge);
    dies("roll -ne1", roll_neg_ne);
    D(ggml_roll(ctx, a2, -7, -3, 0, 0));

    puts("=== flash_attn_ext_rows ===");
    {
        struct ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 3);
        struct ggml_tensor * kk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 40, 2, 1);
        struct ggml_tensor * vv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 48, 40, 2, 1);
        struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 4, 1, 3);
        struct ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 3);
        D(ggml_flash_attn_ext_rows(ctx, q, kk, vv, mask, rows, 0.125f, 0.0f, 0.0f));
        D(ggml_flash_attn_ext_rows(ctx, q, kk, vv, mask, rows, 0.25f, 8.0f, 30.0f));
        dies("fa_rows valid", far_ok);
        dies("fa_rows no mask", far_no_mask);
        dies("fa_rows mask ne0", far_mask_ne0);
        dies("fa_rows rows type", far_rows_type);
        dies("fa_rows rows strided", far_rows_strided);
        dies("fa_rows rows ne1", far_rows_ne1);
        dies("fa_rows rows ne2", far_rows_ne2);
        dies("fa_rows rows ne3", far_rows_ne3);
        dies("fa_rows k ne3", far_k_ne3);
        dies("fa_rows v ne3", far_v_ne3);
        dies("fa k ne3 != q ne3", fa_k_ne3);
    }

    puts("=== f8_e4m3 ===");
    {
        struct ggml_tensor * f8 = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 32, 6, 2);
        struct ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 5, 2);
        struct ggml_tensor * ix = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
        D(f8);
        D(ggml_mul_mat_ext(ctx, f8, x, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1), NULL));
        D(ggml_get_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 32, 6), ix));
        D(ggml_cpy(ctx, x, ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 32, 5, 2)));
        D(ggml_view_2d(ctx, f8, 16, 3, f8->nb[1] * 2, 8));
        D(ggml_add(ctx, f8, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 6, 2)));
        printf("row_size(f8,33)=%zu nbytes=%zu ftype=%d\n", ggml_row_size(GGML_TYPE_F8_E4M3, 33), ggml_nbytes(f8),
               (int) ggml_ftype_to_ggml_type(GGML_FTYPE_MOSTLY_F8_E4M3));
    }

    puts("=== backward ===");
    {
        /* The autodiff pass, node by node. SUM's and MEAN's gradients without ADD1, gave TRI a gradient and
         * carries RoPE's truncation into ROPE_BACK. */
        struct ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 8);
        struct ggml_tensor * y  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 8);
        struct ggml_tensor * qb = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 6);
        struct ggml_tensor * pb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6);
        ggml_set_param(x);
        ggml_set_param(y);
        ggml_set_param(qb);

        struct ggml_tensor * t1 = ggml_tri(ctx, x, GGML_TRI_TYPE_LOWER_DIAG);
        struct ggml_tensor * t2 = ggml_add(ctx, t1, ggml_mean(ctx, y));
        struct ggml_tensor * t3 = ggml_scale(ctx, ggml_sum(ctx, ggml_mul(ctx, t2, y)), 0.5f);
        struct ggml_tensor * r  = ggml_rope_set_truncate(
            ggml_rope_ext(ctx, qb, pb, NULL, 64, GGML_ROPE_TYPE_NEOX, 2048, 10000.0f, 0.25f, 1.0f, 1.0f, 32.0f, 1.0f), false);
        struct ggml_tensor * loss = ggml_add(ctx, t3, ggml_sum(ctx, r));
        ggml_set_loss(loss);

        struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gb, loss);
        ggml_build_backward_expand(ctx, gb, NULL);
        printf("backward nodes=%d\n", ggml_graph_n_nodes(gb));
        for (int i = 0; i < ggml_graph_n_nodes(gb); i++) {
            char label[32];
            snprintf(label, sizeof label, "backward node %d", i);
            dump(label, ggml_graph_node(gb, i));
        }
    }

    puts("=== v1.1.0 ops ===");
    {
        D(ggml_sleep(ctx, a2, 250));
        D(ggml_sleep(ctx, ggml_permute(ctx, a3, 0, 2, 1, 3), 0));
        dies("sleep negative", sleep_negative);

        D(ggml_tri(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 8), GGML_TRI_TYPE_UPPER));
        D(ggml_tri(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 8, 8, 2), GGML_TRI_TYPE_LOWER_DIAG));
        dies("tri i32", tri_i32);
        D(ggml_set_rows(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 32, 16), ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, 4),
                        ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4)));
        dies("set_rows q8_0 data", set_rows_q8);

        struct ggml_tensor * fa = fab_node();
        printf("has_indexed_bias before=%d\n", ggml_flash_attn_ext_has_indexed_bias(fa));
        struct ggml_tensor * fab_table = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8);
        struct ggml_tensor * fab_idx   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8);
        ggml_flash_attn_ext_add_indexed_bias(fa, fab_table, fab_idx);
        /* rope's op param 5 is freq_base, never zero: the op check matters. */
        struct ggml_tensor * rope = ggml_rope_ext(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 6), ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6),
                                                  NULL, 64, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        printf("has_indexed_bias after=%d on add=%d on rope=%d\n", ggml_flash_attn_ext_has_indexed_bias(fa),
               ggml_flash_attn_ext_has_indexed_bias(ggml_add(ctx, a2, b2)), ggml_flash_attn_ext_has_indexed_bias(rope));
        D(fa);
        {
            const struct ggml_tensor * c[] = { fa->src[0], fa->src[1], fa->src[2], fa->src[3], fab_table, fab_idx };
            wiring("fa indexed bias", fa, c, 6);
        }
        ggml_flash_attn_ext_add_indexed_bias(fa, NULL, NULL);
        printf("has_indexed_bias cleared=%d\n", ggml_flash_attn_ext_has_indexed_bias(fa));
        D(fa);
        dies("fa bias valid", fab_ok);
        dies("fa bias one null", fab_one_null);
        dies("fa bias table f16", fab_table_f16);
        dies("fa bias table ne2", fab_table_ne2);
        dies("fa bias indices ne0", fab_idx_ne0);
        dies("fa bias indices i64", fab_idx_i64);
        dies("fa bias no mask", fab_no_mask);

        D(ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), NULL, NULL, NULL, NULL, false));
        D(ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), GDN_NR(), false));
        D(ggml_gated_delta_net_ext(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), GDN_NR(), true));
        {
            /* q, k, v share a shape, as do g and beta, and pend_k and pend_v. */
            struct ggml_tensor * m[] = { GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), GDN_PK(), GDN_PK(), GDN_PG(), GDN_NR() };
            const struct ggml_tensor * c[] = { m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9] };
            wiring("gdn replay", ggml_gated_delta_net_ext(ctx, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], true), c, 10);
        }
        D(ggml_gated_delta_net(ctx, GDN_Q(), GDN_Q(), GDN_Q(), GDN_G(), GDN_G(), GDN_S(), 3));
        dies("gdn replay valid", gdn_replay_ok);
        dies("gdn keep without replay", gdn_keep_alone);
        dies("gdn partial replay", gdn_partial);
        dies("gdn pend_gb ne2", gdn_pend_gb_ne2);
        dies("gdn n_rep f32", gdn_n_rep_f32);
        dies("gdn n_rep nelements", gdn_n_rep_ne);
    }

    puts("=== v1.1.1 ops ===");
    {
        struct ggml_tensor * w  = MM_W(GGML_TYPE_F8_E4M3);
        struct ggml_tensor * x  = MM_X();
        struct ggml_tensor * s1 = MM_S1();
        struct ggml_tensor * sv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        struct ggml_tensor * sb = MM_S1();
        D(ggml_mul_mat_ext(ctx, w, x, s1, NULL));
        D(ggml_mul_mat_ext(ctx, w, x, sv, sb));
        D(ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_NVFP4), x, sv, NULL));
        D(ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_Q4_0), x, NULL, sb));
        D(ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), x, NULL, NULL));
        D(ggml_mul_mat_ext(ctx, MM_W(GGML_TYPE_F32), ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, 64, 5, 2, 3), s1, NULL));
        {
            const struct ggml_tensor * c[] = { w, x, sv, sb };
            wiring("mul_mat_ext", ggml_mul_mat_ext(ctx, w, x, sv, sb), c, 4);
            wiring("mul_mat_ext b only", ggml_mul_mat_ext(ctx, w, x, sv, NULL), c, 4);
            wiring("mul_mat_ext f32 sb", ggml_mul_mat_ext(ctx, x, x, NULL, sb), c, 4);
        }
        dies("mul_mat f8 plain", mm_f8_plain);
        dies("mul_mat nvfp4 plain", mm_nvfp4_plain);
        dies("mul_mat_ext f8 no scale", mm_ext_f8_noscale);
        dies("mul_mat_ext valid", mm_ext_ok);
        dies("mul_mat_ext b f8", mm_ext_b_f8);
        dies("mul_mat_ext scale_a f16", mm_ext_sa_f16);
        dies("mul_mat_ext scale_b f16", mm_ext_sb_f16);
        dies("mul_mat_ext scale_a len", mm_ext_sa_len);
        dies("mul_mat_ext scale_a 2d", mm_ext_sa_2d);
        dies("mul_mat_ext scale_b vec", mm_ext_sb_vec);

        struct ggml_tensor * as  = MMID_AS(GGML_TYPE_F8_E4M3);
        struct ggml_tensor * b   = MMID_B();
        struct ggml_tensor * ids = MMID_IDS();
        struct ggml_tensor * st  = MM_S1();
        struct ggml_tensor * se  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        struct ggml_tensor * sce = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
        struct ggml_tensor * sbe = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
        D(ggml_mul_mat_id_ext(ctx, as, b, ids, st, NULL));
        D(ggml_mul_mat_id_ext(ctx, as, b, ids, se, st));
        D(ggml_mul_mat_id_ext(ctx, as, b, ids, sce, sbe));
        D(ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_Q8_0), ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, 64, 2, 3), ids, NULL, sbe));
        {
            const struct ggml_tensor * c[] = { as, b, ids, sce, sbe };
            wiring("mul_mat_id_ext", ggml_mul_mat_id_ext(ctx, as, b, ids, sce, sbe), c, 5);
            wiring("mul_mat_id_ext as only", ggml_mul_mat_id_ext(ctx, as, b, ids, sce, NULL), c, 5);
            wiring("mul_mat_id_ext b only", ggml_mul_mat_id_ext(ctx, MMID_AS(GGML_TYPE_F32), b, ids, NULL, sbe), c, 5);
        }
        dies("mul_mat_id f8 plain", mmid_f8_plain);
        dies("mul_mat_id_ext f8 no scale", mmid_ext_noscale);
        dies("mul_mat_id_ext valid", mmid_ext_ok);
        dies("mul_mat_id_ext b f8", mmid_ext_b_f8);
        dies("mul_mat_id_ext scale_as i32", mmid_ext_sa_i32);
        dies("mul_mat_id_ext scale_b f16", mmid_ext_sb_f16);
        dies("mul_mat_id_ext scale_as len", mmid_ext_sa_len);
        dies("mul_mat_id_ext scale_as 3d", mmid_ext_sa_ch3);
        dies("mul_mat_id_ext scale_as ch", mmid_ext_sa_ch1);
        dies("mul_mat_id_ext scale_b ch", mmid_ext_sb_ch);
        dies("mul_mat_id_ext scale_b len", mmid_ext_sb_len);

        for (int t = 0; t < GGML_TYPE_COUNT; t++) {
            printf("%d", ggml_needs_scale((enum ggml_type) t));
        }
        printf(" needs_scale\n");

        dies("fa q rows permuted", fa_q_rows);
        dies("fa q nb1 % 16", fa_q_nb1);
        dies("fa q nb2 % 16", fa_q_nb2);
        dies("fa q nb3 % 16", fa_q_nb3);
        dies("fa sinks twice", fa_sinks_twice);
        dies("fa sinks ne", fa_sinks_ne);
        dies("fa sinks f16", fa_sinks_f16);
        dies("fa sinks null on non-fa", fa_sinks_null_add);
        dies("fa sinks on non-fa", fa_sinks_not_fa);
        {
            struct ggml_tensor * fa = fab_node();
            struct ggml_tensor * s0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
            struct ggml_tensor * s1b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
            ggml_flash_attn_ext_set_sinks(fa, s0);
            ggml_flash_attn_ext_add_sinks(fa, s1b);
            struct ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5, 8, 8);
            struct ggml_tensor * bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, 8);
            ggml_flash_attn_ext_set_bias(fa, bias, bidx);
            D(fa);
            const struct ggml_tensor * c[] = { fa->src[0], fa->src[1], fa->src[2], fa->src[3], s0, s1b, bias, bidx };
            wiring("fa sinks and bias", fa, c, 8);
            printf("is_indexed=%d\n", ggml_flash_attn_ext_has_indexed_bias(fa));
            ggml_flash_attn_ext_set_bias(fa, NULL, NULL);
            ggml_flash_attn_ext_set_sinks(fa, NULL);
            D(fa);
            printf("is_indexed cleared=%d\n", ggml_flash_attn_ext_has_indexed_bias(fa));
        }
        dies("fa set_bias valid", fsb_ok);
        dies("fa set_bias clear", fsb_clear);
        dies("fa set_bias dense", fsb_dense);
        dies("fa set_bias idx only", fsb_idx_only);
        dies("fa set_bias bins 0", fsb_bins0);
        dies("fa set_bias heads", fsb_heads);
        dies("fa set_bias ne3", fsb_ne3);
        dies("fa set_bias idx 3d", fsb_idx_3d);
        dies("fa set_bias idx ne1", fsb_idx_ne1);
        dies("fa set_bias non-fa", fsb_not_fa);
        dies("fa set_bias strided bias", fsb_bias_strided);
        dies("fa set_bias mask f32", fsb_mask_f32);
        dies("fa set_bias no v", fsb_no_v);
        dies("fa set_bias rows valid", fsb_rows_ok);
        dies("fa set_bias rows idx kv", fsb_rows_idx_kv);
        dies("fa set_bias rows mutated", fsb_rows_mutated);

        {
            /* op_params hold pointers here, so the node is printed by shape and description only. */
            static const char saxpy_id[] = "ggml_internal_saxpy";
            struct ggml_tensor * args[2] = { ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3) };
            struct ggml_tensor * io = ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 3, 1, 1, args, 2, NULL, 1, (void *) saxpy_id);
            struct ggml_tensor * uo = ggml_custom_4d(ctx, GGML_TYPE_F32, 8, 3, 1, 1, args, 2, custom_fn, 1, NULL);
            struct ggml_tensor * ii = ggml_custom_inplace(ctx, args[0], &args[1], 1, NULL, 1, (void *) saxpy_id);
            printf("internal op desc=%s n_tasks=%d op=%s ne=[%lld,%lld] src=%c%c%c\n", ggml_op_desc(io), ((const int32_t *) io->op_params)[2],
                   ggml_op_name(io->op), (long long) io->ne[0], (long long) io->ne[1], io->src[0] == args[0] ? 'a' : '?', io->src[1] == args[1] ? 'b' : '?', io->src[2] ? '?' : '-');
            printf("user op desc=%s inplace desc=%s view=%d\n", ggml_op_desc(uo), ggml_op_desc(ii), ii->view_src == args[0]);
            printf("unary desc=%s glu desc=%s\n", ggml_op_desc(ggml_relu(ctx, a2)), ggml_op_desc(ggml_swiglu(ctx, a2)));
        }
        dies("custom_4d no fun no id", custom_no_id);
        dies("custom_inplace no fun no id", custom_inplace_no_id);
    }

    puts("=== backward (concat) ===");
    for (int dim = 0; dim < 4; dim++) {
        struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, 3, 2, 2);
        struct ggml_tensor * y = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim == 0 ? 5 : 4, dim == 1 ? 1 : 3, dim == 2 ? 3 : 2, dim == 3 ? 1 : 2);
        ggml_set_param(x);
        if (dim != 3) {
            ggml_set_param(y);
        }
        struct ggml_tensor * loss = ggml_sum(ctx, ggml_sqr(ctx, ggml_concat(ctx, x, y, dim)));
        ggml_set_loss(loss);

        struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, 64, true);
        ggml_build_forward_expand(gb, loss);
        ggml_build_backward_expand(ctx, gb, NULL);
        printf("concat dim %d backward nodes=%d\n", dim, ggml_graph_n_nodes(gb));
        for (int i = 0; i < ggml_graph_n_nodes(gb); i++) {
            char label[40];
            snprintf(label, sizeof label, "concat %d backward node %d", dim, i);
            struct ggml_tensor * t = ggml_graph_node(gb, i);
            dump(label, t);
            printf("  view_offs=%zu\n", t->view_offs);
        }
    }

    puts("=== backward (sigmoid, tanh) ===");
    {
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
        ggml_set_param(x);
        struct ggml_tensor * loss = ggml_sum(ctx, ggml_add(ctx, ggml_sigmoid(ctx, x), ggml_tanh(ctx, x)));
        ggml_set_loss(loss);

        struct ggml_cgraph * gb = ggml_new_graph_custom(ctx, 64, true);
        ggml_build_forward_expand(gb, loss);
        ggml_build_backward_expand(ctx, gb, NULL);
        printf("backward nodes=%d\n", ggml_graph_n_nodes(gb));
        for (int i = 0; i < ggml_graph_n_nodes(gb); i++) {
            char label[32];
            snprintf(label, sizeof label, "backward node %d", i);
            struct ggml_tensor * t = ggml_graph_node(gb, i);
            dump(label, t);
            /* Each input as the node it is (nN), the parameter (x) or another
             * leaf (l): sigmoid's backward takes x, tanh's squares its output. */
            printf("  inputs=");
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; s++) {
                int k = -1;
                for (int j = 0; j < ggml_graph_n_nodes(gb); j++) {
                    if (ggml_graph_node(gb, j) == t->src[s]) { k = j; break; }
                }
                if (k >= 0) printf("n%d,", k);
                else printf("%s,", t->src[s] == x ? "x" : "l");
            }
            printf("\n");
        }
    }

    puts("=== op tables ===");
    for (int op = 0; op < GGML_OP_COUNT; op++) {
        printf("op %3d %-24s %-46s expand=%d\n", op, ggml_op_name((enum ggml_op) op), ggml_op_symbol((enum ggml_op) op),
               ggml_op_alloc_size_may_expand((enum ggml_op) op));
    }

    puts("=== type and shape queries ===");
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        printf("type %2d %-12s blck=%lld size=%zu quant=%d\n", t,
               ggml_type_name((enum ggml_type) t),
               (long long) ggml_blck_size((enum ggml_type) t),
               ggml_type_size((enum ggml_type) t),
               ggml_is_quantized((enum ggml_type) t));
    }

    ggml_free(ctx);
    return 0;
}
