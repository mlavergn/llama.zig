/*
 * The Vulkan backend's registry and device vtables, asked the same questions
 * on the port and on the reference: `cuda-backend-diff` for Vulkan. **Not a
 * port.** See testing/scripts/vk-backend-diff.
 *
 * One binary links both -- the port through `ggml_backend_vk_*`, the
 * reference through `ref_ggml_backend_vk_*` (upstream's `ggml-vulkan.cpp`
 * with its exports renamed, in `libggml-vulkan-ref.a`) -- but each run asks
 * **one** side, named by `argv[1]`, and prints every answer and every log
 * line. The instance initialises once per process and prints while it does,
 * and some of the C++'s messages go straight to `stderr`; only a process of
 * its own makes all of that attributable to one side. The script runs each
 * side under each environment and diffs the transcripts.
 *
 * Asked so far -- what the port has: the registry's name, device count and
 * proc addresses; per device, name, description, type, props (total memory
 * only: free memory moves under any run), `offload_op` on both sides of
 * `op_offload_min_batch_size` for every arm of `ggml_vk_get_op_batch_size`;
 * the exported description at buffer sizes that truncate; and
 * `vk_conv_block_sizes`. Each later layer adds its questions here.
 *
 * The logical device: per device, the buffer type's name, alignment, max
 * size, `alloc_size` and `is_host`, `supports_buft` against both devices'
 * buffer types and the CPU's; then a buffer, round-tripped through
 * `set_tensor` and `get_tensor` (whole, at an offset, and 2-D), cleared,
 * `memset_tensor` and `cpy_tensor`ed, with every byte read back hashed. The
 * host buffer type is asked the same of device 0. Creating the device runs
 * `ggml_vk_get_device` and the pipeline walk on both sides.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include <math.h>

struct conv_block_size { uint32_t K, NPQ, CRS; };

ggml_backend_reg_t ref_ggml_backend_vk_reg(void);
bool ref_ggml_backend_is_vk(ggml_backend_t backend);
static int g_port;
static bool is_vk(ggml_backend_t be) { return g_port ? ggml_backend_is_vk(be) : ref_ggml_backend_is_vk(be); }
int ref_ggml_backend_vk_get_device_count(void);
void ref_ggml_backend_vk_get_device_description(int device, char * description, size_t description_size);
void ref_ggml_backend_vk_get_device_memory(int device, size_t * free, size_t * total);
extern struct conv_block_size ref_vk_conv_block_sizes[5];
extern struct conv_block_size vk_conv_block_sizes[5];

static void log_cb(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    printf("log %d %s", (int) level, text);
}

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

/* Every byte of a buffer, through a tensor spanning it. */
static uint64_t read_all(ggml_backend_buffer_t buf, struct ggml_tensor * t, uint8_t * scratch, size_t n) {
    memset(scratch, 0xa5, n);
    ggml_backend_tensor_get(t, scratch, 0, n);
    (void) buf;
    return fnv(scratch, n);
}

static void ask_buffers(size_t i, ggml_backend_dev_t dev, ggml_backend_reg_t reg, struct ggml_context * ctx) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    struct ggml_tensor * probe = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 3);
    printf("dev %zu buft name = %s alignment = %zu max_size = %zu alloc_size = %zu is_host = %d\n", i,
           ggml_backend_buft_name(buft), ggml_backend_buft_get_alignment(buft), ggml_backend_buft_get_max_size(buft),
           ggml_backend_buft_get_alloc_size(buft, probe), ggml_backend_buft_is_host(buft));
    for (size_t j = 0; j < ggml_backend_reg_dev_count(reg); j++) {
        printf("dev %zu supports_buft(dev %zu buft) = %d\n", i, j,
               ggml_backend_dev_supports_buft(dev, ggml_backend_dev_buffer_type(ggml_backend_reg_dev_get(reg, j))));
    }
    printf("dev %zu supports_buft(cpu) = %d\n", i, ggml_backend_dev_supports_buft(dev, ggml_backend_cpu_buffer_type()));

    const size_t n = 1 << 16;
    uint8_t * src = malloc(n), * scratch = malloc(n);
    for (size_t k = 0; k < n; k++) src[k] = (uint8_t) (k * 131 + 7);

    ggml_backend_buffer_t a = ggml_backend_buft_alloc_buffer(buft, n);
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, n);
    printf("dev %zu buffer = %s size = %zu base = %p name = %s is_host = %d\n", i, a ? "yes" : "null",
           a ? ggml_backend_buffer_get_size(a) : 0, a ? ggml_backend_buffer_get_base(a) : NULL,
           a ? ggml_backend_buffer_name(a) : "", a ? ggml_backend_buffer_is_host(a) : 0);
    if (a && b) {
        struct ggml_tensor * ta = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n);
        struct ggml_tensor * tb = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n);
        ggml_backend_tensor_alloc(a, ta, ggml_backend_buffer_get_base(a));
        ggml_backend_tensor_alloc(b, tb, ggml_backend_buffer_get_base(b));

        ggml_backend_tensor_set(ta, src, 0, n);
        printf("dev %zu set/get = %016llx\n", i, (unsigned long long) read_all(a, ta, scratch, n));
        ggml_backend_tensor_set(ta, src + 100, 4096, 1000);
        printf("dev %zu set at offset = %016llx\n", i, (unsigned long long) read_all(a, ta, scratch, n));
        memset(scratch, 0, 64);
        ggml_backend_tensor_get(ta, scratch, 4090, 64);
        printf("dev %zu get at offset = %016llx\n", i, (unsigned long long) fnv(scratch, 64));
        ggml_backend_tensor_set_2d(ta, src, 128, 32, 5, 256, 64);
        printf("dev %zu set_2d = %016llx\n", i, (unsigned long long) read_all(a, ta, scratch, n));
        memset(scratch, 0, 5 * 48);
        ggml_backend_tensor_get_2d(ta, scratch, 300, 40, 5, 200, 48);
        printf("dev %zu get_2d = %016llx\n", i, (unsigned long long) fnv(scratch, 5 * 48));
        ggml_backend_tensor_memset(ta, 0x3c, 1000, 2000);
        printf("dev %zu memset_tensor = %016llx\n", i, (unsigned long long) read_all(a, ta, scratch, n));
        ggml_backend_buffer_clear(b, 0x5a);
        printf("dev %zu clear = %016llx\n", i, (unsigned long long) read_all(b, tb, scratch, n));
        ggml_backend_tensor_copy(ta, tb);
        printf("dev %zu cpy_tensor = %016llx\n", i, (unsigned long long) read_all(b, tb, scratch, n));

        /* The batched transfers (set_tensor_n, get_tensor_n,
         * cpy_tensor_n): five regions over views of both buffers, one of
         * them empty, staged in as few submissions as the staging buffer
         * allows -- GGML_VK_SUBALLOCATION_BLOCK_SIZE caps it. */
        struct ggml_tensor * va[3], * vb[3];
        for (int k = 0; k < 3; k++) {
            va[k] = ggml_view_1d(ctx, ta, 8192 + k * 1000, (size_t) k * 20000);
            vb[k] = ggml_view_1d(ctx, tb, 8192 + k * 1000, (size_t) k * 20000 + 333);
            va[k]->buffer = a; va[k]->data = (char *) ta->data + (size_t) k * 20000;
            vb[k]->buffer = b; vb[k]->data = (char *) tb->data + (size_t) k * 20000 + 333;
        }
        struct ggml_tensor * set_t[5] = { va[0], va[1], va[2], vb[0], vb[2] };
        size_t offs[5] = { 0, 17, 100, 0, 4000 }, szs[5] = { 8192, 3000, 0, 6000, 5000 }, doffs[5] = { 0, 9000, 11, 20000, 33000 };
        /* one batch on each buffer: a mixed batch falls back to groups */
        ggml_backend_tensor_set_n(set_t, src, offs, szs, doffs, 3);
        ggml_backend_tensor_set_n(set_t + 3, src, offs + 3, szs + 3, doffs + 3, 2);
        printf("dev %zu set_n a = %016llx\n", i, (unsigned long long) read_all(a, ta, scratch, n));
        printf("dev %zu set_n b = %016llx\n", i, (unsigned long long) read_all(b, tb, scratch, n));
        uint8_t * out = malloc(n);
        memset(out, 0x11, n);
        ggml_backend_tensor_get_n((const struct ggml_tensor * const *) set_t, out, offs, szs, doffs, 3);
        ggml_backend_tensor_get_n((const struct ggml_tensor * const *) set_t + 3, out, offs + 3, szs + 3, doffs + 3, 2);
        printf("dev %zu get_n = %016llx\n", i, (unsigned long long) fnv(out, n));
        free(out);
        const struct ggml_tensor * cs[3] = { va[0], va[1], va[2] };
        struct ggml_tensor * cd[3] = { vb[0], vb[1], vb[2] };
        ggml_backend_tensor_copy_n(cs, cd, 3);
        printf("dev %zu copy_n = %016llx\n", i, (unsigned long long) read_all(b, tb, scratch, n));
    }
    if (a) ggml_backend_buffer_free(a);
    if (b) ggml_backend_buffer_free(b);

    if (i == 0) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
        printf("host buft name = %s alignment = %zu max_size = %zu is_host = %d alloc_size = %zu\n",
               ggml_backend_buft_name(host), ggml_backend_buft_get_alignment(host), ggml_backend_buft_get_max_size(host),
               ggml_backend_buft_is_host(host), ggml_backend_buft_get_alloc_size(host, probe));
        ggml_backend_buffer_t h = ggml_backend_buft_alloc_buffer(host, n);
        printf("host buffer = %s size = %zu is_host = %d name = %s\n", h ? "yes" : "null", h ? ggml_backend_buffer_get_size(h) : 0,
               h ? ggml_backend_buffer_is_host(h) : 0, h ? ggml_backend_buffer_name(h) : "");
        if (h) {
            uint8_t * p = ggml_backend_buffer_get_base(h);
            memcpy(p, src, n);
            printf("host buffer readback = %016llx\n", (unsigned long long) fnv(p, n));
            /* A transfer whose host side is pinned memory copies through it
             * instead of the staging buffer, when the device buffer is not
             * mapped. */
            ggml_backend_buffer_t d = ggml_backend_buft_alloc_buffer(buft, n / 2);
            if (d) {
                struct ggml_tensor * td = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n / 2);
                ggml_backend_tensor_alloc(d, td, ggml_backend_buffer_get_base(d));
                ggml_backend_tensor_set(td, p + 1000, 0, n / 2);
                memset(p, 0, n);
                ggml_backend_tensor_get(td, p + 64, 0, n / 2);
                printf("pinned set/get = %016llx\n", (unsigned long long) fnv(p, n));
                ggml_backend_tensor_set_2d(td, p + 7, 16, 100, 9, 300, 333);
                ggml_backend_tensor_get_2d(td, p + 5, 20, 90, 9, 300, 120);
                printf("pinned 2d = %016llx\n", (unsigned long long) fnv(p, n));
                ggml_backend_buffer_free(d);
            }
            ggml_backend_buffer_free(h);
        }
    }
    free(src);
    free(scratch);
}

/* The backend object: init, the async transfers through a backend
 * (contexts, submission, synchronize), events, and host-pointer buffers. */
static void ask_backend(size_t i, ggml_backend_dev_t dev, struct ggml_context * ctx) {
    ggml_backend_t be = ggml_backend_dev_init(dev, NULL);
    printf("dev %zu backend = %s name = %s is_vk = %d default_buft = %s\n", i, be ? "yes" : "null",
           be ? ggml_backend_name(be) : "", be ? is_vk(be) : 0,
           be ? ggml_backend_buft_name(ggml_backend_get_default_buffer_type(be)) : "");
    if (!be) return;
    const size_t n = 1 << 15;
    uint8_t * src = malloc(n), * dst = malloc(n);
    for (size_t k = 0; k < n; k++) src[k] = (uint8_t) (k * 37 + 3);
    ggml_backend_buffer_t a = ggml_backend_alloc_buffer(be, n);
    ggml_backend_buffer_t b = ggml_backend_alloc_buffer(be, n);
    struct ggml_tensor * ta = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n);
    struct ggml_tensor * tb = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n);
    ggml_backend_tensor_alloc(a, ta, ggml_backend_buffer_get_base(a));
    ggml_backend_tensor_alloc(b, tb, ggml_backend_buffer_get_base(b));

    ggml_backend_tensor_set_async(be, ta, src, 0, n);
    ggml_backend_tensor_set_async(be, ta, src + 9, 500, 3000);
    ggml_backend_tensor_set_2d_async(be, ta, src, 64, 20, 7, 100, 30);
    ggml_backend_synchronize(be);
    memset(dst, 0, n);
    ggml_backend_tensor_get_async(be, ta, dst, 0, n);
    ggml_backend_synchronize(be);
    printf("dev %zu async set/get = %016llx\n", i, (unsigned long long) fnv(dst, n));
    memset(dst, 0, n);
    ggml_backend_tensor_get_2d_async(be, ta, dst, 40, 50, 9, 300, 60);
    ggml_backend_synchronize(be);
    printf("dev %zu async get_2d = %016llx\n", i, (unsigned long long) fnv(dst, n));

    /* The same through pinned memory: an async transfer whose host side
     * is the backend's host buffer copies through it, not the staging
     * buffer. */
    ggml_backend_buffer_t hbuf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), n);
    if (hbuf) {
        uint8_t * hp = ggml_backend_buffer_get_base(hbuf);
        memset(hp, 0, n);
        ggml_backend_tensor_get_2d_async(be, ta, hp, 40, 50, 9, 300, 60);
        ggml_backend_synchronize(be);
        printf("dev %zu pinned async get_2d = %016llx\n", i, (unsigned long long) fnv(hp, n));
        for (size_t k = 0; k < n; k++) hp[k] = (uint8_t) (k * 11 + 5);
        ggml_backend_tensor_set_2d_async(be, tb, hp, 32, 70, 11, 200, 90);
        ggml_backend_synchronize(be);
        memset(dst, 0, n);
        ggml_backend_tensor_get(tb, dst, 0, n);
        printf("dev %zu pinned async set_2d = %016llx\n", i, (unsigned long long) fnv(dst, n));
        /* A host tensor in pinned memory copied asynchronously to the device. */
        struct ggml_tensor * th = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n / 2);
        struct ggml_tensor * tbh = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, n / 2);
        ggml_backend_tensor_alloc(hbuf, th, hp + n / 4);
        ggml_backend_tensor_alloc(b, tbh, (char *) ggml_backend_buffer_get_base(b) + n / 8);
        ggml_backend_tensor_copy_async(be, be, th, tbh);
        ggml_backend_synchronize(be);
        memset(dst, 0, n);
        ggml_backend_tensor_get(tb, dst, 0, n);
        printf("dev %zu pinned cpy_tensor_async = %016llx\n", i, (unsigned long long) fnv(dst, n));
        ggml_backend_buffer_free(hbuf);
    }

    ggml_backend_tensor_copy_async(be, be, ta, tb);
    ggml_backend_synchronize(be);
    memset(dst, 0, n);
    ggml_backend_tensor_get(tb, dst, 0, n);
    printf("dev %zu cpy_tensor_async = %016llx\n", i, (unsigned long long) fnv(dst, n));

    /* An event recorded after a write, waited on, and synchronized. */
    ggml_backend_event_t ev = ggml_backend_event_new(dev);
    printf("dev %zu event = %s\n", i, ev ? "yes" : "null");
    if (ev) {
        ggml_backend_event_synchronize(ev);   /* never recorded: a no-op */
        ggml_backend_tensor_set_async(be, tb, src + 77, 0, 1000);
        ggml_backend_event_record(ev, be);
        ggml_backend_event_wait(be, ev);
        ggml_backend_event_synchronize(ev);
        ggml_backend_event_record(ev, be);
        ggml_backend_event_synchronize(ev);
        ggml_backend_synchronize(be);
        memset(dst, 0, n);
        ggml_backend_tensor_get(tb, dst, 0, n);
        printf("dev %zu after events = %016llx\n", i, (unsigned long long) fnv(dst, n));
        ggml_backend_event_free(ev);
    }

    /* Host memory imported as a device buffer, if the device can. */
    void * host = NULL;
    if (posix_memalign(&host, 65536, 1 << 16) == 0) {
        memcpy(host, src, 1 << 15);
        ggml_backend_buffer_t hb = ggml_backend_dev_buffer_from_host_ptr(dev, host, 1 << 16, 1 << 16);
        printf("dev %zu buffer_from_host_ptr = %s\n", i, hb ? "yes" : "null");
        if (hb) {
            struct ggml_tensor * th = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 1 << 15);
            ggml_backend_tensor_alloc(hb, th, ggml_backend_buffer_get_base(hb));
            memset(dst, 0, n);
            ggml_backend_tensor_get(th, dst, 0, 1 << 15);
            printf("dev %zu host ptr readback = %016llx\n", i, (unsigned long long) fnv(dst, n));
            ggml_backend_buffer_free(hb);
        }
        /* A misaligned pointer is refused. */
        ggml_backend_buffer_t hm = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) host + 64, 4096, 4096);
        printf("dev %zu buffer_from_host_ptr misaligned = %s\n", i, hm ? "yes" : "null");
        if (hm) ggml_backend_buffer_free(hm);
        free(host);
    }

    ggml_backend_buffer_free(a);
    ggml_backend_buffer_free(b);
    ggml_backend_free(be);
    free(src);
    free(dst);
}

static void ask_offload(ggml_backend_dev_t dev, struct ggml_context * ctx) {
    /* One tensor per arm of `ggml_vk_get_op_batch_size`, its batch
     * dimension at 31 and 32 -- either side of the default minimum. */
    for (int64_t n = 31; n <= 32; n++) {
        struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 64, 4);
        struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, n, 4);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, n);
        struct ggml_tensor * bid = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, n);
        struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 2, n);
        struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        struct ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        struct ggml_tensor * add = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, n);
        struct ggml_tensor * ops[] = {
            ggml_mul_mat(ctx, a, b),
            ggml_mul_mat_id(ctx, a, bid, ids),
            ggml_rope(ctx, x, pos, 64, 0),
            ggml_rope_ext_back(ctx, x, pos, NULL, 64, 0, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f),
            ggml_get_rows(ctx, table, rows),
            ggml_add(ctx, add, add),
        };
        for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); i++) {
            printf("offload_op %s n=%lld = %d\n", ggml_op_desc(ops[i]), (long long) n, ggml_backend_dev_offload_op(dev, ops[i]));
        }
    }
}

/* ---------------------------------------------------------------------------
 * graph_optimize. test-backend-ops never calls it -- it computes graphs
 * directly -- and node-diff sees it only through hashes after the reorder.
 * Here both backends reorder the same graphs and the new order is printed
 * as original indices. No allocation: the reorder reads ops, sources and
 * view sources, never data. */

/* The scheduler's allocation-dependency callback (ggml-backend.cpp).
 * Vulkan calls it for the external inputs of each
 * topk_moe pattern it keeps whole; each call is printed with both tensors
 * as their index in the original node order (a leaf as its name), so the
 * calls, their order and their targets are compared. */
struct alloc_dep_ctx {
    struct ggml_tensor ** orig;
    int n;
};

static void print_tensor_ref(const struct alloc_dep_ctx * c, const struct ggml_tensor * t) {
    for (int k = 0; k < c->n; k++) {
        if (c->orig[k] == t) { printf("node%d", k); return; }
    }
    printf("leaf[%s %lld,%lld,%lld,%lld]", t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
}

static void record_alloc_dep(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until) {
    const struct alloc_dep_ctx * c = (const struct alloc_dep_ctx *) user_data;
    printf("add_alloc_dep ");
    print_tensor_ref(c, tensor);
    printf(" until ");
    print_tensor_ref(c, until);
    printf("\n");
}

static void print_order(size_t i, const char * name, struct ggml_cgraph * g, ggml_backend_t be) {
    const int n = ggml_graph_n_nodes(g);
    struct ggml_tensor ** orig = (struct ggml_tensor **) malloc(sizeof(*orig) * (size_t) n);
    for (int k = 0; k < n; k++) orig[k] = ggml_graph_node(g, k);
    struct alloc_dep_ctx dep = { orig, n };
    /* add_scratch (v1.1.0) left NULL: no backend calls it at this pin. */
    struct ggml_backend_graph_optimize_params params = { .add_alloc_dep = record_alloc_dep, .add_scratch = NULL, .user_data = &dep };
    be->iface.graph_optimize(be, g, &params);
    printf("dev %zu graph_optimize %s (%d nodes):", i, name, n);
    for (int k = 0; k < n; k++) {
        int at = -1;
        for (int j = 0; j < n; j++) if (orig[j] == ggml_graph_node(g, k)) { at = j; break; }
        printf(" %d", at);
    }
    printf("\n");
    free(orig);
}

/* Two decoder layers: rms_norm*w feeding q/k/v projections, rope on q and
 * k, k written into a cache through view+set_rows, attention, residual
 * add, rms_norm*w, gated FFN, matmul+add+add bias chain, residual add. */
static struct ggml_cgraph * graph_decoder(struct ggml_context * ctx) {
    const int64_t d = 64, nh = 4, hd = 16, nt = 3, ff = 128;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
    struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, nt);
    for (int l = 0; l < 2; l++) {
        struct ggml_tensor * h = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d));
        struct ggml_tensor * q = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, d), h);
        struct ggml_tensor * k = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, d), h);
        struct ggml_tensor * v = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, d), h);
        /* QK-norm, both norms expanded before either rope, so each rope
         * sits a few nodes past its MUL: the reorder has to find it. */
        q = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, q, hd, nh, nt), 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd));
        k = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, k, hd, nh, nt), 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hd));
        ggml_build_forward_expand(g, q);
        ggml_build_forward_expand(g, k);
        q = ggml_rope(ctx, q, pos, (int) hd, GGML_ROPE_TYPE_NEOX);
        k = ggml_rope(ctx, k, pos, (int) hd, GGML_ROPE_TYPE_NEOX);
        struct ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, 16);
        struct ggml_tensor * kc = ggml_set_rows(ctx, cache, ggml_view_2d(ctx, k, d, nt, k->nb[2], 0), rows);
        struct ggml_tensor * att = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, kc, d, 16), ggml_reshape_2d(ctx, q, d, nt)), NULL, 0.125f, 0.0f);
        ggml_build_forward_expand(g, att);
        /* A second reader of the cache through its own view: it depends on
         * the set_rows only through their shared view_src. */
        struct ggml_tensor * q2 = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt), 0.5f);
        struct ggml_tensor * att2 = ggml_mul_mat(ctx, ggml_view_2d(ctx, cache, d, 16, cache->nb[1], 0), q2);
        struct ggml_tensor * o = ggml_add(ctx, ggml_add(ctx, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, d), att), v),
                                          ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, d), att2));
        x = ggml_add(ctx, x, ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, d), o));
        h = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d));
        struct ggml_tensor * gate = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, ff), h);
        struct ggml_tensor * up = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, ff), h);
        struct ggml_tensor * f = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ff, d), ggml_swiglu_split(ctx, gate, up));
        f = ggml_add(ctx, ggml_add(ctx, f, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt)), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt));
        x = ggml_add(ctx, x, f);
    }
    ggml_build_forward_expand(g, x);
    return g;
}

/* llama's MoE router (soft_max, argsort top-k, get_rows, sum_rows, clamp,
 * div: the early_softmax_norm pattern), expert matmuls with add_id and a
 * scale, a snake chain, and ssm_conv + add + silu -- interleaved with
 * independent work so the reorder has something to move. */
static struct ggml_cgraph * graph_patterns(struct ggml_context * ctx) {
    const int64_t n_exp = 8, k_used = 2, nt = 4, d = 32;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    struct ggml_tensor * side = ggml_sqr(ctx, x);
    struct ggml_tensor * logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_exp), x);
    struct ggml_tensor * probs = ggml_soft_max(ctx, logits);
    /* A zero-row GET_ROWS, as a single-token decode of a recurrent model
     * has: ggml_vk_is_empty counts it empty, the reorder's own is_empty
     * does not, and swapping the two moved it among the views. */
    ggml_build_forward_expand(g, ggml_scale(ctx, ggml_get_rows(ctx, x, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 0)), 2.0f));
    struct ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, (int) k_used);
    struct ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_exp, nt), sel);
    w = ggml_reshape_2d(ctx, w, k_used, nt);
    w = ggml_div(ctx, w, ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY));
    w = ggml_reshape_3d(ctx, w, 1, k_used, nt);
    side = ggml_add(ctx, side, x);
    struct ggml_tensor * e = ggml_mul_mat_id(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, d, n_exp), ggml_reshape_3d(ctx, x, d, 1, nt), sel);
    e = ggml_add_id(ctx, e, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_exp), sel);
    e = ggml_mul(ctx, e, w);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);
    struct ggml_tensor * ib = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);
    struct ggml_tensor * sn = ggml_add(ctx, side, ggml_mul(ctx, ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, side, a))), ib));
    struct ggml_tensor * conv = ggml_ssm_conv(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3 + nt, d, 1), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, d));
    conv = ggml_silu(ctx, ggml_add(ctx, conv, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d)));
    ggml_build_forward_expand(g, ggml_add(ctx, ggml_sum_rows(ctx, e), ggml_reshape_3d(ctx, ggml_sum_rows(ctx, sn), 1, 1, nt)));
    ggml_build_forward_expand(g, conv);
    return g;
}

/* llama's MoE router with the normalisation denominator as a SCALE by one
 * with a bias (`expert_weights_norm_eps`, DeepSeek-V4.1's 1e-20) in place of
 * the CLAMP: early softmax, sigmoid with a selection bias, and sqrt(softplus)
 * with one, each kept whole by the reorder through the SCALE form of its
 * pattern. Then the same early-softmax router with a SCALE by two, which is
 * not a bias: neither form matches, so the reorder may split it. Each router
 * follows independent work the first pass can pull ahead. */
static struct ggml_tensor * moe_router_norm(struct ggml_context * ctx, struct ggml_tensor * x, int gating, float denom_scale, float denom_bias) {
    const int64_t n_exp = 8, k_used = 2;
    const int64_t d = x->ne[0], nt = x->ne[1];
    struct ggml_tensor * logits = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, n_exp), x);
    struct ggml_tensor * probs = gating == 0 ? ggml_soft_max(ctx, logits) :
                                 gating == 1 ? ggml_sigmoid(ctx, logits) :
                                               ggml_sqrt(ctx, ggml_softplus(ctx, logits));
    struct ggml_tensor * selection = gating == 0 ? probs : ggml_add(ctx, probs, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp));
    struct ggml_tensor * sel = ggml_argsort_top_k(ctx, selection, (int) k_used);
    struct ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_exp, nt), sel);
    w = ggml_reshape_2d(ctx, w, k_used, nt);
    w = ggml_div(ctx, w, ggml_scale_bias(ctx, ggml_sum_rows(ctx, w), denom_scale, denom_bias));
    return ggml_reshape_3d(ctx, w, 1, k_used, nt);
}

static struct ggml_cgraph * graph_moe_norm_bias(struct ggml_context * ctx) {
    const int64_t d = 32, nt = 4;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    const float scales[4] = { 1.0f, 1.0f, 1.0f, 2.0f };
    const float biases[4] = { 1e-20f, 1e-6f, 1e-6f, 1e-6f };
    const int gatings[4] = { 0, 1, 2, 0 };
    for (int r = 0; r < 4; r++) {
        ggml_build_forward_expand(g, ggml_sqr(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt)));
        ggml_build_forward_expand(g, moe_router_norm(ctx, x, gatings[r], scales[r], biases[r]));
    }
    return g;
}

/* A seeded random DAG: each node is an elementwise op, an rms_norm, a view
 * or a reshape of one or two recent tensors, so dependencies reach back a
 * few nodes -- within and beyond the reorder's 20-node window. */
static struct ggml_cgraph * graph_random(struct ggml_context * ctx, uint32_t seed, int count) {
    uint32_t s = seed;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    enum { POOL = 64 };
    struct ggml_tensor * pool[POOL];
    int np = 0;
    for (int k = 0; k < 4; k++) pool[np++] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
    for (int k = 0; k < count; k++) {
        s = s * 1664525u + 1013904223u;
        const uint32_t r = s >> 8;
        struct ggml_tensor * a = pool[np - 1 - (int) (r % (uint32_t) (np < 12 ? np : 12))];
        struct ggml_tensor * b = pool[np - 1 - (int) ((r >> 8) % (uint32_t) (np < 30 ? np : 30))];
        struct ggml_tensor * t;
        switch ((r >> 16) % 7) {
            case 0:  t = ggml_add(ctx, a, b); break;
            case 1:  t = ggml_mul(ctx, a, b); break;
            case 2:  t = ggml_rms_norm(ctx, a, 1e-6f); break;
            case 3:  t = ggml_view_2d(ctx, a, 16, 4, a->nb[1], 0); break;
            case 4:  t = ggml_reshape_2d(ctx, a, 16, 4); break;
            case 5:  t = ggml_scale(ctx, a, 0.5f); break;
            default: t = ggml_sqr(ctx, a); break;
        }
        if (np == POOL) { memmove(pool, pool + 1, sizeof(pool[0]) * (POOL - 1)); np--; }
        pool[np++] = t;
        if ((r & 7) == 0) ggml_build_forward_expand(g, t);
    }
    ggml_build_forward_expand(g, pool[np - 1]);
    return g;
}

/* A serial chain long enough that nothing past it is in reach, then a
 * snake chain on its last node, then a node that depends on that node
 * too. Only keeping the snake whole stops the reorder from pulling the
 * independent node into the middle of the chain. */
static struct ggml_cgraph * graph_snake_tail(struct ggml_context * ctx) {
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 4);
    struct ggml_tensor * t = x;
    for (int k = 0; k < 24; k++) t = ggml_add(ctx, ggml_sqr(ctx, t), x);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4);
    struct ggml_tensor * ib = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 4);
    ggml_build_forward_expand(g, ggml_add(ctx, t, ggml_mul(ctx, ggml_sqr(ctx, ggml_sin(ctx, ggml_mul(ctx, t, a))), ib)));
    ggml_build_forward_expand(g, ggml_scale(ctx, t, 2.0f));
    return g;
}

/* The fusions the reorder keeps together or pulls forward:
 * RMS_NORM+MUL+ADD(+MUL) and RMS_NORM+VIEW+SET_ROWS kept whole; a MUL that
 * consumes a GELU/SILU a few nodes later, pulled forward when its other
 * operand is a weight or already scheduled; an RMS_NORM's MUL found past
 * independent nodes; a ROPE+VIEW+SET_ROWS whose SET_ROWS sits beyond an
 * unrelated node; and an IMROPE rope. */
static struct ggml_cgraph * graph_fusions_041(struct ggml_context * ctx) {
    const int64_t d = 32, nt = 4, hd = 8, nh = 4;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    struct ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    struct ggml_tensor * res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt);
    struct ggml_tensor * sc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, nt);
    struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
    /* RMS_NORM + MUL + ADD + MUL, consecutive */
    struct ggml_tensor * h = ggml_mul(ctx, ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w), res), sc);
    ggml_build_forward_expand(g, h);
    /* RMS_NORM + MUL + ADD, with independent work expanded first */
    ggml_build_forward_expand(g, ggml_sqr(ctx, res));
    struct ggml_tensor * h2 = ggml_add(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, h, 1e-6f), w), x);
    ggml_build_forward_expand(g, h2);
    /* RMS_NORM, an unrelated node, then its MUL */
    struct ggml_tensor * n3 = ggml_rms_norm(ctx, h2, 1e-6f);
    ggml_build_forward_expand(g, n3);
    ggml_build_forward_expand(g, ggml_scale(ctx, res, 3.0f));
    ggml_build_forward_expand(g, ggml_mul(ctx, n3, w));
    /* RMS_NORM + VIEW + SET_ROWS with a node between the view and the set_rows */
    struct ggml_tensor * r4 = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, h2, hd, nh, nt), 1e-6f);
    struct ggml_tensor * v4 = ggml_view_2d(ctx, r4, d, nt, r4->nb[2], 0);
    ggml_build_forward_expand(g, v4);
    ggml_build_forward_expand(g, ggml_sqr(ctx, x));
    struct ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, 16);
    ggml_build_forward_expand(g, ggml_set_rows(ctx, cache, v4, rows));
    /* GELU then, a few nodes later, the MUL that consumes it with a weight;
     * SILU whose MUL partner is computed only later */
    struct ggml_tensor * ge = ggml_gelu(ctx, h);
    ggml_build_forward_expand(g, ge);
    ggml_build_forward_expand(g, ggml_sqr(ctx, h2));
    ggml_build_forward_expand(g, ggml_scale(ctx, h, 0.25f));
    ggml_build_forward_expand(g, ggml_mul(ctx, ge, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nt)));
    struct ggml_tensor * si = ggml_silu(ctx, h2);
    ggml_build_forward_expand(g, si);
    struct ggml_tensor * late = ggml_sqr(ctx, h);
    ggml_build_forward_expand(g, late);
    ggml_build_forward_expand(g, ggml_mul(ctx, late, si));
    /* ROPE (imrope) + VIEW + SET_ROWS, the SET_ROWS past an unrelated node */
    int sections[4] = { 1, 1, 2, 0 };
    struct ggml_tensor * q = ggml_reshape_3d(ctx, h, hd, nh, nt);
    struct ggml_tensor * pos4 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt * 4);
    struct ggml_tensor * ro = ggml_rope_multi(ctx, q, pos4, NULL, (int) hd, sections, GGML_ROPE_TYPE_IMROPE, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
    struct ggml_tensor * vr = ggml_view_2d(ctx, ro, d, nt, ro->nb[2], 0);
    ggml_build_forward_expand(g, vr);
    ggml_build_forward_expand(g, ggml_scale(ctx, x, 5.0f));
    struct ggml_tensor * cache2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 16);
    ggml_build_forward_expand(g, ggml_set_rows(ctx, cache2, vr, rows));
    (void) pos;
    return g;
}

/* HC_POST_GATE: qwen4exp's hc_combine weights,
 * scale(sigmoid(scale(p))), feeding a DSV4_HC_POST. The reorder keeps the
 * four nodes whole and asks the scheduler to keep their external inputs
 * (p, x, residual, comb) alive until the HC_POST. An independent node
 * comes before the pattern and another after it: the first pass has to
 * skip the pattern's SCALE, which depends on nothing pending, and pull the
 * second forward. Then the same chain without comb, and one whose first
 * scale carries a bias (still kept whole by the reorder, which only
 * matches ops). */
static struct ggml_cgraph * graph_hc_post_gate(struct ggml_context * ctx) {
    const int64_t n_embd = 32, hc = 4, nt = 5;
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    for (int v = 0; v < 3; v++) {
        struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
        struct ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
        struct ggml_tensor * p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);
        struct ggml_tensor * comb = v == 1 ? NULL : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, nt);
        ggml_build_forward_expand(g, ggml_sqr(ctx, x));
        struct ggml_tensor * s1 = v == 2 ? ggml_scale_bias(ctx, p, 0.25f, 1.0f) : ggml_scale(ctx, p, 0.25f);
        struct ggml_tensor * post = ggml_scale(ctx, ggml_sigmoid(ctx, s1), 2.0f);
        ggml_build_forward_expand(g, ggml_dsv4_hc_post(ctx, x, residual, post, comb));
        ggml_build_forward_expand(g, ggml_sqr(ctx, residual));
    }
    return g;
}

/*
 * The test-fusion interface (`tests/test-fusion.cpp`'s proc
 * addresses): which fusions the graph walk took, by label and count, over
 * the graphs above computed on zeroed buffers -- once fused, then reset and
 * with fusion disabled, then enabled again. The labels are a sorted map, so
 * their order is part of the answer.
 */
typedef void * (*fusion_get_t)(ggml_backend_dev_t);
typedef void (*fusion_init_t)(void *);
typedef void (*fusion_reset_t)(void *);
typedef int (*fusion_stats_get_t)(void *, const char **, uint64_t *, int);
typedef void (*fusion_set_enabled_t)(void *, bool);

static void print_fusion_stats(size_t i, const char * what, fusion_stats_get_t get, void * finfo) {
    const int total = get(finfo, NULL, NULL, 0);
    const char * labels[256];
    uint64_t counts[256];
    const int got = get(finfo, labels, counts, total < 256 ? total : 256);
    printf("dev %zu fusion %s: %d labels, %d returned\n", i, what, total, got);
    for (int k = 0; k < got; k++) printf("dev %zu fusion %s %s = %llu\n", i, what, labels[k], (unsigned long long) counts[k]);
    /* a short array stops at n */
    const int two = get(finfo, labels, NULL, 2);
    printf("dev %zu fusion %s first two: %d\n", i, what, two);
}

/* One row, ADD then RMS_NORM of the sum: the add+rms_norm partials, which
 * GGML_VK_DISABLE_FUSION turns off at each use. */
static struct ggml_cgraph * graph_add_rms_row(struct ggml_context * ctx) {
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096);
    ggml_build_forward_expand(g, ggml_rms_norm(ctx, ggml_add(ctx, a, b), 1e-6f));
    ggml_build_forward_expand(g, ggml_rms_norm(ctx, ggml_add(ctx, ggml_add(ctx, a, b), b), 1e-6f));
    return g;
}

static void compute_zeroed(ggml_backend_t be, struct ggml_cgraph * (*make)(struct ggml_context *)) {
    struct ggml_init_params params = { 4096 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_cgraph * g = make(ctx);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (buf) {
        ggml_backend_buffer_clear(buf, 0);
        ggml_backend_graph_compute(be, g);
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
}

static void ask_fusion(size_t i, ggml_backend_dev_t dev, ggml_backend_reg_t reg) {
    fusion_get_t get_fi = (fusion_get_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    fusion_init_t init = (fusion_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    fusion_reset_t reset = (fusion_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
    fusion_stats_get_t get = (fusion_stats_get_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
    fusion_set_enabled_t set_enabled = (fusion_set_enabled_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_set_enabled");
    if (!get_fi || !init || !reset || !get || !set_enabled) { printf("dev %zu fusion: unavailable\n", i); return; }
    ggml_backend_t be = ggml_backend_dev_init(dev, NULL);
    if (be == NULL) return;
    void * finfo = get_fi(dev);
    print_fusion_stats(i, "before init", get, finfo);
    init(finfo);
    compute_zeroed(be, graph_decoder);
    compute_zeroed(be, graph_fusions_041);
    compute_zeroed(be, graph_hc_post_gate);
    compute_zeroed(be, graph_moe_norm_bias);
    compute_zeroed(be, graph_snake_tail);
    compute_zeroed(be, graph_add_rms_row);
    compute_zeroed(be, graph_add_rms_row);
    print_fusion_stats(i, "fused", get, finfo);
    reset(finfo);
    set_enabled(finfo, false);
    compute_zeroed(be, graph_decoder);
    compute_zeroed(be, graph_fusions_041);
    print_fusion_stats(i, "unfused", get, finfo);
    set_enabled(finfo, true);
    compute_zeroed(be, graph_decoder);
    compute_zeroed(be, graph_add_rms_row);
    print_fusion_stats(i, "re-enabled", get, finfo);
    ggml_backend_free(be);
}

static void ask_graph_optimize(size_t i, ggml_backend_dev_t dev) {
    ggml_backend_t be = ggml_backend_dev_init(dev, NULL);
    if (be == NULL) return;
    struct ggml_init_params params = { 4096 * ggml_tensor_overhead() + 10 * ggml_graph_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    print_order(i, "decoder", graph_decoder(ctx), be);
    print_order(i, "patterns", graph_patterns(ctx), be);
    print_order(i, "snake_tail", graph_snake_tail(ctx), be);
    print_order(i, "fusions_041", graph_fusions_041(ctx), be);
    print_order(i, "hc_post_gate", graph_hc_post_gate(ctx), be);
    print_order(i, "moe_norm_bias", graph_moe_norm_bias(ctx), be);
    for (uint32_t seed = 1; seed <= 4; seed++) {
        char name[32];
        snprintf(name, sizeof(name), "random%u", seed);
        print_order(i, name, graph_random(ctx, seed, 150), be);
    }
    ggml_free(ctx);
    ggml_backend_free(be);
}

/*
 * The all-reduce (`ggml-vulkan-comm.cpp`), reached as the meta backend
 * reaches it: through the registry's proc addresses. Two backends -- devices
 * 0 and 1, or device 0 twice when there is one -- and one f32 tensor on
 * each, reduced in place; every byte of both results is hashed. The cases
 * cross each arm of `ggml_backend_vk_comm_allreduce_tensor`: an f32 wire
 * below 1 MiB, an f16 wire at and above it, an f32 wire forced by a
 * GGML_PREC_F32 MUL_MAT, tensors without the compute flag (zero-filled),
 * growth of the shared host buffer, both slot parities, and the refusals
 * (a type, an element count, empty tensors). `comm_init` with one backend
 * must refuse too. Which sync mode ran is not printed by upstream; the GB10
 * and llvmpipe both take `host_bridge` (sync_fd needs a Mesa RADV, ANV or
 * NVK device), so `sync_fd` is not reached on any gate machine.
 */
static void ask_allreduce(ggml_backend_reg_t reg, size_t n_dev) {
    ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    ggml_backend_comm_allreduce_tensor_t allreduce =
        (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    if (comm_init == NULL || comm_free == NULL || allreduce == NULL || n_dev == 0) {
        printf("allreduce: unavailable\n");
        return;
    }
    ggml_backend_t be[2];
    be[0] = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), NULL);
    be[1] = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, n_dev > 1 ? 1 : 0), NULL);
    void * one = comm_init(be, 1);
    printf("allreduce comm_init(1) = %s\n", one ? "ctx" : "null");
    void * comm = comm_init(be, 2);
    printf("allreduce comm_init(2) = %s\n", comm ? "ctx" : "null");
    if (comm != NULL) {
        /* label, elements, type, compute flag, PREC_F32 MUL_MAT, element count of the second */
        struct { const char * label; int64_t ne; enum ggml_type type; int compute; int prec_f32; int64_t ne1; } cases[] = {
            { "f32 1",            1,      GGML_TYPE_F32, 1, 0, 1 },
            { "f32 1000",         1000,   GGML_TYPE_F32, 1, 0, 1000 },
            { "f32 1000 again",   1000,   GGML_TYPE_F32, 1, 0, 1000 },
            { "f16 wire 300000",  300000, GGML_TYPE_F32, 1, 0, 300000 },
            { "f16 wire 262144",  262144, GGML_TYPE_F32, 1, 0, 262144 },
            { "f32 wire 262143",  262143, GGML_TYPE_F32, 1, 0, 262143 },
            { "prec_f32 300000",  300000, GGML_TYPE_F32, 1, 1, 300000 },
            { "no compute 1000",  1000,   GGML_TYPE_F32, 0, 0, 1000 },
            { "no compute 300000", 300000, GGML_TYPE_F32, 0, 0, 300000 },
            { "grow 700000",      700000, GGML_TYPE_F32, 1, 0, 700000 },
            { "f16 refused",      1000,   GGML_TYPE_F16, 1, 0, 1000 },
            { "count refused",    1000,   GGML_TYPE_F32, 1, 0, 999 },
            /* One element, emptied after allocation: an unallocated tensor has no buffer to ask about. */
            { "empty",            1,      GGML_TYPE_F32, 1, 0, 1 },
        };
        for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
            struct ggml_context * tctx[2];
            struct ggml_tensor * t[2];
            ggml_backend_buffer_t buf[2];
            for (int b = 0; b < 2; b++) {
                struct ggml_init_params ip = { ggml_tensor_overhead() * 2, NULL, true };
                tctx[b] = ggml_init(ip);
                t[b] = ggml_new_tensor_1d(tctx[b], cases[k].type, b == 0 ? cases[k].ne : cases[k].ne1);
                if (cases[k].prec_f32) {
                    t[b]->op = GGML_OP_MUL_MAT;
                    t[b]->op_params[0] = GGML_PREC_F32;
                }
                buf[b] = ggml_backend_alloc_ctx_tensors(tctx[b], be[b]);
            }
            /* Under GGML_VK_FORCE_MAX_BUFFER_SIZE the larger cases cannot be
             * allocated at all; say so, as both sides must, and go on. */
            if (buf[0] == NULL || buf[1] == NULL) {
                printf("allreduce %s = unallocated %d %d\n", cases[k].label, buf[0] != NULL, buf[1] != NULL);
                for (int b = 0; b < 2; b++) {
                    if (buf[b] != NULL) ggml_backend_buffer_free(buf[b]);
                    ggml_free(tctx[b]);
                }
                continue;
            }
            for (int b = 0; b < 2; b++) {
                if (cases[k].compute) {
                    t[b]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                }
                if (strcmp(cases[k].label, "empty") == 0) {
                    t[b]->ne[0] = 0;
                }
                const size_t nb = ggml_nbytes(t[b]);
                if (nb > 0) {
                    uint8_t * host = (uint8_t *) malloc(nb);
                    if (cases[k].type == GGML_TYPE_F32) {
                        float * f = (float *) host;
                        for (int64_t i = 0; i < ggml_nelements(t[b]); i++) {
                            /* The low term puts bits below f16's precision in every
                             * value, so an f16 wire and an f32 wire give different
                             * sums: with multiples of 1/8 alone both were exact, and
                             * the f16 threshold and needsF32 injections escaped. */
                            f[i] = (float) ((i * 7 + b * 13 + (int64_t) k * 5) % 101) / 8.0f - 3.0f
                                 + (float) ((i * 2654435761u + (uint32_t) b * 40503u) % 8191u) * 1.0e-6f;
                        }
                    } else {
                        for (size_t i = 0; i < nb; i++) host[i] = (uint8_t) (i * 31 + b);
                    }
                    ggml_backend_tensor_set(t[b], host, 0, nb);
                    free(host);
                }
            }
            const bool ok = allreduce(comm, t);
            ggml_backend_synchronize(be[0]);
            ggml_backend_synchronize(be[1]);
            printf("allreduce %s = %d", cases[k].label, ok);
            for (int b = 0; b < 2; b++) {
                const size_t nb = ggml_nbytes(t[b]);
                uint8_t * host = (uint8_t *) malloc(nb + 1);
                memset(host, 0xa5, nb + 1);
                if (nb > 0) ggml_backend_tensor_get(t[b], host, 0, nb);
                printf(" %016llx", (unsigned long long) fnv(host, nb));
                free(host);
            }
            printf("\n");
            for (int b = 0; b < 2; b++) {
                ggml_backend_buffer_free(buf[b]);
                ggml_free(tctx[b]);
            }
        }
        /* Back to back: two rounds with no synchronize between them, so the
         * second round's partials go out while the first round's adds may
         * still read the other slot. Every case above synchronizes after its
         * round, which serializes them, and a slot parity fixed at 0 escaped. */
        {
            struct ggml_context * bctx[2];
            struct ggml_tensor * bt[2][4];
            ggml_backend_buffer_t bbuf[2];
            const int64_t bne = 1000;
            int ok_alloc = 1;
            for (int b = 0; b < 2; b++) {
                struct ggml_init_params ip = { ggml_tensor_overhead() * 4, NULL, true };
                bctx[b] = ggml_init(ip);
                for (int r = 0; r < 4; r++) {
                    bt[b][r] = ggml_new_tensor_1d(bctx[b], GGML_TYPE_F32, bne);
                }
                bbuf[b] = ggml_backend_alloc_ctx_tensors(bctx[b], be[b]);
                ok_alloc &= bbuf[b] != NULL;
            }
            if (!ok_alloc) {
                printf("allreduce back to back = unallocated\n");
            } else {
                float * host = (float *) malloc(bne * sizeof(float));
                for (int b = 0; b < 2; b++) {
                    for (int r = 0; r < 4; r++) {
                        bt[b][r]->flags |= GGML_TENSOR_FLAG_COMPUTE;
                        for (int64_t i = 0; i < bne; i++) {
                            host[i] = (float) ((i * 11 + b * 17 + r * 23) % 97) / 8.0f - 5.0f
                                    + (float) ((i * 2654435761u + (uint32_t) (b * 4 + r) * 40503u) % 8191u) * 1.0e-6f;
                        }
                        ggml_backend_tensor_set(bt[b][r], host, 0, bne * sizeof(float));
                    }
                }
                free(host);
                int oks = 0;
                for (int r = 0; r < 4; r++) {
                    struct ggml_tensor * pair[2] = { bt[0][r], bt[1][r] };
                    oks = oks * 2 + allreduce(comm, pair);
                }
                ggml_backend_synchronize(be[0]);
                ggml_backend_synchronize(be[1]);
                printf("allreduce back to back = %d", oks);
                uint8_t * out = (uint8_t *) malloc(bne * sizeof(float));
                for (int r = 0; r < 4; r++) {
                    for (int b = 0; b < 2; b++) {
                        ggml_backend_tensor_get(bt[b][r], out, 0, bne * sizeof(float));
                        printf(" %016llx", (unsigned long long) fnv(out, bne * sizeof(float)));
                    }
                }
                free(out);
                printf("\n");
            }
            for (int b = 0; b < 2; b++) {
                if (bbuf[b] != NULL) ggml_backend_buffer_free(bbuf[b]);
                ggml_free(bctx[b]);
            }
        }
        comm_free(comm);
    }
    ggml_backend_free(be[0]);
    ggml_backend_free(be[1]);
}

int main(int argc, char ** argv) {
    if (argc != 2 || (strcmp(argv[1], "port") != 0 && strcmp(argv[1], "ref") != 0)) {
        fprintf(stderr, "usage: vk_backend_diff port|ref\n");
        return 2;
    }
    const int port = strcmp(argv[1], "port") == 0;
    g_port = port;
    ggml_log_set(log_cb, NULL);
    setvbuf(stdout, NULL, _IONBF, 0);

    ggml_backend_reg_t reg = port ? ggml_backend_vk_reg() : ref_ggml_backend_vk_reg();
    printf("reg = %s\n", reg ? "yes" : "null");
    if (reg == NULL) {
        return 0;
    }
    printf("reg name = %s\n", ggml_backend_reg_name(reg));
    const size_t n_dev = ggml_backend_reg_dev_count(reg);
    printf("reg dev_count = %zu\n", n_dev);
    static const char * procs[] = { "ggml_backend_get_features", "ggml_backend_split_buffer_type", "no_such_function",
                                    "ggml_backend_comm_init", "ggml_backend_comm_free", "ggml_backend_comm_allreduce_tensor",
                                    "ggml_backend_fusion_get", "ggml_backend_fusion_stats_init", "ggml_backend_fusion_stats_reset",
                                    "ggml_backend_fusion_stats_get", "ggml_backend_fusion_set_enabled" };
    for (size_t i = 0; i < sizeof(procs) / sizeof(procs[0]); i++) {
        printf("reg proc %s = %s\n", procs[i], ggml_backend_reg_get_proc_address(reg, procs[i]) ? "yes" : "null");
    }

    const int count = port ? ggml_backend_vk_get_device_count() : ref_ggml_backend_vk_get_device_count();
    printf("get_device_count = %d\n", count);

    struct ggml_init_params params = { 1024 * ggml_tensor_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);

    for (size_t i = 0; i < n_dev; i++) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
        printf("dev %zu name = %s\n", i, ggml_backend_dev_name(dev));
        printf("dev %zu description = %s\n", i, ggml_backend_dev_description(dev));
        printf("dev %zu type = %d\n", i, (int) ggml_backend_dev_type(dev));
        struct ggml_backend_dev_props props;
        memset(&props, 0, sizeof(props));
        ggml_backend_dev_get_props(dev, &props);
        printf("dev %zu props name = %s description = %s type = %d device_id = %s total = %zu\n", i,
               props.name, props.description, (int) props.type, props.device_id ? props.device_id : "(null)", props.memory_total);
        printf("dev %zu caps async=%d host_buffer=%d buffer_from_host_ptr=%d events=%d mmap=%d\n", i,
               props.caps.async, props.caps.host_buffer, props.caps.buffer_from_host_ptr, props.caps.events, props.caps.mmap_support);
        size_t free = 0, total = 0;
        if (port) ggml_backend_vk_get_device_memory((int) i, &free, &total);
        else      ref_ggml_backend_vk_get_device_memory((int) i, &free, &total);
        printf("dev %zu get_device_memory total = %zu free<=total = %d\n", i, total, free <= total);

        static const size_t sizes[] = { 1, 2, 7, 12, 256 };
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
            char buf[256];
            memset(buf, 'x', sizeof(buf));
            if (port) ggml_backend_vk_get_device_description((int) i, buf, sizes[s]);
            else      ref_ggml_backend_vk_get_device_description((int) i, buf, sizes[s]);
            buf[sizeof(buf) - 1] = 0;
            printf("dev %zu get_device_description(%zu) = [%s]\n", i, sizes[s], buf);
        }
        ask_offload(dev, ctx);
    }
    if (getenv("VK_DIFF_NO_DEVICE") == NULL) {
        for (size_t i = 0; i < n_dev; i++) {
            ask_buffers(i, ggml_backend_reg_dev_get(reg, i), reg, ctx);
            ask_backend(i, ggml_backend_reg_dev_get(reg, i), ctx);
            ask_graph_optimize(i, ggml_backend_reg_dev_get(reg, i));
            ask_fusion(i, ggml_backend_reg_dev_get(reg, i), reg);
        }
        ask_allreduce(reg, n_dev);
    }
    ggml_free(ctx);

    const struct conv_block_size * cbs = port ? vk_conv_block_sizes : ref_vk_conv_block_sizes;
    for (int i = 0; i < 5; i++) {
        printf("vk_conv_block_sizes[%d] = %u %u %u\n", i, cbs[i].K, cbs[i].NPQ, cbs[i].CRS);
    }
    return 0;
}
