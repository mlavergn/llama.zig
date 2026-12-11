//! The logical device: what `ggml_vk_get_device` learns about a physical
//! device, the `VkDevice` and queues it creates, and every pipeline slot
//! `ggml_vk_load_shaders` fills.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` and
//! `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-types.h` at v1.1.1
//! (`1579b0254`). A device is created once per index and lives for the process, as
//! the C++'s `vk_instance.devices[]` shared pointers do; the C++ destroys
//! them from a static destructor at exit, which the port does not reproduce.

const std = @import("std");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `mul_mat_vec_max_cols` and `p021_max_gqa_ratio` (ggml-vulkan-types.h:393, 395 @1579b0254).
pub const mul_mat_vec_max_cols = 8;
pub const p021_max_gqa_ratio = 8;

/// Ports `dmmv_wg_sizes` (ggml-vulkan-types.h:435 @1579b0254).
pub const DmmvWgSize = enum(u32) { subgroup, large };
pub const dmmv_wg_size_count = 2;

/// Ports `FaCodePath` (ggml-vulkan-types.h:441 @1579b0254).
pub const FaCodePath = enum(u32) { scalar, coopmat1, coopmat2 };

/// Ports `vk_fa_pipeline_state` (ggml-vulkan-types.h:447 @1579b0254). The C++
/// keys a `std::map` on it; only lookup and iteration are needed, so the
/// port hashes it.
pub const FaPipelineState = struct {
    HSK: u32,
    HSV: u32,
    Br: u32,
    Bc: u32,
    D_split: u32,
    row_split: u32,
    shmem_staging: bool,
    path: FaCodePath,
    workgroup_size: u32,
    subgroup_size: u32,
    aligned: bool,
    f32acc: bool,
    flags: u32,
    limit_occupancy_shmem: u32,
    k_type: ggml.impl.ggml_c.ggml_type,
    v_type: ggml.impl.ggml_c.ggml_type,
    bias_bins: u32,
    gqa_tok: u32,
};

/// Ports `vk_conv_halo_key` (ggml-vulkan-types.h:487 @1579b0254): the halo
/// shader's specialization values, in `ConvHaloParams.key`'s order.
pub const ConvHaloKey = [12]u32;

/// Ports `vk_conv2d_pipeline_state` (ggml-vulkan-types.h:489 @1579b0254).
/// `aligned`: the shader can skip K/CRS/NPQ bounds checks and address clamps;
/// `split_k`: the number of workgroups the CRS loop is split across (1 = no
/// split).
pub const Conv2dPipelineState = struct { s0: u32, s1: u32, p0: u32, p1: u32, d0: u32, d1: u32, KW: u32, KH: u32, aligned: u32, split_k: u32 };

/// Ports `vk_conv3d_pipeline_state` (ggml-vulkan-types.h:505 @1579b0254).
pub const Conv3dPipelineState = struct { s0: u32, s1: u32, s2: u32, p0: u32, p1: u32, p2: u32, d0: u32, d1: u32, d2: u32, KW: u32, KH: u32, KD: u32, aligned: u32, split_k: u32 };

/// Ports `vk_solve_tri_pipeline_state` (ggml-vulkan-types.h:519 @1579b0254).
pub const SolveTriPipelineState = struct { N: u32, K: u32 };

/// Ports `vk_xe_fa_pipeline_state` (ggml-vulkan-types.h:469 @1579b0254): the
/// key of `pipeline_xe_fa_decode_dual_phases` and `pipeline_xe_fa_prefill`.
/// The C++ orders a `std::map` on it; only lookup and iteration are needed,
/// so the port hashes it, as it does `vk_fa_pipeline_state`.
pub const XeFaPipelineState = struct {
    HSK: u32,
    HSV: u32,
    qk_ratio: u32,
    pv_ratio: u32,
    decode_n: u32,
    unaligned_seq_len: bool = false,
    unaligned_q: bool = false,
    partial_row_mask: bool = false,
    multi_head_mask: bool = false,
    bias_bins: u32 = 0,
    kv_rows: bool = false,
};

/// Ports `vk_xe_fa_tuning_params` (ggml-vulkan-types.h:1504 @1579b0254).
pub const XeFaTuningParams = struct {
    shmem_sz: usize = 0,
    workgroup_size: [2]u32 = .{ 0, 0 },
    subgroup_size: [2]u32 = .{ 0, 0 },
    tm: u32 = 0,
    tn: u32 = 0,
    tk: u32 = 0,
    prefill_params: struct {
        wg_row: u32 = 0,
        gqa_fold: u32 = 0,
        q_in_reg: u32 = 0,
        p_per_iter: u32 = 0,
        sg_col: u32 = 0,
        acc_count: u32 = 0,
        pipeline_flag: u32 = 0,
    } = .{},
    decode_params: struct {
        p_chunk_ph1: u32 = 0,
        out_per_wg_ph1: u32 = 0,
        split_p_per_iter_ph2: u32 = 0,
        out_row_per_wg_ph2: u32 = 0,
        out_col_per_wg_ph2: u32 = 0,
        pipeline_flag_ph2: u32 = 0,
    } = .{},
};

/// One entry of `vk_device_struct::fusion_counts`: an owned label and its
/// count.
pub const FusionCount = struct { label: [:0]u8, count: u64 };

/// The two phases' pipelines of one Xe decode key.
pub const XeFaDecodePipelines = struct { first: ?*ggml.vulkan.pipeline.Pipeline = null, second: ?*ggml.vulkan.pipeline.Pipeline = null };

/// A dynamic pipeline map: `std::map<State, vk_pipeline>`.
pub fn PipelineMap(comptime K: type) type {
    return std.AutoArrayHashMapUnmanaged(K, ?*ggml.vulkan.pipeline.Pipeline);
}

/// Ports `num_argsort_pipelines`, `num_topk_moe_pipelines` and
/// `num_topk_pipelines` (ggml-vulkan-types.h:538, 540, 542 @1579b0254).
pub const num_argsort_pipelines = 11;
pub const num_topk_moe_pipelines = 10;
pub const num_topk_pipelines = 11;

/// Ports `num_fwht_pipelines`, `fwht_max_subgroup_n`, `fwht_max_subgroup_el_w`
/// and `fwht_rows` (ggml-vulkan-types.h:548, 549, 550, 551 @1579b0254): FWHT
/// block widths with a dedicated pipeline. The subgroup shader keeps
/// n/subgroup_size values per invocation, so widths above
/// fwht_max_subgroup_n, or a subgroup narrow enough to exceed
/// fwht_max_subgroup_el_w values, use the shared-memory shader with one row
/// per workgroup instead.
pub const num_fwht_pipelines = 8;
pub const fwht_max_subgroup_n = 512;
pub const fwht_max_subgroup_el_w = 64;
pub const fwht_rows = 4;

/// Ports `CONV_SHAPE_COUNT` (ggml-vulkan-types.h:417 @1579b0254).
pub const conv_shape_count = 5;

/// Ports `vk_command_buffer` (ggml-vulkan-types.h:333 @1579b0254).
pub const CommandBuffer = struct {
    buf: ggml.vulkan.common.vulkan_c.VkCommandBuffer = null,
    use_counter: u64 = 0,
    in_use: bool = false,
};

/// Ports `vk_command_pool` (ggml-vulkan-types.h:341 @1579b0254). The C++ keeps
/// its buffers in a `std::deque` so pointers to them survive growth; here
/// each is its own allocation.
pub const CommandPool = struct {
    pool: ggml.vulkan.common.vulkan_c.VkCommandPool = null,
    cmd_buffers: std.ArrayList(*CommandBuffer) = .empty,
    q: ?*Queue = null,

    /// Ports `vk_command_pool`'s `init` (ggml-vulkan-types.h:1118 @1579b0254).
    pub fn init(self: *CommandPool, device: *Device, q: *Queue) void {
        self.clearBuffers();
        self.q = q;
        var info = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkCommandPoolCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        info.flags = ggml.vulkan.common.vulkan_c.VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | ggml.vulkan.common.vulkan_c.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        info.queueFamilyIndex = q.queue_family_index;
        ggml.vulkan.common.checkOrAbort(ggml.vulkan.common.dispatch.vkCreateCommandPool.?(device.device, &info, null, &self.pool), "vk::Device::createCommandPool");
    }

    /// Ports `vk_command_pool`'s `destroy` (ggml-vulkan-types.h:1128 @1579b0254).
    pub fn destroy(self: *CommandPool, device: ggml.vulkan.common.vulkan_c.VkDevice) void {
        ggml.vulkan.common.dispatch.vkDestroyCommandPool.?(device, self.pool, null);
        self.pool = null;
        self.clearBuffers();
    }

    fn clearBuffers(self: *CommandPool) void {
        for (self.cmd_buffers.items) |b| std.heap.c_allocator.destroy(b);
        self.cmd_buffers.clearRetainingCapacity();
    }

    /// Ports `vk_command_pool`'s `buffers_in_use` (ggml-vulkan-types.h:352 @1579b0254).
    pub fn buffersInUse(self: *const CommandPool) usize {
        var n: usize = 0;
        for (self.cmd_buffers.items) |b| n += @intFromBool(b.in_use);
        return n;
    }
};

/// Ports `vk_queue_handle` with its two implementations,
/// `vk_queue_handle_synchronized` and `vk_queue_handle_unsynchronized`
/// (ggml-vulkan-types.h:358, 368, 376 @1579b0254): a queue that serialises its
/// own submissions unless the driver synchronises it internally.
/// `device_submit_mutex`, set on NVIDIA, serialises submissions across
/// every queue of the device, around a driver bug.
pub const QueueHandle = struct {
    queue: ggml.vulkan.common.vulkan_c.VkQueue = null,
    device: *Device,
    device_submit_mutex: ?*stdlib.sync.Mutex = null,
    synchronized: bool,
    mutex: stdlib.sync.Mutex = .{},

    pub fn lock(self: *QueueHandle) void {
        if (self.synchronized) self.mutex.lock();
    }

    pub fn unlock(self: *QueueHandle) void {
        if (self.synchronized) self.mutex.unlock();
    }
};

/// Ports `vk_queue` (ggml-vulkan-types.h:382 @1579b0254).
pub const Queue = struct {
    queue_family_index: u32 = 0,
    handle: *QueueHandle,
    cmd_pool: CommandPool = .{},
    stage_flags: ggml.vulkan.common.vulkan_c.VkPipelineStageFlags = 0,
    transfer_only: bool = false,
};

/// `std::recursive_mutex`: a mutex the holding thread may lock again.
/// libc++ builds it on a `PTHREAD_MUTEX_RECURSIVE` mutex, whose attribute
/// type and constant differ between C libraries; this is the same contract
/// over a plain one.
pub const RecursiveMutex = struct {
    m: stdlib.sync.Mutex = .{},
    owner: std.atomic.Value(std.Thread.Id) = .init(0),
    depth: u32 = 0,

    pub fn lock(self: *RecursiveMutex) void {
        const me = std.Thread.getCurrentId();
        if (self.owner.load(.monotonic) == me) {
            self.depth += 1;
            return;
        }
        self.m.lock();
        self.owner.store(me, .monotonic);
        self.depth = 1;
    }

    pub fn unlock(self: *RecursiveMutex) void {
        self.depth -= 1;
        if (self.depth != 0) return;
        self.owner.store(0, .monotonic);
        self.m.unlock();
    }
};

/// Ports `lightning_indexer_k_types` (ggml-vulkan-types.h:714 @1579b0254): the
/// K types the lightning-indexer shader decodes.
pub const lightning_indexer_k_types = [_]ggml.impl.ggml_c.ggml_type{
    ggml.impl.ggml_c.GGML_TYPE_F32,
    ggml.impl.ggml_c.GGML_TYPE_F16,
    ggml.impl.ggml_c.GGML_TYPE_BF16,
    ggml.impl.ggml_c.GGML_TYPE_Q8_0,
    ggml.impl.ggml_c.GGML_TYPE_Q5_1,
    ggml.impl.ggml_c.GGML_TYPE_Q5_0,
    ggml.impl.ggml_c.GGML_TYPE_Q4_1,
    ggml.impl.ggml_c.GGML_TYPE_Q4_0,
    ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
};

/// Ports `ggml_vk_lightning_indexer_k_type_supported` (ggml-vulkan.cpp:155 @1579b0254).
pub fn lightningIndexerKTypeSupported(t: ggml.impl.ggml_c.ggml_type) bool {
    return std.mem.indexOfScalar(ggml.impl.ggml_c.ggml_type, &lightning_indexer_k_types, t) != null;
}

/// Ports `GGML_VK_GDN_CM_V`, `GGML_VK_GDN_CM2_V`, `GGML_VK_GDN_CM_D`,
/// `GGML_VK_GDN_CM_PAD` and `GGML_VK_GDN_CM_LDP` (ggml-vulkan-types.h:246,
/// 247, 248, 249, 250 @1579b0254): the chunked gated-delta-net shaders' value
/// widths, key width and padded row stride.
pub const gdn_cm_v: u32 = 64;
pub const gdn_cm2_v: u32 = 32;
pub const gdn_cm_d: u32 = 128;
pub const gdn_cm_pad: u32 = 8;
pub const gdn_cm_ldp: u32 = gdn_cm_d + gdn_cm_pad;

/// Ports `vk_device_struct` (ggml-vulkan-types.h:728 @1579b0254).
pub const Device = struct {
    mutex: RecursiveMutex = .{},
    queue_submit_mutex: stdlib.sync.Mutex = .{},

    // Guards compile_pending, all_pipelines, and the dynamic pipeline maps.
    // Lock order is device->mutex -> compile_mutex, never the reverse.
    compile_mutex: stdlib.sync.Mutex = .{},
    compile_cv: stdlib.sync.Condition = .{},

    debug_cmdbuf_idx: u32 = 0,

    physical_device: ggml.vulkan.common.vulkan_c.VkPhysicalDevice = null,
    properties: ggml.vulkan.common.vulkan_c.VkPhysicalDeviceProperties = std.mem.zeroes(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceProperties),
    name: [:0]const u8 = "",
    max_memory_allocation_size: u64 = 0,
    max_buffer_size: u64 = 0,
    suballocation_block_size: u64 = 0,
    min_imported_host_pointer_alignment: u64 = 0,
    external_memory_host: bool = false,
    external_semaphore: bool = false,
    fp16: bool = false,
    bf16: bool = false,
    pipeline_robustness: bool = false,
    memory_priority: bool = false,
    device: ggml.vulkan.common.vulkan_c.VkDevice = null,
    vendor_id: u32 = 0,
    driver_id: ggml.vulkan.common.vulkan_c.VkDriverId = 0,
    architecture: ggml.vulkan.instance.Architecture = .other,
    compute_queue: ?*Queue = null,
    transfer_queue: ?*Queue = null,
    single_queue: bool = false,
    support_async: bool = false,
    async_use_transfer_queue: bool = false,
    has_internally_synchronized_queues: bool = false,
    subgroup_size: u32 = 0,
    subgroup_size_log2: u32 = 0,
    shader_core_count: u32 = 0,
    uma: bool = false,
    rebar: bool = false,
    prefer_host_memory: bool = false,
    float_controls_rte_fp16: bool = false,
    float_controls_denorm_preserve_fp16: bool = false,
    subgroup_basic: bool = false,
    subgroup_arithmetic: bool = false,
    subgroup_shuffle: bool = false,
    subgroup_ballot: bool = false,
    subgroup_clustered: bool = false,
    subgroup_vote: bool = false,
    multi_add: bool = false,
    shader_int64: bool = false,
    buffer_device_address: bool = false,
    vulkan_memory_model: bool = false,
    shader_clock: bool = false,

    add_rms_fusion: bool = false,
    partials_binding_alignment: u32 = 0,
    max_nodes_per_submit: u32 = 0,

    shader_64b_indexing: bool = false,

    integer_dot_product: bool = false,
    // Which 4x8 bit packed integer dot products are accelerated
    integer_dot_signed: bool = false,
    integer_dot_mixed: bool = false,
    integer_dot_unsigned: bool = false,
    // 0: default, 1: force mmvq, -1: disable mmvq
    mmvq_mode: i32 = 0,

    subgroup_size_control: bool = false,
    subgroup_min_size: u32 = 0,
    subgroup_max_size: u32 = 0,
    subgroup_require_full_support: bool = false,

    // floor(log2(maxComputeWorkGroupInvocations))
    max_workgroup_size_log2: u32 = 0,

    coopmat_support: bool = false,
    coopmat_acc_f32_support: bool = false,
    coopmat_acc_f16_support: bool = false,
    coopmat_bf16_support: bool = false,
    coopmat_bf16_acc_support: bool = false,
    coopmat_maintenance1: bool = false,
    coopmat_m1_reductions: bool = false,
    coopmat_m1_conversions: bool = false,
    coopmat_m1_per_element_ops: bool = false,
    coopmat_m1_get_coordinate: bool = false,
    coopmat_support_16x16x16_f16acc: bool = false,
    coopmat_support_16x8x16_f16acc: bool = false,
    coopmat_support_16x16x16_f32acc: bool = false,
    coopmat1_fa_support: bool = false,
    coopmat_m: u32 = 0,
    coopmat_n: u32 = 0,
    coopmat_k: u32 = 0,

    coopmat_int_support: bool = false,
    coopmat_int_m: u32 = 0,
    coopmat_int_n: u32 = 0,
    coopmat_int_k: u32 = 0,

    coopmat2: bool = false,
    coopmat2_bf16_support: bool = false,
    coopmat2_gdn_support: bool = false,
    coopmat2_ssm_support: bool = false,
    coopmat2_decode_vector: bool = false,
    coopmat2_reserved_shmem: u32 = 0,

    dot2_f16: bool = false,
    ocp_fp4: bool = false,

    workgroup_memory_explicit_layout: bool = false,
    workgroup_memory_explicit_layout_16bit: bool = false,

    pipeline_executable_properties_support: bool = false,

    device_fault: bool = false,
    pfn_vkGetDeviceFaultInfoEXT: ggml.vulkan.common.vulkan_c.PFN_vkGetDeviceFaultInfoEXT = null,

    serialize_submissions: bool = false,

    diag_cgraph: ?*const ggml.impl.CGraph = null,
    diag_prev_start: c_int = -1,
    diag_prev_end: c_int = -1,

    idx: usize = 0,

    mul_mat_l: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_m: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_s: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_l: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_m: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_s: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),

    // Separate flags for the q8_1 (integer dot) mmq path.
    mul_mat_l_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_m_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_s_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_l_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_m_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),
    mul_mat_id_s_int: [ggml.impl.ggml_c.GGML_TYPE_COUNT]bool = @splat(false),

    dsl: ggml.vulkan.common.vulkan_c.VkDescriptorSetLayout = null,

    pipeline_matmul: std.AutoHashMapUnmanaged(ggml.vulkan.pipeline.MatmulPipelineKey, *ggml.vulkan.pipeline.MatmulPipelineList) = .empty,
    matmul_tile_selector: ?ggml.vulkan.pipeline.MatmulTileSelector = null,
    matmul_id_tile_selector: ?ggml.vulkan.pipeline.MatmulTileSelector = null,

    pipeline_matmul_split_k_reduce: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_matmul_stream_k_fixup: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_mul_mat_scale_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_quantize_q8_1_x4: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_dequant: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_dequant_transpose: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_fa_kv_rows_copy: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dequant_mul_mat_vec_f32_f32: [dmmv_wg_size_count][ggml.impl.ggml_c.GGML_TYPE_COUNT][mul_mat_vec_max_cols]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_dequant_mul_mat_vec_f16_f32: [dmmv_wg_size_count][ggml.impl.ggml_c.GGML_TYPE_COUNT][mul_mat_vec_max_cols]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_dequant_mul_mat_vec_id_f32: [dmmv_wg_size_count][ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),

    pipeline_dequant_mul_mat_vec_q8_1_f32: [dmmv_wg_size_count][ggml.impl.ggml_c.GGML_TYPE_COUNT][mul_mat_vec_max_cols]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_dequant_mul_mat_vec_id_q8_1_f32: [dmmv_wg_size_count][ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),

    pipeline_mul_mat_vec_p021_f16_f32: [p021_max_gqa_ratio]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_mul_mat_vec_nc_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_get_rows: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_get_rows_f32: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_get_rows_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_acc_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_set_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    // [src0][src1][dst], 0=fp32,1=fp16,2=bf16, null where unsupported
    pipeline_add: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_add_norepeat: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_sub: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_sub_norepeat: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_mul: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_mul_norepeat: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_div: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_div_norepeat: [3][3][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    // [src0 0=fp32,1=fp16][src1 0=fp32,1=fp16][dst 0=fp32,1=fp16]
    pipeline_add_rms: [2][2][2]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_add_rms_norepeat: [2][2][2]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),

    // indexed by num_additional_fused_ops == num_adds - 1
    pipeline_multi_add: [ggml.vulkan.pipeline.max_fused_adds]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_multi_add_rms: [ggml.vulkan.pipeline.max_fused_adds]?*ggml.vulkan.pipeline.Pipeline = @splat(null),

    pipeline_add_id_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_concat_i8: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_i16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_i64: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_transpose_i8: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_transpose_i16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_concat_transpose_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_upscale_nearest_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_upscale_bilinear_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_upscale_bicubic_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_upscale_bilinear_antialias_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    // [src/dst 0=fp32,1=fp16,2=bf16]
    pipeline_scale: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_log: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_tri: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_diag: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_clamp: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_sqr: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_sqrt: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_sin: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_cos: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_leaky_relu: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_pad_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_pad_reflect_1d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_roll_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_repeat_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_repeat_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_repeat_i16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f32_bf16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_bf16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_bf16_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_8: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f8_e4m3_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f32_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_i32_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_f32_bf16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_bf16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_bf16_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_8: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_f8_e4m3_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_f32_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_contig_cpy_i32_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_f32_quant: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_cpy_quant_f32: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_cpy_transpose_16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_transpose_32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_transpose_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_transpose_02_16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cpy_transpose_02_32: ?*ggml.vulkan.pipeline.Pipeline = null,
    // [src0 0=fp32,1=fp16][dst]
    pipeline_set_rows_i32: [2][ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),
    pipeline_set_rows_i64: [2][ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),
    pipeline_norm_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_group_norm_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    // [src/dst 0=fp32,1=bf16][mul]
    pipeline_rms_norm: [2][2][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    // [src/dst 0=fp32,1=bf16][residual 0=fp32,1=bf16][post mul]
    pipeline_rms_norm_mul_add: [2][2][2][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(@splat(null)))),
    pipeline_rms_norm_mul_add_partials_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_mul_add_mul_partials_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_set_rows_f32_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_set_rows_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_partials_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_mul_partials_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rms_norm_mul_rope_f32_f32: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_rms_norm_mul_rope_f32_f16: [3]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_rms_norm_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_l2_norm_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    // [src/dst 0=fp32,1=fp16,2=bf16]
    pipeline_unary: [ggml.impl.ggml_c.GGML_UNARY_OP_COUNT][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),

    // fused UNARY+MUL pipelines: [op][0=fp32,1=fp16,2=bf16][norepeat][op_on_b]
    pipeline_unary_mul: [4][3][2][2]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(@splat(null)))),

    pipeline_add1_f16_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_add1_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_add1_f32_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_arange_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_fill_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_fill_f16: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_sleep: ?*ggml.vulkan.pipeline.Pipeline = null,

    // [src/dst 0=fp32,1=fp16,2=bf16]
    pipeline_glu: [ggml.impl.ggml_c.GGML_GLU_OP_COUNT][3]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),

    pipeline_silu_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_short_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_short_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_f32_wg512: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_f32_f16_wg512: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_soft_max_large1_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_large1_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_large2_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_large2_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_large3_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_soft_max_large3_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_rope_norm_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_norm_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_norm_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_neox_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_neox_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_neox_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_multi_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_multi_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_multi_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_vision_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rope_vision_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_argsort_f32: [num_argsort_pipelines]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_argsort_large_f32: [num_argsort_pipelines]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_topk_f32: [num_topk_pipelines]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_topk_radix_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_topk_radix_qsa: ?*ggml.vulkan.pipeline.Pipeline = null, // qwen4 QSA indexer fusion (f16 mask)
    pipeline_sum_rows_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_sum_rows_short_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cross_entropy_loss_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cross_entropy_loss_f32_wg512: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cross_entropy_loss_back_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cross_entropy_loss_back_f32_wg512: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_fwht_f32: [num_fwht_pipelines]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_fwht_f16: [num_fwht_pipelines]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    fwht_rows_per_wg: [num_fwht_pipelines]u32 = @splat(0),
    pipeline_cumsum_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cumsum_small_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cumsum_multipass1_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_cumsum_multipass2_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_argmax_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_count_equal_i32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dsv4_hc_comb_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dsv4_hc_pre_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dsv4_hc_pre_gated_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dsv4_hc_post_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_dsv4_hc_post_nocomb_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_top_k_mask_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_top_k_mask_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_solve_tri_f32: PipelineMap(SolveTriPipelineState) = .empty,
    pipeline_im2col_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_im2col_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_im2col_3d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_im2col_3d_f32_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_timestep_embedding_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_conv_transpose_1d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_col2im_1d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_col2im_1d_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_col2im_1d_bf16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_out_prod_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_snake_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_snake_f16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_snake_bf16: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_pool1d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_pool1d_subgroup_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_pool2d_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_pool2d_subgroup_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rwkv_wkv6_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_rwkv_wkv7_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_gated_linear_attn_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_lightning_indexer_f32: [ggml.impl.ggml_c.GGML_TYPE_COUNT]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    // [size_idx][kda][replay] where size_idx: 0=d16, 1=d32, 2=d64, 3=d128
    pipeline_gated_delta_net: [4][2][2]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(@splat(null))),
    pipeline_gated_delta_net_cm: [2]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_gated_delta_net_cm_v32: [2]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_gated_delta_net_cm_v128: [2]?*ggml.vulkan.pipeline.Pipeline = @splat(null),
    pipeline_ssm_scan_f32_d96: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_f32_d128: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_f32_d256: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_prefill_f32_d96: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_prefill_f32_d128: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_prefill_f32_d256: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_cm2_f32_d96: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_scan_cm2_f32_d128: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_conv_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_conv_silu_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_ssm_conv_bias_silu_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_opt_step_adamw_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_opt_step_sgd_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_conv2d_f32: [conv_shape_count]PipelineMap(Conv2dPipelineState) = @splat(.empty),
    pipeline_conv2d_f16_f32: [conv_shape_count]PipelineMap(Conv2dPipelineState) = @splat(.empty),
    pipeline_conv2d_halo_f16_f32: PipelineMap(ConvHaloKey) = .empty,
    pipeline_conv3d_halo_f16_f32: PipelineMap(ConvHaloKey) = .empty,
    pipeline_conv_transpose_2d_f32: [conv_shape_count]PipelineMap(Conv2dPipelineState) = @splat(.empty),
    pipeline_conv_transpose_2d_f16_f32: [conv_shape_count]PipelineMap(Conv2dPipelineState) = @splat(.empty),
    pipeline_conv3d_f32: [conv_shape_count]PipelineMap(Conv3dPipelineState) = @splat(.empty),
    pipeline_conv3d_f16_f32: [conv_shape_count]PipelineMap(Conv3dPipelineState) = @splat(.empty),
    pipeline_conv2d_dw_whcn_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_conv2d_dw_whcn_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_conv2d_dw_cwhn_f32: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_conv2d_dw_cwhn_f16_f32: ?*ggml.vulkan.pipeline.Pipeline = null,

    pipeline_flash_attn_f32_f16: PipelineMap(FaPipelineState) = .empty,

    pipeline_fa_mask_opt: PipelineMap(struct { u32, u32 }) = .empty,

    pipeline_fa_sparse_compact: ?*ggml.vulkan.pipeline.Pipeline = null,
    pipeline_fa_sparse_compact_subgroup: ?*ggml.vulkan.pipeline.Pipeline = null,
    fa_sparse_compact_use_subgroups: bool = false,

    pipeline_flash_attn_split_k_reduce: ?*ggml.vulkan.pipeline.Pipeline = null,
    /// Intel Xe's two-phase decode flash attention:
    /// `std::map<vk_xe_fa_pipeline_state, std::pair<vk_pipeline, vk_pipeline>>`.
    pipeline_xe_fa_decode_dual_phases: std.AutoArrayHashMapUnmanaged(XeFaPipelineState, XeFaDecodePipelines) = .empty,
    pipeline_xe_fa_prefill: PipelineMap(XeFaPipelineState) = .empty,
    pipeline_count_experts: ?*ggml.vulkan.pipeline.Pipeline = null,

    // [2] is for whether to take n_experts from spec constant (0) or push constant (1)
    pipeline_topk_moe: [num_topk_moe_pipelines][2]?*ggml.vulkan.pipeline.Pipeline = @splat(@splat(null)),

    all_pipelines: std.ArrayList(*ggml.vulkan.pipeline.Pipeline) = .empty,

    fence: ggml.vulkan.common.vulkan_c.VkFence = null,
    sync_staging: ?*ggml.vulkan.buffer.Buffer = null,

    iq_grid_buf: ?*ggml.vulkan.buffer.Buffer = null,

    buffer_type: ggml.impl.ggml_c.struct_ggml_backend_buffer_type = undefined,

    disable_fusion: bool = false,
    fusion_stats_enabled: std.atomic.Value(bool) = .init(false),
    fusion_mutex: stdlib.sync.Mutex = .{},
    /// `std::map<std::string, uint64_t>`: kept sorted by label, as the map
    /// iterates, because `ggml_backend_vk_fusion_stats_get` reports in that
    /// order.
    fusion_counts: std.ArrayList(FusionCount) = .empty,
    disable_descriptor_reuse: bool = false,
    buffer_destroy_count: std.atomic.Value(u64) = .init(0),
    disable_stream_k: bool = false,
    force_stream_k: bool = false,
    disable_host_visible_vidmem: bool = false,
    allow_sysmem_fallback: bool = false,
    disable_graph_optimize: bool = false,
    xe_fa_support: bool = false,
    disable_narrow_mul_mat: bool = false,

    /// Locks the device's recursive mutex, `std::lock_guard<std::recursive_mutex>`.
    pub fn lock(self: *Device) void {
        self.mutex.lock();
    }

    pub fn unlock(self: *Device) void {
        self.mutex.unlock();
    }
};

/// Ports `vk_instance_t`'s `devices` (ggml-vulkan-types.h:1460 @1579b0254).
pub var devices: [ggml.vulkan.common.max_devices]?*Device = @splat(null);

/// `std::make_shared<vk_device_struct>()`: every pipeline slot null.
fn newDevice() *Device {
    const dev = std.heap.c_allocator.create(Device) catch ggml.impl.abort("ggml_vulkan: out of memory");
    dev.* = .{};
    return dev;
}

/// `device->pipeline_matmul[key]`: the key's pair list, created empty on
/// first use as `std::map::operator[]` does. Every key exists after the
/// first walk, so later walks only look up -- never grow the map under a
/// reader in `ggml_vk_get_mul_mat_mat_pipeline_map`.
pub fn matmulPipelines(device: *Device, key: ggml.vulkan.pipeline.MatmulPipelineKey) *ggml.vulkan.pipeline.MatmulPipelineList {
    if (device.pipeline_matmul.get(key)) |list| return list;
    const gop = device.pipeline_matmul.getOrPut(std.heap.c_allocator, key) catch ggml.impl.abort("ggml_vulkan: out of memory");
    if (!gop.found_existing) {
        const list = std.heap.c_allocator.create(ggml.vulkan.pipeline.MatmulPipelineList) catch ggml.impl.abort("ggml_vulkan: out of memory");
        list.* = .empty;
        gop.value_ptr.* = list;
    }
    return gop.value_ptr.*;
}

/// Ports `ggml_vk_find_queue_family_index` (ggml-vulkan.cpp:1044 @1579b0254).
fn findQueueFamilyIndex(props: []const ggml.vulkan.common.vulkan_c.VkQueueFamilyProperties, required: ggml.vulkan.common.vulkan_c.VkQueueFlags, avoid: ggml.vulkan.common.vulkan_c.VkQueueFlags, compute_index: i32, min_num_queues: u32) u32 {
    const qfsize: u32 = @intCast(props.len);
    const other = struct {
        fn f(ci: i32, i: u32) bool {
            return ci < 0 or i != @as(u32, @bitCast(ci));
        }
    }.f;

    // Try with avoid preferences first
    var i: u32 = 0;
    while (i < qfsize) : (i += 1) {
        if (props[i].queueCount >= min_num_queues and other(compute_index, i) and props[i].queueFlags & required != 0 and props[i].queueFlags & avoid == 0) return i;
    }
    // Fall back to only required
    i = 0;
    while (i < qfsize) : (i += 1) {
        if (props[i].queueCount >= min_num_queues and other(compute_index, i) and props[i].queueFlags & required != 0) return i;
    }
    // Fall back to reusing compute queue
    i = 0;
    while (i < qfsize) : (i += 1) {
        if (props[i].queueCount >= min_num_queues and props[i].queueFlags & required != 0) return i;
    }
    // Fall back to ignoring min_num_queries
    i = 0;
    while (i < qfsize) : (i += 1) {
        if (props[i].queueFlags & required != 0) return i;
    }
    // A transfer-capable family need not say so if it has graphics or compute.
    if (compute_index >= 0) return @intCast(compute_index);

    ggml.impl.fprintfStderr("ggml_vulkan: No suitable queue family index found.\n", .{});
    for (props) |q| {
        var buf: [256]u8 = undefined;
        ggml.impl.fprintfStderr("Queue number: %u flags: %s\n", .{ q.queueCount, queueFlagsString(q.queueFlags, &buf).ptr });
    }
    std.c.abort();
}

/// `vk::to_string(vk::QueueFlags)`: `{ Graphics | Compute | ... }`.
fn queueFlagsString(flags: ggml.vulkan.common.vulkan_c.VkQueueFlags, buf: []u8) [:0]const u8 {
    const names = [_]struct { u32, []const u8 }{
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_GRAPHICS_BIT, "Graphics" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT, "Compute" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, "Transfer" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_SPARSE_BINDING_BIT, "SparseBinding" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_PROTECTED_BIT, "Protected" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_VIDEO_DECODE_BIT_KHR, "VideoDecodeKHR" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_VIDEO_ENCODE_BIT_KHR, "VideoEncodeKHR" },
        .{ ggml.vulkan.common.vulkan_c.VK_QUEUE_OPTICAL_FLOW_BIT_NV, "OpticalFlowNV" },
    };
    if (flags == 0) return "{}";
    var w: std.Io.Writer = .fixed(buf[0 .. buf.len - 1]);
    var first = true;
    w.writeAll("{ ") catch {};
    for (names) |n| {
        if (flags & n[0] == 0) continue;
        if (!first) w.writeAll(" | ") catch {};
        w.writeAll(n[1]) catch {};
        first = false;
    }
    w.writeAll(" }") catch {};
    buf[w.end] = 0;
    return buf[0..w.end :0];
}

/// Ports `ggml_vk_create_queue` (ggml-vulkan.cpp:1090 @1579b0254).
fn createQueue(device: *Device, queue_family_index: u32, queue_index: u32, stage_flags: ggml.vulkan.common.vulkan_c.VkPipelineStageFlags, transfer_only: bool) *Queue {
    device.lock();
    defer device.unlock();

    const h = std.heap.c_allocator.create(QueueHandle) catch ggml.impl.abort("ggml_vulkan: out of memory");
    h.* = .{ .device = device, .synchronized = !device.has_internally_synchronized_queues };
    var info2 = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkDeviceQueueInfo2, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2);
    info2.queueFamilyIndex = queue_family_index;
    info2.queueIndex = queue_index;
    if (device.has_internally_synchronized_queues) info2.flags = ggml.vulkan.common.vulkan_c.VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR;
    ggml.vulkan.common.dispatch.vkGetDeviceQueue2.?(device.device, &info2, &h.queue);
    // Avoid concurrent submissions on NVIDIA due to driver bug.
    if (device.vendor_id == ggml.vulkan.common.vendor_id.nvidia) {
        h.device_submit_mutex = &device.queue_submit_mutex;
    }

    const q = std.heap.c_allocator.create(Queue) catch ggml.impl.abort("ggml_vulkan: out of memory");
    q.* = .{ .queue_family_index = queue_family_index, .handle = h, .transfer_only = transfer_only };
    q.cmd_pool.init(device, q);
    q.stage_flags = stage_flags;
    return q;
}

/// Ports `ggml_vk_create_aliased_queue` (ggml-vulkan.cpp:1124 @1579b0254):
/// a second queue record over the same `VkQueue`, with its own pool.
fn createAliasedQueue(device: *Device, source: *const Queue) *Queue {
    device.lock();
    defer device.unlock();
    const q = std.heap.c_allocator.create(Queue) catch ggml.impl.abort("ggml_vulkan: out of memory");
    q.* = .{
        .handle = source.handle,
        .queue_family_index = source.queue_family_index,
        .stage_flags = source.stage_flags,
        .transfer_only = source.transfer_only,
    };
    q.cmd_pool.init(device, q);
    return q;
}

/// Ports `ggml_vk_intel_shader_core_count` (ggml-vulkan.cpp:18618 @1579b0254).
fn intelShaderCoreCount(vkdev: ggml.vulkan.common.vulkan_c.VkPhysicalDevice) u32 {
    var props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceProperties2, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    ggml.vulkan.common.dispatch.vkGetPhysicalDeviceProperties2.?(vkdev, &props);
    if (props.properties.vendorID != ggml.vulkan.common.vendor_id.intel) return 0;
    return switch (props.properties.deviceID) {
        0x56A6 => 6, // A310
        0x5693, 0x56A5, 0x56B1 => 8, // A370M, A380, Pro A40/A50
        0x5697 => 12, // A530M
        0x5692, 0x56B3 => 16, // A550M, Pro A60
        0x56A2 => 24, // A580
        0x5691, 0x56A1 => 28, // A730M, A750
        0x56A0, 0x5690 => 32, // A770, A770M
        0xE212 => 16, // Pro B50
        0xE20C => 18, // B570
        0xE20B, 0xE211, 0xE222 => 20, // B580, Pro B60, Pro B65
        0xE223 => 32, // Pro B70
        0xB080 => 12, // PTL Xe3 LPG 2x6 (12 subslices)
        else => 0,
    };
}

/// `std::stoull` / `std::stoul` on an environment value: leading
/// whitespace, an optional sign, then digits in base 10; anything else, or
/// overflow, throws -- and nothing catches it.
fn stoull(comptime var_name: []const u8, s: [*:0]const u8) u64 {
    return switch (stdlib.num.stoull(std.mem.span(s))) {
        .ok => |v| v,
        .no_conversion => ggml.impl.abort("ggml_vulkan: std::stoull: no conversion (" ++ var_name ++ ")"),
        .out_of_range => ggml.impl.abort("ggml_vulkan: std::stoull: out of range (" ++ var_name ++ ")"),
    };
}

/// `std::stoul`, which is `strtoul` and on an LP64 target the same width as
/// `stoull`; the C++ then narrows the result to `uint32_t`.
fn stoul(comptime var_name: []const u8, s: [*:0]const u8) u32 {
    return @truncate(stoull(var_name, s));
}

/// Links `next` onto the end of a `pNext` chain at `last`, the C++'s
/// `last_struct->pNext = ...; last_struct = ...;`.
fn link(last: **ggml.vulkan.common.vulkan_c.VkBaseOutStructure, next: anytype) void {
    last.*.pNext = @ptrCast(next);
    last.* = @ptrCast(next);
}

/// `ggml_vk_get_device`'s function-local `static std::mutex mutex`.
var get_device_mutex: stdlib.sync.Mutex = .{};

/// Ports `ggml_vk_get_device` (ggml-vulkan.cpp:4862 @1579b0254): creates
/// the logical device for index `idx` on first use, and returns it. One
/// lock covers the whole construction, and the device is published only
/// once it is fully built, so concurrent first calls build it once.
pub fn getDevice(idx: usize) *Device {
    get_device_mutex.lock();
    defer get_device_mutex.unlock();

    if (devices[idx]) |dev| return dev;

    const device = newDevice();

    const dev_num = ggml.vulkan.instance.instance.device_indices.items[idx];

    const physical_devices = ggml.vulkan.common.enumeratePhysicalDevices(ggml.vulkan.instance.instance.instance) catch ggml.vulkan.common.abortLastError();
    defer std.heap.c_allocator.free(physical_devices);
    if (dev_num >= physical_devices.len) {
        ggml.impl.fprintfStderr("ggml_vulkan: Device with index %zu does not exist.\n", .{dev_num});
        ggml.impl.abort("Device not found");
    }

    device.physical_device = physical_devices[dev_num];
    const ext_props = ggml.vulkan.common.enumerateDeviceExtensionProperties(device.physical_device) catch ggml.vulkan.common.abortLastError();
    defer std.heap.c_allocator.free(ext_props);

    device.architecture = ggml.vulkan.instance.getDeviceArchitecture(device.physical_device) catch ggml.vulkan.common.abortLastError();

    device.prefer_host_memory = ggml.vulkan.common.envSet("GGML_VK_PREFER_HOST_MEMORY");
    device.disable_host_visible_vidmem = ggml.vulkan.common.envSet("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM");
    device.allow_sysmem_fallback = ggml.vulkan.common.envSet("GGML_VK_ALLOW_SYSMEM_FALLBACK");
    device.disable_graph_optimize = ggml.vulkan.common.envSet("GGML_VK_DISABLE_GRAPH_OPTIMIZE");
    device.disable_narrow_mul_mat = ggml.vulkan.common.envSet("GGML_VK_DISABLE_NARROW_MUL_MAT");

    var fp16_storage = false;
    var fp16_compute = false;
    var maintenance4_support = false;
    var sm_builtins = false;
    var amd_shader_core_properties2 = false;
    var pipeline_robustness = false;
    var coopmat2_support = false;
    var coopmat2_decode_vector_support = false;
    var pipeline_executable_properties_support = false;
    var internally_sync_support = false;
    device.coopmat_support = false;
    device.integer_dot_product = false;
    device.shader_64b_indexing = false;
    var bfloat16_support = false;
    var dot2_f16_support = false;
    var ocp_microscaling_extension = false;
    var shader_float8_extension = false;
    var workgroup_memory_explicit_layout_support = false;
    var shader_clock_support = false;

    // One `else if` chain in the C++: the first matching arm wins, and an
    // arm whose environment veto is set falls through to the next.
    for (ext_props) |*p| {
        const n = std.mem.sliceTo(&p.extensionName, 0);
        const eq = struct {
            fn f(a: []const u8, b: []const u8) bool {
                return std.mem.eql(u8, a, b);
            }
        }.f;
        if (eq("VK_KHR_maintenance4", n)) {
            maintenance4_support = true;
        } else if (eq("VK_KHR_16bit_storage", n)) {
            fp16_storage = true;
        } else if (eq("VK_KHR_shader_float16_int8", n)) {
            fp16_compute = true;
        } else if (eq("VK_NV_shader_sm_builtins", n)) {
            sm_builtins = true;
        } else if (eq("VK_AMD_shader_core_properties2", n)) {
            amd_shader_core_properties2 = true;
        } else if (eq("VK_EXT_pipeline_robustness", n)) {
            pipeline_robustness = true;
        } else if (eq("VK_EXT_subgroup_size_control", n)) {
            device.subgroup_size_control = true;
        } else if (ggml.vulkan.instance.glslc.coopmat and eq("VK_KHR_cooperative_matrix", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_COOPMAT")) {
            device.coopmat_support = true;
            device.coopmat_m = 0;
            device.coopmat_n = 0;
            device.coopmat_k = 0;
        } else if (ggml.vulkan.instance.glslc.coopmat2 and eq("VK_NV_cooperative_matrix2", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_COOPMAT2")) {
            coopmat2_support = true;
        } else if (ggml.vulkan.instance.glslc.coopmat_maintenance1 and eq("VK_EXT_cooperative_matrix_maintenance1", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_COOPMAT_MAINTENANCE1")) {
            device.coopmat_maintenance1 = true;
        } else if (eq(ggml.vulkan.common.vulkan_c.VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME, n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR")) {
            coopmat2_decode_vector_support = true;
        } else if (ggml.vulkan.instance.glslc.integer_dot and eq("VK_KHR_shader_integer_dot_product", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT")) {
            device.integer_dot_product = true;
        } else if (ggml.vulkan.instance.glslc.bfloat16 and eq("VK_KHR_shader_bfloat16", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_BFLOAT16")) {
            bfloat16_support = true;
        } else if (ggml.vulkan.instance.glslc.float_e2m1 and eq(ggml.vulkan.common.vulkan_c.VK_EXT_SHADER_OCP_MICROSCALING_TYPES_EXTENSION_NAME, n)) {
            ocp_microscaling_extension = true;
        } else if (ggml.vulkan.instance.glslc.float_e4m3 and eq(ggml.vulkan.common.vulkan_c.VK_EXT_SHADER_FLOAT8_EXTENSION_NAME, n)) {
            shader_float8_extension = true;
        } else if (eq("VK_KHR_shader_clock", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_SHADER_CLOCK")) {
            shader_clock_support = true;
        } else if (eq("VK_VALVE_shader_mixed_float_dot_product", n) and !ggml.vulkan.common.envSet("GGML_VK_DISABLE_DOT2")) {
            dot2_f16_support = true;
        } else if (eq("VK_KHR_pipeline_executable_properties", n)) {
            pipeline_executable_properties_support = true;
        } else if (@hasDecl(ggml.vulkan.common.vulkan_c, "VK_KHR_workgroup_memory_explicit_layout") and eq("VK_KHR_workgroup_memory_explicit_layout", n)) {
            workgroup_memory_explicit_layout_support = true;
        } else if (eq("VK_EXT_memory_priority", n) and ggml.vulkan.common.envSet("GGML_VK_ENABLE_MEMORY_PRIORITY")) {
            device.memory_priority = true;
        } else if (eq("VK_EXT_external_memory_host", n)) {
            device.external_memory_host = true;
        } else if (eq("VK_KHR_external_semaphore_fd", n)) {
            device.external_semaphore = true;
        } else if (@hasDecl(ggml.vulkan.common.vulkan_c, "VK_EXT_shader_64bit_indexing") and eq("VK_EXT_shader_64bit_indexing", n)) {
            device.shader_64b_indexing = true;
        } else if (eq(ggml.vulkan.common.vulkan_c.VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME, n)) {
            internally_sync_support = true;
        } else if (eq("VK_EXT_device_fault", n)) {
            device.device_fault = true;
        }
    }

    var props2 = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceProperties2, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    var props3 = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceMaintenance3Properties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES);
    var props4 = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceMaintenance4Properties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES);
    var subgroup_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceSubgroupProperties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
    var driver_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceDriverProperties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES);
    var sm_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderSMBuiltinsPropertiesNV, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV);
    var amd_shader_core_properties2_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderCoreProperties2AMD, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD);
    var vk11_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceVulkan11Properties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES);
    var vk12_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceVulkan12Properties, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES);
    var subgroup_size_control_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceSubgroupSizeControlPropertiesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES);
    var shader_integer_dot_product_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES);
    var external_memory_host_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceExternalMemoryHostPropertiesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT);

    props2.pNext = &props3;
    props3.pNext = &subgroup_props;
    subgroup_props.pNext = &driver_props;
    driver_props.pNext = &vk11_props;
    vk11_props.pNext = &vk12_props;

    var last_struct: *ggml.vulkan.common.vulkan_c.VkBaseOutStructure = @ptrCast(&vk12_props);
    if (maintenance4_support) link(&last_struct, &props4);
    if (sm_builtins) link(&last_struct, &sm_props);
    if (amd_shader_core_properties2) link(&last_struct, &amd_shader_core_properties2_props);
    if (device.subgroup_size_control) link(&last_struct, &subgroup_size_control_props);
    var coopmat2_props = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrix2PropertiesNV, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV);
    if (coopmat2_support) link(&last_struct, &coopmat2_props);
    if (device.integer_dot_product) link(&last_struct, &shader_integer_dot_product_props);
    if (device.external_memory_host) link(&last_struct, &external_memory_host_props);

    ggml.vulkan.common.dispatch.vkGetPhysicalDeviceProperties2.?(device.physical_device, &props2);
    device.properties = props2.properties;
    device.vendor_id = device.properties.vendorID;
    device.driver_id = driver_props.driverID;

    device.external_memory_host = device.external_memory_host and ggml.vulkan.common.externalMemoryHostUsable(device.driver_id);

    // Implementing the async backend interfaces seems broken on older Intel HW.
    device.support_async = (device.vendor_id != ggml.vulkan.common.vendor_id.intel or
        std.mem.indexOf(u8, std.mem.sliceTo(&device.properties.deviceName, 0), "(DG1)") == null) and
        !ggml.vulkan.common.envSet("GGML_VK_DISABLE_ASYNC");
    if (!device.support_async) {
        ggml.impl.logDebug("ggml_vulkan: WARNING: Async execution disabled on certain Intel devices.\n", .{});
    }

    if (stdlib.env.getenv("GGML_VK_FORCE_MAX_ALLOCATION_SIZE")) |s| {
        device.max_memory_allocation_size = stoull("GGML_VK_FORCE_MAX_ALLOCATION_SIZE", s);
    } else if (maintenance4_support) {
        device.max_memory_allocation_size = @min(props3.maxMemoryAllocationSize, props4.maxBufferSize);
    } else {
        device.max_memory_allocation_size = props3.maxMemoryAllocationSize;
    }

    if (stdlib.env.getenv("GGML_VK_FORCE_MAX_BUFFER_SIZE")) |s| {
        device.max_buffer_size = stoull("GGML_VK_FORCE_MAX_BUFFER_SIZE", s);
    } else if (maintenance4_support) {
        device.max_buffer_size = props4.maxBufferSize;
    } else {
        device.max_buffer_size = device.max_memory_allocation_size;
    }

    if (stdlib.env.getenv("GGML_VK_SUBALLOCATION_BLOCK_SIZE")) |s| {
        device.suballocation_block_size = stoull("GGML_VK_SUBALLOCATION_BLOCK_SIZE", s);
    } else {
        // Limit batching of allocations to 1GB by default to avoid fragmentation issues
        device.suballocation_block_size = 1024 * 1024 * 1024;
    }
    device.suballocation_block_size = @min(device.suballocation_block_size, device.max_memory_allocation_size);

    device.subgroup_size = subgroup_props.subgroupSize;
    device.subgroup_size_log2 = @intFromFloat(@log2(@as(f32, @floatFromInt(device.subgroup_size))));
    device.uma = device.properties.deviceType == ggml.vulkan.common.vulkan_c.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    device.rebar = ggml.vulkan.common.hasRebar(device.physical_device);
    if (sm_builtins) {
        device.shader_core_count = sm_props.shaderSMCount;
    } else if (amd_shader_core_properties2) {
        device.shader_core_count = amd_shader_core_properties2_props.activeComputeUnitCount;
    } else if (device.vendor_id == ggml.vulkan.common.vendor_id.intel) {
        device.shader_core_count = intelShaderCoreCount(device.physical_device);
    } else {
        device.shader_core_count = 0;
    }
    device.float_controls_rte_fp16 = vk12_props.shaderRoundingModeRTEFloat16 != 0;
    device.float_controls_denorm_preserve_fp16 = vk12_props.shaderDenormPreserveFloat16 != 0;

    const compute_stage = vk11_props.subgroupSupportedStages & ggml.vulkan.common.vulkan_c.VK_SHADER_STAGE_COMPUTE_BIT != 0;
    const ops = vk11_props.subgroupSupportedOperations;
    device.subgroup_basic = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_BASIC_BIT != 0;
    device.subgroup_arithmetic = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_ARITHMETIC_BIT != 0;
    // Workaround for subgroup arithmetic failing on MoltenVK with AMD GPUs (issue 15846)
    if (@import("builtin").os.tag.isDarwin() and device.vendor_id == ggml.vulkan.common.vendor_id.amd) device.subgroup_arithmetic = false;
    // Workaround for subgroupAdd() returning wrong sums on Adreno after divergent code
    if (device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_QUALCOMM_PROPRIETARY) device.subgroup_arithmetic = false;
    device.subgroup_shuffle = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT != 0;
    if (@import("builtin").os.tag.isDarwin() and device.vendor_id == ggml.vulkan.common.vendor_id.amd) device.subgroup_shuffle = false;
    device.subgroup_clustered = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_CLUSTERED_BIT != 0;
    device.subgroup_ballot = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_BALLOT_BIT != 0;
    device.subgroup_vote = compute_stage and ops & ggml.vulkan.common.vulkan_c.VK_SUBGROUP_FEATURE_VOTE_BIT != 0;

    // Submit at least every 100 nodes, in case there are workloads without as much matmul.
    device.max_nodes_per_submit = 100;
    if (stdlib.env.getenv("GGML_VK_MAX_NODES_PER_SUBMIT")) |s| {
        device.max_nodes_per_submit = @max(stoul("GGML_VK_MAX_NODES_PER_SUBMIT", s), 1);
    }

    const force_disable_f16 = ggml.vulkan.common.envSet("GGML_VK_DISABLE_F16");
    device.fp16 = !force_disable_f16 and fp16_storage and fp16_compute;

    if (!ggml.vulkan.instance.khrCooperativeMatrixSupport(&device.properties, &driver_props, device.architecture)) {
        device.coopmat_support = false;
    }

    device.integer_dot_signed = shader_integer_dot_product_props.integerDotProduct4x8BitPackedSignedAccelerated != 0;
    device.integer_dot_mixed = shader_integer_dot_product_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated != 0;
    device.integer_dot_unsigned = shader_integer_dot_product_props.integerDotProduct4x8BitPackedUnsignedAccelerated != 0;
    device.integer_dot_product = device.integer_dot_product and (device.integer_dot_signed or device.integer_dot_mixed);
    device.min_imported_host_pointer_alignment = external_memory_host_props.minImportedHostPointerAlignment;
    device.max_workgroup_size_log2 = @intFromFloat(@log2(@as(f32, @floatFromInt(device.properties.limits.maxComputeWorkGroupInvocations))));

    var qf_count: u32 = 0;
    ggml.vulkan.common.dispatch.vkGetPhysicalDeviceQueueFamilyProperties.?(device.physical_device, &qf_count, null);
    const queue_family_props = std.heap.c_allocator.alloc(ggml.vulkan.common.vulkan_c.VkQueueFamilyProperties, qf_count) catch ggml.impl.abort("ggml_vulkan: out of memory");
    defer std.heap.c_allocator.free(queue_family_props);
    ggml.vulkan.common.dispatch.vkGetPhysicalDeviceQueueFamilyProperties.?(device.physical_device, &qf_count, queue_family_props.ptr);

    // Try to find a non-graphics compute queue and transfer-focused queues
    const allow_graphics_queue = ggml.vulkan.common.envSet("GGML_VK_ALLOW_GRAPHICS_QUEUE");
    const graphics_flag: ggml.vulkan.common.vulkan_c.VkQueueFlags = if (allow_graphics_queue) 0 else ggml.vulkan.common.vulkan_c.VK_QUEUE_GRAPHICS_BIT;
    const compute_queue_family_index = findQueueFamilyIndex(queue_family_props[0..qf_count], ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT, graphics_flag, -1, 1);
    const transfer_queue_family_index = findQueueFamilyIndex(queue_family_props[0..qf_count], ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, @as(ggml.vulkan.common.vulkan_c.VkQueueFlags, ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT) | graphics_flag, @bitCast(compute_queue_family_index), 1);

    const priorities = [_]f32{ 1.0, 1.0 };
    device.single_queue = compute_queue_family_index == transfer_queue_family_index and queue_family_props[compute_queue_family_index].queueCount == 1;

    var device_queue_create_infos: [2]ggml.vulkan.common.vulkan_c.VkDeviceQueueCreateInfo = undefined;
    var n_queue_create_infos: u32 = 0;
    var device_extensions: std.ArrayList([*:0]const u8) = .empty;
    defer device_extensions.deinit(std.heap.c_allocator);
    const addExt = struct {
        fn f(list: *std.ArrayList([*:0]const u8), name: [*:0]const u8) void {
            list.append(std.heap.c_allocator, name) catch ggml.impl.abort("ggml_vulkan: out of memory");
        }
    }.f;
    var device_features: ggml.vulkan.common.vulkan_c.VkPhysicalDeviceFeatures = undefined;
    ggml.vulkan.common.dispatch.vkGetPhysicalDeviceFeatures.?(device.physical_device, &device_features);

    var device_features2: ggml.vulkan.common.vulkan_c.VkPhysicalDeviceFeatures2 = .{ .sType = ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = null, .features = device_features };
    // The C++ leaves the feature bits of these two uninitialised; the query
    // writes every one of them.
    var vk11_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceVulkan11Features, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    device_features2.pNext = &vk11_features;
    var vk12_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceVulkan12Features, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    vk11_features.pNext = &vk12_features;

    last_struct = @ptrCast(&vk12_features);

    var internally_synchronized_queues_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceInternallySynchronizedQueuesFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INTERNALLY_SYNCHRONIZED_QUEUES_FEATURES_KHR);
    if (internally_sync_support) {
        link(&last_struct, &internally_synchronized_queues_features);
        addExt(&device_extensions, ggml.vulkan.common.vulkan_c.VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME);
    }

    var pl_robustness_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDevicePipelineRobustnessFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES);
    if (pipeline_robustness) {
        link(&last_struct, &pl_robustness_features);
        addExt(&device_extensions, "VK_EXT_pipeline_robustness");
    }

    var memory_priority_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceMemoryPriorityFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT);
    if (device.memory_priority) {
        link(&last_struct, &memory_priority_features);
        addExt(&device_extensions, "VK_EXT_memory_priority");
    }

    var subgroup_size_control_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceSubgroupSizeControlFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES);
    if (device.subgroup_size_control) link(&last_struct, &subgroup_size_control_features);

    var coopmat_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrixFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    if (device.coopmat_support) link(&last_struct, &coopmat_features);

    var coopmat2_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrix2FeaturesNV, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV);
    if (coopmat2_support) {
        link(&last_struct, &coopmat2_features);
        addExt(&device_extensions, "VK_NV_cooperative_matrix2");
    }

    var coopmat_m1_features = ggml.vulkan.common.structure(ggml.vulkan.common.coopmat_maintenance1.Features, ggml.vulkan.common.coopmat_maintenance1.structure_type);
    if (ggml.vulkan.instance.glslc.coopmat_maintenance1 and device.coopmat_support and device.coopmat_maintenance1) link(&last_struct, &coopmat_m1_features);

    var coopmat2_decode_vector_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV);
    if (coopmat2_decode_vector_support) {
        link(&last_struct, &coopmat2_decode_vector_features);
        addExt(&device_extensions, ggml.vulkan.common.vulkan_c.VK_NV_COOPERATIVE_MATRIX_DECODE_VECTOR_EXTENSION_NAME);
    }

    var bfloat16_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderBfloat16FeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR);
    if (bfloat16_support) {
        link(&last_struct, &bfloat16_features);
        addExt(&device_extensions, "VK_KHR_shader_bfloat16");
    }

    var ocp_microscaling_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OCP_MICROSCALING_TYPES_FEATURES_EXT);
    if (ocp_microscaling_extension) {
        link(&last_struct, &ocp_microscaling_features);
        addExt(&device_extensions, ggml.vulkan.common.vulkan_c.VK_EXT_SHADER_OCP_MICROSCALING_TYPES_EXTENSION_NAME);
    }

    var shader_float8_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderFloat8FeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT);
    if (shader_float8_extension) {
        link(&last_struct, &shader_float8_features);
        addExt(&device_extensions, ggml.vulkan.common.vulkan_c.VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    }

    var maint4_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceMaintenance4Features, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES);
    if (maintenance4_support) {
        link(&last_struct, &maint4_features);
        addExt(&device_extensions, "VK_KHR_maintenance4");
    }

    var shader_integer_dot_product_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES);
    if (device.integer_dot_product) {
        link(&last_struct, &shader_integer_dot_product_features);
        addExt(&device_extensions, "VK_KHR_shader_integer_dot_product");
    }

    var shader_clock_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderClockFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR);
    if (shader_clock_support) {
        link(&last_struct, &shader_clock_features);
        addExt(&device_extensions, "VK_KHR_shader_clock");
    }

    var dot2_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE);
    if (dot2_f16_support) {
        link(&last_struct, &dot2_features);
        addExt(&device_extensions, "VK_VALVE_shader_mixed_float_dot_product");
    }

    var pep_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR);
    if (pipeline_executable_properties_support) {
        link(&last_struct, &pep_features);
        addExt(&device_extensions, "VK_KHR_pipeline_executable_properties");
    }

    var wg_explicit_layout_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR);
    if (@hasDecl(ggml.vulkan.common.vulkan_c, "VK_KHR_workgroup_memory_explicit_layout") and workgroup_memory_explicit_layout_support) {
        link(&last_struct, &wg_explicit_layout_features);
        addExt(&device_extensions, "VK_KHR_workgroup_memory_explicit_layout");
    }

    if (device.external_memory_host) addExt(&device_extensions, "VK_EXT_external_memory_host");
    if (device.external_semaphore) addExt(&device_extensions, "VK_KHR_external_semaphore_fd");

    var shader_64bit_indexing_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceShader64BitIndexingFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT);
    if (device.shader_64b_indexing) {
        link(&last_struct, &shader_64bit_indexing_features);
        addExt(&device_extensions, "VK_EXT_shader_64bit_indexing");
    }

    var fault_features = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkPhysicalDeviceFaultFeaturesEXT, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT);
    if (device.device_fault) {
        link(&last_struct, &fault_features);
        addExt(&device_extensions, "VK_EXT_device_fault");
    }

    ggml.vulkan.common.vkGetPhysicalDeviceFeatures2(device.physical_device, &device_features2);

    device.device_fault = device.device_fault and fault_features.deviceFault != 0;
    device.has_internally_synchronized_queues = internally_synchronized_queues_features.internallySynchronizedQueues != 0;

    // Build queue create infos only after querying whether internally synchronized queues are enabled.
    const queue_flags: ggml.vulkan.common.vulkan_c.VkDeviceQueueCreateFlags = if (device.has_internally_synchronized_queues) ggml.vulkan.common.vulkan_c.VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR else 0;
    const qci = struct {
        fn f(flags: ggml.vulkan.common.vulkan_c.VkDeviceQueueCreateFlags, family: u32, count: u32, prio: [*]const f32) ggml.vulkan.common.vulkan_c.VkDeviceQueueCreateInfo {
            var info = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkDeviceQueueCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
            info.flags = flags;
            info.queueFamilyIndex = family;
            info.queueCount = count;
            info.pQueuePriorities = prio;
            return info;
        }
    }.f;
    if (compute_queue_family_index != transfer_queue_family_index) {
        device_queue_create_infos[0] = qci(queue_flags, compute_queue_family_index, 1, &priorities);
        device_queue_create_infos[1] = qci(queue_flags, transfer_queue_family_index, 1, priorities[1..].ptr);
        n_queue_create_infos = 2;
    } else if (!device.single_queue) {
        device_queue_create_infos[0] = qci(queue_flags, compute_queue_family_index, 2, &priorities);
        n_queue_create_infos = 1;
    } else {
        device_queue_create_infos[0] = qci(queue_flags, compute_queue_family_index, 1, &priorities);
        n_queue_create_infos = 1;
    }

    device.pipeline_executable_properties_support = pipeline_executable_properties_support;
    device.fp16 = device.fp16 and vk12_features.shaderFloat16 != 0;
    device.bf16 = bfloat16_support and bfloat16_features.shaderBFloat16Type != 0;
    device.dot2_f16 = dot2_f16_support and dot2_features.shaderMixedFloatDotProductFloat16AccFloat32 != 0;
    device.ocp_fp4 = ocp_microscaling_extension and ocp_microscaling_features.shaderFloat4 != 0 and
        shader_float8_extension and shader_float8_features.shaderFloat8 != 0 and
        !ggml.vulkan.common.envSet("GGML_VK_DISABLE_OCP_FP4");

    if (@hasDecl(ggml.vulkan.common.vulkan_c, "VK_KHR_workgroup_memory_explicit_layout")) {
        device.workgroup_memory_explicit_layout = workgroup_memory_explicit_layout_support and
            wg_explicit_layout_features.workgroupMemoryExplicitLayout != 0;
        device.workgroup_memory_explicit_layout_16bit = device.workgroup_memory_explicit_layout and
            wg_explicit_layout_features.workgroupMemoryExplicitLayout16BitAccess != 0;
    } else {
        device.workgroup_memory_explicit_layout = false;
        device.workgroup_memory_explicit_layout_16bit = false;
    }

    device.pipeline_robustness = pl_robustness_features.pipelineRobustness != 0;
    device.multi_add = vk12_props.shaderRoundingModeRTEFloat16 != 0 and
        device.properties.limits.maxPushConstantsSize >= @sizeOf(ggml.vulkan.push.MultiAdd) and
        !ggml.vulkan.common.envSet("GGML_VK_DISABLE_MULTI_ADD");
    device.shader_int64 = device_features2.features.shaderInt64 != 0;
    device.buffer_device_address = vk12_features.bufferDeviceAddress != 0;
    device.vulkan_memory_model = vk12_features.vulkanMemoryModel != 0;
    device.shader_clock = shader_clock_support and shader_clock_features.shaderDeviceClock != 0;

    if (device.subgroup_size_control) {
        device.subgroup_min_size = subgroup_size_control_props.minSubgroupSize;
        device.subgroup_max_size = subgroup_size_control_props.maxSubgroupSize;
        addExt(&device_extensions, "VK_EXT_subgroup_size_control");
    }
    device.subgroup_size_control = device.subgroup_size_control and
        subgroup_size_control_props.requiredSubgroupSizeStages & ggml.vulkan.common.vulkan_c.VK_SHADER_STAGE_COMPUTE_BIT != 0 and
        subgroup_size_control_features.subgroupSizeControl != 0;
    device.subgroup_require_full_support = subgroup_size_control_features.computeFullSubgroups != 0;

    device.coopmat_support = device.coopmat_support and coopmat_features.cooperativeMatrix != 0;
    device.coopmat1_fa_support = device.coopmat_support and device.subgroup_require_full_support;

    if (ggml.vulkan.instance.glslc.coopmat_maintenance1) {
        device.coopmat_maintenance1 = device.coopmat_support and device.coopmat_maintenance1;
        if (device.coopmat_maintenance1) {
            device.coopmat_m1_reductions = coopmat_m1_features.cooperativeMatrixReductions != 0;
            device.coopmat_m1_conversions = coopmat_m1_features.cooperativeMatrixConversions != 0;
            device.coopmat_m1_per_element_ops = coopmat_m1_features.cooperativeMatrixPerElementOperations != 0;
            device.coopmat_m1_get_coordinate = coopmat_m1_features.cooperativeMatrixGetCoordinate != 0;
            addExt(&device_extensions, ggml.vulkan.common.coopmat_maintenance1.extension_name);
        }
    }

    if (coopmat2_support) {
        if (comptime ggml.vulkan.instance.glslc.coopmat2) {
            if (coopmat2_features.cooperativeMatrixWorkgroupScope != 0 and
                coopmat2_features.cooperativeMatrixFlexibleDimensions != 0 and
                coopmat2_features.cooperativeMatrixReductions != 0 and
                coopmat2_features.cooperativeMatrixConversions != 0 and
                coopmat2_features.cooperativeMatrixPerElementOperations != 0 and
                coopmat2_features.cooperativeMatrixTensorAddressing != 0 and
                coopmat2_features.cooperativeMatrixBlockLoads != 0 and
                vk12_features.bufferDeviceAddress != 0)
            {
                coopmat2Dimensions(device, &coopmat2_props, coopmat2_decode_vector_support, &coopmat2_decode_vector_features, bfloat16_support);
            }
        }
    }

    if (vk11_features.storageBuffer16BitAccess == 0) {
        ggml.impl.fprintfStderr("ggml_vulkan: device %s%zu does not support 16-bit storage.\n", .{ ggml.vulkan.common.name, idx });
        ggml.impl.abort("Unsupported device");
    }

    addExt(&device_extensions, "VK_KHR_16bit_storage");
    if (device.fp16) addExt(&device_extensions, "VK_KHR_shader_float16_int8");

    if (device.coopmat_support) coopmatShapes(device, bfloat16_support);
    if (device.coopmat_support) addExt(&device_extensions, "VK_KHR_cooperative_matrix");

    device.name = std.fmt.allocPrintSentinel(std.heap.c_allocator, ggml.vulkan.common.name ++ "{d}", .{idx}, 0) catch ggml.impl.abort("ggml_vulkan: out of memory");

    var device_create_info = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkDeviceCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    device_create_info.queueCreateInfoCount = n_queue_create_infos;
    device_create_info.pQueueCreateInfos = &device_queue_create_infos;
    device_create_info.enabledExtensionCount = @intCast(device_extensions.items.len);
    device_create_info.ppEnabledExtensionNames = device_extensions.items.ptr;
    device_create_info.pNext = &device_features2;
    ggml.vulkan.common.checkOrAbort(ggml.vulkan.common.dispatch.vkCreateDevice.?(device.physical_device, &device_create_info, null, &device.device), "vk::PhysicalDevice::createDevice");

    if (device.device_fault) {
        device.pfn_vkGetDeviceFaultInfoEXT = @ptrCast(vkGetDeviceProcAddr(device.device, "vkGetDeviceFaultInfoEXT"));
    }

    // Queues
    device.compute_queue = createQueue(device, compute_queue_family_index, 0, ggml.vulkan.common.vulkan_c.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | ggml.vulkan.common.vulkan_c.VK_PIPELINE_STAGE_TRANSFER_BIT, false);

    // Shaders
    // Disable matmul tile sizes early if performance low or not supported
    for (0..ggml.impl.ggml_c.GGML_TYPE_COUNT) |i| {
        switch (device.vendor_id) {
            ggml.vulkan.common.vendor_id.amd => {
                device.mul_mat_l[i] = device.coopmat_support and ggml.vulkan.shaders.amdLargeTileSupported(device);
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = true;
                device.mul_mat_id_l[i] = false;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = true;
            },
            ggml.vulkan.common.vendor_id.intel => {
                // Current Windows driver does not expose BF16 support.
                const use_l_warptile = if (i == ggml.impl.ggml_c.GGML_TYPE_BF16) device.coopmat_bf16_support and device.coopmat_support else device.coopmat_support;
                device.mul_mat_l[i] = use_l_warptile;
                device.mul_mat_id_l[i] = use_l_warptile;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = true;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = true;
            },
            ggml.vulkan.common.vendor_id.apple => {
                device.mul_mat_l[i] = false;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = false;
                device.mul_mat_id_l[i] = false;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = false;
            },
            ggml.vulkan.common.vendor_id.qualcomm => {
                device.mul_mat_l[i] = false;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = !device.coopmat_support;
                device.mul_mat_id_l[i] = false;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = !device.coopmat_support;
            },
            ggml.vulkan.common.vendor_id.samsung => {
                device.mul_mat_l[i] = false;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = true;
                device.mul_mat_id_l[i] = false;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = true;
            },
            else => {
                device.mul_mat_l[i] = true;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = true;
                device.mul_mat_id_l[i] = true;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = true;
            },
        }

        if (comptime ggml.vulkan.common.vulkan_c.VK_HEADER_VERSION >= 287) {
            // Honeykrisp (Asahi Linux) doesn't report VK_VENDOR_ID_APPLE.
            if (device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_MESA_HONEYKRISP) {
                device.mul_mat_l[i] = false;
                device.mul_mat_m[i] = true;
                device.mul_mat_s[i] = false;
                device.mul_mat_id_l[i] = false;
                device.mul_mat_id_m[i] = true;
                device.mul_mat_id_s[i] = false;
            }
        }

        device.mul_mat_l_int[i] = device.mul_mat_l[i];
        device.mul_mat_m_int[i] = device.mul_mat_m[i];
        device.mul_mat_s_int[i] = device.mul_mat_s[i];
        device.mul_mat_id_l_int[i] = device.mul_mat_id_l[i];
        device.mul_mat_id_m_int[i] = device.mul_mat_id_m[i];
        device.mul_mat_id_s_int[i] = device.mul_mat_id_s[i];
    }

    var dsl_binding: [ggml.vulkan.pipeline.num_descriptor_bindings]ggml.vulkan.common.vulkan_c.VkDescriptorSetLayoutBinding = undefined;
    var dsl_binding_flags: [ggml.vulkan.pipeline.num_descriptor_bindings]ggml.vulkan.common.vulkan_c.VkDescriptorBindingFlags = @splat(0);
    for (&dsl_binding, 0..) |*b, i| {
        b.* = .{ .binding = @intCast(i), .descriptorType = ggml.vulkan.common.vulkan_c.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = ggml.vulkan.common.vulkan_c.VK_SHADER_STAGE_COMPUTE_BIT, .pImmutableSamplers = null };
    }
    var dslbfci = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkDescriptorSetLayoutBindingFlagsCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
    dslbfci.bindingCount = dsl_binding_flags.len;
    dslbfci.pBindingFlags = &dsl_binding_flags;
    var dslci = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkDescriptorSetLayoutCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dslci.bindingCount = dsl_binding.len;
    dslci.pBindings = &dsl_binding;
    dslci.pNext = &dslbfci;
    ggml.vulkan.common.checkOrAbort(ggml.vulkan.common.dispatch.vkCreateDescriptorSetLayout.?(device.device, &dslci, null, &device.dsl), "vk::Device::createDescriptorSetLayout");

    if (ggml.vulkan.instance.glslc.coopmat) {
        device.xe_fa_support = device.coopmat_support and device.properties.limits.maxComputeSharedMemorySize >= 48 * 1024 and
            device.workgroup_memory_explicit_layout and device.workgroup_memory_explicit_layout_16bit and
            ((device.vendor_id == ggml.vulkan.common.vendor_id.intel and (device.architecture == .intel_xe2 or (device.architecture == .intel_xe1 and device.uma))) or
                (device.subgroup_size == 32 and device.coopmat_support_16x16x16_f32acc and stdlib.env.getenv("GGML_VK_FORCE_XE_FA") != null));
    }

    ggml.vulkan.shaders.loadShaders(device, null);

    // Prefer a dedicated transfer queue on AMD dGPUs (non-GCN) when graphics queue use is disabled.
    const prefers_transfer_queue = device.vendor_id == ggml.vulkan.common.vendor_id.amd and
        device.architecture != .amd_gcn and !device.uma and !allow_graphics_queue;

    if (!device.single_queue) {
        const transfer_queue_index: u32 = if (compute_queue_family_index == transfer_queue_family_index) 1 else 0;
        device.transfer_queue = createQueue(device, transfer_queue_family_index, transfer_queue_index, ggml.vulkan.common.vulkan_c.VK_PIPELINE_STAGE_TRANSFER_BIT, true);
        device.async_use_transfer_queue = prefers_transfer_queue or ggml.vulkan.common.envSet("GGML_VK_ASYNC_USE_TRANSFER_QUEUE");
    } else {
        device.transfer_queue = createAliasedQueue(device, device.compute_queue.?);
        device.async_use_transfer_queue = false;
    }

    var fence_info = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkFenceCreateInfo, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    ggml.vulkan.common.checkOrAbort(ggml.vulkan.common.dispatch.vkCreateFence.?(device.device, &fence_info, null, &device.fence), "vk::Device::createFence");

    initIqGrids(device);

    device.buffer_type = .{
        .iface = ggml.vulkan.buffer.buffer_type_iface,
        .device = ggml.backend.ggml_backend_reg_dev_get(ggml.vulkan.backend.reg(), idx),
        .context = ggml.vulkan.buffer.BufferTypeCtx.create(device.name, device),
    };

    device.idx = idx;
    device.serialize_submissions = ggml.vulkan.common.envSet("GGML_VK_SERIALIZE_SUBMISSIONS");
    device.disable_fusion = ggml.vulkan.common.envSet("GGML_VK_DISABLE_FUSION");
    device.disable_stream_k = ggml.vulkan.common.envSet("GGML_VK_DISABLE_STREAM_K");
    device.force_stream_k = ggml.vulkan.common.envSet("GGML_VK_FORCE_STREAM_K");

    device.disable_descriptor_reuse = ggml.vulkan.common.envSet("GGML_VK_DISABLE_DESCRIPTOR_REUSE");
    device.add_rms_fusion = device.subgroup_arithmetic and device.vendor_id != ggml.vulkan.common.vendor_id.intel;
    device.partials_binding_alignment = @max(4, @as(u32, @intCast(device.properties.limits.minStorageBufferOffsetAlignment)));

    device.mmvq_mode = 0;
    if (ggml.vulkan.common.envSet("GGML_VK_DISABLE_MMVQ")) {
        device.mmvq_mode = -1;
    } else if (ggml.vulkan.common.envSet("GGML_VK_FORCE_MMVQ")) {
        device.mmvq_mode = 1;
    }

    // publish the device only when it is fully built
    devices[idx] = device;

    return device;
}

/// Ports `vk_iq_grids` (ggml-vulkan.cpp:586 @1579b0254): the grid tables of
/// the IQ1/IQ2/IQ3 types, read by the shaders at `IQ_GRID_BINDING`. The
/// offsets must match the IQ*_GRID_OFFSET values in types.glsl (bytes).
const IqGrids = extern struct {
    iq1s: [ggml.impl.ggml_c.NGRID_IQ1S / 2]u32, // 2 bits per value (v & 3), two grid entries per uint32
    iq1s_gpu: [ggml.impl.ggml_c.NGRID_IQ1S]u32, // 4 bits per value (v + 1), values 0-3 in the low nibbles
    iq2xxs: [256]u64,
    iq2xs: [512]u64,
    iq2s: [1024]u64,
    iq3xxs: [256]u32,
    iq3s: [512]u32,

    comptime {
        std.debug.assert(@offsetOf(IqGrids, "iq1s_gpu") == 4096);
        std.debug.assert(@offsetOf(IqGrids, "iq2xxs") == 12288);
        std.debug.assert(@offsetOf(IqGrids, "iq2xs") == 14336);
        std.debug.assert(@offsetOf(IqGrids, "iq2s") == 18432);
        std.debug.assert(@offsetOf(IqGrids, "iq3xxs") == 26624);
        std.debug.assert(@offsetOf(IqGrids, "iq3s") == 27648);
    }
};

/// Ports `ggml_vk_init_iq_grids` (ggml-vulkan.cpp:602 @1579b0254): packs the
/// grids once per device and uploads them to `iq_grid_buf`. A failed
/// allocation aborts, as the C++'s rethrow out of `ggml_vk_get_device` does.
fn initIqGrids(device: *Device) void {
    const grids = std.heap.c_allocator.create(IqGrids) catch ggml.impl.abort("ggml_vulkan: out of memory");
    defer std.heap.c_allocator.destroy(grids);
    grids.* = std.mem.zeroes(IqGrids); // zero-initialized
    for (0..ggml.impl.ggml_c.NGRID_IQ1S) |i| {
        const g: *const [8]i8 = @ptrCast(&ggml.impl.ggml_c.iq1s_grid[i]);
        var gpu: u32 = 0;
        for (0..8) |j| {
            grids.iq1s[i / 2] |= @as(u32, @bitCast(@as(i32, g[j]) & 3)) << @intCast(16 * (i % 2) + 2 * j);
            gpu |= @as(u32, @bitCast(@as(i32, g[j]) + 1)) << @intCast(8 * (j % 4) + 4 * (j / 4));
        }
        grids.iq1s_gpu[i] = gpu;
    }
    @memcpy(std.mem.asBytes(&grids.iq2xxs), std.mem.asBytes(&ggml.impl.ggml_c.iq2xxs_grid)[0..@sizeOf(@TypeOf(grids.iq2xxs))]);
    @memcpy(std.mem.asBytes(&grids.iq2xs), std.mem.asBytes(&ggml.impl.ggml_c.iq2xs_grid)[0..@sizeOf(@TypeOf(grids.iq2xs))]);
    @memcpy(std.mem.asBytes(&grids.iq2s), std.mem.asBytes(&ggml.impl.ggml_c.iq2s_grid)[0..@sizeOf(@TypeOf(grids.iq2s))]);
    @memcpy(std.mem.asBytes(&grids.iq3xxs), std.mem.asBytes(&ggml.impl.ggml_c.iq3xxs_grid)[0..@sizeOf(@TypeOf(grids.iq3xxs))]);
    @memcpy(std.mem.asBytes(&grids.iq3s), std.mem.asBytes(&ggml.impl.ggml_c.iq3s_grid)[0..@sizeOf(@TypeOf(grids.iq3s))]);

    device.iq_grid_buf = ggml.vulkan.buffer.createBufferDevice(device, @sizeOf(IqGrids)) catch ggml.impl.abort("ggml_vulkan: failed to allocate the IQ grid buffer");
    ggml.vulkan.submit.bufferWrite(device.iq_grid_buf.?, 0, @ptrCast(grids), @sizeOf(IqGrids));
}

extern fn vkGetDeviceProcAddr(device: ggml.vulkan.common.vulkan_c.VkDevice, name: [*:0]const u8) ggml.vulkan.common.vulkan_c.PFN_vkVoidFunction;

/// The coopmat2 flexible-dimension query inside `ggml_vk_get_device`: the
/// device takes the coopmat2 path only if it supports fp16 with both
/// accumulators at workgroup sizes 128 and 256.
fn coopmat2Dimensions(device: *Device, coopmat2_props: *const ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrix2PropertiesNV, decode_vector_support: bool, decode_vector_features: *const ggml.vulkan.common.vulkan_c.VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV, bfloat16_support: bool) void {
    const pfn: ggml.vulkan.common.vulkan_c.PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV = @ptrCast(ggml.vulkan.common.vkGetInstanceProcAddr(ggml.vulkan.instance.instance.instance, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
    var count: u32 = 0;
    _ = pfn.?(device.physical_device, &count, null);
    const flexible_dimensions = std.heap.c_allocator.alloc(ggml.vulkan.common.vulkan_c.VkCooperativeMatrixFlexibleDimensionsPropertiesNV, count) catch ggml.impl.abort("ggml_vulkan: out of memory");
    defer std.heap.c_allocator.free(flexible_dimensions);
    for (flexible_dimensions) |*p| p.* = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkCooperativeMatrixFlexibleDimensionsPropertiesNV, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV);
    _ = pfn.?(device.physical_device, &count, flexible_dimensions.ptr);

    var found_fp16_128 = false;
    var found_fp16_256 = false;
    var found_fp32_128 = false;
    var found_fp32_256 = false;
    var found_bf16_128 = false;
    var found_bf16_256 = false;
    // need to support fp16*fp16 with fp16/fp32 accumulator, for workgroupsize 128
    // with 32x16x16 and 256 with 32x32x16.
    for (flexible_dimensions) |prop| {
        if (prop.saturatingAccumulation != ggml.vulkan.common.vulkan_c.VK_FALSE or prop.scope != ggml.vulkan.common.vulkan_c.VK_SCOPE_WORKGROUP_KHR) continue;
        if (prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR) {
            if (prop.workgroupInvocations == 128 and prop.MGranularity <= 32 and prop.NGranularity <= 16 and prop.KGranularity <= 16) {
                if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR) found_fp16_128 = true;
                if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR) found_fp32_128 = true;
            }
            // The SSM scan's matrix dimensions are d_state (96 or 128), T and ROWS.
            const ssm_dims_ok = struct {
                fn f(g: u32) bool {
                    return g != 0 and 96 % g == 0 and 128 % g == 0 and ggml.vulkan.shaders.ssm_cm2_t % g == 0 and ggml.vulkan.shaders.ssm_cm2_rows % g == 0;
                }
            }.f;
            if (prop.workgroupInvocations == ggml.vulkan.shaders.ssm_cm2_wg_size and
                prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and
                prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and
                ssm_dims_ok(prop.MGranularity) and ssm_dims_ok(prop.NGranularity) and ssm_dims_ok(prop.KGranularity))
            {
                device.coopmat2_ssm_support = true;
            }
            if (prop.workgroupInvocations == 256 and prop.MGranularity <= 32 and prop.NGranularity <= 32 and prop.KGranularity <= 16) {
                if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR) found_fp16_256 = true;
                if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR) found_fp32_256 = true;
            }
        }
        if (ggml.vulkan.instance.glslc.bfloat16 and bfloat16_support and prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and
            prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR)
        {
            if (prop.workgroupInvocations == 128 and prop.MGranularity <= 32 and prop.NGranularity <= 16 and prop.KGranularity <= 16) found_bf16_128 = true;
            // GDN uses M=32, with N/K dimensions that are multiples of 16.
            if (prop.workgroupInvocations == 128 and
                prop.MGranularity != 0 and 32 % prop.MGranularity == 0 and
                prop.NGranularity != 0 and 16 % prop.NGranularity == 0 and
                prop.KGranularity != 0 and 16 % prop.KGranularity == 0)
            {
                device.coopmat2_gdn_support = true;
            }
            if (prop.workgroupInvocations == 256 and prop.MGranularity <= 32 and prop.NGranularity <= 32 and prop.KGranularity <= 16) found_bf16_256 = true;
        }
    }
    // The shared memory of d_state 128 also covers 96.
    device.coopmat2_ssm_support = device.coopmat2_ssm_support and
        coopmat2_props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize >= ggml.vulkan.shaders.ssm_cm2_wg_size and
        device.properties.limits.maxComputeWorkGroupInvocations >= ggml.vulkan.shaders.ssm_cm2_wg_size and
        device.properties.limits.maxComputeWorkGroupSize[0] >= ggml.vulkan.shaders.ssm_cm2_wg_size and
        device.subgroup_size_control and
        device.subgroup_min_size <= ggml.vulkan.shaders.ssm_cm2_t and ggml.vulkan.shaders.ssm_cm2_t <= device.subgroup_max_size and
        @as(u64, ggml.vulkan.shaders.ssmScanCm2ShmemSize(128)) + coopmat2_props.cooperativeMatrixWorkgroupScopeReservedSharedMemory <=
            device.properties.limits.maxComputeSharedMemorySize;
    device.coopmat2_gdn_support = device.coopmat2_gdn_support and
        coopmat2_props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize >= 128 and
        device.properties.limits.maxComputeWorkGroupInvocations >= 128 and
        device.properties.limits.maxComputeWorkGroupSize[0] >= 128 and
        @as(u64, ggml.vulkan.shaders.gatedDeltaNetShmemSize(gdn_cm2_v, true, false)) + coopmat2_props.cooperativeMatrixWorkgroupScopeReservedSharedMemory <=
            device.properties.limits.maxComputeSharedMemorySize;
    if (found_fp16_128 and found_fp16_256 and found_fp32_128 and found_fp32_256 and
        coopmat2_props.cooperativeMatrixFlexibleDimensionsMaxDimension >= 512)
    {
        device.coopmat2 = true;
        device.coopmat2_bf16_support = found_bf16_128 and found_bf16_256;
        device.coopmat2_decode_vector = decode_vector_support and decode_vector_features.cooperativeMatrixDecodeVector != 0;
        device.coopmat2_reserved_shmem = coopmat2_props.cooperativeMatrixWorkgroupScopeReservedSharedMemory;
    }
}

/// The KHR coopmat shape query inside `ggml_vk_get_device`: picks the
/// first fp16 subgroup shape and records which accumulators share it.
fn coopmatShapes(device: *Device, bfloat16_support: bool) void {
    const pfn: ggml.vulkan.common.vulkan_c.PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = @ptrCast(ggml.vulkan.common.vkGetInstanceProcAddr(ggml.vulkan.instance.instance.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    var cm_props_num: u32 = 0;
    _ = pfn.?(device.physical_device, &cm_props_num, null);
    const cm_props = std.heap.c_allocator.alloc(ggml.vulkan.common.vulkan_c.VkCooperativeMatrixPropertiesKHR, cm_props_num) catch ggml.impl.abort("ggml_vulkan: out of memory");
    defer std.heap.c_allocator.free(cm_props);
    // The C++ value-initialises the vector, then sets each `sType`.
    for (cm_props) |*p| p.* = ggml.vulkan.common.structure(ggml.vulkan.common.vulkan_c.VkCooperativeMatrixPropertiesKHR, ggml.vulkan.common.vulkan_c.VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR);
    _ = pfn.?(device.physical_device, &cm_props_num, cm_props.ptr);

    for (cm_props) |prop| {
        if (prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.scope == ggml.vulkan.common.vulkan_c.VK_SCOPE_SUBGROUP_KHR) {
            if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR) {
                // coopmat sizes not set yet
                if (device.coopmat_m == 0) {
                    device.coopmat_acc_f32_support = true;
                    device.coopmat_m = prop.MSize;
                    device.coopmat_n = prop.NSize;
                    device.coopmat_k = prop.KSize;
                } else if (device.coopmat_m == prop.MSize and device.coopmat_n == prop.NSize and device.coopmat_k == prop.KSize) {
                    // Only enable if shape is identical
                    device.coopmat_acc_f32_support = true;
                }
                if (prop.MSize == 16 and prop.NSize == 16 and prop.KSize == 16) device.coopmat_support_16x16x16_f32acc = true;
            } else if (prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT16_KHR) {
                if (device.coopmat_m == 0) {
                    device.coopmat_acc_f16_support = true;
                    device.coopmat_m = prop.MSize;
                    device.coopmat_n = prop.NSize;
                    device.coopmat_k = prop.KSize;
                } else if (device.coopmat_m == prop.MSize and device.coopmat_n == prop.NSize and device.coopmat_k == prop.KSize) {
                    device.coopmat_acc_f16_support = true;
                }
                if (prop.MSize == 16 and prop.NSize == 16 and prop.KSize == 16) device.coopmat_support_16x16x16_f16acc = true;
                if (prop.MSize == 16 and prop.NSize == 8 and prop.KSize == 16) device.coopmat_support_16x8x16_f16acc = true;
            }
        } else if (prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_SINT8_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_SINT8_KHR and
            prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_SINT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_SINT32_KHR and
            prop.scope == ggml.vulkan.common.vulkan_c.VK_SCOPE_SUBGROUP_KHR and device.coopmat_int_m == 0)
        {
            device.coopmat_int_support = true;
            device.coopmat_int_m = prop.MSize;
            device.coopmat_int_n = prop.NSize;
            device.coopmat_int_k = prop.KSize;
        }
        if (ggml.vulkan.instance.glslc.bfloat16 and bfloat16_support and prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and
            prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_FLOAT32_KHR and
            prop.scope == ggml.vulkan.common.vulkan_c.VK_SCOPE_SUBGROUP_KHR)
        {
            if (device.coopmat_m == 0) {
                device.coopmat_bf16_support = true;
                device.coopmat_m = prop.MSize;
                device.coopmat_n = prop.NSize;
                device.coopmat_k = prop.KSize;
            } else if (device.coopmat_m == prop.MSize and device.coopmat_n == prop.NSize and device.coopmat_k == prop.KSize) {
                device.coopmat_bf16_support = true;
            }
        }
        // bf16 accumulator (bf16/bf16/bf16/bf16) at the shader's fixed 16x16x16
        // shape lets the GDN coopmat1 path keep the hi/lo split as accumulators.
        if (ggml.vulkan.instance.glslc.bfloat16 and bfloat16_support and prop.AType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and prop.BType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and
            prop.CType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and prop.ResultType == ggml.vulkan.common.vulkan_c.VK_COMPONENT_TYPE_BFLOAT16_KHR and
            prop.scope == ggml.vulkan.common.vulkan_c.VK_SCOPE_SUBGROUP_KHR and
            prop.MSize == 16 and prop.NSize == 16 and prop.KSize == 16)
        {
            device.coopmat_bf16_acc_support = true;
        }
    }

    if (device.coopmat_m == 0 or !device.coopmat_acc_f32_support) {
        // No suitable matmul mode found
        ggml.impl.logDebug("ggml_vulkan: WARNING: No suitable matrix core mode found. Disabling matrix cores.\n", .{});
        device.coopmat_support = false;
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "findQueueFamilyIndex prefers a family without the avoided flags" {
    const props = [_]ggml.vulkan.common.vulkan_c.VkQueueFamilyProperties{
        .{ .queueFlags = ggml.vulkan.common.vulkan_c.VK_QUEUE_GRAPHICS_BIT | ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT | ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, .queueCount = 16, .timestampValidBits = 0, .minImageTransferGranularity = .{ .width = 0, .height = 0, .depth = 0 } },
        .{ .queueFlags = ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT | ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, .queueCount = 8, .timestampValidBits = 0, .minImageTransferGranularity = .{ .width = 0, .height = 0, .depth = 0 } },
        .{ .queueFlags = ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, .queueCount = 2, .timestampValidBits = 0, .minImageTransferGranularity = .{ .width = 0, .height = 0, .depth = 0 } },
    };
    const compute = findQueueFamilyIndex(&props, ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT, ggml.vulkan.common.vulkan_c.VK_QUEUE_GRAPHICS_BIT, -1, 1);
    try std.testing.expectEqual(@as(u32, 1), compute);
    try std.testing.expectEqual(@as(u32, 2), findQueueFamilyIndex(&props, ggml.vulkan.common.vulkan_c.VK_QUEUE_TRANSFER_BIT, ggml.vulkan.common.vulkan_c.VK_QUEUE_COMPUTE_BIT | ggml.vulkan.common.vulkan_c.VK_QUEUE_GRAPHICS_BIT, @intCast(compute), 1));
}
