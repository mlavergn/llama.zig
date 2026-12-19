//! Type traits, and the shape and layout queries built on them.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml.c` (v1.1.1, `1579b0254`), roughly
//! lines 631-1605. Each function names the C function it replaces and the line
//! it began at.
//!
//! # The traits table
//!
//! `type_traits` is the table every quantized format is described by: block
//! size, bytes per block, and the reference conversion routines. It is
//! generated from the C table rather than retyped, and the entries point at the
//! same `dequantize_row_*` and `quantize_row_*_ref` symbols the C does, which
//! still live in `ggml-quants.c`.
//!
//! `GGML_TYPE_COUNT` is 43 but only 35 entries are populated; the gaps are
//! retired formats and stay zeroed, exactly as the C designated initialisers
//! leave them.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");

// -----------------------------------------------------------------------------
// ggml.h
//
// The header's declarations, in the C ABI's shapes: enums are the
// integer type and constants C gives them, struct fields keep `[*c]`.

/// Ports `GGML_QNT_VERSION` (ggml.h:46 @1579b0254).
pub const GGML_QNT_VERSION = @as(c_int, 2);

/// Ports `GGML_MAX_DIMS` (ggml.h:49 @1579b0254).
pub const GGML_MAX_DIMS = @as(c_int, 4);

/// Ports `GGML_MAX_SRC` (ggml.h:51 @1579b0254).
pub const GGML_MAX_SRC = @as(c_int, 10);

/// Ports `GGML_MAX_N_THREADS` (ggml.h:52 @1579b0254).
pub const GGML_MAX_N_THREADS = @as(c_int, 512);

/// Ports `GGML_MAX_OP_PARAMS` (ggml.h:53 @1579b0254).
pub const GGML_MAX_OP_PARAMS = @as(c_int, 64);

/// Ports `GGML_MAX_NAME` (ggml.h:56 @1579b0254).
pub const GGML_MAX_NAME = @as(c_int, 64);

/// Ports `GGML_DEFAULT_N_THREADS` (ggml.h:59 @1579b0254).
pub const GGML_DEFAULT_N_THREADS = @as(c_int, 4);

/// Ports `GGML_DEFAULT_GRAPH_SIZE` (ggml.h:60 @1579b0254).
pub const GGML_DEFAULT_GRAPH_SIZE = @as(c_int, 2048);

/// Ports `GGML_ROPE_TYPE_NORMAL` (ggml.h:77 @1579b0254).
pub const GGML_ROPE_TYPE_NORMAL = @as(c_int, 0);

/// Ports `GGML_ROPE_TYPE_NEOX` (ggml.h:78 @1579b0254).
pub const GGML_ROPE_TYPE_NEOX = @as(c_int, 2);

/// Ports `GGML_ROPE_TYPE_MROPE` (ggml.h:79 @1579b0254).
pub const GGML_ROPE_TYPE_MROPE = @as(c_int, 8);

/// Ports `GGML_ROPE_TYPE_VISION` (ggml.h:80 @1579b0254).
pub const GGML_ROPE_TYPE_VISION = @as(c_int, 24);

/// Ports `GGML_ROPE_TYPE_IMROPE` (ggml.h:81 @1579b0254).
pub const GGML_ROPE_TYPE_IMROPE = @as(c_int, 40);

/// Ports `GGML_MROPE_SECTIONS` (ggml.h:83 @1579b0254).
pub const GGML_MROPE_SECTIONS = @as(c_int, 4);

/// Ports `ggml_abort_callback_t` (ggml.h:176 @1579b0254).
pub const ggml_abort_callback_t = ?*const fn (error_message: [*c]const u8) callconv(.c) void;

/// Ports `enum ggml_status` (ggml.h:185 @1579b0254).
pub const ggml_status = c_int;
pub const GGML_STATUS_ALLOC_FAILED: c_int = -2;
pub const GGML_STATUS_FAILED: c_int = -1;
pub const GGML_STATUS_SUCCESS: c_int = 0;
pub const GGML_STATUS_ABORTED: c_int = 1;

/// Ports `ggml_fp16_t` (ggml.h:197 @1579b0254).
pub const ggml_fp16_t = u16;

/// Ports `ggml_bf16_t` (ggml.h:204 @1579b0254).
pub const ggml_bf16_t = extern struct {
    bits: u16 = 0,
};

/// Ports `ggml_fp8_e4m3_t` (ggml.h:211 @1579b0254).
pub const ggml_fp8_e4m3_t = extern struct {
    bits: u8 = 0,
};

/// Ports `struct ggml_context` (ggml.h:214 @1579b0254): opaque in the
/// header; `ggml.c` defines it, ported as `context.Context`.
pub const ggml_context = mod.context.Context;

/// Ports `struct ggml_cgraph` (ggml.h:215 @1579b0254): opaque in the
/// header; `ggml-impl.h` defines it, ported as `impl.CGraph`.
pub const ggml_cgraph = mod.impl.CGraph;

/// Ports `enum ggml_type` (ggml.h:218 @1579b0254).
pub const ggml_type = c_uint;
pub const GGML_TYPE_F32: c_int = 0;
pub const GGML_TYPE_F16: c_int = 1;
pub const GGML_TYPE_Q4_0: c_int = 2;
pub const GGML_TYPE_Q4_1: c_int = 3;
pub const GGML_TYPE_Q5_0: c_int = 6;
pub const GGML_TYPE_Q5_1: c_int = 7;
pub const GGML_TYPE_Q8_0: c_int = 8;
pub const GGML_TYPE_Q8_1: c_int = 9;
pub const GGML_TYPE_Q2_K: c_int = 10;
pub const GGML_TYPE_Q3_K: c_int = 11;
pub const GGML_TYPE_Q4_K: c_int = 12;
pub const GGML_TYPE_Q5_K: c_int = 13;
pub const GGML_TYPE_Q6_K: c_int = 14;
pub const GGML_TYPE_Q8_K: c_int = 15;
pub const GGML_TYPE_IQ2_XXS: c_int = 16;
pub const GGML_TYPE_IQ2_XS: c_int = 17;
pub const GGML_TYPE_IQ3_XXS: c_int = 18;
pub const GGML_TYPE_IQ1_S: c_int = 19;
pub const GGML_TYPE_IQ4_NL: c_int = 20;
pub const GGML_TYPE_IQ3_S: c_int = 21;
pub const GGML_TYPE_IQ2_S: c_int = 22;
pub const GGML_TYPE_IQ4_XS: c_int = 23;
pub const GGML_TYPE_I8: c_int = 24;
pub const GGML_TYPE_I16: c_int = 25;
pub const GGML_TYPE_I32: c_int = 26;
pub const GGML_TYPE_I64: c_int = 27;
pub const GGML_TYPE_F64: c_int = 28;
pub const GGML_TYPE_IQ1_M: c_int = 29;
pub const GGML_TYPE_BF16: c_int = 30;
pub const GGML_TYPE_TQ1_0: c_int = 34;
pub const GGML_TYPE_TQ2_0: c_int = 35;
pub const GGML_TYPE_MXFP4: c_int = 39;
pub const GGML_TYPE_NVFP4: c_int = 40;
pub const GGML_TYPE_Q1_0: c_int = 41;
pub const GGML_TYPE_Q2_0: c_int = 42;
pub const GGML_TYPE_F8_E4M3: c_int = 43;
pub const GGML_TYPE_COUNT: c_int = 44;

/// Ports `enum ggml_prec` (ggml.h:273 @1579b0254).
pub const ggml_prec = c_uint;
pub const GGML_PREC_UNDEFINED: c_int = 0;
pub const GGML_PREC_F32: c_int = 10;
pub const GGML_PREC_BF16: c_int = 15;
pub const GGML_PREC_F16: c_int = 20;
pub const GGML_PREC_Q8: c_int = 30;
pub const GGML_PREC_Q4: c_int = 40;

/// Ports `enum ggml_op_hint` (ggml.h:283 @1579b0254).
pub const ggml_op_hint = c_uint;
pub const GGML_HINT_NONE: c_int = 0;
pub const GGML_HINT_SRC0_IS_HADAMARD: c_int = 1;

/// Ports `enum ggml_ftype` (ggml.h:290 @1579b0254).
pub const ggml_ftype = c_int;
pub const GGML_FTYPE_UNKNOWN: c_int = -1;
pub const GGML_FTYPE_ALL_F32: c_int = 0;
pub const GGML_FTYPE_MOSTLY_F16: c_int = 1;
pub const GGML_FTYPE_MOSTLY_Q4_0: c_int = 2;
pub const GGML_FTYPE_MOSTLY_Q4_1: c_int = 3;
pub const GGML_FTYPE_MOSTLY_Q4_1_SOME_F16: c_int = 4;
pub const GGML_FTYPE_MOSTLY_Q8_0: c_int = 7;
pub const GGML_FTYPE_MOSTLY_Q5_0: c_int = 8;
pub const GGML_FTYPE_MOSTLY_Q5_1: c_int = 9;
pub const GGML_FTYPE_MOSTLY_Q2_K: c_int = 10;
pub const GGML_FTYPE_MOSTLY_Q3_K: c_int = 11;
pub const GGML_FTYPE_MOSTLY_Q4_K: c_int = 12;
pub const GGML_FTYPE_MOSTLY_Q5_K: c_int = 13;
pub const GGML_FTYPE_MOSTLY_Q6_K: c_int = 14;
pub const GGML_FTYPE_MOSTLY_IQ2_XXS: c_int = 15;
pub const GGML_FTYPE_MOSTLY_IQ2_XS: c_int = 16;
pub const GGML_FTYPE_MOSTLY_IQ3_XXS: c_int = 17;
pub const GGML_FTYPE_MOSTLY_IQ1_S: c_int = 18;
pub const GGML_FTYPE_MOSTLY_IQ4_NL: c_int = 19;
pub const GGML_FTYPE_MOSTLY_IQ3_S: c_int = 20;
pub const GGML_FTYPE_MOSTLY_IQ2_S: c_int = 21;
pub const GGML_FTYPE_MOSTLY_IQ4_XS: c_int = 22;
pub const GGML_FTYPE_MOSTLY_IQ1_M: c_int = 23;
pub const GGML_FTYPE_MOSTLY_BF16: c_int = 24;
pub const GGML_FTYPE_MOSTLY_MXFP4: c_int = 25;
pub const GGML_FTYPE_MOSTLY_NVFP4: c_int = 26;
pub const GGML_FTYPE_MOSTLY_Q1_0: c_int = 27;
pub const GGML_FTYPE_MOSTLY_Q2_0: c_int = 28;
pub const GGML_FTYPE_MOSTLY_F8_E4M3: c_int = 29;

/// Ports `enum ggml_op` (ggml.h:324 @1579b0254).
pub const ggml_op = c_uint;
pub const GGML_OP_NONE: c_int = 0;
pub const GGML_OP_DUP: c_int = 1;
pub const GGML_OP_ADD: c_int = 2;
pub const GGML_OP_ADD_ID: c_int = 3;
pub const GGML_OP_ACC: c_int = 4;
pub const GGML_OP_SUB: c_int = 5;
pub const GGML_OP_MUL: c_int = 6;
pub const GGML_OP_DIV: c_int = 7;
pub const GGML_OP_SQR: c_int = 8;
pub const GGML_OP_SQRT: c_int = 9;
pub const GGML_OP_LOG: c_int = 10;
pub const GGML_OP_SIN: c_int = 11;
pub const GGML_OP_COS: c_int = 12;
pub const GGML_OP_SUM: c_int = 13;
pub const GGML_OP_SUM_ROWS: c_int = 14;
pub const GGML_OP_CUMSUM: c_int = 15;
pub const GGML_OP_MEAN: c_int = 16;
pub const GGML_OP_ARGMAX: c_int = 17;
pub const GGML_OP_COUNT_EQUAL: c_int = 18;
pub const GGML_OP_REPEAT: c_int = 19;
pub const GGML_OP_REPEAT_BACK: c_int = 20;
pub const GGML_OP_CONCAT: c_int = 21;
pub const GGML_OP_SILU_BACK: c_int = 22;
pub const GGML_OP_NORM: c_int = 23;
pub const GGML_OP_RMS_NORM: c_int = 24;
pub const GGML_OP_RMS_NORM_BACK: c_int = 25;
pub const GGML_OP_GROUP_NORM: c_int = 26;
pub const GGML_OP_L2_NORM: c_int = 27;
pub const GGML_OP_MUL_MAT: c_int = 28;
pub const GGML_OP_MUL_MAT_ID: c_int = 29;
pub const GGML_OP_OUT_PROD: c_int = 30;
pub const GGML_OP_SCALE: c_int = 31;
pub const GGML_OP_SET: c_int = 32;
pub const GGML_OP_CPY: c_int = 33;
pub const GGML_OP_CONT: c_int = 34;
pub const GGML_OP_RESHAPE: c_int = 35;
pub const GGML_OP_VIEW: c_int = 36;
pub const GGML_OP_PERMUTE: c_int = 37;
pub const GGML_OP_TRANSPOSE: c_int = 38;
pub const GGML_OP_GET_ROWS: c_int = 39;
pub const GGML_OP_GET_ROWS_BACK: c_int = 40;
pub const GGML_OP_SET_ROWS: c_int = 41;
pub const GGML_OP_DIAG: c_int = 42;
pub const GGML_OP_SOFT_MAX: c_int = 43;
pub const GGML_OP_SOFT_MAX_BACK: c_int = 44;
pub const GGML_OP_ROPE: c_int = 45;
pub const GGML_OP_ROPE_BACK: c_int = 46;
pub const GGML_OP_CLAMP: c_int = 47;
pub const GGML_OP_CONV_TRANSPOSE_1D: c_int = 48;
pub const GGML_OP_IM2COL: c_int = 49;
pub const GGML_OP_IM2COL_BACK: c_int = 50;
pub const GGML_OP_IM2COL_3D: c_int = 51;
pub const GGML_OP_COL2IM_1D: c_int = 52;
pub const GGML_OP_CONV_2D: c_int = 53;
pub const GGML_OP_CONV_3D: c_int = 54;
pub const GGML_OP_CONV_2D_DW: c_int = 55;
pub const GGML_OP_CONV_TRANSPOSE_2D: c_int = 56;
pub const GGML_OP_POOL_1D: c_int = 57;
pub const GGML_OP_POOL_2D: c_int = 58;
pub const GGML_OP_POOL_2D_BACK: c_int = 59;
pub const GGML_OP_UPSCALE: c_int = 60;
pub const GGML_OP_PAD: c_int = 61;
pub const GGML_OP_PAD_REFLECT_1D: c_int = 62;
pub const GGML_OP_ROLL: c_int = 63;
pub const GGML_OP_ARANGE: c_int = 64;
pub const GGML_OP_TIMESTEP_EMBEDDING: c_int = 65;
pub const GGML_OP_ARGSORT: c_int = 66;
pub const GGML_OP_TOP_K: c_int = 67;
pub const GGML_OP_LEAKY_RELU: c_int = 68;
pub const GGML_OP_TRI: c_int = 69;
pub const GGML_OP_FILL: c_int = 70;
pub const GGML_OP_FLASH_ATTN_EXT: c_int = 71;
pub const GGML_OP_FLASH_ATTN_BACK: c_int = 72;
pub const GGML_OP_SSM_CONV: c_int = 73;
pub const GGML_OP_SSM_SCAN: c_int = 74;
pub const GGML_OP_WIN_PART: c_int = 75;
pub const GGML_OP_WIN_UNPART: c_int = 76;
pub const GGML_OP_GET_REL_POS: c_int = 77;
pub const GGML_OP_ADD_REL_POS: c_int = 78;
pub const GGML_OP_RWKV_WKV6: c_int = 79;
pub const GGML_OP_GATED_LINEAR_ATTN: c_int = 80;
pub const GGML_OP_RWKV_WKV7: c_int = 81;
pub const GGML_OP_SOLVE_TRI: c_int = 82;
pub const GGML_OP_GATED_DELTA_NET: c_int = 83;
pub const GGML_OP_LIGHTNING_INDEXER: c_int = 84;
pub const GGML_OP_DSV4_HC_COMB: c_int = 85;
pub const GGML_OP_DSV4_HC_PRE: c_int = 86;
pub const GGML_OP_DSV4_HC_POST: c_int = 87;
pub const GGML_OP_TOP_K_MASK: c_int = 88;
pub const GGML_OP_UNARY: c_int = 89;
pub const GGML_OP_MAP_CUSTOM1: c_int = 90;
pub const GGML_OP_MAP_CUSTOM2: c_int = 91;
pub const GGML_OP_MAP_CUSTOM3: c_int = 92;
pub const GGML_OP_CUSTOM: c_int = 93;
pub const GGML_OP_CROSS_ENTROPY_LOSS: c_int = 94;
pub const GGML_OP_CROSS_ENTROPY_LOSS_BACK: c_int = 95;
pub const GGML_OP_OPT_STEP_ADAMW: c_int = 96;
pub const GGML_OP_OPT_STEP_SGD: c_int = 97;
pub const GGML_OP_GLU: c_int = 98;
pub const GGML_OP_SLEEP: c_int = 99;
pub const GGML_OP_SIGMOID_BACK: c_int = 100;
pub const GGML_OP_COUNT: c_int = 101;

/// Ports `enum ggml_unary_op` (ggml.h:441 @1579b0254).
pub const ggml_unary_op = c_uint;
pub const GGML_UNARY_OP_ABS: c_int = 0;
pub const GGML_UNARY_OP_SGN: c_int = 1;
pub const GGML_UNARY_OP_NEG: c_int = 2;
pub const GGML_UNARY_OP_STEP: c_int = 3;
pub const GGML_UNARY_OP_TANH: c_int = 4;
pub const GGML_UNARY_OP_ELU: c_int = 5;
pub const GGML_UNARY_OP_RELU: c_int = 6;
pub const GGML_UNARY_OP_SIGMOID: c_int = 7;
pub const GGML_UNARY_OP_GELU: c_int = 8;
pub const GGML_UNARY_OP_GELU_QUICK: c_int = 9;
pub const GGML_UNARY_OP_SILU: c_int = 10;
pub const GGML_UNARY_OP_HARDSWISH: c_int = 11;
pub const GGML_UNARY_OP_HARDSIGMOID: c_int = 12;
pub const GGML_UNARY_OP_EXP: c_int = 13;
pub const GGML_UNARY_OP_EXPM1: c_int = 14;
pub const GGML_UNARY_OP_SOFTPLUS: c_int = 15;
pub const GGML_UNARY_OP_GELU_ERF: c_int = 16;
pub const GGML_UNARY_OP_XIELU: c_int = 17;
pub const GGML_UNARY_OP_FLOOR: c_int = 18;
pub const GGML_UNARY_OP_CEIL: c_int = 19;
pub const GGML_UNARY_OP_ROUND: c_int = 20;
pub const GGML_UNARY_OP_TRUNC: c_int = 21;
pub const GGML_UNARY_OP_COUNT: c_int = 22;

/// Ports `enum ggml_glu_op` (ggml.h:468 @1579b0254).
pub const ggml_glu_op = c_uint;
pub const GGML_GLU_OP_REGLU: c_int = 0;
pub const GGML_GLU_OP_GEGLU: c_int = 1;
pub const GGML_GLU_OP_SWIGLU: c_int = 2;
pub const GGML_GLU_OP_SWIGLU_OAI: c_int = 3;
pub const GGML_GLU_OP_GEGLU_ERF: c_int = 4;
pub const GGML_GLU_OP_GEGLU_QUICK: c_int = 5;
pub const GGML_GLU_OP_SWIGLU_CLAMP: c_int = 6;
pub const GGML_GLU_OP_COUNT: c_int = 7;

/// Ports `enum ggml_object_type` (ggml.h:480 @1579b0254).
pub const ggml_object_type = c_uint;
pub const GGML_OBJECT_TYPE_TENSOR: c_int = 0;
pub const GGML_OBJECT_TYPE_GRAPH: c_int = 1;
pub const GGML_OBJECT_TYPE_WORK_BUFFER: c_int = 2;

/// Ports `enum ggml_log_level` (ggml.h:486 @1579b0254).
pub const ggml_log_level = c_uint;
pub const GGML_LOG_LEVEL_NONE: c_int = 0;
pub const GGML_LOG_LEVEL_DEBUG: c_int = 1;
pub const GGML_LOG_LEVEL_INFO: c_int = 2;
pub const GGML_LOG_LEVEL_WARN: c_int = 3;
pub const GGML_LOG_LEVEL_ERROR: c_int = 4;
pub const GGML_LOG_LEVEL_CONT: c_int = 5;

/// Ports `enum ggml_tensor_flag` (ggml.h:496 @1579b0254).
pub const ggml_tensor_flag = c_uint;
pub const GGML_TENSOR_FLAG_INPUT: c_int = 1;
pub const GGML_TENSOR_FLAG_OUTPUT: c_int = 2;
pub const GGML_TENSOR_FLAG_PARAM: c_int = 4;
pub const GGML_TENSOR_FLAG_LOSS: c_int = 8;
pub const GGML_TENSOR_FLAG_COMPUTE: c_int = 16;

/// Ports `enum ggml_tri_type` (ggml.h:504 @1579b0254).
pub const ggml_tri_type = c_uint;
pub const GGML_TRI_TYPE_UPPER_DIAG: c_int = 0;
pub const GGML_TRI_TYPE_UPPER: c_int = 1;
pub const GGML_TRI_TYPE_LOWER_DIAG: c_int = 2;
pub const GGML_TRI_TYPE_LOWER: c_int = 3;

/// Ports `struct ggml_init_params` (ggml.h:511 @1579b0254).
pub const ggml_init_params = extern struct {
    mem_size: usize = 0,
    mem_buffer: ?*anyopaque = null,
    no_alloc: bool = false,
};

/// Ports `struct ggml_tensor` (ggml.h:519 @1579b0254).
pub const ggml_tensor = extern struct {
    type: ggml_type = std.mem.zeroes(ggml_type),
    buffer: [*c]mod.backend.ggml_backend_buffer = null,
    ne: [4]i64 = std.mem.zeroes([4]i64),
    nb: [4]usize = std.mem.zeroes([4]usize),
    op: ggml_op = std.mem.zeroes(ggml_op),
    op_params: [16]i32 = std.mem.zeroes([16]i32),
    flags: i32 = 0,
    src: [10][*c]ggml_tensor = std.mem.zeroes([10][*c]ggml_tensor),
    view_src: [*c]ggml_tensor = null,
    view_offs: usize = 0,
    data: ?*anyopaque = null,
    name: [64]u8 = std.mem.zeroes([64]u8),
    extra: ?*anyopaque = null,
    padding: [8]u8 = std.mem.zeroes([8]u8),
};

/// Ports `ggml_abort_callback` (ggml.h:560 @1579b0254).
pub const ggml_abort_callback = ?*const fn (data: ?*anyopaque) callconv(.c) bool;

/// Ports `ggml_guid` (ggml.h:568 @1579b0254).
pub const ggml_guid = [16]u8;

/// Ports `ggml_guid_t` (ggml.h:569 @1579b0254).
pub const ggml_guid_t = [*c]ggml_guid;

/// Ports `enum ggml_op_pool` (ggml.h:2077 @1579b0254).
pub const ggml_op_pool = c_uint;
pub const GGML_OP_POOL_MAX: c_int = 0;
pub const GGML_OP_POOL_AVG: c_int = 1;
pub const GGML_OP_POOL_COUNT: c_int = 2;

/// Ports `enum ggml_scale_mode` (ggml.h:2116 @1579b0254).
pub const ggml_scale_mode = c_uint;
pub const GGML_SCALE_MODE_NEAREST: c_int = 0;
pub const GGML_SCALE_MODE_BILINEAR: c_int = 1;
pub const GGML_SCALE_MODE_BICUBIC: c_int = 2;
pub const GGML_SCALE_MODE_COUNT: c_int = 3;

/// Ports `enum ggml_scale_flag` (ggml.h:2124 @1579b0254).
pub const ggml_scale_flag = c_uint;
pub const GGML_SCALE_FLAG_ALIGN_CORNERS: c_int = 256;
pub const GGML_SCALE_FLAG_ANTIALIAS: c_int = 512;

/// Ports `enum ggml_sort_order` (ggml.h:2237 @1579b0254).
pub const ggml_sort_order = c_uint;
pub const GGML_SORT_ORDER_ASC: c_int = 0;
pub const GGML_SORT_ORDER_DESC: c_int = 1;

/// Ports `ggml_custom1_op_t` (ggml.h:2602 @1579b0254).
pub const ggml_custom1_op_t = ?*const fn (dst: [*c]ggml_tensor, a: [*c]const ggml_tensor, ith: c_int, nth: c_int, userdata: ?*anyopaque) callconv(.c) void;

/// Ports `ggml_custom2_op_t` (ggml.h:2603 @1579b0254).
pub const ggml_custom2_op_t = ?*const fn (dst: [*c]ggml_tensor, a: [*c]const ggml_tensor, b: [*c]const ggml_tensor, ith: c_int, nth: c_int, userdata: ?*anyopaque) callconv(.c) void;

/// Ports `ggml_custom3_op_t` (ggml.h:2604 @1579b0254).
pub const ggml_custom3_op_t = ?*const fn (dst: [*c]ggml_tensor, a: [*c]const ggml_tensor, b: [*c]const ggml_tensor, c: [*c]const ggml_tensor, ith: c_int, nth: c_int, userdata: ?*anyopaque) callconv(.c) void;

/// Ports `GGML_N_TASKS_MAX` (ggml.h:2606 @1579b0254).
pub const GGML_N_TASKS_MAX = -@as(c_int, 1);

/// Ports `ggml_custom_op_t` (ggml.h:2657 @1579b0254).
pub const ggml_custom_op_t = ?*const fn (dst: [*c]ggml_tensor, ith: c_int, nth: c_int, userdata: ?*anyopaque) callconv(.c) void;

/// Ports `GGML_INTERNAL_OP_PARAMS` (ggml.h:2667 @1579b0254).
pub const GGML_INTERNAL_OP_PARAMS = @as(c_int, 8);

/// Ports `ggml_log_callback` (ggml.h:2805 @1579b0254).
pub const ggml_log_callback = ?*const fn (level: ggml_log_level, text: [*c]const u8, user_data: ?*anyopaque) callconv(.c) void;

/// Ports `ggml_to_float_t` (ggml.h:2861 @1579b0254).
pub const ggml_to_float_t = ?*const fn (noalias x: ?*const anyopaque, noalias y: [*c]f32, k: i64) callconv(.c) void;

/// Ports `ggml_from_float_t` (ggml.h:2862 @1579b0254).
pub const ggml_from_float_t = ?*const fn (noalias x: [*c]const f32, noalias y: ?*anyopaque, k: i64) callconv(.c) void;

/// Ports `struct ggml_type_traits` (ggml.h:2865 @1579b0254).
pub const ggml_type_traits = extern struct {
    type_name: [*c]const u8 = null,
    blck_size: i64 = 0,
    blck_size_interleave: i64 = 0,
    type_size: usize = 0,
    is_quantized: bool = false,
    to_float: ggml_to_float_t = null,
    from_float_ref: ggml_from_float_t = null,
};

/// Ports `enum ggml_sched_priority` (ggml.h:2883 @1579b0254).
pub const ggml_sched_priority = c_int;
pub const GGML_SCHED_PRIO_LOW: c_int = -1;
pub const GGML_SCHED_PRIO_NORMAL: c_int = 0;
pub const GGML_SCHED_PRIO_MEDIUM: c_int = 1;
pub const GGML_SCHED_PRIO_HIGH: c_int = 2;
pub const GGML_SCHED_PRIO_REALTIME: c_int = 3;

/// Ports `struct ggml_threadpool_params` (ggml.h:2894 @1579b0254).
pub const ggml_threadpool_params = extern struct {
    cpumask: [512]bool = std.mem.zeroes([512]bool),
    n_threads: c_int = 0,
    prio: ggml_sched_priority = std.mem.zeroes(ggml_sched_priority),
    poll: u32 = 0,
    strict_cpu: bool = false,
    paused: bool = false,
};

/// Ports `struct ggml_threadpool` (ggml.h:2903 @1579b0254): opaque in the
/// header; `ggml-cpu.c` defines it, ported as `cpu.defs.Threadpool`.
pub const ggml_threadpool = mod.cpu.defs.Threadpool;

/// Ports `ggml_threadpool_t` (ggml.h:2905 @1579b0254).
pub const ggml_threadpool_t = ?*ggml_threadpool;

/// Ports `GGML_MEM_ALIGN` (ggml.h:70 @1579b0254), the 64-bit arm.
pub const GGML_MEM_ALIGN = @as(c_int, 16);

/// Ports `GGML_TENSOR_SIZE` (ggml.h:553 @1579b0254).
pub const GGML_TENSOR_SIZE: usize = @sizeOf(ggml_tensor);

/// Ports `GGML_OP_NAME` (ggml.c:1008 @1579b0254).
pub const op_name = [_][*:0]const u8{
    "NONE",              "DUP",                "ADD",                "ADD_ID",
    "ACC",               "SUB",                "MUL",                "DIV",
    "SQR",               "SQRT",               "LOG",                "SIN",
    "COS",               "SUM",                "SUM_ROWS",           "CUMSUM",
    "MEAN",              "ARGMAX",             "COUNT_EQUAL",        "REPEAT",
    "REPEAT_BACK",       "CONCAT",             "SILU_BACK",          "NORM",
    "RMS_NORM",          "RMS_NORM_BACK",      "GROUP_NORM",         "L2_NORM",
    "MUL_MAT",           "MUL_MAT_ID",         "OUT_PROD",           "SCALE",
    "SET",               "CPY",                "CONT",               "RESHAPE",
    "VIEW",              "PERMUTE",            "TRANSPOSE",          "GET_ROWS",
    "GET_ROWS_BACK",     "SET_ROWS",           "DIAG",               "SOFT_MAX",
    "SOFT_MAX_BACK",     "ROPE",               "ROPE_BACK",          "CLAMP",
    "CONV_TRANSPOSE_1D", "IM2COL",             "IM2COL_BACK",        "IM2COL_3D",
    "COL2IM_1D",         "CONV_2D",            "CONV_3D",            "CONV_2D_DW",
    "CONV_TRANSPOSE_2D", "POOL_1D",            "POOL_2D",            "POOL_2D_BACK",
    "UPSCALE",           "PAD",                "PAD_REFLECT_1D",     "ROLL",
    "ARANGE",            "TIMESTEP_EMBEDDING", "ARGSORT",            "TOP_K",
    "LEAKY_RELU",        "TRI",                "FILL",               "FLASH_ATTN_EXT",
    "FLASH_ATTN_BACK",   "SSM_CONV",           "SSM_SCAN",           "WIN_PART",
    "WIN_UNPART",        "GET_REL_POS",        "ADD_REL_POS",        "RWKV_WKV6",
    "GATED_LINEAR_ATTN", "RWKV_WKV7",          "SOLVE_TRI",          "GATED_DELTA_NET",
    "LIGHTNING_INDEXER", "DSV4_HC_COMB",       "DSV4_HC_PRE",        "DSV4_HC_POST",
    "TOP_K_MASK",        "UNARY",              "MAP_CUSTOM1",        "MAP_CUSTOM2",
    "MAP_CUSTOM3",       "CUSTOM",             "CROSS_ENTROPY_LOSS", "CROSS_ENTROPY_LOSS_BACK",
    "OPT_STEP_ADAMW",    "OPT_STEP_SGD",       "GLU",                "SLEEP",
    "SIGMOID_BACK",
};

/// Ports `GGML_OP_SYMBOL` (ggml.c:1125 @1579b0254).
pub const op_symbol = [_][*:0]const u8{
    "none",                                           "x",                                      "x+y",
    "x[i]+y",                                         "view(x,nb,offset)+=y->x",                "x-y",
    "x*y",                                            "x/y",                                    "x^2",
    "√x",
    "log(x)",                                         "sin(x)",                                 "cos(x)",
    "Σx",
    "Σx_k",
    "cumsum(x)",
    "Σx/n",
    "argmax(x)",                                      "count_equal(x)",                         "repeat(x)",
    "repeat_back(x)",                                 "concat(x, y)",                           "silu_back(x)",
    "norm(x)",                                        "rms_norm(x)",                            "rms_norm_back(x)",
    "group_norm(x)",                                  "l2_norm(x)",                             "X*Y",
    "X[i]*Y",                                         "X*Y",                                    "x*v",
    "y-\\>view(x)",                                   "x-\\>y",                                 "cont(x)",
    "reshape(x)",                                     "view(x)",                                "permute(x)",
    "transpose(x)",                                   "get_rows(x)",                            "get_rows_back(x)",
    "set_rows(x)",                                    "diag(x)",                                "soft_max(x)",
    "soft_max_back(x)",                               "rope(x)",                                "rope_back(x)",
    "clamp(x)",                                       "conv_transpose_1d(x)",                   "im2col(x)",
    "im2col_back(x)",                                 "im2col_3d(x)",                           "col2im_1d(x)",
    "conv_2d(x)",                                     "conv_3d(x)",                             "conv_2d_dw(x)",
    "conv_transpose_2d(x)",                           "pool_1d(x)",                             "pool_2d(x)",
    "pool_2d_back(x)",                                "upscale(x)",                             "pad(x)",
    "pad_reflect_1d(x)",                              "roll(x)",                                "arange(start, stop, step)",
    "timestep_embedding(timesteps, dim, max_period)", "argsort(x)",                             "top_k(x)",
    "leaky_relu(x)",                                  "tri(x)",                                 "fill(x, c)",
    "flash_attn_ext(x)",                              "flash_attn_back(x)",                     "ssm_conv(x)",
    "ssm_scan(x)",                                    "win_part(x)",                            "win_unpart(x)",
    "get_rel_pos(x)",                                 "add_rel_pos(x)",                         "rwkv_wkv6(k, v, r, tf, td, s)",
    "gated_linear_attn(k, v, q, gate, s)",            "rwkv_wkv7(r, w, k, v, a, b, s)",         "A X = B, A triangular, solve X",
    "gated_delta_net(q, k, v, g, beta, s)",           "lightning_indexer(q, k, weights, mask)", "dsv4_hc_comb(mixes, scale, base)",
    "dsv4_hc_pre(x, weights)",                        "dsv4_hc_post(x, residual, post, comb)",  "top_k_mask(mask, top_k, score, blocks, extra)",
    "unary(x)",                                       "map_custom(x)",                          "map_custom(x,y)",
    "map_custom(x,y,z)",                              "custom(x)",                              "cross_entropy_loss(x,y)",
    "cross_entropy_loss_back(x,y)",                   "adamw(x)",                               "sgd(x)",
    "glu(x)",                                         "sleep(x)",                               "sigmoid_back(x)",
};

// The C's `static_assert(GGML_OP_COUNT == 101)` after each table.
comptime {
    std.debug.assert(op_name.len == mod.types.GGML_OP_COUNT);
    std.debug.assert(op_symbol.len == mod.types.GGML_OP_COUNT);
}

pub const unary_op_name = [_][*:0]const u8{
    "ABS",         "SGN",        "NEG",   "STEP",
    "TANH",        "ELU",        "RELU",  "SIGMOID",
    "GELU",        "GELU_QUICK", "SILU",  "HARDSWISH",
    "HARDSIGMOID", "EXP",        "EXPM1", "SOFTPLUS",
    "GELU_ERF",    "XIELU",      "FLOOR", "CEIL",
    "ROUND",       "TRUNC",
};

/// Ports `GGML_GLU_OP_NAME` (ggml.c:1271 @1579b0254).
pub const glu_op_name = [_][*:0]const u8{
    "REGLU",     "GEGLU",       "SWIGLU",       "SWIGLU_OAI",
    "GEGLU_ERF", "GEGLU_QUICK", "SWIGLU_CLAMP",
};

pub const type_traits = blk: {
    var t: [mod.types.GGML_TYPE_COUNT]mod.types.ggml_type_traits = @splat(std.mem.zeroes(mod.types.ggml_type_traits));
    t[mod.types.GGML_TYPE_I8] = .{
        .type_name = "i8",
        .blck_size = 1,
        .type_size = @sizeOf(i8),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_I16] = .{
        .type_name = "i16",
        .blck_size = 1,
        .type_size = @sizeOf(i16),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_I32] = .{
        .type_name = "i32",
        .blck_size = 1,
        .type_size = @sizeOf(i32),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_I64] = .{
        .type_name = "i64",
        .blck_size = 1,
        .type_size = @sizeOf(i64),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_F64] = .{
        .type_name = "f64",
        .blck_size = 1,
        .type_size = @sizeOf(f64),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_F32] = .{
        .type_name = "f32",
        .blck_size = 1,
        .type_size = @sizeOf(f32),
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_F16] = .{
        .type_name = "f16",
        .blck_size = 1,
        .type_size = @sizeOf(mod.types.ggml_fp16_t),
        .is_quantized = false,
        .to_float = @ptrCast(&mod.runtime.ggml_fp16_to_fp32_row),
        .from_float_ref = @ptrCast(&mod.runtime.ggml_fp32_to_fp16_row),
    };
    t[mod.types.GGML_TYPE_Q1_0] = .{
        .type_name = "q1_0",
        .blck_size = mod.quants.blocks.QK1_0,
        .type_size = @sizeOf(mod.quants.blocks.Q1_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q1_0),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q1_0_ref),
    };
    t[mod.types.GGML_TYPE_Q2_0] = .{
        .type_name = "q2_0",
        .blck_size = mod.quants.blocks.QK2_0,
        .type_size = @sizeOf(mod.quants.blocks.Q2_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q2_0),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q2_0_ref),
    };
    t[mod.types.GGML_TYPE_Q4_0] = .{
        .type_name = "q4_0",
        .blck_size = mod.quants.blocks.QK4_0,
        .type_size = @sizeOf(mod.quants.blocks.Q4_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q4_0),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q4_0_ref),
    };
    t[mod.types.GGML_TYPE_Q4_1] = .{
        .type_name = "q4_1",
        .blck_size = mod.quants.blocks.QK4_1,
        .type_size = @sizeOf(mod.quants.blocks.Q4_1),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q4_1),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q4_1_ref),
    };
    t[4] = .{
        .type_name = "REMOVED",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[5] = .{
        .type_name = "REMOVED",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_Q5_0] = .{
        .type_name = "q5_0",
        .blck_size = mod.quants.blocks.QK5_0,
        .type_size = @sizeOf(mod.quants.blocks.Q5_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q5_0),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q5_0_ref),
    };
    t[mod.types.GGML_TYPE_Q5_1] = .{
        .type_name = "q5_1",
        .blck_size = mod.quants.blocks.QK5_1,
        .type_size = @sizeOf(mod.quants.blocks.Q5_1),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q5_1),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q5_1_ref),
    };
    t[mod.types.GGML_TYPE_Q8_0] = .{
        .type_name = "q8_0",
        .blck_size = mod.quants.blocks.QK8_0,
        .type_size = @sizeOf(mod.quants.blocks.Q8_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_q8_0),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q8_0_ref),
    };
    t[mod.types.GGML_TYPE_Q8_1] = .{
        .type_name = "q8_1",
        .blck_size = mod.quants.blocks.QK8_1,
        .type_size = @sizeOf(mod.quants.blocks.Q8_1),
        .is_quantized = true,
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_q8_1_ref),
    };
    t[mod.types.GGML_TYPE_MXFP4] = .{
        .type_name = "mxfp4",
        .blck_size = mod.quants.blocks.QK_MXFP4,
        .type_size = @sizeOf(mod.quants.blocks.MXFP4),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_mxfp4),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_mxfp4_ref),
    };
    t[mod.types.GGML_TYPE_NVFP4] = .{
        .type_name = "nvfp4",
        .blck_size = mod.quants.blocks.QK_NVFP4,
        .type_size = @sizeOf(mod.quants.blocks.NVFP4),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_nvfp4),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_nvfp4_ref),
    };
    t[mod.types.GGML_TYPE_F8_E4M3] = .{
        .type_name = "f8_e4m3",
        .blck_size = 1,
        .type_size = @sizeOf(mod.types.ggml_fp8_e4m3_t),
        .is_quantized = false,
        .to_float = @ptrCast(&mod.quants.legacy.dequantize_row_f8_e4m3),
        .from_float_ref = @ptrCast(&mod.quants.legacy.quantize_row_f8_e4m3_ref),
    };
    t[mod.types.GGML_TYPE_Q2_K] = .{
        .type_name = "q2_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q2_K),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.k.dequantize_row_q2_K),
        .from_float_ref = @ptrCast(&mod.quants.k.quantize_row_q2_K_ref),
    };
    t[mod.types.GGML_TYPE_Q3_K] = .{
        .type_name = "q3_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q3_K),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.k.dequantize_row_q3_K),
        .from_float_ref = @ptrCast(&mod.quants.k.quantize_row_q3_K_ref),
    };
    t[mod.types.GGML_TYPE_Q4_K] = .{
        .type_name = "q4_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q4_K),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.k.dequantize_row_q4_K),
        .from_float_ref = @ptrCast(&mod.quants.k.quantize_row_q4_K_ref),
    };
    t[mod.types.GGML_TYPE_Q5_K] = .{
        .type_name = "q5_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q5_K),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.k.dequantize_row_q5_K),
        .from_float_ref = @ptrCast(&mod.quants.k.quantize_row_q5_K_ref),
    };
    t[mod.types.GGML_TYPE_Q6_K] = .{
        .type_name = "q6_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q6_K),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.k.dequantize_row_q6_K),
        .from_float_ref = @ptrCast(&mod.quants.k.quantize_row_q6_K_ref),
    };
    t[mod.types.GGML_TYPE_IQ2_XXS] = .{
        .type_name = "iq2_xxs",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ2_XXS),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq2_xxs),
    };
    t[mod.types.GGML_TYPE_IQ2_XS] = .{
        .type_name = "iq2_xs",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ2_XS),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq2_xs),
    };
    t[mod.types.GGML_TYPE_IQ3_XXS] = .{
        .type_name = "iq3_xxs",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ3_XXS),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq3_xxs),
        .from_float_ref = @ptrCast(&mod.quants.iq3.quantize_row_iq3_xxs_ref),
    };
    t[mod.types.GGML_TYPE_IQ3_S] = .{
        .type_name = "iq3_s",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ3_S),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq3_s),
        .from_float_ref = @ptrCast(&mod.quants.iq3.quantize_row_iq3_s_ref),
    };
    t[mod.types.GGML_TYPE_IQ2_S] = .{
        .type_name = "iq2_s",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ2_S),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq2_s),
        .from_float_ref = @ptrCast(&mod.quants.iq2.quantize_row_iq2_s_ref),
    };
    t[mod.types.GGML_TYPE_IQ1_S] = .{
        .type_name = "iq1_s",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ1_S),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq1_s),
    };
    t[mod.types.GGML_TYPE_IQ1_M] = .{
        .type_name = "iq1_m",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ1_M),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq1_m),
    };
    t[mod.types.GGML_TYPE_IQ4_NL] = .{
        .type_name = "iq4_nl",
        .blck_size = mod.quants.blocks.QK4_NL,
        .type_size = @sizeOf(mod.quants.blocks.IQ4_NL),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq4_nl),
        .from_float_ref = @ptrCast(&mod.quants.iq4.quantize_row_iq4_nl_ref),
    };
    t[mod.types.GGML_TYPE_IQ4_XS] = .{
        .type_name = "iq4_xs",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.IQ4_XS),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.iq_dequant.dequantize_row_iq4_xs),
        .from_float_ref = @ptrCast(&mod.quants.iq4.quantize_row_iq4_xs_ref),
    };
    t[mod.types.GGML_TYPE_Q8_K] = .{
        .type_name = "q8_K",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.Q8_K),
        .is_quantized = true,
    };
    t[mod.types.GGML_TYPE_BF16] = .{
        .type_name = "bf16",
        .blck_size = 1,
        .type_size = @sizeOf(mod.types.ggml_bf16_t),
        .is_quantized = false,
        .to_float = @ptrCast(&mod.runtime.ggml_bf16_to_fp32_row),
        .from_float_ref = @ptrCast(&mod.runtime.ggml_fp32_to_bf16_row_ref),
    };
    t[31] = .{
        .type_name = "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[32] = .{
        .type_name = "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[33] = .{
        .type_name = "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[mod.types.GGML_TYPE_TQ1_0] = .{
        .type_name = "tq1_0",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.TQ1_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.ternary.dequantize_row_tq1_0),
        .from_float_ref = @ptrCast(&mod.quants.ternary.quantize_row_tq1_0_ref),
    };
    t[mod.types.GGML_TYPE_TQ2_0] = .{
        .type_name = "tq2_0",
        .blck_size = mod.quants.blocks.QK_K,
        .type_size = @sizeOf(mod.quants.blocks.TQ2_0),
        .is_quantized = true,
        .to_float = @ptrCast(&mod.quants.ternary.dequantize_row_tq2_0),
        .from_float_ref = @ptrCast(&mod.quants.ternary.quantize_row_tq2_0_ref),
    };
    t[36] = .{
        .type_name = "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[37] = .{
        .type_name = "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    t[38] = .{
        .type_name = "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size = 0,
        .type_size = 0,
        .is_quantized = false,
    };
    break :blk t;
};

// -----------------------------------------------------------------------------
// Table accessors

/// Ports `ggml_get_type_traits` (ggml.c:965 @1579b0254).
pub fn ggml_get_type_traits(t: mod.types.ggml_type) callconv(.c) *const mod.types.ggml_type_traits {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return &type_traits[@intCast(t)];
}

/// Ports `ggml_blck_size` (ggml.c:1348 @1579b0254).
pub fn ggml_blck_size(t: mod.types.ggml_type) callconv(.c) i64 {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return type_traits[@intCast(t)].blck_size;
}

/// Ports `ggml_type_size` (ggml.c:1354 @1579b0254).
pub fn ggml_type_size(t: mod.types.ggml_type) callconv(.c) usize {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return type_traits[@intCast(t)].type_size;
}

/// Ports `ggml_row_size` (ggml.c:1360 @1579b0254).
///
/// A row's size is not `ne * type_size`: for a quantized type, `type_size` is
/// the size of a whole block, so the element count divides by the block size.
pub fn ggml_row_size(t: mod.types.ggml_type, ne: i64) callconv(.c) usize {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    std.debug.assert(@rem(ne, ggml_blck_size(t)) == 0);
    return ggml_type_size(t) * @as(usize, @intCast(ne)) / @as(usize, @intCast(ggml_blck_size(t)));
}

/// Ports `ggml_type_name` (ggml.c:1367 @1579b0254).
pub fn ggml_type_name(t: mod.types.ggml_type) callconv(.c) [*:0]const u8 {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return @ptrCast(type_traits[@intCast(t)].type_name);
}

/// Ports `ggml_is_quantized` (ggml.c:1373 @1579b0254).
pub fn ggml_is_quantized(t: mod.types.ggml_type) callconv(.c) bool {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return type_traits[@intCast(t)].is_quantized;
}

/// Ports `ggml_needs_scale` (ggml.c:1379 @1579b0254).
///
/// The types whose blocks carry no usable magnitude on their own: a matmul
/// with one as `a` must be given a scale (`ggml_mul_mat_ext`).
pub fn ggml_needs_scale(t: mod.types.ggml_type) callconv(.c) bool {
    std.debug.assert(t >= 0 and t < mod.types.GGML_TYPE_COUNT);
    return switch (t) {
        mod.types.GGML_TYPE_NVFP4,
        mod.types.GGML_TYPE_F8_E4M3,
        => true,
        else => false,
    };
}

/// Ports `ggml_op_name` (ggml.c:1391 @1579b0254).
pub fn ggml_op_name(op: mod.types.ggml_op) callconv(.c) [*:0]const u8 {
    return op_name[@intCast(op)];
}

/// Ports `ggml_op_symbol` (ggml.c:1395 @1579b0254).
pub fn ggml_op_symbol(op: mod.types.ggml_op) callconv(.c) [*:0]const u8 {
    return op_symbol[@intCast(op)];
}

/// Ports `ggml_unary_op_name` (ggml.c:1399 @1579b0254).
pub fn ggml_unary_op_name(op: mod.types.ggml_unary_op) callconv(.c) [*:0]const u8 {
    return unary_op_name[@intCast(op)];
}

/// Ports `ggml_glu_op_name` (ggml.c:1403 @1579b0254).
pub fn ggml_glu_op_name(op: mod.types.ggml_glu_op) callconv(.c) [*:0]const u8 {
    return glu_op_name[@intCast(op)];
}

/// Ports `ggml_op_desc` (ggml.c:1407 @1579b0254).
///
/// Unary and GLU ops all share one `ggml_op`, so a useful description has to
/// reach into `op_params` for the real operation; an internal op is named by
/// its id.
pub fn ggml_op_desc(t: *const mod.types.ggml_tensor) callconv(.c) [*:0]const u8 {
    if (t.op == mod.types.GGML_OP_UNARY) return ggml_unary_op_name(ggml_get_unary_op(t));
    if (t.op == mod.types.GGML_OP_GLU) return ggml_glu_op_name(ggml_get_glu_op(t));
    if (mod.impl.internalOpId(t)) |id| return id;
    return ggml_op_name(t.op);
}

/// Ports `ggml_get_unary_op` (ggml.c:1983 @1579b0254).
pub fn ggml_get_unary_op(t: *const mod.types.ggml_tensor) callconv(.c) mod.types.ggml_unary_op {
    mod.impl.assert(t.op == mod.types.GGML_OP_UNARY, "tensor->op == GGML_OP_UNARY");
    return @intCast(t.op_params[0]);
}

/// Ports `ggml_get_glu_op` (ggml.c:1988 @1579b0254).
pub fn ggml_get_glu_op(t: *const mod.types.ggml_tensor) callconv(.c) mod.types.ggml_glu_op {
    mod.impl.assert(t.op == mod.types.GGML_OP_GLU, "tensor->op == GGML_OP_GLU");
    return @intCast(t.op_params[0]);
}

/// Ports `ggml_ftype_to_ggml_type` (ggml.c:1458 @1579b0254).
///
/// A file type names the format most tensors in a model use; this maps it to
/// the tensor type that implies. Aborts on an unknown or mixed file type,
/// which the C does too.
pub fn ggml_ftype_to_ggml_type(ftype: mod.types.ggml_ftype) callconv(.c) mod.types.ggml_type {
    const wtype: mod.types.ggml_type = switch (ftype) {
        mod.types.GGML_FTYPE_ALL_F32 => mod.types.GGML_TYPE_F32,
        mod.types.GGML_FTYPE_MOSTLY_F16 => mod.types.GGML_TYPE_F16,
        mod.types.GGML_FTYPE_MOSTLY_BF16 => mod.types.GGML_TYPE_BF16,
        mod.types.GGML_FTYPE_MOSTLY_Q4_0 => mod.types.GGML_TYPE_Q4_0,
        mod.types.GGML_FTYPE_MOSTLY_Q4_1 => mod.types.GGML_TYPE_Q4_1,
        mod.types.GGML_FTYPE_MOSTLY_Q1_0 => mod.types.GGML_TYPE_Q1_0,
        mod.types.GGML_FTYPE_MOSTLY_Q2_0 => mod.types.GGML_TYPE_Q2_0,
        mod.types.GGML_FTYPE_MOSTLY_Q5_0 => mod.types.GGML_TYPE_Q5_0,
        mod.types.GGML_FTYPE_MOSTLY_Q5_1 => mod.types.GGML_TYPE_Q5_1,
        mod.types.GGML_FTYPE_MOSTLY_Q8_0 => mod.types.GGML_TYPE_Q8_0,
        mod.types.GGML_FTYPE_MOSTLY_MXFP4 => mod.types.GGML_TYPE_MXFP4,
        mod.types.GGML_FTYPE_MOSTLY_NVFP4 => mod.types.GGML_TYPE_NVFP4,
        mod.types.GGML_FTYPE_MOSTLY_F8_E4M3 => mod.types.GGML_TYPE_F8_E4M3,
        mod.types.GGML_FTYPE_MOSTLY_Q2_K => mod.types.GGML_TYPE_Q2_K,
        mod.types.GGML_FTYPE_MOSTLY_Q3_K => mod.types.GGML_TYPE_Q3_K,
        mod.types.GGML_FTYPE_MOSTLY_Q4_K => mod.types.GGML_TYPE_Q4_K,
        mod.types.GGML_FTYPE_MOSTLY_Q5_K => mod.types.GGML_TYPE_Q5_K,
        mod.types.GGML_FTYPE_MOSTLY_Q6_K => mod.types.GGML_TYPE_Q6_K,
        mod.types.GGML_FTYPE_MOSTLY_IQ2_XXS => mod.types.GGML_TYPE_IQ2_XXS,
        mod.types.GGML_FTYPE_MOSTLY_IQ2_XS => mod.types.GGML_TYPE_IQ2_XS,
        mod.types.GGML_FTYPE_MOSTLY_IQ3_XXS => mod.types.GGML_TYPE_IQ3_XXS,
        mod.types.GGML_FTYPE_MOSTLY_IQ1_S => mod.types.GGML_TYPE_IQ1_S,
        mod.types.GGML_FTYPE_MOSTLY_IQ1_M => mod.types.GGML_TYPE_IQ1_M,
        mod.types.GGML_FTYPE_MOSTLY_IQ4_NL => mod.types.GGML_TYPE_IQ4_NL,
        mod.types.GGML_FTYPE_MOSTLY_IQ4_XS => mod.types.GGML_TYPE_IQ4_XS,
        mod.types.GGML_FTYPE_MOSTLY_IQ3_S => mod.types.GGML_TYPE_IQ3_S,
        mod.types.GGML_FTYPE_MOSTLY_IQ2_S => mod.types.GGML_TYPE_IQ2_S,
        // Unknown, and the mixed Q4_1/F16 format, have no single tensor type.
        else => mod.types.GGML_TYPE_COUNT,
    };

    mod.impl.assert(wtype != mod.types.GGML_TYPE_COUNT, "wtype != GGML_TYPE_COUNT");
    return wtype;
}

// -----------------------------------------------------------------------------
// Element counts and sizes

/// Ports `ggml_nelements` (ggml.c:1307 @1579b0254).
pub fn ggml_nelements(tensor: *const mod.types.ggml_tensor) callconv(.c) i64 {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return tensor.ne[0] * tensor.ne[1] * tensor.ne[2] * tensor.ne[3];
}

/// Ports `ggml_nrows` (ggml.c:1313 @1579b0254).
pub fn ggml_nrows(tensor: *const mod.types.ggml_tensor) callconv(.c) i64 {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return tensor.ne[1] * tensor.ne[2] * tensor.ne[3];
}

/// Ports `ggml_nbytes` (ggml.c:1319 @1579b0254).
///
/// Computed from strides rather than from the element count, so a view of a
/// larger tensor reports the span it actually occupies.
pub fn ggml_nbytes(tensor: *const mod.types.ggml_tensor) callconv(.c) usize {
    for (0..mod.types.GGML_MAX_DIMS) |i| {
        if (tensor.ne[i] <= 0) return 0;
    }

    const blck_size: usize = @intCast(ggml_blck_size(tensor.type));
    var nbytes: usize = undefined;
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor.type);
        for (0..mod.types.GGML_MAX_DIMS) |i| {
            nbytes += @as(usize, @intCast(tensor.ne[i] - 1)) * tensor.nb[i];
        }
    } else {
        nbytes = @as(usize, @intCast(tensor.ne[0])) * tensor.nb[0] / blck_size;
        for (1..mod.types.GGML_MAX_DIMS) |i| {
            nbytes += @as(usize, @intCast(tensor.ne[i] - 1)) * tensor.nb[i];
        }
    }
    return nbytes;
}

/// Ports `ggml_nbytes_pad` (ggml.c:1344 @1579b0254).
pub fn ggml_nbytes_pad(tensor: *const mod.types.ggml_tensor) callconv(.c) usize {
    return stdlib.num.pad(usize, ggml_nbytes(tensor), mod.types.GGML_MEM_ALIGN);
}

/// Ports `ggml_element_size` (ggml.c:1423 @1579b0254).
pub fn ggml_element_size(tensor: *const mod.types.ggml_tensor) callconv(.c) usize {
    return ggml_type_size(tensor.type);
}

/// Ports `ggml_tensor_overhead` (ggml.c:1498 @1579b0254).
///
/// What a tensor costs a context beyond its data: the object header plus the
/// tensor struct.
pub fn ggml_tensor_overhead() callconv(.c) usize {
    return object_size + mod.types.GGML_TENSOR_SIZE;
}

/// Ports `GGML_OBJECT_SIZE` (ggml.c:986 @1579b0254).
pub const object_size: usize = @sizeOf(mod.impl.Object);

// -----------------------------------------------------------------------------
// Shape predicates

/// Ports `ggml_is_scalar` (ggml.c:1427 @1579b0254).
pub fn ggml_is_scalar(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return tensor.ne[0] == 1 and tensor.ne[1] == 1 and tensor.ne[2] == 1 and tensor.ne[3] == 1;
}

/// Ports `ggml_is_vector` (ggml.c:1433 @1579b0254).
pub fn ggml_is_vector(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.ne[1] == 1 and tensor.ne[2] == 1 and tensor.ne[3] == 1;
}

/// Ports `ggml_is_matrix` (ggml.c:1439 @1579b0254).
pub fn ggml_is_matrix(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.ne[2] == 1 and tensor.ne[3] == 1;
}

/// Ports `ggml_is_3d` (ggml.c:1445 @1579b0254).
pub fn ggml_is_3d(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.ne[3] == 1;
}

/// Ports `ggml_n_dims` (ggml.c:1449 @1579b0254).
///
/// Return: the index of the highest non-unit dimension, plus one. Always at
/// least 1, so a scalar reports one dimension rather than none.
pub fn ggml_n_dims(tensor: *const mod.types.ggml_tensor) callconv(.c) c_int {
    var i: usize = mod.types.GGML_MAX_DIMS - 1;
    while (i >= 1) : (i -= 1) {
        if (tensor.ne[i] > 1) return @intCast(i + 1);
    }
    return 1;
}

/// Ports `ggml_is_empty` (ggml.c:1586 @1579b0254).
pub fn ggml_is_empty(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    for (0..mod.types.GGML_MAX_DIMS) |i| {
        if (tensor.ne[i] == 0) return true;
    }
    return false;
}

/// Ports `ggml_are_same_shape` (ggml.c:1596 @1579b0254).
pub fn ggml_are_same_shape(t0: *const mod.types.ggml_tensor, t1: *const mod.types.ggml_tensor) callconv(.c) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return t0.ne[0] == t1.ne[0] and t0.ne[1] == t1.ne[1] and
        t0.ne[2] == t1.ne[2] and t0.ne[3] == t1.ne[3];
}

/// Ports `ggml_are_same_stride` (ggml.c:1606 @1579b0254).
pub fn ggml_are_same_stride(t0: *const mod.types.ggml_tensor, t1: *const mod.types.ggml_tensor) callconv(.c) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return t0.nb[0] == t1.nb[0] and t0.nb[1] == t1.nb[1] and
        t0.nb[2] == t1.nb[2] and t0.nb[3] == t1.nb[3];
}

/// Ports `ggml_is_view` (ggml.c:1616 @1579b0254).
pub fn ggml_is_view(t: *const mod.types.ggml_tensor) callconv(.c) bool {
    return mod.impl.isView(t);
}

/// Ports `ggml_can_repeat` (ggml.c:1621 @1579b0254).
///
/// Return: whether `t1`'s shape is a whole-number tiling of `t0`'s, which is
/// what broadcasting requires. Two empty tensors count as compatible.
pub fn ggml_can_repeat(t0: *const mod.types.ggml_tensor, t1: *const mod.types.ggml_tensor) callconv(.c) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    if (ggml_is_empty(t0)) return ggml_is_empty(t1);
    return @rem(t1.ne[0], t0.ne[0]) == 0 and
        @rem(t1.ne[1], t0.ne[1]) == 0 and
        @rem(t1.ne[2], t0.ne[2]) == 0 and
        @rem(t1.ne[3], t0.ne[3]) == 0;
}

/// Ports `ggml_can_repeat_rows` (ggml.c:1631 @1579b0254).
pub fn canRepeatRows(t0: *const mod.types.ggml_tensor, t1: *const mod.types.ggml_tensor) bool {
    return t0.ne[0] == t1.ne[0] and ggml_can_repeat(t0, t1);
}

// -----------------------------------------------------------------------------
// Layout predicates

/// Ports `ggml_is_transposed` (ggml.c:1502 @1579b0254).
pub fn ggml_is_transposed(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.nb[0] > tensor.nb[1];
}

/// Ports `ggml_is_contiguous_m_n` (ggml.c:1506 @1579b0254).
///
/// Walks the strides checking each equals the running product of the lower
/// dimensions. Dimensions at or below `m` are exempt, which is how the
/// `_1`/`_2` variants allow a gap at a chosen level.
///
/// Parameters:
/// - `tensor`: the tensor to inspect.
/// - `m`: highest dimension allowed to be non-contiguous.
/// - `n`: number of dimensions to check.
///
/// Return: whether the layout is contiguous under those relaxations.
fn isContiguousMN(tensor: *const mod.types.ggml_tensor, m: usize, n: usize) bool {
    const blck: usize = @intCast(ggml_blck_size(tensor.type));
    var next_nb = ggml_type_size(tensor.type);
    if (tensor.ne[0] != ggml_blck_size(tensor.type) and tensor.nb[0] != next_nb) {
        return false;
    }
    next_nb *= @as(usize, @intCast(tensor.ne[0])) / blck;
    for (1..n) |i| {
        if (i > m) {
            if (tensor.ne[i] != 1 and tensor.nb[i] != next_nb) return false;
            next_nb *= @intCast(tensor.ne[i]);
        } else {
            // This dimension is allowed a gap, so the running product restarts
            // from whatever stride it actually has.
            next_nb = @as(usize, @intCast(tensor.ne[i])) * tensor.nb[i];
        }
    }
    return true;
}

/// Ports `ggml_is_contiguous` (ggml.c:1526 @1579b0254).
pub fn ggml_is_contiguous(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return ggml_is_contiguous_0(tensor);
}

/// Ports `ggml_is_contiguous_0` (ggml.c:1530 @1579b0254).
pub fn ggml_is_contiguous_0(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 0, mod.types.GGML_MAX_DIMS);
}

/// Ports `ggml_is_contiguous_1` (ggml.c:1534 @1579b0254).
pub fn ggml_is_contiguous_1(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 1, mod.types.GGML_MAX_DIMS);
}

/// Ports `ggml_is_contiguous_2` (ggml.c:1538 @1579b0254).
pub fn ggml_is_contiguous_2(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 2, mod.types.GGML_MAX_DIMS);
}

/// Ports `ggml_is_contiguous_to_1` (ggml.c:1542 @1579b0254).
pub fn ggml_is_contiguous_to_1(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 0, 1);
}

/// Ports `ggml_is_contiguous_to_2` (ggml.c:1546 @1579b0254).
pub fn ggml_is_contiguous_to_2(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 0, 2);
}

/// Ports `ggml_is_contiguous_to_3` (ggml.c:1550 @1579b0254).
pub fn ggml_is_contiguous_to_3(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return isContiguousMN(tensor, 0, 3);
}

/// Ports `ggml_is_contiguously_allocated` (ggml.c:1554 @1579b0254).
///
/// Stronger than `ggml_is_contiguous`: the span the tensor occupies must equal
/// what its elements need, so there is no trailing slack either.
pub fn ggml_is_contiguously_allocated(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return ggml_nbytes(tensor) == @as(usize, @intCast(ggml_nelements(tensor))) *
        ggml_type_size(tensor.type) / @as(usize, @intCast(ggml_blck_size(tensor.type)));
}

/// Ports `ggml_is_permuted` (ggml.c:1558 @1579b0254).
pub fn ggml_is_permuted(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return tensor.nb[0] > tensor.nb[1] or tensor.nb[1] > tensor.nb[2] or tensor.nb[2] > tensor.nb[3];
}

/// Ports `ggml_is_contiguous_channels` (ggml.c:1564 @1579b0254).
pub fn ggml_is_contiguous_channels(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.nb[0] > tensor.nb[2] and
        tensor.nb[1] > tensor.nb[0] and
        tensor.nb[2] == ggml_type_size(tensor.type);
}

/// Ports `ggml_is_contiguous_rows` (ggml.c:1571 @1579b0254).
pub fn ggml_is_contiguous_rows(tensor: *const mod.types.ggml_tensor) callconv(.c) bool {
    return tensor.ne[0] == ggml_blck_size(tensor.type) or
        tensor.nb[0] == ggml_type_size(tensor.type);
}

/// Ports `ggml_is_padded_1d` (ggml.c:1577 @1579b0254).
pub fn isPadded1d(tensor: *const mod.types.ggml_tensor) bool {
    comptime std.debug.assert(mod.types.GGML_MAX_DIMS == 4);
    return tensor.nb[0] == ggml_type_size(tensor.type) and
        tensor.nb[2] == tensor.nb[1] * @as(usize, @intCast(tensor.ne[1])) and
        tensor.nb[3] == tensor.nb[2] * @as(usize, @intCast(tensor.ne[2]));
}

// -----------------------------------------------------------------------------
// Unit Tests

test "traits conversion pointers name the right routines" {
    // The checksum above only records whether a pointer is set. This checks
    // identity against the real symbols in ggml-quants.c, which this file does
    // not export, so the comparison is genuine.
    const cases = .{
        .{ mod.types.GGML_TYPE_Q4_K, &mod.quants.k.dequantize_row_q4_K, &mod.quants.k.quantize_row_q4_K_ref },
        .{ mod.types.GGML_TYPE_Q5_K, &mod.quants.k.dequantize_row_q5_K, &mod.quants.k.quantize_row_q5_K_ref },
        .{ mod.types.GGML_TYPE_Q6_K, &mod.quants.k.dequantize_row_q6_K, &mod.quants.k.quantize_row_q6_K_ref },
        .{ mod.types.GGML_TYPE_Q8_0, &mod.quants.legacy.dequantize_row_q8_0, &mod.quants.legacy.quantize_row_q8_0_ref },
        .{ mod.types.GGML_TYPE_IQ4_XS, &mod.quants.iq_dequant.dequantize_row_iq4_xs, &mod.quants.iq4.quantize_row_iq4_xs_ref },
    };
    inline for (cases) |case| {
        const tr = &type_traits[@intCast(case[0])];
        try std.testing.expectEqual(@intFromPtr(case[1]), @intFromPtr(tr.to_float));
        try std.testing.expectEqual(@intFromPtr(case[2]), @intFromPtr(tr.from_float_ref));
    }
    // Types that genuinely have no reference quantizer must stay null.
    try std.testing.expect(type_traits[@intCast(mod.types.GGML_TYPE_IQ2_XXS)].from_float_ref == null);
    try std.testing.expect(type_traits[@intCast(mod.types.GGML_TYPE_Q8_K)].to_float == null);
}

test "row size accounts for block quantization" {
    // f32 is one element per block, so a row is the plain product.
    try std.testing.expectEqual(@as(usize, 256 * 4), ggml_row_size(mod.types.GGML_TYPE_F32, 256));
    // Q4_K packs 256 elements into one 144-byte block.
    try std.testing.expectEqual(@as(usize, 144), ggml_row_size(mod.types.GGML_TYPE_Q4_K, 256));
    try std.testing.expectEqual(@as(usize, 288), ggml_row_size(mod.types.GGML_TYPE_Q4_K, 512));
}
