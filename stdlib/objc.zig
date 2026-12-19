//! The Objective-C runtime and Apple's Block ABI, for the Metal host layer
//! that used to be Objective-C (`ggml-metal-device.m`,
//! `ggml-metal-context.m`).
//!
//! **Not a port.** What clang emits for those files under manual reference
//! counting, written as calls: a message send is `objc_msgSend` cast to the
//! method's C signature, `[x release]` is `objc_release`, `@autoreleasepool`
//! is a push and a pop, a block literal is the struct the Block ABI defines.
//!
//! # Message sends
//!
//! `msgSend(Ret, receiver, "selector:with:", .{ a, b })` casts
//! `objc_msgSend` to `fn (id, SEL, @TypeOf(a), @TypeOf(b)) callconv(.c)
//! Ret`, which is how the C ABI passes the arguments on every Apple target.
//! A selector is registered once per spelling and cached, as the
//! compiler's `__objc_selrefs` entry is fixed up once by dyld. A message to
//! nil returns zero, as in Objective-C.
//!
//! On x86_64 a method returning a struct larger than 16 bytes needs
//! `objc_msgSend_stret`; no caller does, and `msgSend` refuses one at
//! compile time rather than miscall it.
//!
//! # BOOL
//!
//! `BOOL` is `bool` on arm64 and `signed char` on x86_64; both are one
//! byte holding 0 or 1. `msgSendBool` reads it as a byte on both.

const std = @import("std");
const builtin = @import("builtin");

/// `id`: a reference to an Objective-C object, nil when null.
pub const Id = ?*anyopaque;

/// `SEL`.
pub const Sel = *anyopaque;

/// `NSUInteger`, `NSInteger`.
pub const NSUInteger = usize;
pub const NSInteger = isize;

/// `NSUTF8StringEncoding` (`NSString.h`).
pub const NSUTF8StringEncoding: NSUInteger = 4;

/// `NSRange`, passed by value.
pub const NSRange = extern struct {
    location: NSUInteger,
    length: NSUInteger,
};

extern "c" fn objc_getClass(name: [*:0]const u8) Id;
extern "c" fn sel_registerName(name: [*:0]const u8) Sel;
extern "c" fn objc_msgSend() void;
extern "c" fn objc_retain(obj: Id) Id;
extern "c" fn objc_release(obj: Id) void;
extern "c" fn objc_autoreleasePoolPush() ?*anyopaque;
extern "c" fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;

/// `[obj retain]`.
///
/// Parameters:
/// - `obj`: the object, or nil.
///
/// Return: `obj`.
pub fn retain(obj: Id) Id {
    return objc_retain(obj);
}

/// `[obj release]`.
///
/// Parameters:
/// - `obj`: the object, or nil (a no-op).
pub fn release(obj: Id) void {
    objc_release(obj);
}

/// `@autoreleasepool {`: pushes a pool.
///
/// Return: the token `poolPop` takes.
pub fn poolPush() ?*anyopaque {
    return objc_autoreleasePoolPush();
}

/// `}` closing an `@autoreleasepool`: drains the pool `token` opened.
///
/// Parameters:
/// - `token`: what `poolPush` returned.
pub fn poolPop(token: ?*anyopaque) void {
    objc_autoreleasePoolPop(token);
}

/// The selector named `name`, registered on first use and cached.
///
/// Parameters:
/// - `name`: the selector's spelling, colons included.
///
/// Return: the `SEL`.
pub fn sel(comptime name: [:0]const u8) Sel {
    // One cache per spelling: a struct that did not name `name` would be
    // one type, and one cache, for every selector.
    const Cache = struct {
        const spelling = name;
        var value: std.atomic.Value(?Sel) = .init(null);
    };
    if (Cache.value.load(.monotonic)) |s| return s;
    const s = sel_registerName(name.ptr);
    Cache.value.store(s, .monotonic);
    return s;
}

/// The class named `name` (`[Name class]`), looked up on first use and
/// cached.
///
/// Parameters:
/// - `name`: the class name.
///
/// Return: the class object; nil when the process has no such class.
pub fn class(comptime name: [:0]const u8) Id {
    const Cache = struct {
        const spelling = name;
        var value: std.atomic.Value(Id) = .init(null);
    };
    if (Cache.value.load(.monotonic)) |c| return c;
    const c = objc_getClass(name.ptr);
    Cache.value.store(c, .monotonic);
    return c;
}

/// `[receiver selector:args...]`.
///
/// Parameters:
/// - `Ret`: the method's C return type (`void`, `Id`, an integer, ...).
/// - `receiver`: the object or class; nil sends nothing and returns zero.
/// - `selector`: the selector's spelling.
/// - `args`: a tuple of the arguments, each of the method's C type.
///
/// Return: the method's result.
pub fn msgSend(comptime Ret: type, receiver: Id, comptime selector: [:0]const u8, args: anytype) Ret {
    if (builtin.cpu.arch == .x86_64 and @typeInfo(Ret) == .@"struct" and @sizeOf(Ret) > 16)
        @compileError("a struct return larger than 16 bytes needs objc_msgSend_stret on x86_64");
    const s = sel(selector);
    const T = @TypeOf(args);
    const n = @typeInfo(T).@"struct".field_types.len;
    const A = @typeInfo(T).@"struct".field_types;
    const f = &objc_msgSend;
    return switch (n) {
        0 => @as(*const fn (Id, Sel) callconv(.c) Ret, @ptrCast(f))(receiver, s),
        1 => @as(*const fn (Id, Sel, A[0]) callconv(.c) Ret, @ptrCast(f))(receiver, s, args[0]),
        2 => @as(*const fn (Id, Sel, A[0], A[1]) callconv(.c) Ret, @ptrCast(f))(receiver, s, args[0], args[1]),
        3 => @as(*const fn (Id, Sel, A[0], A[1], A[2]) callconv(.c) Ret, @ptrCast(f))(receiver, s, args[0], args[1], args[2]),
        4 => @as(*const fn (Id, Sel, A[0], A[1], A[2], A[3]) callconv(.c) Ret, @ptrCast(f))(receiver, s, args[0], args[1], args[2], args[3]),
        5 => @as(*const fn (Id, Sel, A[0], A[1], A[2], A[3], A[4]) callconv(.c) Ret, @ptrCast(f))(receiver, s, args[0], args[1], args[2], args[3], args[4]),
        else => @compileError("msgSend: add an arity"),
    };
}

/// `[receiver selector:args...]` for a method returning `BOOL`.
///
/// Parameters: as `msgSend`.
///
/// Return: whether the method returned `YES`.
pub fn msgSendBool(receiver: Id, comptime selector: [:0]const u8, args: anytype) bool {
    return msgSend(u8, receiver, selector, args) != 0;
}

/// `[[NSString alloc] initWithBytes:length:encoding:NSUTF8StringEncoding]`:
/// a retained string the caller releases.
///
/// Parameters:
/// - `bytes`: UTF-8 text, borrowed for the call.
///
/// Return: the string; nil when `bytes` is not UTF-8.
pub fn stringFromBytes(bytes: []const u8) Id {
    const s = msgSend(Id, class("NSString"), "alloc", .{});
    return msgSend(Id, s, "initWithBytes:length:encoding:", .{ @as(?*const anyopaque, bytes.ptr), @as(NSUInteger, bytes.len), NSUTF8StringEncoding });
}

/// `[NSString stringWithUTF8String:]`: an autoreleased string.
///
/// Parameters:
/// - `text`: NUL-terminated UTF-8, borrowed for the call.
///
/// Return: the string, owned by the current autorelease pool.
pub fn stringWithUTF8String(text: [*:0]const u8) Id {
    return msgSend(Id, class("NSString"), "stringWithUTF8String:", .{text});
}

/// `[obj UTF8String]`.
///
/// Parameters:
/// - `obj`: an `NSString`.
///
/// Return: its UTF-8 bytes, valid as long as the string and the current
/// autorelease pool; null for nil.
pub fn utf8(obj: Id) ?[*:0]const u8 {
    return msgSend(?[*:0]const u8, obj, "UTF8String", .{});
}

/// `[[obj description] UTF8String]`, as the C logs an `NSError`.
///
/// Parameters:
/// - `obj`: the object.
///
/// Return: as `utf8`.
pub fn describe(obj: Id) ?[*:0]const u8 {
    return utf8(msgSend(Id, obj, "description", .{}));
}

// -----------------------------------------------------------------------------
// Blocks
//
// A block literal is `isa`, `flags`, `reserved`, `invoke`, `descriptor`,
// then its captures (Block-ABI-Apple). Clang emits a stack block with
// `BLOCK_HAS_SIGNATURE`, and `BLOCK_HAS_COPY_DISPOSE` when a capture is an
// object: the copy helper retains it through `_Block_object_assign`, the
// dispose helper releases it, so a block a framework copies keeps its
// captures alive. Callers build the literal for their captures with
// `Literal`.

/// `BLOCK_HAS_COPY_DISPOSE`.
pub const block_has_copy_dispose: c_int = 1 << 25;
/// `BLOCK_HAS_SIGNATURE`.
pub const block_has_signature: c_int = 1 << 30;
/// `BLOCK_FIELD_IS_OBJECT`: a captured Objective-C object.
pub const block_field_is_object: c_int = 3;

/// `_NSConcreteStackBlock`, the `isa` of a block literal on the stack.
pub extern "c" var _NSConcreteStackBlock: [32]?*anyopaque;
pub extern "c" fn _Block_object_assign(dst: *anyopaque, object: ?*const anyopaque, flags: c_int) void;
pub extern "c" fn _Block_object_dispose(object: ?*const anyopaque, flags: c_int) void;

/// A block descriptor with copy and dispose helpers and a signature.
pub const BlockDescriptor = extern struct {
    reserved: c_ulong = 0,
    size: c_ulong,
    copy: *const fn (dst: *anyopaque, src: *const anyopaque) callconv(.c) void,
    dispose: *const fn (src: *const anyopaque) callconv(.c) void,
    signature: [*:0]const u8,
};

/// The block literal holding `Captures`.
///
/// Parameters:
/// - `Captures`: an `extern struct` of the captured variables.
///
/// Return: the literal's type.
pub fn Literal(comptime Captures: type) type {
    return extern struct {
        isa: *anyopaque = @ptrCast(&_NSConcreteStackBlock),
        flags: c_int,
        reserved: c_int = 0,
        invoke: *const anyopaque,
        descriptor: *const BlockDescriptor,
        captures: Captures,
    };
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a block literal's captures follow the five ABI words" {
    const L = Literal(extern struct { obj: Id });
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(L, "captures"));
}

test "a message to a class runs and selectors are cached" {
    if (!builtin.os.tag.isDarwin()) return error.SkipZigTest;
    const pool = poolPush();
    defer poolPop(pool);
    // `NSObject` is libobjc's own; the test links no framework.
    const obj = msgSend(Id, msgSend(Id, class("NSObject"), "alloc", .{}), "init", .{});
    defer release(obj);
    try std.testing.expect(obj != null);
    try std.testing.expect(msgSendBool(obj, "isEqual:", .{obj}));
    try std.testing.expect(msgSendBool(obj, "respondsToSelector:", .{sel("hash")}));
    try std.testing.expect(!msgSendBool(obj, "respondsToSelector:", .{sel("noSuchSelector")}));
    try std.testing.expectEqual(@intFromPtr(obj), msgSend(NSUInteger, obj, "hash", .{}));
    try std.testing.expectEqual(sel("hash"), sel("hash"));
    try std.testing.expect(sel("hash") != sel("isEqual:"));
    try std.testing.expect(class("NSObject") != null);
    try std.testing.expect(class("NoSuchClassAnywhere") == null);
}
