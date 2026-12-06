// Ray tracing in a weekend, ported from raytracing-c (itself from raytracing-nim,
// branch optimized) to Zig. Renders the random sphere scene to ray.tga.
//
//   zig build-exe src/main.zig -O ReleaseFast -mcpu=native -lc -femit-bin=ray
//   ./ray [samples] [--threads n]
//
// The math, the random numbers and the scene are those of raytracing-c,
// operation by operation and all in f32, so it writes the same image. Zig's
// default float mode never fuses multiply-adds, and tanf/powf come from the C
// library, as in C. It uses libc for files, printing and threads (pthreads),
// and only the language's builtins otherwise, so it does not depend on the
// standard library's I/O, which changes between Zig versions.

const W = 1200;
const H = 600;
const MAX_SPHERES = 512;
const FAR: f32 = 1000000000.0;
const T_MIN: f32 = 0.01;

// libc
extern fn tanf(x: f32) f32;
extern fn powf(x: f32, y: f32) f32;
extern fn printf(fmt: [*:0]const u8, ...) c_int;
extern fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;
extern fn fwrite(p: [*]const u8, size: usize, n: usize, f: *anyopaque) usize;
extern fn fclose(f: *anyopaque) c_int;
extern fn fflush(f: ?*anyopaque) c_int;
extern fn atoi(s: [*:0]const u8) c_int;
extern fn strcmp(a: [*:0]const u8, b: [*:0]const u8) c_int;
extern fn exit(code: c_int) noreturn;
extern fn sysconf(name: c_int) c_long;
const Timespec = extern struct { sec: c_long, nsec: c_long };
extern fn clock_gettime(clock: c_int, ts: *Timespec) c_int;
const pthread_t = c_ulong;
extern fn pthread_create(t: *pthread_t, attr: ?*const anyopaque, start: *const fn (?*anyopaque) callconv(.c) ?*anyopaque, arg: ?*anyopaque) c_int;
extern fn pthread_join(t: pthread_t, ret: ?*?*anyopaque) c_int;
const SC_NPROCESSORS_ONLN = 84; // Linux
const CLOCK_MONOTONIC = 1;

const V3 = struct { x: f32, y: f32, z: f32 };
const Ray = struct { a: V3, b: V3 };
const Kind = enum { lambertian, metalic, dielectric };
const Mat = struct {
    kind: Kind,
    albedo: V3,
    param: f32, // fuzz or refraction
};
const Cam = struct { origin: V3, corner: V3, hor: V3, vert: V3, u: V3, v: V3, lens: f32 };

// Vec
// ---

inline fn vec(x: f32, y: f32, z: f32) V3 {
    return .{ .x = x, .y = y, .z = z };
}
inline fn add(a: V3, b: V3) V3 {
    return vec(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline fn sub(a: V3, b: V3) V3 {
    return vec(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline fn mul(a: V3, b: V3) V3 {
    return vec(a.x * b.x, a.y * b.y, a.z * b.z);
}
inline fn scale(v: V3, k: f32) V3 {
    return vec(v.x * k, v.y * k, v.z * k);
}
inline fn divk(v: V3, k: f32) V3 {
    return vec(v.x / k, v.y / k, v.z / k);
}
inline fn neg(v: V3) V3 {
    return vec(0.0 - v.x, 0.0 - v.y, 0.0 - v.z);
}
inline fn dot(a: V3, b: V3) f32 {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline fn cross(a: V3, b: V3) V3 {
    return vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline fn len(v: V3) f32 {
    return @sqrt(dot(v, v));
}
// not a plain normalize: the + 0.0001 is the Nim original's
inline fn unitOf(v: V3) V3 {
    return scale(v, 1.0 / (len(v) + 0.0001));
}
inline fn reflect(v: V3, n: V3) V3 {
    return sub(v, scale(n, dot(v, n) * 2.0));
}

const ZERO = V3{ .x = 0.0, .y = 0.0, .z = 0.0 };
const ONE = V3{ .x = 1.0, .y = 1.0, .z = 1.0 };

// Random
// ------
// A xorshift32 state; each pixel seeds its own from its index. A state is
// fresh until read: u reads it, next steps past it.

fn rngHash(x: u32) u32 {
    const a = (x ^ (x >> 16)) *% 2146121005;
    const b = (a ^ (a >> 15)) *% 2221713035;
    return b ^ (b >> 16);
}

inline fn next(s0: u32) u32 {
    var s = s0;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}
inline fn next2(s: u32) u32 {
    return next(next(s));
}
inline fn next3(s: u32) u32 {
    return next(next(next(s)));
}

// rand(1f): the float in [0, 1) of a state
inline fn u(s: u32) f32 {
    return @as(f32, @floatFromInt(s >> 8)) / 16777216.0;
}
fn at(h: u32, j: u32) f32 {
    return u(rngHash(h +% j));
}

// the point in [-1, 1]^3 drawn from s, next(s) and next2(s)
inline fn vec3Of(s: u32) V3 {
    const s1 = next(s);
    return vec(2.0 * u(s) - 1.0, 2.0 * u(s1) - 1.0, 2.0 * u(next(s1)) - 1.0);
}
inline fn vec2Of(s: u32) V3 {
    return vec(2.0 * u(s) - 1.0, 2.0 * u(next(s)) - 1.0, 0.0);
}

// randInSphere and randInDisk: the state whose point is accepted (outside the
// unit ball, as in the old v3.nim), giving up after 64 redraws.
fn inSphere(s0: u32) u32 {
    var s = s0;
    for (0..64) |_| {
        const p = vec3Of(s);
        if (dot(p, p) >= 1.0) return s;
        s = next3(s);
    }
    return s;
}
fn inDisk(s0: u32) u32 {
    var s = s0;
    for (0..64) |_| {
        const p = vec2Of(s);
        if (dot(p, p) >= 1.0) return s;
        s = next2(s);
    }
    return s;
}

// Camera
// ------

fn newCam(from: V3, to: V3) Cam {
    const vup = vec(0.0, 1.0, 0.0);
    const dist = sub(from, to);
    const w = unitOf(dist);
    const uu = unitOf(cross(vup, w));
    const v = cross(w, uu);
    const fd = len(dist);
    const pi: f32 = 3.14159265;
    const angle: f32 = 20.0 * pi / 180.0 / 2.0;
    const hh = tanf(angle);
    const hw = 2.0 * hh;
    // v points up; rows go top to bottom, so the corner is the top left and
    // the vertical span points down
    const corner = sub(add(sub(from, scale(uu, hw * fd)), scale(v, hh * fd)), scale(w, fd));
    const lens: f32 = 0.005;
    return .{
        .origin = from,
        .corner = corner,
        .hor = scale(uu, hw * fd * 2.0),
        .vert = scale(v, 0.0 - hh * fd * 2.0),
        .u = uu,
        .v = v,
        .lens = lens / 2.0,
    };
}

// d: the randInDisk() point for the lens
inline fn camRay(c: *const Cam, pu: f32, pv: f32, d: V3) Ray {
    const offset = add(scale(c.u, d.x * c.lens), scale(c.v, d.y * c.lens));
    const uh = scale(c.hor, pu);
    const vv = sub(sub(scale(c.vert, pv), c.origin), offset);
    return .{ .a = sub(c.origin, offset), .b = add(c.corner, add(uh, vv)) };
}

// Scene
// -----
// Plain global arrays, written once before the threads start.

var count: usize = 0;
var ox: [MAX_SPHERES]f32 = undefined; // hot loop
var oy: [MAX_SPHERES]f32 = undefined;
var oz: [MAX_SPHERES]f32 = undefined;
var rr: [MAX_SPHERES]f32 = undefined;
var rad: [MAX_SPHERES]f32 = undefined;
var mats: [MAX_SPHERES]Mat = undefined;

fn addSphere(o: V3, r: f32, m: Mat) void {
    ox[count] = o.x;
    oy[count] = o.y;
    oz[count] = o.z;
    rr[count] = r * r;
    rad[count] = r;
    mats[count] = m;
    count += 1;
}

fn mat(kind: Kind, albedo: V3, param: f32) Mat {
    return .{ .kind = kind, .albedo = albedo, .param = param };
}

// a cell's material from its random numbers h + 3, h + 4, ..
fn pickMat(mp: f32, h: u32) Mat {
    if (mp < 0.8)
        return mat(.lambertian, vec(at(h, 3) * at(h, 4), at(h, 5) * at(h, 6), at(h, 7) * at(h, 8)), 0.0);
    if (mp < 0.95)
        return mat(.metalic, vec(0.5 * (at(h, 3) + 1.0), 0.5 * (at(h, 4) + 1.0), 0.5 * (at(h, 5) + 1.0)), 0.01);
    return mat(.dielectric, ZERO, 1.5);
}

// The ground, the kept cells from the last to the first, then the three big
// spheres: the order of the Bend scene, so a tie between two spheres goes the
// same way.
fn buildScene() void {
    addSphere(vec(0.0, -1000.0, 0.0), 1000.0, mat(.lambertian, vec(0.5, 0.5, 0.5), 0.0));
    const tilt: f32 = 0.2;
    var k: u32 = 484;
    while (k > 0) {
        k -= 1;
        // the 22 x 22 grid, cell k at (k / 22 - 11, k % 22 - 11)
        const h = k * 16 + 1000;
        const mp = at(h, 0);
        const cx = @as(f32, @floatFromInt(k / 22)) - 11.0 + 0.9 + at(h, 1);
        const cz = @as(f32, @floatFromInt(k % 22)) - 11.0 + 0.9 + at(h, 2);
        const c = vec(cx, 0.2, cz);
        if (len(sub(c, vec(4.0, 0.2, 0.0))) > 0.9) {
            const cy = 0.2 - tilt / 45.0 * len(c);
            addSphere(vec(cx, cy, cz), 0.2, pickMat(mp, h));
        }
    }
    addSphere(vec(0.0, 1.0, 0.0), 1.0, mat(.dielectric, ZERO, 1.5));
    addSphere(vec(-4.0, 1.0, 0.0), 1.0, mat(.lambertian, vec(0.4, 0.2, 0.1), 0.0));
    addSphere(vec(4.0, 1.0, 0.0), 1.0, mat(.metalic, vec(0.7, 0.6, 0.5), 0.01));
}

// Hits
// ----

const Hit = struct { i: isize, t: f32 };

// The nearest sphere in (0.01, FAR): its index (-1 on a miss) and t. Same
// arithmetic as raytracing-c, in two passes. The first has no branches: qb and
// disc for every sphere. It walks the six arrays as slices in one `for`, which
// LLVM vectorizes across spheres; indexing them with `for (0..total) |i|` made
// it pack two coordinates of one sphere per register instead (SLP), about 2.7
// times slower than gcc. The second pass only takes the sqrt of the few with
// disc > 0.
fn hit(r: Ray) Hit {
    var qbs: [MAX_SPHERES]f32 = undefined;
    var discs: [MAX_SPHERES]f32 = undefined;
    const a = r.a;
    const b = r.b;
    const qa = dot(b, b);
    const total = count;
    const ax = a.x;
    const ay = a.y;
    const az = a.z;
    const bx = b.x;
    const by = b.y;
    const bz = b.z;
    for (ox[0..total], oy[0..total], oz[0..total], rr[0..total], qbs[0..total], discs[0..total]) |sx, sy, sz, r2, *qbo, *disco| {
        const cx = ax - sx;
        const cy = ay - sy;
        const cz = az - sz;
        const qb = cx * bx + cy * by + cz * bz;
        const qc = cx * cx + cy * cy + cz * cz - r2;
        qbo.* = qb;
        disco.* = qb * qb - qa * qc;
    }
    var closest = FAR;
    var best: isize = -1;
    for (0..total) |i| {
        const disc = discs[i];
        if (disc > 0.0) {
            const qb = qbs[i];
            const sq = @sqrt(disc);
            const tm = (0.0 - qb - sq) / qa;
            if (tm > T_MIN and tm < closest) {
                closest = tm;
                best = @intCast(i);
            } else {
                const tp = (0.0 - qb + sq) / qa;
                if (tp > T_MIN and tp < closest) {
                    closest = tp;
                    best = @intCast(i);
                }
            }
        }
    }
    return .{ .i = best, .t = closest };
}

// Color
// -----

fn sky(d: V3) V3 {
    const t = 0.5 * (unitOf(d).y + 1.0);
    return add(scale(ONE, 1.0 - t), scale(vec(0.5, 0.7, 1.0), t));
}

fn schlick(cosine: f32, ri: f32) f32 {
    const r0 = (1.0 - ri) / (1.0 + ri);
    const r = r0 * r0;
    return r + (1.0 - r) * powf(1.0 - cosine, 5.0);
}

// Up to 49 bounces, then a last hit test, whose hit is black. Returns the
// color; *sp is the generator state, read and advanced.
fn color(ray0: Ray, sp: *u32) V3 {
    var ray = ray0;
    var acc = ONE;
    var s = sp.*;
    for (0..49) |_| {
        const h = hit(ray);
        if (h.i < 0) {
            sp.* = s;
            return mul(acc, sky(ray.b));
        }
        const i: usize = @intCast(h.i);
        const b = ray.b;
        const p = add(ray.a, scale(b, h.t));
        const nrm = divk(sub(p, vec(ox[i], oy[i], oz[i])), rad[i]);
        const m = mats[i];
        switch (m.kind) {
            .lambertian => {
                const c = inSphere(s);
                const target = add(add(p, nrm), vec3Of(c));
                ray = .{ .a = p, .b = sub(target, p) };
                acc = mul(acc, m.albedo);
                s = next3(c);
            },
            .metalic => {
                const c = inSphere(s);
                const d = add(reflect(unitOf(b), nrm), scale(vec3Of(c), m.param));
                s = next3(c);
                if (dot(d, nrm) <= 0.0) {
                    sp.* = s;
                    return ZERO;
                }
                ray = .{ .a = p, .b = d };
                acc = mul(acc, m.albedo);
            },
            .dielectric => {
                const refraction = m.param;
                const bn = dot(b, nrm);
                const inside = bn > 0.0;
                const out = if (inside) neg(nrm) else nrm;
                const ni = if (inside) refraction else 1.0 / refraction;
                const cos0 = 0.0 - bn / len(b);
                const cosine = if (inside) 0.0 - cos0 * refraction else cos0;
                const nv = unitOf(b);
                const dt = dot(nv, out);
                const disc = 1.0 - ni * ni * (1.0 - dt * dt);
                const through = disc > 0.0 and u(s) > schlick(cosine, refraction);
                const d = if (through)
                    sub(scale(sub(nv, scale(out, dt)), ni), scale(out, @sqrt(disc)))
                else
                    reflect(b, nrm);
                ray = .{ .a = p, .b = d };
                s = next(s);
            },
        }
    }
    sp.* = s;
    return if (hit(ray).i < 0) mul(acc, sky(ray.b)) else ZERO;
}

fn toByte(x: f32) u8 {
    const v: u32 = @intFromFloat(255.99 * @sqrt(x));
    return @truncate(v & 255);
}

// Render
// ------

var cam: Cam = undefined;
var ns: u32 = 64;
var img: [W * H * 3]u8 = undefined;
var next_row: usize = 0;

// One image line into img, as r, g, b bytes.
fn renderRow(y: usize) void {
    const px = img[y * W * 3 .. (y + 1) * W * 3];
    for (0..W) |x| {
        var s = rngHash(@intCast(y * W + x + 1));
        var sum = ZERO;
        for (0..ns) |_| {
            const d = inDisk(next2(s));
            const fx: f32 = @floatFromInt(x);
            const fy: f32 = @floatFromInt(y);
            const r = camRay(&cam, (fx + u(s)) / @as(f32, W), (fy + u(next(s))) / @as(f32, H), vec2Of(d));
            var s2 = next2(d);
            sum = add(sum, color(r, &s2));
            s = s2;
        }
        const m = divk(sum, @floatFromInt(ns));
        px[x * 3] = toByte(m.x);
        px[x * 3 + 1] = toByte(m.y);
        px[x * 3 + 2] = toByte(m.z);
    }
}

// Rows handed out one at a time from a shared counter, like OpenMP's
// schedule(dynamic, 1).
fn worker(_: ?*anyopaque) callconv(.c) ?*anyopaque {
    while (true) {
        const y = @atomicRmw(usize, &next_row, .Add, 1, .monotonic);
        if (y >= H) break;
        renderRow(y);
    }
    return null;
}

// targa stores rows bottom up, as b, g, r
var tga: [18 + W * H * 3]u8 = undefined;

fn writeTga() void {
    const head = [18]u8{ 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, W & 255, W >> 8, H & 255, H >> 8, 24, 0 };
    @memcpy(tga[0..18], &head);
    var o: usize = 18;
    var y: usize = H;
    while (y > 0) {
        y -= 1;
        for (0..W) |x| {
            const p = (y * W + x) * 3;
            tga[o] = img[p + 2];
            tga[o + 1] = img[p + 1];
            tga[o + 2] = img[p];
            o += 3;
        }
    }
    const f = fopen("ray.tga", "wb") orelse {
        _ = printf("cannot write ray.tga\n");
        exit(1);
    };
    if (fwrite(&tga, 1, tga.len, f) != tga.len or fclose(f) != 0) {
        _ = printf("cannot write ray.tga\n");
        exit(1);
    }
    _ = printf("wrote ray.tga\n");
}

fn now() f64 {
    var ts: Timespec = undefined;
    _ = clock_gettime(CLOCK_MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) / 1e9;
}

pub export fn main(argc: c_int, argv: [*][*:0]u8) c_int {
    var threads: usize = @intCast(@max(sysconf(SC_NPROCESSORS_ONLN), 1));
    var i: usize = 1;
    const args: usize = @intCast(argc);
    while (i < args) : (i += 1) {
        if (strcmp(argv[i], "--threads") == 0 and i + 1 < args) {
            i += 1;
            const k = atoi(argv[i]);
            if (k > 0) threads = @intCast(k);
        } else {
            const k = atoi(argv[i]);
            if (k > 0) ns = @intCast(k);
        }
    }
    _ = printf("rendering %dx%d at %d samples per pixel\n", @as(c_int, W), @as(c_int, H), @as(c_int, @intCast(ns)));
    buildScene();
    cam = newCam(vec(-1.0, 1.0, 18.0), vec(0.0, 1.0, -1.0));
    const t0 = now();
    var tids: [256]pthread_t = undefined;
    if (threads > tids.len) threads = tids.len;
    for (0..threads) |k| {
        if (pthread_create(&tids[k], null, &worker, null) != 0) {
            _ = printf("cannot start a thread\n");
            exit(1);
        }
    }
    for (0..threads) |k| _ = pthread_join(tids[k], null);
    _ = printf("rendered in %d ms\n", @as(c_int, @intFromFloat((now() - t0) * 1000.0)));
    _ = fflush(null);
    writeTga();
    return 0;
}
