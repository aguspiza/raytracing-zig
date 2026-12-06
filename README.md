# raytracing-zig

Ray tracing in a weekend in Zig, ported from
[raytracing-c](https://github.com/aguspiza/raytracing-c). It writes the same
`ray.tga`, byte for byte, as the C, Nim (branch `optimized`), Goose, Bend,
[Valk](https://github.com/aguspiza/raytracing-valk) and
[Rust](https://github.com/aguspiza/raytracing-rust) ports.

Written blind, without a local Zig compiler: GitHub Actions builds it with Zig
0.17.1, checks the sha256 of `ray.tga` (`test.sh`) and benchmarks it against C
on the same runner (`bench.sh`). The second push matched both hashes (the first
did not compile: a parameter named `n` shadowed the global sphere count, which
Zig rejects).

```
zig build-exe src/main.zig -O ReleaseFast -mcpu=native -lc -femit-bin=ray
./ray [samples] [--threads n]
./test.sh     # ray.tga byte-identical at 1 spp / 1 thread and 4 spp / all threads
./bench.sh    # against ../raytracing-c, on this machine
```

## Same image as C

Everything is `f32`, operation by operation as in `main.c`. Zig's default
float mode never fuses multiply-adds. `tanf` and `powf` come from libc, as in C.

## Layout

The C port's structure, almost line for line: global arrays for the scene,
a two-pass hit test, and rows handed out from an atomic counter
(`@atomicRmw`) to one pthread per CPU.

It uses libc for files, printing, arguments (an exported C `main`) and
threads, and otherwise only language builtins (`@sqrt`, `@floatFromInt`,
`@atomicRmw`). Zig's standard library I/O has changed a lot between versions
(0.15 rewrote readers and writers, 0.16 added the `Io` interface), and blind
code that avoids it is more likely to build.

## Timing

GitHub Actions `ubuntu-latest` (AMD EPYC, 4 threads), Zig 0.17.1 `ReleaseFast
-mcpu=native`, against raytracing-c with gcc `-O3 -march=native -fopenmp` built
and run on the same runner. Median of 3 runs.

| Run | C | Zig | Zig vs C |
| --- | --- | --- | --- |
| 4 spp, 1 thread | 2.17 s | 5.95 s | 2.7× |
| 4 spp, 4 threads | 0.95 s | 2.70 s | 2.8× |
| 64 spp, 4 threads | 15.10 s | 43.35 s | 2.9× |
| Peak RAM | 6.5-6.7 MB | 6.3-6.5 MB | |
| Binary, stripped | 22 KB | 13 KB | |

### Why it is 2.7 times slower

The `asm` job in CI disassembles both binaries. gcc vectorizes the hit test's
first pass across spheres, 8 per AVX instruction (63-119 `ymm` uses). The Zig
binary has no AVX code at all. LLVM's loop vectorizer leaves that loop alone,
and its SLP vectorizer packs two coordinates of one sphere into an SSE register
instead (`vsubps xmm`, `vmovshdup`), still one sphere at a time. Tried without
any change:

- `-mcpu` native, `x86_64_v3` and baseline;
- indexing the arrays with `for (0..n) |i|`, and walking them as six slices in
  one `for`;
- copying the ray's components into plain scalars before the loop.

The Rust port, also LLVM, gets the loop vectorized and runs faster than C. So
this is something in how Zig's IR reaches LLVM's loop vectorizer, not in the
algorithm. Not chased further. Writing the loop with `@Vector(8, f32)` by hand
would close the gap, but that is not how the other ports are written (see
[raytracing-valk](https://github.com/aguspiza/raytracing-valk), whose SIMD
version lives on a separate branch for the same reason).
