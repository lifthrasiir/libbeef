# 🥩 libbeef

[![docs.rs](https://img.shields.io/docsrs/libbeef)](https://docs.rs/libbeef)

A Rust translation of Fabrice Bellard's [libbf](https://bellard.org/libbf/) —
a tiny arbitrary-precision floating-point library. The name stands for "Beeg
Float".

- Full IEEE 754 semantics: signed zeros, NaN, infinities, configurable exponent
  width, subnormals, all five rounding modes, all five status flags.
- Transcendental functions: exp, log, pow, sin, cos, tan, atan, atan2, asin, acos.
- Decimal floating point (`BigDecimal`), a port of libbf's `bfdec_t` on base-10¹⁹ limbs.
- `no_std` compatible (requires `alloc`).
- Pure Rust with zero dependencies.

## Quick example

```rust
use libbeef::format::formats;
use libbeef::Float;

type Quad = Float<formats::Binary128>;

fn main() {
    let a: Quad = "3.14159265358979323846".parse().unwrap();
    let b: Quad = "2.71828182845904523536".parse().unwrap();
    let result = (a * b).sin();
    println!("{result}");
    // 0.773942685266708278263054855332479932...
}
```

`Float<F>` pairs a value with a compile-time format, so `*` and `.sin()` use
128-bit precision and round-to-nearest-even automatically — no format argument
at every call site.

## Performance

libbeef implements the same algorithms as the C libbf: NTT-based multiplication,
Newton iteration for division/sqrt, and AGM/binary-splitting for
transcendentals. The asymptotic complexity is optimal for each operation class:

| Operation class | Complexity | Algorithm |
|---|---|---|
| add, sub, cmp | O(n) | Linear scan |
| mul | O(n log n) | Number-theoretic transform |
| div, sqrt | O(M(n)) | Newton iteration over NTT mul |
| exp, log, sin, … | O(M(n) · log n) | AGM / binary splitting |

Empirically (full data in [`docs/benchmark-report.md`](docs/benchmark-report.md)),
libbeef tracks the C libbf's throughput, ahead of it at small precisions and
within a small constant factor at large ones (ns per 64-bit limb, ratios over
the three precisions shown):

| op | 256 bits | 30 000 bits | 300 000 bits | vs libbf | vs rug (GMP/MPFR) |
|---|---:|---:|---:|---|---|
| mul | 6.3 | 65 | 76 ns/limb | 0.4–1.3× | 0.9–1.9× |
| div | 17.1 | 394 | 516 ns/limb | 0.6–1.1× | 1.1–6.1× |
| sqrt | 36.7 | 294 | 466 ns/limb | 0.8–1.0× | 1.3–6.4× |
| sin | 1002 | — | — ns/limb | 0.7× (faster) | 3.5× |

The **mul** row is the most informative: a quadratic algorithm would show
~10× growth per decade of operand size (47 → 469 → 4688 limbs), but libbeef grows
3.4× then 1.2× — the O(n log n) NTT envelope, the same shape as the C
original. At 300k bits libbeef is 1.2× libbf and on par with GMP, while being
5× faster than num-bigint's schoolbook/Toom multiplication.

For **transcendentals**, libbeef beats the C libbf on
sin/cos/tan/log/atan/atan2/acos at all measured precisions and is within 20% on
asin/pow; exp at 112–256 bits is the one function where the C original is still
clearly faster (up to 2.2×).
The 1.5–7× gap to MPFR is algorithmic (MPFR uses different, better algorithms
for these functions; the C libbf shows the same gap).

Division and sqrt show a larger constant-factor gap to GMP/MPFR (3–6× at large
precisions). This is an inherent property of libbf's Newton-reciprocal approach
vs. GMP's tuned divide-and-conquer — the same ratio appears in the C original.

## Why libbeef?

**1. Pure Rust, no system dependencies.** rug/GMP requires a C compiler, system
GMP/MPFR libraries, and a build script that probes the host. libbeef is a single
`cargo add` with no `build.rs`, `-lm`, nor `pkg-config`. It builds on any
target `rustc` supports — including WASM, embedded, and cross-compilation — with
zero configuration.

**2. Small binary footprint.** With GMP/MPFR statically linked, a trivial
program that multiplies two numbers and computes sin produces:

| Library | Binary size (stripped) |
|---|---:|
| **libbeef** | 482 KiB |
| num-bigint (integers only, no trig) | 448 KiB |
| malachite (integers only, no trig) | 658 KiB |
| rug (GMP + MPFR statically linked) | 680 KiB |

libbeef delivers full floating-point arithmetic *and* transcendentals in less space
than malachite or rug need for integers alone. The num-bigint binary is smaller
only because it cannot compute sin at all — it has no floating-point layer.

**3. Correct and complete.** libbeef passes libbf's own verification suite across
every operation, precision, and rounding mode. It is not a "good enough"
approximation library — it implements IEEE 754 correctly-rounded arithmetic with
configurable exponent width and subnormals.

**4. `no_std` ready.** Only requires `alloc`. No file I/O, no threads, no
system calls beyond allocation.

**5. More permissive license.** libbeef is MIT-licensed, while GMP/MPFR are LGPL.
This makes libbeef a better choice for license-sensitive projects where additional
legal review for LGPL is undesirable.

### When to use something else

- **Maximum throughput at large precisions (>10k bits):** GMP/MPFR (via rug) has
  a heavily tuned FFT and Toom-Cook stack with up to ~2× better constants for
  multiplication and 3–6× for division and square root. If raw ns/op at
  million-bit precision is the bottleneck, use rug.
- **Integer-only workloads:** If you never need floating point, rounding, or
  transcendentals, num-bigint or malachite give you a simpler API focused
  purely on integers.
- **Decimal arithmetic at scale:** as in libbf, the decimal path only has
  quadratic schoolbook kernels (no NTT), so at thousands of digits and beyond
  it is much slower than the binary one.

## Build & test

```bash
cargo build                    # build (default features: std)
cargo test                     # run all tests
cargo test --test bftest       # libbf verification suite (quick, single-seed)
cargo doc --open               # generate and view API docs
```

## Features

| Feature | Description |
|---|---|
| `std` (default) | Enables `std` support |
| `num-traits` | Trait impls for the `num` ecosystem |
| `num-integer` | Additional `num` integer traits |
| `serde` | Serialization support |

## License

MIT (same as in libbf).
