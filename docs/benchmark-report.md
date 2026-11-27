# Benchmark report: libbeef vs libbf, MPFR (rug), num-bigint, malachite

*Measured 2026-11-27.*

## Environment

| | |
|---|---|
| CPU / RAM | Apple M4, 32 GiB |
| OS | macOS 27.0.1 |
| Rust | rustc 1.96.1, `--release` |
| libbeef | this repository (commit `91000808c4a1d72d4f69c4ee12b0a4d7ee108730`) |
| libbf (C) | version 2025-06-03, prebuilt `bftest` at `../libbf`, clang `-O2` |
| rug | 1.30.0 (gmp-mpfr-sys 1.7.1 → GMP 6.3 / MPFR 4.2) |
| num-bigint | 0.4.8 |
| malachite-nz | 0.4.22 |

## Methodology

All numbers are **ns per 64-bit limb per operation** (`total_ns / iterations /
ceil(prec/64)`), lower is better. Every harness follows the C `bftest`
methodology: inputs are pre-generated outside the timed region, each call is
timed individually with a monotonic clock (`std::time::Instant` in Rust,
`clock_gettime(CLOCK_MONOTONIC)` in C — both report nanoseconds), and the
accumulated time is divided by the iteration count. The result variable is
reused across iterations wherever the library allows it (`set_*`/`*_assign` in
libbeef, `assign_round` in rug, `bf_t` reuse in C), so allocator behaviour under
reuse is part of what is measured — as it is in real workloads.

- **libbeef, rug, num-bigint, malachite** — the `bftest_bench` test with
  `--release --features vs`, `BFTEST_SEED=1234`, `BFTEST_DURATION=200`.
  All four libraries run inside the same process with the same seed;
  per-(op, precision) input counts are 1024, reduced to 64 at ≥ 20 000 bits
  and 32 at ≥ 100 000 bits so that one pass over the inputs (the granularity
  of the deadline check) stays short.
- **libbf (C)** — `./bftest -S -p <prec> <op> <op>` per combination, which
  prints libbf's own ns/limb for **each rounding mode** (and an MPFR
  reference measured through libbf's harness; we quote rug's numbers instead
  since they come from the same process and generator as libbeef's). The
  Rust harness always rounds to nearest-even, so the `RNDN` line is quoted.
  (The previous report took the last line, which is `RNDF` for most
  operations: faithful rounding skips Ziv's loop and is markedly cheaper,
  e.g. exp at 53 bits is 3207 ns/limb under `RNDN` and 2565 under `RNDF`.
  This made libbf look faster than it is in several rows.)
- **Repetition.** The machine shows a large run-to-run spread for small
  operations (up to 3× for the C small-precision mul). Each op is run on its
  own with short cooldowns in between, alternating the Rust and C harnesses,
  for three rounds; the minimum of the three is quoted. The remaining spread
  between rounds is ≤ 5 % for nearly all libbeef rows.

### Comparability caveats

- **rug (MPFR)** computes the same thing as libbeef/libbf: correctly rounded
  floating point at the given precision. This is the like-for-like comparison.
- **num-bigint and malachite are integer libraries.** Their columns measure
  `prec`-bit integer operations (mul/add/sub/cmp/logic; div is a `prec`-bit ÷
  `prec/2`-bit floor division). No rounding or exponent handling is performed,
  so treat these as a raw limb-throughput reference, not an equivalent
  operation.
- libbeef and libbf draw operands from the same `bf_rrandom`-style generator
  (run-length random bits, sizes uniform in `[1, 2·prec]` bits); the other
  libraries use full-width `prec`-bit operands. This matches how the original
  C `bftest` benchmarks itself.
- The C `pow` benchmark uses a random `int32` exponent for 10 % of the
  inputs, which mostly overflow or underflow early; the Rust harness always
  uses `x, y ∈ [1/2, 1)`. The pow rows are therefore only roughly comparable.
- `Instant` on Apple Silicon ticks at ~41 ns, coarser than a single small
  operation. The averages over millions of calls are still meaningful, but
  differences of a few ns/limb at ≤ 256 bits should not be over-read.
- Decimal rows are **not** cross-comparable with the C decimal rows (different
  operand sizes and different limb normalization); see the decimal section.

## Core arithmetic

ns/limb; `libbeef` and `rug` are correctly rounded floats, `libbf` is the C
original, `nbi`/`mal` are integer-library references.

### mul

| prec (bits) | libbeef | libbf (C) | rug | nbi | mal |
|---:|---:|---:|---:|---:|---:|
| 53 | 23.1 | 56.6 | 15.5 | 18.2 | 17.2 |
| 112 | 10.3 | 27.4 | 8.2 | 10.5 | 10.5 |
| 256 | 6.3 | 15.8 | 6.8 | 6.0 | 5.7 |
| 3 000 | 19.0 | 16.8 | 9.5 | 25.6 | 20.3 |
| 30 000 | 64.7 | 49.7 | 34.9 | 130.2 | 70.0 |
| 300 000 | 76.4 | 62.8 | 77.5 | 393.8 | 127.1 |

### add / sub

| prec | libbeef add | libbf add | rug add | libbeef sub | libbf sub | rug sub |
|---:|---:|---:|---:|---:|---:|---:|
| 53 | 27.7 | 46.3 | 15.4 | 27.7 | 46.6 | 15.4 |
| 112 | 12.4 | 25.2 | 7.9 | 12.0 | 24.0 | 8.0 |
| 256 | 6.9 | 18.0 | 4.3 | 7.0 | 17.5 | 4.3 |
| 3 000 | 1.8 | 2.8 | 0.6 | 1.8 | 2.9 | 0.6 |
| 30 000 | 1.3 | 1.2 | 0.4 | 1.3 | 1.2 | 0.4 |
| 300 000 | 1.2 | 1.0 | 0.4 | 1.2 | 1.0 | 0.4 |

### div

| prec | libbeef | libbf (C) | rug | nbi | mal |
|---:|---:|---:|---:|---:|---:|
| 53 | 32.0 | 116.5 | 16.3 | 16.9 | 13.8 |
| 112 | 20.6 | 40.9 | 8.8 | 10.2 | 10.1 |
| 256 | 17.1 | 30.7 | 15.7 | 31.4 | 13.2 |
| 3 000 | 49.6 | 54.2 | 17.5 | 24.4 | 9.8 |
| 30 000 | 394.0 | 363.4 | 64.8 | 90.8 | 46.8 |
| 300 000 | 515.7 | 479.4 | 187.5 | 370.2 | 155.1 |

### sqrt

| prec | libbeef | libbf (C) | rug |
|---:|---:|---:|---:|
| 53 | 39.4 | 58.8 | 16.0 |
| 112 | 31.2 | 42.9 | 8.8 |
| 256 | 36.7 | 47.4 | 28.2 |
| 3 000 | 30.8 | 35.6 | 14.4 |
| 30 000 | 293.5 | 290.7 | 45.6 |
| 300 000 | 465.9 | 457.0 | 139.9 |

## Rounding, compare, logic, remainder

| op / prec | 53 | 112 | 256 | 3 000 |
|---|---:|---:|---:|---:|
| rint — libbeef | 22.0 | 9.3 | 4.7 | 0.5 |
| rint — libbf | 33.4 | 23.2 | 15.8 | 2.5 |
| round — libbeef | 24.6 | 10.3 | 5.3 | 0.7 |
| round — libbf | 31.6 | 16.4 | 10.7 | 1.5 |
| cmp — libbeef | 17.5 | 7.4 | 3.7 | 0.3 |
| cmp — nbi / mal | 14.5 / 13.8 | 7.3 / 7.8 | 3.7 / 3.9 | 0.3 / 0.3 |
| logic (or+xor+and) — libbeef | 48.3 | 24.5 | 16.9 | 4.6 |
| or — libbf | 165.7 | 63.4 | 39.3 | 6.4 |
| logic — nbi | 20.2 | 19.1 | 10.8 | 2.2 |
| fmod — libbeef | 82.9 | 39.7 | 22.0 | — |
| fmod — libbf | 135.4 | 61.2 | 40.3 | — |
| rem — libbeef | 119.3 | 52.6 | 28.1 | — |
| rem — libbf | 183.7 | 76.4 | 48.8 | — |

Note: the libbeef `logic` row times **three** operations (or, xor, and) per
iteration, the libbf `or` row times one; per single operation libbeef is roughly
3× faster than the numbers suggest relative to libbf's column, and comparable
per-op with num-bigint once the float→integer view reconstruction is accounted
for.

## Transcendental functions

ns/limb at 53 / 112 / 256 bits.

| op | libbeef | libbf (C) | rug (MPFR) |
|---|---|---|---|
| exp | 2794 / 1580 / 1415 | 4737 / 1366 / 631 | 491 / 382 / 304 |
| log | 2965 / 2101 / 1809 | 3787 / 2434 / 1977 | 476 / 628 / 534 |
| sin | 2158 / 1245 / 1002 | 3008 / 1936 / 1473 | 476 / 325 / 288 |
| cos | 2156 / 1238 / 993 | 4143 / 1951 / 1460 | 394 / 265 / 232 |
| tan | 2395 / 1344 / 1056 | 3416 / 2065 / 1575 | 575 / 443 / 344 |
| atan | 3742 / 2283 / 1992 | 5271 / 2671 / 2139 | 1037 / 748 / 1254 |
| atan2 | 4596 / 2668 / 2391 | 5910 / 3014 / 2440 | 1192 / 1055 / 1384 |
| asin | 4153 / 2492 / 2135 | 5175 / 2602 / 2082 | 1241 / 1067 / 1394 |
| acos | 4229 / 2538 / 2150 | 5570 / 2905 / 2355 | 1244 / 1128 / 1415 |
| pow | 7697 / 4528 / 3759 | 11072 / 4602 / 3175 | 1109 / 1050 / 901 |

Under the same rounding mode libbeef is below the C original for every
function at 53 bits, for all but exp at 112 bits, and for all but exp, asin
(+3 %) and pow (+18 %, with the input caveat above) at 256 bits. The one real
outlier is **exp at 112–256 bits**, where the C original is 1.2–2.2× faster
(1366/631 vs 1580/1415); this is the transcendental where a gap to the C port
remains. The 1.5–7× gap to MPFR is algorithmic — MPFR uses different (better)
algorithms for these functions, and the C libbf shows the same gap.

## Decimal (BigDecimal)

ns per **operation** (libbeef bench uses ≤ 2-decimal-limb operands at 16-digit
precision and normalizes by 1 limb; the C bench uses ~100-digit random
precision and normalizes by 6 limbs — the two columns are *not* directly
comparable and are listed for absolute orientation only).

| op | libbeef (ns/op, 16 digits) | libbf (ns/limb, ~100 digits) |
|---|---:|---:|
| add_dec | 40.6 | 55.2 |
| mul_dec | 27.1 | 62.3 |
| div_dec | 74.0 | 172.6 |
| sqrt_dec | 64.4 | 161.4 |
| rint_dec | 26.2 | 37.3 |

The decimal code is now a port of libbf's `bfdec_*` with its native
base-10¹⁹ kernels (`src/decimal/mp.rs`), replacing the earlier
`ScaledDecimalLimbs` design that converted to binary and allocated per step.
Compared with the previous report this is 2–40× faster per operation
(e.g. sqrt_dec 2536 → 64 ns, add_dec 191 → 41 ns). As in libbf, the decimal
kernels are quadratic (no NTT), so large decimal precisions remain much
slower than binary ones.

## Asymptotic behaviour

The 53 → 300 000-bit ladder confirms libbeef sits in the same asymptotic class as
libbf and GMP/MPFR; constant factors differ but growth does not:

- **mul** — ns/limb *falls* from 23.1 (53 b) to 6.3 (256 b) as per-call
  overhead amortizes, then grows slowly through the NTT range: 19.0 → 64.7 →
  76.4 for 3 k → 30 k → 300 k bits. A quadratic algorithm would grow ~10× per
  decade of size (47 → 469 → 4 688 limbs); libbeef grows 3.4× then 1.2×,
  i.e. the O(n log n) FFT envelope, the same shape as libbf (16.8 → 49.7 →
  62.8) and rug/GMP (9.5 → 34.9 → 77.5). At 300 k bits libbeef is 1.2× libbf's
  cost, on par with GMP's, and 5× faster than num-bigint's.
- **div** — libbeef 50 → 394 → 516 vs libbf 54 → 363 → 479 vs rug 18 → 65 → 188:
  the same Newton-reciprocal-over-FFT shape as the C original (libbeef ≤ 1.1×
  libbf everywhere, and well below it at small precisions), while GMP's
  divide-and-conquer division keeps a 3–6× better constant.
- **sqrt** — libbeef 31 → 294 → 466 tracks libbf's 36 → 291 → 457 (≤ 1.02×);
  rug/MPFR again wins on constants (14 → 46 → 140).
- **add/sub/rint/round/cmp** — ns/limb decreases monotonically toward the
  memory-bandwidth floor (≈ 1.2 ns/limb for add at 300 k bits, vs 1.0 libbf /
  0.4 rug / 0.8 num-bigint): O(n), as expected.

In short: linear ops are linear, multiplication-class ops follow the FFT
envelope, and division/sqrt cost a small constant multiple of multiplication —
libbeef never falls out of libbf's asymptotic class; remaining differences at
large sizes are constant-factor (NTT vs GMP's tuned FFT/Toom stack).

## Reproducing

```bash
# libbeef + rug + num-bigint + malachite (one process, same seed)
BFTEST_DURATION=200 cargo test --test bftest --release --features vs \
    bftest_bench -- --ignored --nocapture

# libbf C reference (built in ../libbf); one line per rounding mode,
# quote the RNDN line (RND column "N"): columns are libbf, MPFR (ns/limb)
cd ../libbf && ./bftest -S -p 300000 mul mul | awk '$4 == "N"'
```

`BFTEST_SEED`, `BFTEST_DURATION` and `BFTEST_OP` (substring filter) control
the Rust harness; see `CLAUDE.md`. Run each op separately (`BFTEST_OP`) and
repeat to filter out the run-to-run noise described above.
