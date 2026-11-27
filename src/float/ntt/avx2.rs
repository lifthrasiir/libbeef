//! libbf's `__AVX2__` configuration of the NTT: 50/51-bit moduli, NTT limbs
//! stored as `f64` and processed four at a time with AVX2 and FMA.
//!
//! The kernels are functions with `#[target_feature(enable = "avx2,fma")]`
//! behind safe wrappers with the names of libbf, whose calls are sound since
//! this module is only compiled with both features enabled for the whole
//! build (see the `cfg` in `ntt.rs`), as libbf's `__AVX2__` code.
//!
//! The NTT buffers are aligned to 64 bytes as `ntt_malloc` does in libbf, and
//! the kernels view them as slices of `__m256d`, so that every vector access
//! is an aligned one as libbf's `_mm256_load_pd` and `_mm256_store_pd`.

use alloc::alloc::{alloc_zeroed, handle_alloc_error, Layout};
use alloc::vec::Vec;
use core::arch::x86_64::*;
use core::ops::{Deref, DerefMut};

use super::{mul_mod_fast, put_bits, BFNTTState, LIMB_BITS};

pub(super) type NTTLimb = f64;

/// We must have: modulo >= 1 << NTT_MOD_LOG2_MIN.
pub(super) const NTT_MOD_LOG2_MIN: u32 = 50;
pub(super) const NTT_MOD_LOG2_MAX: u32 = 51;
pub(super) const NB_MODS: usize = 5;
pub(super) const NTT_PROOT_2EXP: usize = 39;
pub(super) static NTT_INT_BITS: [i32; NB_MODS] = [254, 203, 152, 101, 50];

pub(super) static NTT_MODS: [u64; NB_MODS] = [
    0x00073a8000000001,
    0x0007858000000001,
    0x0007a38000000001,
    0x0007a68000000001,
    0x0007fd8000000001,
];

pub(super) static NTT_PROOT: [[u64; NB_MODS]; 2] = [
    [
        0x00056198d44332c8,
        0x0002eb5d640aad39,
        0x00047e31eaa35fd0,
        0x0005271ac118a150,
        0x00075e0ce8442bd5,
    ],
    [
        0x000461169761bcc5,
        0x0002dac3cb2da688,
        0x0004abc97751e3bf,
        0x000656778fc8c485,
        0x0000dc6469c269fa,
    ],
];

static NTT_MODS_CR: [u64; NB_MODS * (NB_MODS - 1) / 2] = [
    0x00020e4da740da8e,
    0x0004c3dc09c09c1d,
    0x000063bd097b4271,
    0x000799d8f18f18fd,
    0x0005384222222264,
    0x000572b07c1f07fe,
    0x00035cd08888889a,
    0x00066015555557e3,
    0x000725960b60b623,
    0x0002fc1fa1d6ce12,
];

pub(super) const NTT_TRIG_K_MAX: usize = 18;

const VEC_LEN: usize = 4;

/// The fields of libbf's `BFNTTState` that only this configuration has.
pub(super) struct ArchState {
    ntt_mods_cr_vec: [__m256d; NB_MODS * (NB_MODS - 1) / 2],
    ntt_mods_vec: [__m256d; NB_MODS],
    ntt_mods_inv_vec: [__m256d; NB_MODS],
}

impl ArchState {
    /// The part of `ntt_static_init` that initializes these fields.
    pub(super) fn new() -> Self {
        // SAFETY: AVX2 and FMA are enabled for the whole build.
        unsafe { Self::new_avx2() }
    }

    #[allow(clippy::needless_range_loop)]
    #[target_feature(enable = "avx2,fma")]
    fn new_avx2() -> Self {
        let mut s = ArchState {
            ntt_mods_cr_vec: [_mm256_setzero_pd(); NB_MODS * (NB_MODS - 1) / 2],
            ntt_mods_vec: [_mm256_setzero_pd(); NB_MODS],
            ntt_mods_inv_vec: [_mm256_setzero_pd(); NB_MODS],
        };
        for j in 0..NB_MODS {
            let m = NTT_MODS[j];
            s.ntt_mods_vec[j] = _mm256_set1_pd(m as f64);
            s.ntt_mods_inv_vec[j] = _mm256_set1_pd(1.0 / m as f64);
        }
        let mut l = 0;
        for j in 0..NB_MODS - 1 {
            for k in j + 1..NB_MODS {
                s.ntt_mods_cr_vec[l] =
                    _mm256_set1_pd(int_to_ntt_limb2(NTT_MODS_CR[l], NTT_MODS[k]));
                l += 1;
            }
        }
        s
    }
}

// libbf's `ntt_limb_to_int` is not used in this configuration: `ntt_to_limb`
// reduces four limbs at a time with `ntt_mod1` instead.

#[inline(always)]
pub(super) fn int_to_ntt_limb(a: u64, _m: u64) -> NTTLimb {
    a as i64 as f64
}

#[inline(always)]
pub(super) fn int_to_ntt_limb2(a: u64, m: u64) -> NTTLimb {
    let a = if a >= m / 2 { a.wrapping_sub(m) } else { a };
    a as i64 as f64
}

/// Returns r + m if r < 0 otherwise r.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn ntt_mod1(r: __m256d, m: __m256d) -> __m256d {
    _mm256_blendv_pd(r, _mm256_add_pd(r, m), r)
}

/// Input: abs(r) < 2 * m. Output: abs(r) < m.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn ntt_mod(r: __m256d, mf: __m256d, m2f: __m256d) -> __m256d {
    _mm256_sub_pd(_mm256_blendv_pd(r, _mm256_add_pd(r, m2f), r), mf)
}

/// Input: abs(a*b) < 2 * m^2, output: abs(r) < m.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn ntt_mul_mod(a: __m256d, b: __m256d, mf: __m256d, m_inv: __m256d) -> __m256d {
    let ab1 = _mm256_mul_pd(a, b);
    let q = _mm256_round_pd::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_pd(ab1, m_inv));
    let qm1 = _mm256_mul_pd(q, mf);
    let qm0 = _mm256_fmsub_pd(q, mf, qm1); // low part
    let ab0 = _mm256_fmsub_pd(a, b, ab1); // low part
    _mm256_add_pd(_mm256_sub_pd(ab1, qm1), _mm256_sub_pd(ab0, qm0))
}

/// The alignment unit of [`NttBuf`].
#[repr(C, align(64))]
struct Align64([f64; 8]);

/// A zeroed buffer of NTT limbs aligned to 64 bytes (`ntt_malloc` in libbf).
pub(super) struct NttBuf {
    chunks: Vec<Align64>,
    len: usize,
}

pub(super) fn ntt_malloc(len: usize) -> NttBuf {
    let n = len.div_ceil(8);
    let chunks = if n == 0 {
        Vec::new()
    } else {
        let layout = Layout::array::<Align64>(n).expect("NTT buffer too large");
        // SAFETY: `layout` has a nonzero size. A non-null result is an
        // allocation of the global allocator with the layout of `n` values
        // of `Align64`, as `Vec::from_raw_parts` requires, and these values
        // are initialized since all-zero bytes are a valid `Align64`.
        unsafe {
            let ptr = alloc_zeroed(layout).cast::<Align64>();
            if ptr.is_null() {
                handle_alloc_error(layout);
            }
            Vec::from_raw_parts(ptr, n, n)
        }
    };
    NttBuf { chunks, len }
}

impl Deref for NttBuf {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        // SAFETY: `Align64` is a `repr(C)` `[f64; 8]` without padding, so
        // the chunks are `8 * chunks.len() >= len` contiguous `f64`s.
        unsafe { core::slice::from_raw_parts(self.chunks.as_ptr().cast(), self.len) }
    }
}

impl DerefMut for NttBuf {
    fn deref_mut(&mut self) -> &mut [f64] {
        // SAFETY: as in `deref`, through a unique borrow of the chunks.
        unsafe { core::slice::from_raw_parts_mut(self.chunks.as_mut_ptr().cast(), self.len) }
    }
}

/// Views NTT limbs as vectors of four. `buf` must start at a 32-byte boundary
/// and have a multiple of four limbs, which holds for the NTT buffers and the
/// parts of them that the transforms work on.
fn vecs(buf: &[f64]) -> &[__m256d] {
    assert!(buf.as_ptr().cast::<__m256d>().is_aligned() && buf.len().is_multiple_of(VEC_LEN));
    // SAFETY: `__m256d` has the size of four `f64`s, any bits are valid for
    // it, and its alignment was checked above.
    unsafe { core::slice::from_raw_parts(buf.as_ptr().cast(), buf.len() / VEC_LEN) }
}

/// [`vecs`] for a mutable `buf`.
fn vecs_mut(buf: &mut [f64]) -> &mut [__m256d] {
    assert!(buf.as_ptr().cast::<__m256d>().is_aligned() && buf.len().is_multiple_of(VEC_LEN));
    // SAFETY: as in `vecs`, through a unique borrow of `buf`.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), buf.len() / VEC_LEN) }
}

/// The four limbs of a vector (`VecUnion` in libbf).
#[inline(always)]
fn lanes(v: __m256d) -> [f64; 4] {
    // SAFETY: `__m256d` and `[f64; 4]` have the same size, and any bits are
    // valid for both.
    unsafe { core::mem::transmute::<__m256d, [f64; 4]>(v) }
}

impl BFNTTState {
    /// NTT of `buf` in place, using `tmp_buf` (of the same length) for the
    /// intermediate steps (`ntt_fft(s, buf, buf, tmp_buf, ..)` in libbf).
    pub(super) fn ntt_fft(
        &mut self,
        buf: &mut [NTTLimb],
        tmp_buf: &mut [NTTLimb],
        fft_len_log2: usize,
        inverse: usize,
        m_idx: usize,
    ) {
        // SAFETY: AVX2 and FMA are enabled for the whole build.
        unsafe { self.ntt_fft_avx2(buf, tmp_buf, fft_len_log2, inverse, m_idx) }
    }

    /// [`Self::ntt_fft`]; indices below count vectors of four limbs.
    #[target_feature(enable = "avx2,fma")]
    fn ntt_fft_avx2(
        &mut self,
        buf: &mut [NTTLimb],
        tmp_buf: &mut [NTTLimb],
        fft_len_log2: usize,
        inverse: usize,
        m_idx: usize,
    ) {
        let m = NTT_MODS[m_idx];

        let m_inv = _mm256_set1_pd(1.0 / m as f64);
        let mf = _mm256_set1_pd(m as f64);
        let m2f = _mm256_set1_pd((m * 2) as f64);

        let n = 1_usize << fft_len_log2;
        assert!(n >= 8);
        let stride_in = n / 2 / VEC_LEN;

        let mut tab_in = vecs_mut(&mut buf[..n]);
        let mut tab_out = vecs_mut(&mut tmp_buf[..n]);
        let trig = self
            .get_trig(fft_len_log2, inverse, m_idx)
            .expect("NTT size within NTT_TRIG_K_MAX");
        let (in0, in1) = tab_in.split_at(stride_in);
        let blocks = in0
            .iter()
            .zip(in1)
            .zip(vecs(trig))
            .zip(tab_out.as_chunks_mut::<2>().0);
        for (((&a0, &a1), &c), out) in blocks {
            let b0 = ntt_mod(_mm256_add_pd(a0, a1), mf, m2f);
            let b1 = ntt_mul_mod(_mm256_sub_pd(a0, a1), c, mf, m_inv);
            let a0 = _mm256_permute2f128_pd::<0x20>(b0, b1);
            let a1 = _mm256_permute2f128_pd::<0x31>(b0, b1);
            out[0] = _mm256_permute4x64_pd::<0xd8>(a0);
            out[1] = _mm256_permute4x64_pd::<0xd8>(a1);
        }
        core::mem::swap(&mut tab_in, &mut tab_out);

        let trig = self
            .get_trig(fft_len_log2 - 1, inverse, m_idx)
            .expect("NTT size within NTT_TRIG_K_MAX");
        let (in0, in1) = tab_in.split_at(stride_in);
        let blocks = in0
            .iter()
            .zip(in1)
            .zip(trig.as_chunks::<2>().0)
            .zip(tab_out.as_chunks_mut::<2>().0);
        for (((&a0, &a1), &[t0, t1]), out) in blocks {
            let c = _mm256_setr_pd(t0, t0, t1, t1);
            let b0 = ntt_mod(_mm256_add_pd(a0, a1), mf, m2f);
            let b1 = ntt_mul_mod(_mm256_sub_pd(a0, a1), c, mf, m_inv);
            out[0] = _mm256_permute2f128_pd::<0x20>(b0, b1);
            out[1] = _mm256_permute2f128_pd::<0x31>(b0, b1);
        }
        core::mem::swap(&mut tab_in, &mut tab_out);

        let mut nb_blocks = n / 4;
        let mut fft_per_block = 4 / VEC_LEN;
        let mut l = fft_len_log2 - 2;
        let mut swapped = false;
        while nb_blocks != 2 {
            nb_blocks >>= 1;
            let trig = self
                .get_trig(l, inverse, m_idx)
                .expect("NTT size within NTT_TRIG_K_MAX");
            // Block i reads `fft_per_block` vectors at `i * fft_per_block` of
            // each half and writes `2 * fft_per_block` vectors at twice that.
            let (in0, in1) = tab_in.split_at(stride_in);
            let blocks = in0
                .chunks_exact(fft_per_block)
                .zip(in1.chunks_exact(fft_per_block))
                .zip(tab_out.chunks_exact_mut(2 * fft_per_block))
                .zip(trig);
            for (((a0s, a1s), out), &t) in blocks {
                let c = _mm256_set1_pd(t);
                let (out0, out1) = out.split_at_mut(fft_per_block);
                for (((&a0, &a1), b0), b1) in a0s.iter().zip(a1s).zip(out0).zip(out1) {
                    *b0 = ntt_mod(_mm256_add_pd(a0, a1), mf, m2f);
                    *b1 = ntt_mul_mod(_mm256_sub_pd(a0, a1), c, mf, m_inv);
                }
            }
            fft_per_block <<= 1;
            l -= 1;
            core::mem::swap(&mut tab_in, &mut tab_out);
            swapped = !swapped;
        }

        // The output goes to `buf`: `tab_out` after an odd number of steps
        // in the loop, `tab_in` itself otherwise.
        let butterfly = |a0, a1| {
            (
                ntt_mod(_mm256_add_pd(a0, a1), mf, m2f),
                ntt_mod(_mm256_sub_pd(a0, a1), mf, m2f),
            )
        };
        if swapped {
            let (in0, in1) = tab_in.split_at(stride_in);
            let (out0, out1) = tab_out.split_at_mut(stride_in);
            for (((&a0, &a1), b0), b1) in in0.iter().zip(in1).zip(out0).zip(out1) {
                (*b0, *b1) = butterfly(a0, a1);
            }
        } else {
            let (tab0, tab1) = tab_in.split_at_mut(stride_in);
            for (a0, a1) in tab0.iter_mut().zip(tab1) {
                (*a0, *a1) = butterfly(*a0, *a1);
            }
        }
    }

    pub(super) fn ntt_vec_mul(
        &self,
        tab1: &mut [NTTLimb],
        tab2: &[NTTLimb],
        fft_len_log2: usize,
        k_tot: usize,
        m_idx: usize,
    ) {
        // SAFETY: AVX2 and FMA are enabled for the whole build.
        unsafe { self.ntt_vec_mul_avx2(tab1, tab2, fft_len_log2, k_tot, m_idx) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn ntt_vec_mul_avx2(
        &self,
        tab1: &mut [NTTLimb],
        tab2: &[NTTLimb],
        fft_len_log2: usize,
        k_tot: usize,
        m_idx: usize,
    ) {
        let m = NTT_MODS[m_idx];
        let c_inv = self.ntt_len_inv[m_idx][k_tot][0];
        let m_inv = _mm256_set1_pd(1.0 / m as f64);
        let mf = _mm256_set1_pd(m as f64);
        let c = _mm256_set1_pd(int_to_ntt_limb(c_inv, m));
        let n = 1_usize << fft_len_log2;
        for (a, &b) in vecs_mut(&mut tab1[..n]).iter_mut().zip(vecs(&tab2[..n])) {
            let r = ntt_mul_mod(*a, b, mf, m_inv);
            *a = ntt_mul_mod(r, c, mf, m_inv);
        }
    }
}

pub(super) fn mul_trig(buf: &mut [NTTLimb], n: usize, c1: u64, m: u64, m_inv1: u64) {
    // SAFETY: AVX2 and FMA are enabled for the whole build.
    unsafe { mul_trig_avx2(buf, n, c1, m, m_inv1) }
}

#[target_feature(enable = "avx2,fma")]
fn mul_trig_avx2(buf: &mut [NTTLimb], n: usize, c1: u64, m: u64, m_inv1: u64) {
    assert!(n >= 2);

    let mf = _mm256_set1_pd(m as f64);
    let m_inv = _mm256_set1_pd(1.0 / m as f64);

    let c2 = mul_mod_fast(c1, c1, m, m_inv1);
    let c3 = mul_mod_fast(c2, c1, m, m_inv1);
    let c4 = mul_mod_fast(c2, c2, m, m_inv1);
    let mut c = _mm256_setr_pd(
        1.0,
        int_to_ntt_limb(c1, m),
        int_to_ntt_limb(c2, m),
        int_to_ntt_limb(c3, m),
    );
    let c_mul = _mm256_set1_pd(int_to_ntt_limb(c4, m));
    for a0 in vecs_mut(&mut buf[..n]) {
        *a0 = ntt_mul_mod(*a0, c, mf, m_inv);
        c = ntt_mul_mod(c, c_mul, mf, m_inv);
    }
}

pub(super) fn ntt_to_limb(
    s: &BFNTTState,
    tabr: &mut [u64],
    r_len: usize,
    buf: &[NTTLimb],
    fft_len_log2: usize,
    dpl: i32,
    nb_mods: usize,
) {
    // SAFETY: AVX2 and FMA are enabled for the whole build.
    unsafe { ntt_to_limb_avx2(s, tabr, r_len, buf, fft_len_log2, dpl, nb_mods) }
}

#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "avx2,fma")]
fn ntt_to_limb_avx2(
    s: &BFNTTState,
    tabr: &mut [u64],
    r_len: usize,
    buf: &[NTTLimb],
    fft_len_log2: usize,
    dpl: i32,
    nb_mods: usize,
) {
    let mods = &NTT_MODS[NB_MODS - nb_mods..];
    let cr_off = NB_MODS * (NB_MODS - 1) / 2 - nb_mods * (nb_mods - 1) / 2;
    let mods_cr_vec = &s.arch.ntt_mods_cr_vec[cr_off..];
    let mf = &s.arch.ntt_mods_vec[NB_MODS - nb_mods..];
    let m_inv = &s.arch.ntt_mods_inv_vec[NB_MODS - nb_mods..];

    let shift = dpl & (LIMB_BITS as i32 - 1);
    let base_mask1: u64 = if shift == 0 {
        u64::MAX
    } else {
        (1_u64 << shift) - 1
    };
    let n_limb1 = ((dpl as u32 - 1) / LIMB_BITS) as usize;
    let mut carry = [0_u64; NB_MODS];
    let mut u = [0_u64; NB_MODS];
    tabr[..r_len].fill(0);
    let fft_len = 1_usize << fft_len_log2;
    let len = (fft_len as i64).min((r_len as i64 * LIMB_BITS as i64 + dpl as i64 - 1) / dpl as i64)
        as usize;
    let len = (len + VEC_LEN - 1) & !(VEC_LEN - 1);
    let buf = vecs(&buf[..fft_len * nb_mods]);
    let mut i = 0;
    while i < len {
        let mut y = [_mm256_setzero_pd(); NB_MODS];
        for j in 0..nb_mods {
            y[j] = buf[(i + fft_len * j) / VEC_LEN];
        }

        // Chinese remainder to get mixed radix representation.
        let mut l = 0;
        for j in 0..nb_mods - 1 {
            y[j] = ntt_mod1(y[j], mf[j]);
            for k in j + 1..nb_mods {
                y[k] = ntt_mul_mod(_mm256_sub_pd(y[k], y[j]), mods_cr_vec[l], mf[k], m_inv[k]);
                l += 1;
            }
        }
        y[nb_mods - 1] = ntt_mod1(y[nb_mods - 1], mf[nb_mods - 1]);
        let y = y.map(lanes);

        for p in 0..VEC_LEN {
            // Back to normal representation.
            u[0] = y[nb_mods - 1][p] as i64 as u64;
            let mut lc = 1_usize;
            for j in (1..nb_mods - 1).rev() {
                let mut r = y[j][p] as i64 as u64;
                for item in u.iter_mut().take(lc) {
                    let t = *item as u128 * mods[j] as u128 + r as u128;
                    r = (t >> LIMB_BITS) as u64;
                    *item = t as u64;
                }
                u[lc] = r;
                lc += 1;
            }

            // The last step adds the carry.
            let mut r = y[0][p] as i64 as u64;
            for k in 0..lc {
                let t = u[k] as u128 * mods[0] as u128 + r as u128 + carry[k] as u128;
                r = (t >> LIMB_BITS) as u64;
                u[k] = t as u64;
            }
            u[lc] = r.wrapping_add(carry[lc]);

            // Write the digits.
            let pos = i as i64 * dpl as i64;
            for (j, &item) in u.iter().enumerate().take(n_limb1) {
                put_bits(tabr, r_len, pos + j as i64 * LIMB_BITS as i64, item);
            }
            put_bits(
                tabr,
                r_len,
                pos + n_limb1 as i64 * LIMB_BITS as i64,
                u[n_limb1] & base_mask1,
            );
            // Shift by dpl digits and set the carry.
            if shift == 0 {
                for j in n_limb1 + 1..nb_mods {
                    carry[j - (n_limb1 + 1)] = u[j];
                }
            } else {
                for j in n_limb1..nb_mods - 1 {
                    carry[j - n_limb1] =
                        (u[j] >> shift as u32) | (u[j + 1] << (LIMB_BITS - shift as u32));
                }
                carry[nb_mods - 1 - n_limb1] = u[nb_mods - 1] >> shift as u32;
            }
            i += 1;
        }
    }
}
