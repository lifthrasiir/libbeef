use alloc::vec;
use alloc::vec::Vec;

use super::mp::mp_mul_karatsuba;
use super::{ceil_log2, get_bits};

const LIMB_BITS: u32 = 64;
const LIMB_LOG2_BITS: u32 = 6;

/// Whether a product of `na` by `nb` limbs, `na >= nb`, uses the NTT rather
/// than Karatsuba.
///
/// libbf uses the NTT from 100 limbs of the shorter operand, but it has no
/// Karatsuba. Karatsuba is faster for balanced operands up to about 320
/// limbs; the more unbalanced they are, the sooner the NTT wins, as its cost
/// depends on `na + nb` only. Below 192 limbs, Karatsuba wins at any ratio
/// since both costs are then linear in `na`. Measured on Apple M4.
#[inline]
pub(crate) fn use_fft(na: usize, nb: usize) -> bool {
    debug_assert!(na >= nb);
    if nb < FFT_MUL_MIN_THRESHOLD {
        false
    } else if nb >= FFT_MUL_THRESHOLD {
        true
    } else {
        na * 16 >= nb * FFT_MUL_MIN_RATIO[(nb - FFT_MUL_MIN_THRESHOLD) / 32] as usize
    }
}

/// The shorter operand length below which the NTT is never used.
const FFT_MUL_MIN_THRESHOLD: usize = 192;
/// The shorter operand length from which the NTT is always used.
const FFT_MUL_THRESHOLD: usize = 320;
/// The minimum `na / nb` for the NTT, in sixteenths, by 32 limbs of `nb`
/// from [`FFT_MUL_MIN_THRESHOLD`].
const FFT_MUL_MIN_RATIO: [u8; (FFT_MUL_THRESHOLD - FFT_MUL_MIN_THRESHOLD) / 32] = [40, 28, 22, 18];

// libbf has two configurations of the NTT, chosen at compile time: a scalar
// one, and one for `__AVX2__` (which needs FMA as well) with 50/51-bit moduli
// and `f64` NTT limbs. `bf_get_fft_size` follows the parameters of the one in
// use, as in libbf.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
use avx2::*;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
)))]
mod scalar;
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
)))]
use scalar::*;

struct BFNTTState {
    ntt_mods_div: [u64; NB_MODS],
    ntt_proot_pow: [[[u64; NTT_PROOT_2EXP + 1]; 2]; NB_MODS],
    ntt_proot_pow_inv: [[[u64; NTT_PROOT_2EXP + 1]; 2]; NB_MODS],
    ntt_trig: Vec<Vec<Vec<Option<NttBuf>>>>,
    /// 1/2^n mod m
    ntt_len_inv: [[[u64; 2]; NTT_PROOT_2EXP + 1]; NB_MODS],
    /// The fields that depend on the configuration.
    arch: ArchState,
}

#[inline(always)]
fn mod_fast(r: u128, m: u64, m_inv: u64) -> u64 {
    let a1 = (r >> NTT_MOD_LOG2_MIN) as u64;
    let q = ((a1 as u128).wrapping_mul(m_inv as u128) >> LIMB_BITS) as u64;
    let mut r = r
        .wrapping_sub((q as u128).wrapping_mul(m as u128))
        .wrapping_sub(m as u128 * 2);
    let r1 = (r >> LIMB_BITS) as u64;
    let t0 = (r1 as i64 >> 1) as u64;
    r = r.wrapping_add((m as u128) & (t0 as u128));
    let r0 = r as u64;
    let r1 = (r >> LIMB_BITS) as u64;
    r0.wrapping_add(m & r1)
}

#[inline(always)]
fn mul_mod_fast(a: u64, b: u64, m: u64, m_inv: u64) -> u64 {
    mod_fast(a as u128 * b as u128, m, m_inv)
}

#[inline(always)]
fn init_mul_mod_fast(m: u64) -> u64 {
    let t: u128 = 1_u128 << (LIMB_BITS + NTT_MOD_LOG2_MIN);
    (t / m as u128) as u64
}

#[inline(always)]
fn mul_mod_fast2(a: u64, b: u64, m: u64, b_inv: u64) -> u64 {
    let q = ((a as u128).wrapping_mul(b_inv as u128) >> LIMB_BITS) as u64;
    let mut r = a.wrapping_mul(b).wrapping_sub(q.wrapping_mul(m));
    if r >= m {
        r -= m;
    }
    r
}

#[inline(always)]
fn init_mul_mod_fast2(b: u64, m: u64) -> u64 {
    ((b as u128) << LIMB_BITS).wrapping_div(m as u128) as u64
}

fn put_bits(tab: &mut [u64], len: usize, pos: i64, val: u64) {
    let i = (pos >> LIMB_LOG2_BITS) as usize;
    let p = (pos & (LIMB_BITS as i64 - 1)) as u32;
    if i < len {
        tab[i] |= val << p;
    }
    if p != 0 {
        let i1 = i + 1;
        if i1 < len {
            tab[i1] |= val >> (LIMB_BITS - p);
        }
    }
}

impl BFNTTState {
    #[allow(clippy::needless_range_loop)]
    fn new() -> Self {
        let mut s = BFNTTState {
            ntt_mods_div: [0; NB_MODS],
            ntt_proot_pow: [[[0; NTT_PROOT_2EXP + 1]; 2]; NB_MODS],
            ntt_proot_pow_inv: [[[0; NTT_PROOT_2EXP + 1]; 2]; NB_MODS],
            ntt_trig: (0..NB_MODS)
                .map(|_| {
                    (0..2)
                        .map(|_| (0..NTT_TRIG_K_MAX + 1).map(|_| None).collect())
                        .collect()
                })
                .collect(),
            ntt_len_inv: [[[0; 2]; NTT_PROOT_2EXP + 1]; NB_MODS],
            arch: ArchState::new(),
        };

        for j in 0..NB_MODS {
            let m = NTT_MODS[j];
            let m_inv = init_mul_mod_fast(m);
            s.ntt_mods_div[j] = m_inv;
            let c_inv2 = m.div_ceil(2);
            let mut c_inv = 1_u64;
            for i in 0..=NTT_PROOT_2EXP {
                s.ntt_len_inv[j][i][0] = c_inv;
                s.ntt_len_inv[j][i][1] = init_mul_mod_fast2(c_inv, m);
                c_inv = mul_mod_fast(c_inv, c_inv2, m, m_inv);
            }
            for inverse in 0..2 {
                let mut c = NTT_PROOT[inverse][j];
                for i in 0..NTT_PROOT_2EXP {
                    s.ntt_proot_pow[j][inverse][NTT_PROOT_2EXP - i] = c;
                    s.ntt_proot_pow_inv[j][inverse][NTT_PROOT_2EXP - i] = init_mul_mod_fast2(c, m);
                    c = mul_mod_fast(c, c, m, m_inv);
                }
            }
        }
        s
    }

    #[allow(clippy::needless_range_loop)]
    fn get_trig(&mut self, k: usize, inverse: usize, m_idx: usize) -> Option<&[NTTLimb]> {
        if k > NTT_TRIG_K_MAX {
            return None;
        }
        if self.ntt_trig[m_idx][inverse][k].is_some() {
            return self.ntt_trig[m_idx][inverse][k].as_deref();
        }
        let n2 = 1_usize << (k - 1);
        let m = NTT_MODS[m_idx];
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ))]
        let mut tab = ntt_malloc(n2);
        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        )))]
        let mut tab = ntt_malloc(n2 * 2);
        let mut c = 1_u64;
        let c_mul = self.ntt_proot_pow[m_idx][inverse][k];
        let c_mul_inv = self.ntt_proot_pow_inv[m_idx][inverse][k];
        for i in 0..n2 {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                tab[i] = int_to_ntt_limb2(c, m);
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                tab[2 * i] = int_to_ntt_limb(c, m);
                tab[2 * i + 1] = init_mul_mod_fast2(c, m);
            }
            c = mul_mod_fast2(c, c_mul, m, c_mul_inv);
        }
        self.ntt_trig[m_idx][inverse][k] = Some(tab);
        self.ntt_trig[m_idx][inverse][k].as_deref()
    }
}

const STRIP_LEN: usize = 16;

#[allow(clippy::too_many_arguments)]
fn ntt_fft_partial(
    s: &mut BFNTTState,
    buf1: &mut [NTTLimb],
    k1: usize,
    k2: usize,
    n1: usize,
    n2: usize,
    inverse: usize,
    m_idx: usize,
) {
    let mut buf3 = ntt_malloc(n1);
    if k2 == 0 {
        s.ntt_fft(buf1, &mut buf3, k1, inverse, m_idx);
        return;
    }
    let strip_len = STRIP_LEN;
    let mut buf2 = ntt_malloc(n1 * strip_len);
    let m = NTT_MODS[m_idx];
    let m_inv = s.ntt_mods_div[m_idx];
    let c0 = s.ntt_proot_pow[m_idx][inverse][k1 + k2];
    let mut c_mul = 1_u64;
    assert!(n2.is_multiple_of(strip_len));
    for j in (0..n2).step_by(strip_len) {
        for i in 0..n1 {
            for l in 0..strip_len {
                buf2[i + l * n1] = buf1[i * n2 + (j + l)];
            }
        }
        for l in 0..strip_len {
            let strip = &mut buf2[l * n1..(l + 1) * n1];
            if inverse != 0 {
                mul_trig(strip, n1, c_mul, m, m_inv);
            }
            s.ntt_fft(strip, &mut buf3, k1, inverse, m_idx);
            if inverse == 0 {
                mul_trig(strip, n1, c_mul, m, m_inv);
            }
            c_mul = mul_mod_fast(c_mul, c0, m, m_inv);
        }
        for i in 0..n1 {
            for l in 0..strip_len {
                buf1[i * n2 + (j + l)] = buf2[i + l * n1];
            }
        }
    }
}

/// `buf1` = `buf1` * `buf2` (cyclic convolution); `buf2` is clobbered.
fn ntt_conv(
    s: &mut BFNTTState,
    buf1: &mut [NTTLimb],
    buf2: &mut [NTTLimb],
    k: usize,
    k_tot: usize,
    m_idx: usize,
) {
    let k1 = if k <= NTT_TRIG_K_MAX {
        k
    } else {
        // Recursive split of the FFT.
        (k / 2).min(NTT_TRIG_K_MAX)
    };
    let k2 = k - k1;
    let n1 = 1_usize << k1;
    let n2 = 1_usize << k2;

    ntt_fft_partial(s, buf1, k1, k2, n1, n2, 0, m_idx);
    ntt_fft_partial(s, buf2, k1, k2, n1, n2, 0, m_idx);
    if k2 == 0 {
        s.ntt_vec_mul(buf1, buf2, k, k_tot, m_idx);
    } else {
        for i in 0..n1 {
            let r = i * n2..(i + 1) * n2;
            ntt_conv(s, &mut buf1[r.clone()], &mut buf2[r], k2, k_tot, m_idx);
        }
    }
    ntt_fft_partial(s, buf1, k1, k2, n1, n2, 1, m_idx);
}

#[allow(clippy::too_many_arguments)]
fn limb_to_ntt(
    s: &BFNTTState,
    tabr: &mut [NTTLimb],
    fft_len: usize,
    taba: &[u64],
    a_len: usize,
    dpl: i32,
    first_m_idx: usize,
    nb_mods: usize,
) {
    let shift = dpl & (LIMB_BITS as i32 - 1);
    let base_mask1: u64 = if shift == 0 {
        u64::MAX
    } else {
        (1_u64 << shift) - 1
    };
    let n = (fft_len as i64).min((a_len as i64 * LIMB_BITS as i64 + dpl as i64 - 1) / dpl as i64);
    // libbf clears the whole buffer first; only the part that is not written
    // below needs it.
    for j in 0..nb_mods {
        tabr[j * fft_len + n as usize..(j + 1) * fft_len].fill(NTTLimb::default());
    }
    for i in 0..n as usize {
        let a0 = get_bits(taba, i as i64 * dpl as i64);
        let (a, a0_low) = if dpl <= LIMB_BITS as i32 {
            ((a0 & base_mask1) as u128, 0_u64)
        } else {
            let a1 = get_bits(taba, i as i64 * dpl as i64 + LIMB_BITS as i64);
            if dpl <= (LIMB_BITS as i32 + NTT_MOD_LOG2_MIN as i32) {
                (a0 as u128 | ((a1 & base_mask1) as u128) << LIMB_BITS, 0_u64)
            } else {
                let (a1v, a2) = if dpl > 2 * LIMB_BITS as i32 {
                    (
                        a1,
                        get_bits(taba, i as i64 * dpl as i64 + LIMB_BITS as i64 * 2) & base_mask1,
                    )
                } else {
                    (a1 & base_mask1, 0_u64)
                };
                let sa = LIMB_BITS - NTT_MOD_LOG2_MAX + NTT_MOD_LOG2_MIN;
                let av = (a0 >> sa) as u128
                    | ((a1v as u128) << (NTT_MOD_LOG2_MAX - NTT_MOD_LOG2_MIN))
                    | ((a2 as u128) << (LIMB_BITS + NTT_MOD_LOG2_MAX - NTT_MOD_LOG2_MIN));
                (av, a0 & ((1_u64 << sa) - 1))
            }
        };
        for j in 0..nb_mods {
            let m = NTT_MODS[first_m_idx + j];
            let m_inv = s.ntt_mods_div[first_m_idx + j];
            let mut r = mod_fast(a, m, m_inv);
            if dpl > (LIMB_BITS as i32 + NTT_MOD_LOG2_MIN as i32) {
                let sa = LIMB_BITS - NTT_MOD_LOG2_MAX + NTT_MOD_LOG2_MIN;
                let b = ((r as u128) << sa) | a0_low as u128;
                r = mod_fast(b, m, m_inv);
            }
            tabr[i + j * fft_len] = int_to_ntt_limb(r, m);
        }
    }
}

pub(crate) fn bf_get_fft_size(len: u64) -> (i32, i32, i32) {
    let mut min_cost = u64::MAX;
    let mut dpl_found = 0_i32;
    let mut nb_mods_found = 4_i32;
    let mut fft_len_log2_found = 0_i32;
    for nb_mods in 3..=NB_MODS as i32 {
        let int_bits = NTT_INT_BITS[(NB_MODS as i32 - nb_mods) as usize];
        let mut dpl = ((int_bits - 4) / 2)
            .min(2 * LIMB_BITS as i32 + 2 * NTT_MOD_LOG2_MIN as i32 - NTT_MOD_LOG2_MAX as i32);
        loop {
            let fft_len_log2 = ceil_log2((len * LIMB_BITS as u64).div_ceil(dpl as u64)) as i32;
            if fft_len_log2 > NTT_PROOT_2EXP as i32 {
                break;
            }
            let n_bits = fft_len_log2 + 2 * dpl;
            if n_bits <= int_bits {
                let cost = ((fft_len_log2 as u64 + 1) << fft_len_log2 as u64) * nb_mods as u64;
                if cost < min_cost {
                    min_cost = cost;
                    dpl_found = dpl;
                    nb_mods_found = nb_mods;
                    fft_len_log2_found = fft_len_log2;
                }
                break;
            }
            dpl -= 1;
            if dpl == 0 {
                break;
            }
        }
    }
    assert!(dpl_found != 0, "multiplication too large for the NTT");
    // Limit dpl if possible to reduce the fixed cost of the limb/NTT conversion.
    if dpl_found > (LIMB_BITS as i32 + NTT_MOD_LOG2_MIN as i32)
        && (((LIMB_BITS as i32 + NTT_MOD_LOG2_MIN as i32) as u64) << fft_len_log2_found as u64)
            >= len * LIMB_BITS as u64
    {
        dpl_found = LIMB_BITS as i32 + NTT_MOD_LOG2_MIN as i32;
    }
    (dpl_found, nb_mods_found, fft_len_log2_found)
}

/// The limbs of a multiplication operand.
pub(crate) enum MulOperand<'a> {
    Borrowed(&'a [u64]),
    /// The limbs from the given index on, of a value that the result replaces
    /// (libbf's `FFT_MUL_R_OVERLAP_A` and `FFT_MUL_R_OVERLAP_B`): its memory
    /// is freed as soon as it is no longer needed.
    Owned(Vec<u64>, usize),
}

impl MulOperand<'_> {
    fn tab(&self) -> &[u64] {
        match self {
            MulOperand::Borrowed(tab) => tab,
            MulOperand::Owned(limbs, start) => &limbs[*start..],
        }
    }
}

/// The product of `a` and `b` (`a` itself if `None`) in the NTT domain, as
/// computed by libbf's `fft_mul` before `ntt_to_limb`. Returns the buffer,
/// `dpl`, `nb_mods` and `fft_len_log2`. The memory of `b`'s transform is freed
/// when this returns, before the caller allocates the result.
fn fft_mul_ntt(
    s: &mut BFNTTState,
    a: MulOperand,
    b: Option<MulOperand>,
) -> (NttBuf, i32, usize, usize) {
    // As libbf, transform an owned operand first so that it is freed early.
    let (a, b) = match (a, b) {
        (a @ MulOperand::Borrowed(_), Some(b @ MulOperand::Owned(..))) => (b, Some(a)),
        (a, b) => (a, b),
    };
    let a_tab = a.tab();
    let b_len = b.as_ref().map_or(a_tab.len(), |b| b.tab().len());
    let len = a_tab.len() + b_len;
    let (dpl, nb_mods, fft_len_log2) = bf_get_fft_size(len as u64);
    let fft_len_log2 = fft_len_log2 as usize;
    let fft_len = 1_usize << fft_len_log2;
    let nb_mods = nb_mods as usize;
    let mut buf1 = ntt_malloc(fft_len * nb_mods);
    limb_to_ntt(
        s,
        &mut buf1,
        fft_len,
        a_tab,
        a_tab.len(),
        dpl,
        NB_MODS - nb_mods,
        nb_mods,
    );
    // `a` is no longer needed, unless it is `b` as well.
    let mut b = Some(b.unwrap_or(a));
    let reduced_mem = fft_len_log2 >= 14;
    let mut buf2 = if reduced_mem {
        ntt_malloc(fft_len)
    } else {
        let mut buf2 = ntt_malloc(fft_len * nb_mods);
        let b_tab = b.take().unwrap();
        let b_tab = b_tab.tab();
        limb_to_ntt(
            s,
            &mut buf2,
            fft_len,
            b_tab,
            b_tab.len(),
            dpl,
            NB_MODS - nb_mods,
            nb_mods,
        );
        buf2
    };
    for j in 0..nb_mods {
        let ptr = if reduced_mem {
            let b_tab = b.as_ref().unwrap().tab();
            limb_to_ntt(
                s,
                &mut buf2,
                fft_len,
                b_tab,
                b_tab.len(),
                dpl,
                NB_MODS - nb_mods + j,
                1,
            );
            &mut buf2[..]
        } else {
            &mut buf2[fft_len * j..fft_len * (j + 1)]
        };
        let m_idx = j + NB_MODS - nb_mods;
        ntt_conv(
            s,
            &mut buf1[fft_len * j..fft_len * (j + 1)],
            ptr,
            fft_len_log2,
            fft_len_log2,
            m_idx,
        );
    }
    (buf1, dpl, nb_mods, fft_len_log2)
}

/// libbf's `fft_mul` with `FFT_MUL_R_NORESIZE`: writes the product into
/// `result`, which has exactly `a_tab.len() + b_tab.len()` limbs.
fn fft_mul(s: &mut BFNTTState, result: &mut [u64], a_tab: &[u64], b_tab: &[u64]) {
    let (buf1, dpl, nb_mods, fft_len_log2) = fft_mul_ntt(
        s,
        MulOperand::Borrowed(a_tab),
        Some(MulOperand::Borrowed(b_tab)),
    );
    ntt_to_limb(s, result, result.len(), &buf1, fft_len_log2, dpl, nb_mods);
}

super::cache::cache_slot!(NTT_STATE: BFNTTState);

fn with_ntt_state<F, R>(f: F) -> R
where
    F: FnOnce(&mut BFNTTState) -> R,
{
    super::cache::with(&NTT_STATE, BFNTTState::new, f)
}

/// Drops the NTT tables (`fft_clear_cache` in libbf).
pub(crate) fn fft_clear_cache() {
    super::cache::clear(&NTT_STATE);
}

/// libbf's `mp_mul`: `result` = `op1` * `op2`, where `result` has exactly
/// `op1.len() + op2.len()` limbs.
pub(crate) fn mp_mul(result: &mut [u64], op1: &[u64], op2: &[u64]) {
    assert_eq!(result.len(), op1.len() + op2.len());
    let (a, b) = if op1.len() >= op2.len() {
        (op1, op2)
    } else {
        (op2, op1)
    };
    if use_fft(a.len(), b.len()) {
        with_ntt_state(|s| fft_mul(s, result, a, b));
    } else {
        mp_mul_karatsuba(result, a, b);
    }
}

/// The product of `bf_mul`: `out` = `a` * `b` (`a` itself if `None`) with
/// `a.len() >= b.len()`, resizing `out` to `a.len() + b.len()` limbs.
pub(crate) fn bf_mul_limbs(out: &mut Vec<u64>, a: MulOperand, b: Option<MulOperand>) {
    let a_len = a.tab().len();
    let b_len = b.as_ref().map_or(a_len, |b| b.tab().len());
    debug_assert!(a_len >= b_len && b_len > 0);
    let len = a_len + b_len;
    if use_fft(a_len, b_len) {
        // As `fft_mul` without flags: free the result first and allocate it
        // once the transforms are done.
        *out = Vec::new();
        with_ntt_state(|s| {
            let (buf1, dpl, nb_mods, fft_len_log2) = fft_mul_ntt(s, a, b);
            // A zeroed allocation, as `ntt_to_limb` clears it anyway.
            *out = vec![0; len];
            ntt_to_limb(s, out, len, &buf1, fft_len_log2, dpl, nb_mods);
        });
    } else {
        mul_basecase_into(out, a.tab(), b.as_ref().unwrap_or(&a).tab());
    }
}

/// [`bf_mul_limbs`] for borrowed operands.
#[inline]
pub(crate) fn bf_mul_limbs_ref(out: &mut Vec<u64>, a: &[u64], b: &[u64]) {
    if use_fft(a.len(), b.len()) {
        bf_mul_limbs(out, MulOperand::Borrowed(a), Some(MulOperand::Borrowed(b)));
    } else {
        mul_basecase_into(out, a, b);
    }
}

/// The product of `bf_mul` below the NTT: `out` = `a` * `b` with
/// `a.len() >= b.len()`, resizing `out` to `a.len() + b.len()` limbs.
pub(crate) fn mul_basecase_into(out: &mut Vec<u64>, a: &[u64], b: &[u64]) {
    debug_assert!(a.len() >= b.len() && !b.is_empty());
    out.clear();
    out.resize(a.len() + b.len(), 0);
    mp_mul_karatsuba(out, a, b);
}
