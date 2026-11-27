//! The scalar configuration of libbf's NTT (without `__AVX2__`): 61/62-bit
//! moduli and integer NTT limbs.

use alloc::vec;
use alloc::vec::Vec;

use super::{init_mul_mod_fast2, mul_mod_fast, mul_mod_fast2, put_bits, BFNTTState, LIMB_BITS};

pub(super) type NTTLimb = u64;

pub(super) const NTT_MOD_LOG2_MIN: u32 = 61;
pub(super) const NTT_MOD_LOG2_MAX: u32 = 62;
pub(super) const NB_MODS: usize = 5;
pub(super) const NTT_PROOT_2EXP: usize = 51;
pub(super) static NTT_INT_BITS: [i32; NB_MODS] = [307, 246, 185, 123, 61];

pub(super) static NTT_MODS: [u64; NB_MODS] = [
    0x28d8000000000001,
    0x2a88000000000001,
    0x2ed8000000000001,
    0x3508000000000001,
    0x3aa8000000000001,
];

pub(super) static NTT_PROOT: [[u64; NB_MODS]; 2] = [
    [
        0x1b8ea61034a2bea7,
        0x21a9762de58206fb,
        0x02ca782f0756a8ea,
        0x278384537a3e50a1,
        0x106e13fee74ce0ab,
    ],
    [
        0x233513af133e13b8,
        0x1d13140d1c6f75f1,
        0x12cde57f97e3eeda,
        0x0d6149e23cbe654f,
        0x36cd204f522a1379,
    ],
];

static NTT_MODS_CR: [u64; NB_MODS * (NB_MODS - 1) / 2] = [
    0x08a9ed097b425eea,
    0x18a44aaaaaaaaab3,
    0x2493f57f57f57f5d,
    0x126b8d0649a7f8d4,
    0x09d80ed7303b5ccc,
    0x25b8bcf3cf3cf3d5,
    0x2ce6ce63398ce638,
    0x0e31fad40a57eb59,
    0x02a3529fd4a7f52f,
    0x3a5493e93e93e94a,
];

pub(super) const NTT_TRIG_K_MAX: usize = 19;

/// The fields of libbf's `BFNTTState` that only this configuration has.
pub(super) struct ArchState {
    ntt_mods_cr_inv: [u64; NB_MODS * (NB_MODS - 1) / 2],
}

impl ArchState {
    /// The part of `ntt_static_init` that initializes these fields.
    #[allow(clippy::needless_range_loop)]
    pub(super) fn new() -> Self {
        let mut s = ArchState {
            ntt_mods_cr_inv: [0; NB_MODS * (NB_MODS - 1) / 2],
        };
        let mut l = 0;
        for j in 0..NB_MODS - 1 {
            for k in j + 1..NB_MODS {
                s.ntt_mods_cr_inv[l] = init_mul_mod_fast2(NTT_MODS_CR[l], NTT_MODS[k]);
                l += 1;
            }
        }
        s
    }
}

#[inline(always)]
fn add_mod(a: u64, b: u64, m: u64) -> u64 {
    let r = a.wrapping_add(b);
    if r >= m {
        r - m
    } else {
        r
    }
}

#[inline(always)]
fn sub_mod(a: u64, b: u64, m: u64) -> u64 {
    let r = a.wrapping_sub(b);
    if r > a {
        r.wrapping_add(m)
    } else {
        r
    }
}

#[inline(always)]
fn mul_mod_fast3(a: u64, b: u64, m: u64, b_inv: u64) -> u64 {
    let q = ((a as u128).wrapping_mul(b_inv as u128) >> LIMB_BITS) as u64;
    a.wrapping_mul(b).wrapping_sub(q.wrapping_mul(m))
}

/// The NTT buffers (`ntt_malloc` in libbf), zeroed.
pub(super) type NttBuf = Vec<NTTLimb>;

pub(super) fn ntt_malloc(len: usize) -> NttBuf {
    vec![0; len]
}

#[inline(always)]
fn ntt_limb_to_int(a: NTTLimb, m: u64) -> u64 {
    if a >= m {
        a - m
    } else {
        a
    }
}

#[inline(always)]
pub(super) fn int_to_ntt_limb(a: u64, _m: u64) -> NTTLimb {
    a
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
        let m = NTT_MODS[m_idx];
        let m2 = 2 * m;
        let n = 1_usize << fft_len_log2;
        let stride_in = n / 2;
        let mut nb_blocks = n;
        let mut fft_per_block = 1_usize;
        let mut l = fft_len_log2;
        let mut tab_in = &mut buf[..n];
        let mut tab_out = &mut tmp_buf[..n];
        let mut swapped = false;
        while nb_blocks != 2 {
            nb_blocks >>= 1;
            let trig = self
                .get_trig(l, inverse, m_idx)
                .expect("NTT size within NTT_TRIG_K_MAX");
            // Block i reads `fft_per_block` values at `i * fft_per_block` of
            // each half and writes `2 * fft_per_block` values at twice that.
            let (in0, in1) = tab_in.split_at(stride_in);
            let blocks = in0
                .chunks_exact(fft_per_block)
                .zip(in1.chunks_exact(fft_per_block))
                .zip(tab_out.chunks_exact_mut(2 * fft_per_block))
                .zip(trig.as_chunks::<2>().0);
            for (((a0s, a1s), out), &[c, c_inv]) in blocks {
                let (out0, out1) = out.split_at_mut(fft_per_block);
                for (((&a0, &a1), b0), b1) in a0s.iter().zip(a1s).zip(out0).zip(out1) {
                    *b0 = add_mod(a0, a1, m2);
                    *b1 = mul_mod_fast3(a0.wrapping_sub(a1).wrapping_add(m2), c, m, c_inv);
                }
            }
            fft_per_block <<= 1;
            l -= 1;
            core::mem::swap(&mut tab_in, &mut tab_out);
            swapped = !swapped;
        }
        // No twiddle in the last step, whose output goes to `buf`: `tab_out`
        // after an odd number of steps, `tab_in` itself otherwise.
        for k in 0..stride_in {
            let (a0, a1) = (tab_in[k], tab_in[k + stride_in]);
            let out = if swapped { &mut *tab_out } else { &mut *tab_in };
            out[k] = add_mod(a0, a1, m2);
            out[k + stride_in] = sub_mod(a0, a1, m2);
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
        let m = NTT_MODS[m_idx];
        let m_inv = self.ntt_mods_div[m_idx];
        let norm = self.ntt_len_inv[m_idx][k_tot][0];
        let norm_inv = self.ntt_len_inv[m_idx][k_tot][1];
        let n = 1_usize << fft_len_log2;
        for i in 0..n {
            let mut a = tab1[i];
            if a >= m {
                a -= m;
            }
            a = mul_mod_fast(a, tab2[i], m, m_inv);
            a = mul_mod_fast3(a, norm, m, norm_inv);
            tab1[i] = a;
        }
    }
}

pub(super) fn mul_trig(buf: &mut [NTTLimb], n: usize, c_mul: u64, m: u64, m_inv: u64) {
    let mut c0 = 1_u64;
    let c_mul_inv = init_mul_mod_fast2(c_mul, m);
    for item in buf.iter_mut().take(n) {
        *item = mul_mod_fast(*item, c0, m, m_inv);
        c0 = mul_mod_fast2(c0, c_mul, m, c_mul_inv);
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
    let mo = NB_MODS - nb_mods;
    let mods = &NTT_MODS[mo..];
    let cr_off = NB_MODS * (NB_MODS - 1) / 2 - nb_mods * (nb_mods - 1) / 2;
    let mods_cr = &NTT_MODS_CR[cr_off..];
    let mods_cr_inv = &s.arch.ntt_mods_cr_inv[cr_off..];
    let shift = dpl & (LIMB_BITS as i32 - 1);
    let base_mask1: u64 = if shift == 0 {
        u64::MAX
    } else {
        (1_u64 << shift) - 1
    };
    let n_limb1 = ((dpl as u32 - 1) / LIMB_BITS) as usize;
    let mut carry = [0_u64; NB_MODS];
    let mut u = [0_u64; NB_MODS];
    for v in tabr[..r_len].iter_mut() {
        *v = 0;
    }
    let fft_len = 1_usize << fft_len_log2;
    let len = (fft_len as i64).min((r_len as i64 * LIMB_BITS as i64 + dpl as i64 - 1) / dpl as i64)
        as usize;

    for i in 0..len {
        let mut y = [0_u64; NB_MODS];
        for j in 0..nb_mods {
            y[j] = ntt_limb_to_int(buf[i + fft_len * j], mods[j]);
        }
        let mut l = 0_usize;
        for j in 0..nb_mods - 1 {
            for k in j + 1..nb_mods {
                let m = mods[k];
                y[k] = mul_mod_fast2(
                    y[k].wrapping_sub(y[j]).wrapping_add(m),
                    mods_cr[l],
                    m,
                    mods_cr_inv[l],
                );
                l += 1;
            }
        }
        u[0] = y[nb_mods - 1];
        let mut lc = 1_usize;
        for j in (1..nb_mods - 1).rev() {
            let mut r = y[j];
            for item in u.iter_mut().take(lc) {
                let t = *item as u128 * mods[j] as u128 + r as u128;
                r = (t >> LIMB_BITS) as u64;
                *item = t as u64;
            }
            u[lc] = r;
            lc += 1;
        }
        let mut r = y[0];
        for k in 0..lc {
            let t = u[k] as u128 * mods[0] as u128 + r as u128 + carry[k] as u128;
            r = (t >> LIMB_BITS) as u64;
            u[k] = t as u64;
        }
        u[lc] = r.wrapping_add(carry[lc]);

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
    }
}
