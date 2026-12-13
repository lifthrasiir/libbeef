//! Multi-precision kernels on base-10^19 limbs: libbf's `mp_*_dec` functions.
//!
//! As in libbf, in-place operations take the destination as their first
//! argument; the C versions that allow `res == op1` are only ported in that
//! form when libbf never calls them out of place.

use alloc::vec::Vec;

use crate::float::mp::{mp_sqrtrem2, udiv1norm, udiv1norm_init};

/// libbf's `LIMB_DIGITS`: the number of decimal digits per limb.
pub(crate) const LIMB_DIGITS: usize = 19;

/// libbf's `BF_DEC_BASE`: `10^LIMB_DIGITS`.
pub(crate) const BF_DEC_BASE: u64 = 10_000_000_000_000_000_000;

/// libbf's `mp_pow_dec`: `10^i` for `0 <= i <= LIMB_DIGITS`.
pub(crate) const MP_POW_DEC: [u64; LIMB_DIGITS + 1] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
];

/// libbf's `divdq_base`: the quotient and remainder of `a1 * 2^64 + a0` by
/// `BF_DEC_BASE`, assuming `a1 < 2^63`.
#[inline(always)]
fn divdq_base(a1: u64, a0: u64) -> (u64, u64) {
    const B: u64 = BF_DEC_BASE;
    let t0 = (a1 << 1) | (a0 >> 63);
    let mut q = ((u128::from(t0) * 17_014_118_346_046_923_173_u128) >> 64) as u64;
    let mut a = ((u128::from(a1) << 64) | u128::from(a0))
        .wrapping_sub(u128::from(q) * u128::from(B))
        .wrapping_sub((1_u128 << 64) | u128::from(B.wrapping_mul(2)));
    let t0 = (((a >> 64) as i64) >> 1) as u64;
    q = q.wrapping_add(2).wrapping_add(t0);
    a = a.wrapping_add(u128::from(B & t0));
    let a1 = (a >> 64) as u64;
    q = q.wrapping_add(a1);
    let r = (a as u64).wrapping_add(B & a1);
    (q, r)
}

/// libbf's `FastDivData`: division by a constant by multiplication, from
/// "Division by Invariant Integers using Multiplication" by Granlund and
/// Montgomery.
struct FastDivData {
    m1: u64,
    shift1: u8,
    shift2: u8,
}

/// libbf's `mp_pow_div`: precomputed `fast_udiv_init(10^i)`.
const MP_POW_DIV: [FastDivData; LIMB_DIGITS + 1] = {
    const fn d(m1: u64, shift1: u8, shift2: u8) -> FastDivData {
        FastDivData { m1, shift1, shift2 }
    }
    [
        d(0x0000000000000001, 0, 0),
        d(0x999999999999999a, 1, 3),
        d(0x47ae147ae147ae15, 1, 6),
        d(0x0624dd2f1a9fbe77, 1, 9),
        d(0xa36e2eb1c432ca58, 1, 13),
        d(0x4f8b588e368f0847, 1, 16),
        d(0x0c6f7a0b5ed8d36c, 1, 19),
        d(0xad7f29abcaf48579, 1, 23),
        d(0x5798ee2308c39dfa, 1, 26),
        d(0x12e0be826d694b2f, 1, 29),
        d(0xb7cdfd9d7bdbab7e, 1, 33),
        d(0x5fd7fe17964955fe, 1, 36),
        d(0x19799812dea11198, 1, 39),
        d(0xc25c268497681c27, 1, 43),
        d(0x6849b86a12b9b01f, 1, 46),
        d(0x203af9ee756159b3, 1, 49),
        d(0xcd2b297d889bc2b7, 1, 53),
        d(0x70ef54646d496893, 1, 56),
        d(0x2725dd1d243aba0f, 1, 59),
        d(0xd83c94fb6d2ac34d, 1, 63),
    ]
};

#[inline(always)]
fn fast_udiv(a: u64, s: &FastDivData) -> u64 {
    let t1 = ((u128::from(s.m1) * u128::from(a)) >> 64) as u64;
    let t0 = (a - t1) >> s.shift1;
    (t1 + t0) >> s.shift2
}

/// libbf's `fast_shr_dec`: `a / 10^shift` for `0 <= shift <= LIMB_DIGITS`.
#[inline(always)]
pub(crate) fn fast_shr_dec(a: u64, shift: usize) -> u64 {
    fast_udiv(a, &MP_POW_DIV[shift])
}

/// libbf's `fast_shr_rem_dec`: the quotient and remainder of `a` by `10^shift`.
#[inline(always)]
pub(crate) fn fast_shr_rem_dec(a: u64, shift: usize) -> (u64, u64) {
    let q = fast_shr_dec(a, shift);
    (q, a - q * MP_POW_DEC[shift])
}

/// libbf's `mp_add_dec` with `res == op1`: `res += op2` over `op2.len()`
/// limbs, returning the carry.
pub(crate) fn mp_add_dec(res: &mut [u64], op2: &[u64], carry: u64) -> u64 {
    let base = BF_DEC_BASE;
    let res = &mut res[..op2.len()];
    let mut k = carry;
    for (r, &b) in res.iter_mut().zip(op2) {
        let v = *r;
        let mut a = v.wrapping_add(b).wrapping_add(k).wrapping_sub(base);
        k = u64::from(a <= v);
        if k == 0 {
            a = a.wrapping_add(base);
        }
        *r = a;
    }
    k
}

/// libbf's `mp_add_ui_dec`: `tab += b`, returning the carry.
pub(crate) fn mp_add_ui_dec(tab: &mut [u64], b: u64) -> u64 {
    let base = BF_DEC_BASE;
    let mut k = b;
    for t in tab.iter_mut() {
        let v = *t;
        let mut a = v.wrapping_add(k).wrapping_sub(base);
        k = u64::from(a <= v);
        if k == 0 {
            a = a.wrapping_add(base);
        }
        *t = a;
        if k == 0 {
            break;
        }
    }
    k
}

/// libbf's `mp_sub_dec` with `res == op1`: `res -= op2` over `op2.len()`
/// limbs, returning the borrow.
pub(crate) fn mp_sub_dec(res: &mut [u64], op2: &[u64], carry: u64) -> u64 {
    let base = BF_DEC_BASE;
    let res = &mut res[..op2.len()];
    let mut k = carry;
    for (r, &b) in res.iter_mut().zip(op2) {
        let v = *r;
        let mut a = v.wrapping_sub(b).wrapping_sub(k);
        k = u64::from(a > v);
        if k != 0 {
            a = a.wrapping_add(base);
        }
        *r = a;
    }
    k
}

/// libbf's `mp_sub_ui_dec`: `tab -= b`, returning the borrow.
pub(crate) fn mp_sub_ui_dec(tab: &mut [u64], b: u64) -> u64 {
    let base = BF_DEC_BASE;
    let mut k = b;
    for t in tab.iter_mut() {
        let v = *t;
        let mut a = v.wrapping_sub(k);
        k = u64::from(a > v);
        if k != 0 {
            a = a.wrapping_add(base);
        }
        *t = a;
        if k == 0 {
            break;
        }
    }
    k
}

/// libbf's `mp_mul1_dec`: `tabr = taba * b + l` with `0 <= b, l < base`,
/// returning the high carry.
pub(crate) fn mp_mul1_dec(tabr: &mut [u64], taba: &[u64], b: u64, mut l: u64) -> u64 {
    for (r, &a) in tabr[..taba.len()].iter_mut().zip(taba) {
        let t = u128::from(a) * u128::from(b) + u128::from(l);
        let (q, rem) = divdq_base((t >> 64) as u64, t as u64);
        l = q;
        *r = rem;
    }
    l
}

/// [`mp_mul1_dec`] with `tabr == taba`.
pub(crate) fn mp_mul1_dec_in_place(tab: &mut [u64], b: u64, mut l: u64) -> u64 {
    for r in tab.iter_mut() {
        let t = u128::from(*r) * u128::from(b) + u128::from(l);
        let (q, rem) = divdq_base((t >> 64) as u64, t as u64);
        l = q;
        *r = rem;
    }
    l
}

/// libbf's `mp_add_mul1_dec`: `tabr += taba * b` with `0 <= b < base`,
/// returning the value to add to the high limb.
pub(crate) fn mp_add_mul1_dec(tabr: &mut [u64], taba: &[u64], b: u64) -> u64 {
    let mut l = 0_u64;
    for (r, &a) in tabr[..taba.len()].iter_mut().zip(taba) {
        let t = u128::from(a) * u128::from(b) + u128::from(l) + u128::from(*r);
        let (q, rem) = divdq_base((t >> 64) as u64, t as u64);
        l = q;
        *r = rem;
    }
    l
}

/// libbf's `mp_sub_mul1_dec`: `tabr -= taba * b` with `0 <= b < base`,
/// returning the value to subtract from the high limb.
fn mp_sub_mul1_dec(tabr: &mut [u64], taba: &[u64], b: u64) -> u64 {
    let base = BF_DEC_BASE;
    let mut l = 0_u64;
    for (t, &a) in tabr[..taba.len()].iter_mut().zip(taba) {
        let p = u128::from(a) * u128::from(b) + u128::from(l);
        let (q, r) = divdq_base((p >> 64) as u64, p as u64);
        l = q;
        let v = *t;
        let mut a = v.wrapping_sub(r);
        let c = u64::from(a > v);
        if c != 0 {
            a = a.wrapping_add(base);
        }
        // Never bigger than base because r = 0 when l = base - 1.
        l += c;
        *t = a;
    }
    l
}

/// libbf's `mp_mul_basecase_dec`: `result = op1 * op2`, where `result` has
/// `op1.len() + op2.len()` limbs.
pub(crate) fn mp_mul_basecase_dec(result: &mut [u64], op1: &[u64], op2: &[u64]) {
    let n1 = op1.len();
    result[n1] = mp_mul1_dec(result, op1, op2[0], 0);
    for (i, &b) in op2.iter().enumerate().skip(1) {
        result[i + n1] = mp_add_mul1_dec(&mut result[i..], op1, b);
    }
}

/// libbf's `mp_div1_dec` with `tabr == taba`: `tab = (tab + r * base^n) / b`
/// with `0 < b < base` and `0 <= r < b`, returning the remainder.
pub(crate) fn mp_div1_dec(tab: &mut [u64], b: u64, mut r: u64) -> u64 {
    let base = BF_DEC_BASE;
    let na = tab.len();
    if b == 2 {
        // Only works because the base is even.
        let base_div2 = base >> 1;
        if r != 0 {
            r = base_div2;
        }
        for t in tab.iter_mut().rev() {
            let t0 = *t;
            *t = (t0 >> 1) + r;
            r = if t0 & 1 != 0 { base_div2 } else { 0 };
        }
        if r != 0 {
            r = 1;
        }
    } else if na >= crate::tunes::udiv1norm_threshold() {
        let shift = b.leading_zeros();
        if shift == 0 {
            // Normalized case: b >= 2^63.
            let b_inv = udiv1norm_init(b);
            for t in tab.iter_mut().rev() {
                let a = u128::from(r) * u128::from(base) + u128::from(*t);
                *t = udiv1norm(&mut r, (a >> 64) as u64, a as u64, b, b_inv);
            }
        } else {
            let b = b << shift;
            let b_inv = udiv1norm_init(b);
            for t in tab.iter_mut().rev() {
                let a = (u128::from(r) * u128::from(base) + u128::from(*t)) << shift;
                *t = udiv1norm(&mut r, (a >> 64) as u64, a as u64, b, b_inv);
                r >>= shift;
            }
        }
    } else {
        for t in tab.iter_mut().rev() {
            let a = u128::from(r) * u128::from(base) + u128::from(*t);
            *t = (a / u128::from(b)) as u64;
            r = (a % u128::from(b)) as u64;
        }
    }
    r
}

/// libbf's `mp_div_dec`: the quotient of `taba[..na]` by `tabb` in `tabq`
/// (`na - nb + 1` limbs) and the remainder in `taba[..nb]`, where `nb =
/// tabb.len()`. `taba` must have `na + 1` limbs if the top limb of `tabb` is
/// less than `base / 2`, which must be non-zero, and `na >= nb`.
pub(crate) fn mp_div_dec(tabq: &mut [u64], taba: &mut [u64], na: usize, tabb1: &[u64]) {
    let base = BF_DEC_BASE;
    let nb = tabb1.len();
    // As in libbf, a small normalized divisor lives on the stack.
    const DIV_STATIC_ALLOC_LEN: usize = 16;
    let mut tabb_static = [0_u64; DIV_STATIC_ALLOC_LEN];
    let mut tabb_heap = Vec::new();

    // Normalize tabb.
    let r = tabb1[nb - 1];
    assert!(r != 0);
    let mut i = (na - nb) as isize;
    let mult;
    let tabb: &[u64] = if r >= BF_DEC_BASE / 2 {
        mult = 1;
        let tabb = tabb1;
        let iu = i as usize;
        let mut q = 1;
        for j in (0..nb).rev() {
            if taba[iu + j] != tabb[j] {
                if taba[iu + j] < tabb[j] {
                    q = 0;
                }
                break;
            }
        }
        tabq[iu] = q;
        if q != 0 {
            mp_sub_dec(&mut taba[iu..], tabb, 0);
        }
        i -= 1;
        tabb
    } else {
        mult = base / (r + 1);
        let tabb_norm: &mut [u64] = if nb <= DIV_STATIC_ALLOC_LEN {
            &mut tabb_static[..nb]
        } else {
            tabb_heap.resize(nb, 0);
            &mut tabb_heap
        };
        mp_mul1_dec(tabb_norm, tabb1, mult, 0);
        taba[na] = mp_mul1_dec_in_place(&mut taba[..na], mult, 0);
        tabb_norm
    };

    while i >= 0 {
        let iu = i as usize;
        let mut q = if taba[iu + nb] >= tabb[nb - 1] {
            // libbf: "XXX: check if it is really possible". It is, with equal
            // top limbs (see `div_dec_with_equal_top_limbs`); the remainder
            // is below `tabb * base`, so its top limb is not larger.
            base - 1
        } else {
            let t = u128::from(taba[iu + nb]) * u128::from(base) + u128::from(taba[iu + nb - 1]);
            (t / u128::from(tabb[nb - 1])) as u64
        };

        let r = mp_sub_mul1_dec(&mut taba[iu..], tabb, q);

        let v = taba[iu + nb];
        let mut a = v.wrapping_sub(r);
        let c = a > v;
        if c {
            a = a.wrapping_add(base);
        }
        taba[iu + nb] = a;

        if c {
            // Negative result.
            loop {
                q -= 1;
                let c = mp_add_dec(&mut taba[iu..], tabb, 0);
                // Propagate the carry and test if the result is positive.
                if c != 0 {
                    taba[iu + nb] += 1;
                    if taba[iu + nb] == base {
                        break;
                    }
                }
            }
        }
        tabq[iu] = q;
        i -= 1;
    }

    // Remove the normalization.
    if mult != 1 {
        mp_div1_dec(&mut taba[..nb], mult, 0);
    }
}

/// libbf's `mp_shr_dec` with `tab_r == tab`: divides by `10^shift` with `1 <=
/// shift < LIMB_DIGITS`, shifting in `high` from the top, and returns the
/// shifted out remainder.
pub(crate) fn mp_shr_dec(tab: &mut [u64], shift: usize, high: u64) -> u64 {
    assert!((1..LIMB_DIGITS).contains(&shift));
    let mut l = high;
    for t in tab.iter_mut().rev() {
        let (q, r) = fast_shr_rem_dec(*t, shift);
        *t = q + l * MP_POW_DEC[LIMB_DIGITS - shift];
        l = r;
    }
    l
}

/// libbf's `mp_shl_dec` with `tab_r == tab`: multiplies by `10^shift` with
/// `1 <= shift < LIMB_DIGITS`, shifting in `low` from the bottom, and returns
/// the shifted out high digits.
pub(crate) fn mp_shl_dec(tab: &mut [u64], shift: usize, low: u64) -> u64 {
    assert!((1..LIMB_DIGITS).contains(&shift));
    let mut l = low;
    for t in tab.iter_mut() {
        let (q, r) = fast_shr_rem_dec(*t, LIMB_DIGITS - shift);
        *t = r * MP_POW_DEC[shift] + l;
        l = q;
    }
    l
}

/// libbf's `mp_sqrtrem2_dec`.
fn mp_sqrtrem2_dec(tabs: &mut [u64], taba: &mut [u64]) -> u64 {
    // Convert to binary and normalize.
    let a = u128::from(taba[1]) * u128::from(BF_DEC_BASE) + u128::from(taba[0]);
    let k = ((a >> 64) as u64).leading_zeros() & !1;
    let b = a << k;
    let mut taba1 = [b as u64, (b >> 64) as u64];
    let mut s = [0_u64];
    mp_sqrtrem2(&mut s, &mut taba1);
    let s = s[0] >> (k >> 1);
    // Convert the remainder back to decimal.
    let r = a - u128::from(s) * u128::from(s);
    let (r1, r0) = divdq_base((r >> 64) as u64, r as u64);
    taba[0] = r0;
    tabs[0] = s;
    r1
}

/// libbf's `mp_sqrtrem_rec_dec`. `tmp_buf` must have `n / 2 + 1` limbs.
fn mp_sqrtrem_rec_dec(tabs: &mut [u64], taba: &mut [u64], n: usize, tmp_buf: &mut [u64]) -> u64 {
    if n == 1 {
        return mp_sqrtrem2_dec(tabs, taba);
    }
    let l = n / 2;
    let h = n - l;
    let mut qh = mp_sqrtrem_rec_dec(&mut tabs[l..], &mut taba[2 * l..], h, tmp_buf);

    // The remainder is in taba + 2 * l. Its high bit is in qh.
    if qh != 0 {
        mp_sub_dec(&mut taba[2 * l..], &tabs[l..l + h], 0);
    }
    // Instead of dividing by 2*s, divide by s (which is normalized) and
    // update q and r.
    mp_div_dec(tmp_buf, &mut taba[l..], n, &tabs[l..l + h]);
    qh += tmp_buf[l];
    tabs[..l].copy_from_slice(&tmp_buf[..l]);
    let ql = mp_div1_dec(&mut tabs[..l], 2, qh & 1);
    qh >>= 1; // 0 or 1
    let mut rh = if ql != 0 {
        mp_add_dec(&mut taba[l..], &tabs[l..l + h], 0)
    } else {
        0
    };

    mp_add_ui_dec(&mut tabs[l..l + h], qh);

    // q = qh, tabs[l - 1 ... 0], r = taba[n - 1 ... l]. Subtract q^2. If qh
    // = 1 then q = B^l, so we can take shortcuts.
    let c = if qh != 0 {
        qh
    } else {
        let (lo, hi) = taba.split_at_mut(n);
        mp_mul_basecase_dec(&mut hi[..2 * l], &tabs[..l], &tabs[..l]);
        mp_sub_dec(lo, &hi[..2 * l], 0)
    };
    rh = rh.wrapping_sub(mp_sub_ui_dec(&mut taba[2 * l..n], c));
    if (rh as i64) < 0 {
        mp_sub_ui_dec(&mut tabs[..n], 1);
        rh = rh.wrapping_add(mp_add_mul1_dec(&mut taba[..n], &tabs[..n], 2));
        rh = rh.wrapping_add(mp_add_ui_dec(&mut taba[..n], 1));
    }
    rh
}

/// libbf's `mp_sqrtrem_dec`: `taba` has `2 * n` limbs with `n >= 1` and
/// `taba[2 * n - 1] >= B / 4`. Sets `tabs` (`n` limbs) to `s = floor(sqrt(a))`
/// and the lower `n + 1` limbs of `taba` to `r = a - s^2`.
pub(crate) fn mp_sqrtrem_dec(tabs: &mut [u64], taba: &mut [u64], n: usize) {
    // As in libbf, a small temporary buffer lives on the stack.
    let mut tmp_buf_static = [0_u64; 8];
    let mut tmp_buf_heap = Vec::new();
    let tmp_buf: &mut [u64] = if n / 2 < tmp_buf_static.len() {
        &mut tmp_buf_static[..n / 2 + 1]
    } else {
        tmp_buf_heap.resize(n / 2 + 1, 0);
        &mut tmp_buf_heap
    };
    taba[n] = mp_sqrtrem_rec_dec(tabs, taba, n, tmp_buf);
}

/// libbf's `clz_dec`: the number of leading zero digits, from 0 to
/// `LIMB_DIGITS`.
#[inline]
pub(crate) fn clz_dec(a: u64) -> usize {
    if a == 0 {
        LIMB_DIGITS
    } else {
        LIMB_DIGITS - 1 - a.ilog10() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divdq_base_matches_u128_division() {
        let mut x = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..100_000 {
            // The callers only pass values below base^2 (< 2^127).
            let base = u128::from(BF_DEC_BASE);
            let a = (u128::from(next()) * base + u128::from(next())) % (base * base);
            let (q, r) = divdq_base((a >> 64) as u64, a as u64);
            assert_eq!(u128::from(q), a / u128::from(BF_DEC_BASE));
            assert_eq!(u128::from(r), a % u128::from(BF_DEC_BASE));
        }
    }

    #[test]
    fn div_dec_with_equal_top_limbs() {
        // b * base - 1 by b: after the first quotient limb (0), the top limb
        // of the remainder equals that of b, and the quotient limb is base - 1.
        let b = [1, BF_DEC_BASE / 10 * 9];
        let mut a = [BF_DEC_BASE - 1, 0, b[1]];
        let mut q = [0; 2];
        mp_div_dec(&mut q, &mut a, 3, &b);
        assert_eq!(q, [BF_DEC_BASE - 1, 0]);
        assert_eq!(a[..2], [0, b[1]]);
        // The same with a divisor that needs normalization.
        let b = [1, BF_DEC_BASE / 10];
        let mut a = [BF_DEC_BASE - 1, 0, b[1], 0];
        let mut q = [0; 2];
        mp_div_dec(&mut q, &mut a, 3, &b);
        assert_eq!(q, [BF_DEC_BASE - 1, 0]);
        assert_eq!(a[..2], [0, b[1]]);
    }

    #[test]
    fn fast_shr_dec_matches_division() {
        for &a in &[0, 1, 9, 10, 99, 12345, BF_DEC_BASE - 1, u64::MAX] {
            for (shift, &p) in MP_POW_DEC.iter().enumerate() {
                assert_eq!(fast_shr_dec(a, shift), a / p, "{a} / 10^{shift}");
            }
        }
    }

    #[test]
    fn clz_dec_counts_leading_zero_digits() {
        assert_eq!(clz_dec(0), 19);
        assert_eq!(clz_dec(1), 18);
        assert_eq!(clz_dec(9), 18);
        assert_eq!(clz_dec(10), 17);
        assert_eq!(clz_dec(BF_DEC_BASE / 10), 0);
        assert_eq!(clz_dec(BF_DEC_BASE - 1), 0);
    }
}
