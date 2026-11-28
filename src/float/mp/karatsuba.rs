//! Karatsuba multiplication, used between the schoolbook product and the NTT.
//!
//! libbf goes straight from the quadratic `mp_mul_basecase` to the NTT; this
//! is not in libbf. Unbalanced operands are handled by Karatsuba itself as
//! long as the shorter one is more than half as long as the longer one, and
//! by cutting the longer one into blocks otherwise.

use alloc::vec::Vec;

use super::mp_mul_basecase;

/// The shorter operand length from which Karatsuba is used.
pub(crate) const KARATSUBA_THRESHOLD: usize = 16;

super::super::cache::cache_slot!(SCRATCH: Vec<u64>);

/// Drops the scratch buffer.
pub(crate) fn clear_cache() {
    super::super::cache::clear(&SCRATCH);
}

/// `r` = `a` * `b` for `a.len() >= b.len() >= 1`, where `r` has exactly
/// `a.len() + b.len()` limbs.
#[inline]
pub(crate) fn mp_mul_karatsuba(r: &mut [u64], a: &[u64], b: &[u64]) {
    debug_assert!(a.len() >= b.len() && !b.is_empty());
    debug_assert_eq!(r.len(), a.len() + b.len());
    if b.len() < KARATSUBA_THRESHOLD {
        mp_mul_basecase(r, a, b);
    } else {
        mul_with_scratch(r, a, b);
    }
}

#[inline(never)]
fn mul_with_scratch(r: &mut [u64], a: &[u64], b: &[u64]) {
    let len = scratch_len(b.len());
    super::super::cache::with(&SCRATCH, Vec::new, |scratch| {
        if scratch.len() < len {
            scratch.resize(len, 0);
        }
        mul::<KARATSUBA_THRESHOLD>(r, a, b, &mut scratch[..len]);
    });
}

/// The scratch limbs that [`mul`] needs for a shorter operand of `nb` limbs.
///
/// Karatsuba on a longer operand of `n` limbs takes `4 * ceil(n/2) + 1`
/// limbs and recurses on at most `ceil(n/2)` limbs, so `6n` limbs plus a
/// few per level suffice. Cutting into blocks takes `3 * nb - 2` limbs and
/// recurses on longer operands of at most `2 * nb - 2` limbs.
fn scratch_len(nb: usize) -> usize {
    15 * nb + 8 * (usize::BITS - nb.leading_zeros()) as usize + 8
}

/// `r` = `a` * `b` for `a.len() >= b.len() >= 1`, with Karatsuba from `KT`
/// limbs on.
fn mul<const KT: usize>(r: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let (na, nb) = (a.len(), b.len());
    if nb < KT {
        mp_mul_basecase(r, a, b);
    } else if nb > na.div_ceil(2) {
        karatsuba::<KT>(r, a, b, scratch);
    } else {
        mul_blocks::<KT>(r, a, b, scratch);
    }
}

/// Karatsuba for `a.len() >= b.len() > ceil(a.len() / 2)`, splitting both at
/// `h = ceil(a.len() / 2)` limbs:
///
/// `a * b = a0*b0 + (a0*b0 + a1*b1 - (a0 - a1)*(b0 - b1)) B^h + a1*b1 B^2h`.
fn karatsuba<const KT: usize>(r: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let (na, nb) = (a.len(), b.len());
    let n = na + nb;
    let h = na.div_ceil(2);
    debug_assert!(nb > h);
    let square = core::ptr::eq(a, b);
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);
    let (da, scratch) = scratch.split_at_mut(h);
    let (db, scratch) = scratch.split_at_mut(h);
    let (zm, scratch) = scratch.split_at_mut(2 * h + 1);

    let a_neg = abs_diff(da, a0, a1);
    let b_neg = if square { a_neg } else { abs_diff(db, b0, b1) };
    {
        let (r0, r2) = r.split_at_mut(2 * h);
        mul::<KT>(r0, a0, b0, scratch);
        // a1.len() >= b1.len() as nb <= na.
        mul::<KT>(r2, a1, b1, scratch);
    }
    zm[2 * h] = 0;
    if square {
        mul::<KT>(&mut zm[..2 * h], da, da, scratch);
    } else {
        mul::<KT>(&mut zm[..2 * h], da, db, scratch);
    }
    // zm = a0*b0 + a1*b1 - (a0 - a1)*(b0 - b1), which is non-negative and
    // fits in 2h+1 limbs; computed modulo B^(2h+1).
    if a_neg == b_neg {
        neg(zm);
    }
    add(zm, &r[..2 * h]);
    add(zm, &r[2 * h..]);
    // The limbs of zm beyond the product are zero.
    let len = zm.len().min(n - h);
    let carry = add(&mut r[h..], &zm[..len]);
    debug_assert_eq!(carry, 0);
}

/// `a * b` for `a.len() >= 2 * b.len() - 1`, cutting `a` into blocks of
/// `b.len()` limbs, the last of which is shorter than `2 * b.len() - 1`
/// limbs so that it goes to Karatsuba (or comes before `b` if shorter).
fn mul_blocks<const KT: usize>(r: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let (na, nb) = (a.len(), b.len());
    let (tmp, scratch) = scratch.split_at_mut(3 * nb - 2);
    mul::<KT>(&mut r[..2 * nb], &a[..nb], b, scratch);
    let mut off = nb;
    while off < na {
        let rem = na - off;
        let len = if rem >= 2 * nb - 1 { nb } else { rem };
        let t = &mut tmp[..len + nb];
        let block = &a[off..off + len];
        if len >= nb {
            mul::<KT>(t, block, b, scratch);
        } else {
            mul::<KT>(t, b, block, scratch);
        }
        // r[off..off + nb] holds the top of the previous block, and
        // r[off + nb..off + nb + len] is not written yet.
        let (lo, hi) = r[off..off + nb + len].split_at_mut(nb);
        let carry = add(lo, &t[..nb]);
        hi.copy_from_slice(&t[nb..]);
        let carry = add_carry(hi, carry);
        debug_assert_eq!(carry, 0);
        off += len;
    }
}

/// `r += b` for `b.len() <= r.len()`, returning the carry out of `r`.
#[inline]
fn add(r: &mut [u64], b: &[u64]) -> u64 {
    let (lo, hi) = r.split_at_mut(b.len());
    let mut carry = 0;
    for (x, &y) in lo.iter_mut().zip(b) {
        let (s, c1) = x.overflowing_add(y);
        let (s, c2) = s.overflowing_add(carry);
        *x = s;
        carry = u64::from(c1 | c2);
    }
    add_carry(hi, carry)
}

/// `r += carry`, returning the carry out of `r`.
#[inline]
fn add_carry(r: &mut [u64], mut carry: u64) -> u64 {
    for x in r {
        if carry == 0 {
            break;
        }
        let (s, c) = x.overflowing_add(carry);
        *x = s;
        carry = u64::from(c);
    }
    carry
}

/// `r -= b` for `b.len() <= r.len()`, returning the borrow out of `r`.
#[inline]
fn sub(r: &mut [u64], b: &[u64]) -> u64 {
    let (lo, hi) = r.split_at_mut(b.len());
    let mut borrow = 0;
    for (x, &y) in lo.iter_mut().zip(b) {
        let (s, c1) = x.overflowing_sub(y);
        let (s, c2) = s.overflowing_sub(borrow);
        *x = s;
        borrow = u64::from(c1 | c2);
    }
    for x in hi {
        if borrow == 0 {
            break;
        }
        let (s, c) = x.overflowing_sub(borrow);
        *x = s;
        borrow = u64::from(c);
    }
    borrow
}

/// `r = -r` modulo `B^r.len()`.
#[inline]
fn neg(r: &mut [u64]) {
    let mut carry = 1;
    for x in r {
        let (s, c) = (!*x).overflowing_add(carry);
        *x = s;
        carry = u64::from(c);
    }
}

/// `r = |a - b|` for `a.len() == r.len() >= b.len()`, returning whether
/// `a < b`.
fn abs_diff(r: &mut [u64], a: &[u64], b: &[u64]) -> bool {
    let (a_lo, a_hi) = a.split_at(b.len());
    let less = a_hi.iter().all(|&x| x == 0) && {
        // The first differing limb from the top, if any.
        let mut i = b.len();
        while i > 0 && a_lo[i - 1] == b[i - 1] {
            i -= 1;
        }
        i > 0 && a_lo[i - 1] < b[i - 1]
    };
    if less {
        r[..b.len()].copy_from_slice(b);
        r[b.len()..].fill(0);
        sub(r, a);
    } else {
        r.copy_from_slice(a);
        sub(r, b);
    }
    less
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Limbs that are often all ones or zero, to exercise the carries.
        fn limbs(&mut self, n: usize) -> Vec<u64> {
            (0..n)
                .map(|_| match self.next() % 8 {
                    0 | 1 => u64::MAX,
                    2 => 0,
                    _ => self.next(),
                })
                .collect()
        }
    }

    fn check<const KT: usize>(a: &[u64], b: &[u64]) {
        let mut expected = vec![0; a.len() + b.len()];
        mp_mul_basecase(&mut expected, a, b);
        let mut actual = vec![u64::MAX; a.len() + b.len()];
        let mut scratch = vec![u64::MAX; scratch_len(b.len())];
        mul::<KT>(&mut actual, a, b, &mut scratch);
        assert_eq!(
            actual,
            expected,
            "{} x {} limbs, KT = {KT}",
            a.len(),
            b.len()
        );
    }

    fn check_shapes<const KT: usize>(max: usize) {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ KT as u64);
        for nb in 1..=max {
            for na in nb..=3 * max {
                let a = rng.limbs(na);
                let b = rng.limbs(nb);
                check::<KT>(&a, &b);
            }
            let a = rng.limbs(nb);
            check::<KT>(&a, &a);
        }
    }

    #[test]
    fn all_shapes_with_small_thresholds() {
        check_shapes::<2>(40);
        check_shapes::<3>(40);
        check_shapes::<5>(30);
    }

    #[test]
    fn large_shapes() {
        let mut rng = Rng(12345);
        for _ in 0..300 {
            let nb = KARATSUBA_THRESHOLD + (rng.next() % 600) as usize;
            let na = nb + (rng.next() % (4 * nb as u64)) as usize;
            let a = rng.limbs(na);
            let b = rng.limbs(nb);
            check::<KARATSUBA_THRESHOLD>(&a, &b);
        }
    }

    #[test]
    fn extreme_values() {
        for n in [16, 17, 31, 32, 33, 100, 255] {
            for (x, y) in [
                (u64::MAX, u64::MAX),
                (u64::MAX, 0),
                (0, u64::MAX),
                (1, u64::MAX),
            ] {
                let a = vec![x; n];
                let b = vec![y; n];
                check::<4>(&a, &b);
                check::<4>(&a, &b[..n / 2 + 1]);
                check::<4>(&a, &a);
            }
        }
    }

    #[test]
    fn entry_point() {
        let mut rng = Rng(2);
        for (na, nb) in [(15, 15), (16, 16), (50, 20), (300, 150), (1000, 17)] {
            let a = rng.limbs(na);
            let b = rng.limbs(nb);
            let mut expected = vec![0; na + nb];
            mp_mul_basecase(&mut expected, &a, &b);
            let mut actual = vec![0; na + nb];
            mp_mul_karatsuba(&mut actual, &a, &b);
            assert_eq!(actual, expected);
        }
    }
}
