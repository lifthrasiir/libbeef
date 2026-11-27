//! Products through the number-theoretic transform, checked modulo 2^64 - 1.
use libbeef::format::{ExpBits, Precision};
use libbeef::{BigFloat, BigFormat, Rounding, Sign};

const M: u128 = u64::MAX as u128;

const EXACT: BigFormat = BigFormat {
    precision: Precision::Infinite,
    rounding: Rounding::NearestEven,
    exp_bits: ExpBits::Max,
    subnormal: false,
    radix_point_precision: false,
};

fn random_int(seed: &mut u64, n: usize) -> (BigFloat, u128) {
    let mut limbs = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        limbs.push(*seed ^ (*seed >> 29));
    }
    limbs[0] |= 1;
    *limbs.last_mut().unwrap() |= 1 << 63;
    let sum = limbs.iter().fold(0u128, |s, &v| (s + u128::from(v)) % M);
    (
        BigFloat::from_raw(Sign::Positive, 64 * n as i64, limbs),
        sum,
    )
}

fn check(na: usize, nb: usize, square: bool) {
    let mut seed = (na * 31 + nb) as u64;
    let (a, sa) = random_int(&mut seed, na);
    let (b, sb) = if square {
        (a.clone(), sa)
    } else {
        random_int(&mut seed, nb)
    };
    let r = a.mul(&b, EXACT);
    let shift = 64 * (na + nb) as i64 - r.raw_exp();
    let got = r
        .limbs()
        .iter()
        .fold(0u128, |s, &v| (s + u128::from(v)) % M);
    let expected = ((sa * sb % M) << shift) % M;
    assert_eq!(got, expected, "{na}x{nb}");
}

#[test]
fn ntt_products() {
    for (na, nb) in [
        (100, 100),
        (150, 120),
        (5000, 4000),
        (20000, 15000),
        (100000, 100),
    ] {
        check(na, nb, false);
    }
    check(3000, 3000, true);
}

#[test]
#[ignore = "large products (fft_len_log2 >= 20), slow without optimizations"]
fn large_ntt_products() {
    check(300_000, 300_000, true);
    check(700_000, 700_000, false);
    check(1_500_000, 1_500_000, true);
}
