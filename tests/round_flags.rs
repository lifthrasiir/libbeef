// Regression tests for the rounding status flags and range checks of
// `round`, `rint` and the arithmetic built on `__bf_round`. Expected values
// were computed with C libbf.
use libbeef::format::ExpBits;
use libbeef::{BigFloat, BigFormat, Precision, Rounding, Sign, Status};

const OF: Status = Status::from_bits_retain(0x14);
const UF: Status = Status::from_bits_retain(0x18);

fn fmt(prec: Precision, rounding: Rounding, e: u8, subnormal: bool) -> BigFormat {
    BigFormat {
        precision: prec,
        rounding,
        exp_bits: ExpBits::Bits(e),
        subnormal,
        radix_point_precision: false,
    }
}

/// `limb / 2^64 * 2^exp`, i.e. libbf's `expn = exp` with the given top limb.
fn val(exp: i64, limb: u64) -> BigFloat {
    BigFloat::from_raw(Sign::Positive, exp, vec![limb])
}

#[track_caller]
fn check_zero(r: &(BigFloat, Status), status: Status) {
    assert!(r.0.is_zero() && !r.0.sign().is_negative(), "{:?}", r.0);
    assert_eq!(r.1, status);
}

#[track_caller]
fn check_inf(r: &(BigFloat, Status), status: Status) {
    assert!(r.0.is_infinite() && !r.0.sign().is_negative(), "{:?}", r.0);
    assert_eq!(r.1, status);
}

#[track_caller]
fn check_fin(r: &(BigFloat, Status), exp: i64, limb: u64, status: Status) {
    assert_eq!((r.0.raw_exp(), r.0.limbs()), (exp, &[limb][..]));
    assert_eq!(r.1, status);
}

#[test]
fn a2_exact_value_below_e_min_without_subnormal_flushes() {
    // 2^-1100 with 11 exponent bits (e_min = -1021), 64-bit precision.
    let f = fmt(Precision::Bits(64), Rounding::NearestEven, 11, false);
    check_zero(&val(-1099, 1 << 63).round_status(f), UF);
    // With subnormals the exact value stays.
    let f = fmt(Precision::Bits(64), Rounding::NearestEven, 11, true);
    check_fin(
        &val(-1030, 1 << 63).round_status(f),
        -1030,
        1 << 63,
        Status::empty(),
    );
}

#[test]
fn a3_nonpositive_precision_reports_underflow_and_inexact() {
    let rint = |v: &BigFloat, rnd| v.rint_status(rnd);
    // rint(0.75) and rint(0.25).
    check_fin(
        &rint(&val(0, 0xC000_0000_0000_0000), Rounding::NearestEven),
        1,
        1 << 63,
        UF,
    );
    check_zero(&rint(&val(-1, 1 << 63), Rounding::NearestEven), UF);
    check_fin(
        &rint(&val(-1, 1 << 63), Rounding::TowardPositive),
        1,
        1 << 63,
        UF,
    );
    // No underflow once the precision is positive.
    check_fin(
        &rint(&val(2, 0xA000_0000_0000_0000), Rounding::NearestEven),
        2,
        1 << 63,
        Status::INEXACT,
    );
}

#[test]
fn a3_subnormal_rounding_to_zero_is_inexact() {
    // 2^-1074 * 3 * 2^-12 in binary64.
    let a = val(-1073, 1 << 63);
    let b = val(-11, 0xC000_0000_0000_0000);
    for rnd in [Rounding::NearestEven, Rounding::Faithful] {
        let f = fmt(Precision::Bits(53), rnd, 11, true);
        check_zero(&a.mul_status(&b, f), UF);
    }
}

#[test]
fn a4_faithful_rounding_always_reports_inexact() {
    let f = fmt(Precision::Bits(53), Rounding::Faithful, 11, true);
    // round(1) and round(1 + 2^-100).
    check_fin(
        &val(1, 1 << 63).round_status(f),
        1,
        1 << 63,
        Status::INEXACT,
    );
    let x = BigFloat::from_raw(Sign::Positive, 1, vec![1 << 27, 1 << 63]);
    check_fin(&x.round_status(f), 1, 1 << 63, Status::INEXACT);
    // Subnormal range: 2^-1031 is exact, but reported as inexact underflow.
    check_fin(&val(-1030, 1 << 63).round_status(f), -1030, 1 << 63, UF);
    // Rounding to 2 bits: the add_one decision is the guard bit.
    let f2 = fmt(Precision::Bits(2), Rounding::Faithful, 11, false);
    for (v, exp, limb) in [
        (3_u64, 2_i64, 0xC000_0000_0000_0000_u64),
        (7, 4, 1 << 63),
        (5, 3, 0xC000_0000_0000_0000),
        (11, 4, 0xC000_0000_0000_0000),
    ] {
        let x = BigFloat::from_u64(v);
        check_fin(&x.round_status(f2), exp, limb, Status::INEXACT);
    }
    // rint(0.75) and rint(1.25).
    check_fin(
        &val(0, 0xC000_0000_0000_0000).rint_status(Rounding::Faithful),
        1,
        1 << 63,
        UF,
    );
    check_fin(
        &val(2, 0xA000_0000_0000_0000).rint_status(Rounding::Faithful),
        2,
        0xC000_0000_0000_0000,
        Status::INEXACT,
    );
}

#[test]
fn a5_infinite_precision_checks_the_range() {
    let f = fmt(Precision::Infinite, Rounding::NearestEven, 11, false);
    // 2^1023 + 2^1023 overflows, 2^-1101 underflows.
    let a = val(1024, 1 << 63);
    check_inf(&a.add_status(&a, f), OF);
    check_zero(&val(-1100, 1 << 63).round_status(f), UF);
    // Within range, faithful rounding still reports INEXACT.
    let f = fmt(Precision::Infinite, Rounding::Faithful, 11, false);
    check_fin(
        &val(1, 1 << 63).round_status(f),
        1,
        1 << 63,
        Status::INEXACT,
    );
    // The rounded result of an exact value is unchanged.
    let f = fmt(Precision::Infinite, Rounding::NearestEven, 11, false);
    check_fin(
        &val(1, 1 << 63).round_status(f),
        1,
        1 << 63,
        Status::empty(),
    );
}

#[test]
fn a6_can_round_faithful_zero() {
    let zero = BigFloat::from_u64(0);
    assert!(zero.can_round(53, Rounding::Faithful, 100));
    assert!(!zero.can_round(53, Rounding::Faithful, 53));
    assert!(!zero.can_round(53, Rounding::NearestEven, 100));
    assert!(!BigFloat::nan().can_round(53, Rounding::Faithful, 100));
    assert!(!BigFloat::infinity(Sign::Positive).can_round(53, Rounding::Faithful, 100));
}

#[test]
fn a7_mul_exp2_clamps_and_rounds() {
    let one = BigFloat::from_u64(1);
    let inf = BigFormat {
        precision: Precision::Infinite,
        rounding: Rounding::TowardZero,
        exp_bits: ExpBits::Max,
        subnormal: false,
        radix_point_precision: false,
    };
    let f = fmt(Precision::Bits(53), Rounding::NearestEven, 61, false);
    for f in [f, inf] {
        check_inf(&one.mul_exp2_status(i64::MAX, f), OF);
        check_zero(&one.mul_exp2_status(i64::MIN, f), UF);
    }
    check_inf(&(one.mul_exp2(i64::MAX), OF), OF);
    check_zero(&(one.mul_exp2(i64::MIN), UF), UF);
    let m = one.mul_exp2_status(1 << 60, f);
    check_inf(&m, OF);
    let m = one.mul_exp2_status((1 << 60) - 1, f);
    check_fin(&m, 1 << 60, 1 << 63, Status::empty());
    // The extended exponent range reaches 2^61.
    let ext = BigFormat {
        exp_bits: ExpBits::Extended,
        ..f
    };
    check_fin(
        &one.mul_exp2_status(1 << 60, ext),
        (1 << 60) + 1,
        1 << 63,
        Status::empty(),
    );
    // Zero, infinity and NaN are unchanged.
    assert!(BigFloat::from_u64(0).mul_exp2(5).is_zero());
    assert!(BigFloat::infinity(Sign::Negative).mul_exp2(5).is_infinite());
    assert!(BigFloat::nan().mul_exp2(5).is_nan());
}

#[test]
fn a8_bf_prec_inf_is_infinite() {
    let one = val(1, 1 << 63);
    let eps = val(-10, 1 << 63);
    // `BF_PREC_MAX` and `BF_PREC_INF`; larger precisions panic (see digit_precision.rs).
    for bits in [(1_u64 << 62) - 2, (1 << 62) - 1] {
        let f = fmt(Precision::Bits(bits), Rounding::NearestEven, 11, true);
        let r = one.add_status(&eps, f);
        assert_eq!(
            (r.0.raw_exp(), r.0.limbs()),
            (1, &[0x8010_0000_0000_0000][..])
        );
        assert_eq!(r.1, Status::empty());
        let r = one.mul_status(&eps, f);
        assert_eq!(r.1, Status::empty());
        assert_eq!(r.0.raw_exp(), -10);
        check_fin(
            &val(1, 1 << 63).round_status(f),
            1,
            1 << 63,
            Status::empty(),
        );
    }
}

#[test]
fn can_round_accepts_negative_precisions() {
    // As `bf_can_round` with a `slimb_t` precision: rounding 0.75 * 2^-10 to
    // an integer (precision = exponent = -10) is always possible.
    let x = BigFloat::from_f64(0.75 * 2f64.powi(-10));
    assert!(x.can_round(-10, Rounding::NearestEven, 53));
    assert!(x.can_round(-10, Rounding::TowardZero, 53));
    assert!(!x.can_round(-10, Rounding::TowardZero, -9));
}
