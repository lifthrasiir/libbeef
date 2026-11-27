//! `radix_point_precision` (`BF_FLAG_RADPNT_PREC`): libbf only applies it to
//! the final rounding of each operation, while the operation itself still
//! uses `precision` as a number of significant bits. The expected values were
//! produced by libbf 2025-06-03 with the same inputs and flags.
use libbeef::format::{ExpBits, Precision};
use libbeef::{BigFloat, BigFormat, DivRemMode, Rounding, Sign, Status};

fn fmt(prec: u64, rounding: Rounding) -> BigFormat {
    BigFormat {
        precision: Precision::Bits(prec),
        rounding,
        exp_bits: ExpBits::Max,
        subnormal: false,
        radix_point_precision: true,
    }
}

/// A value from its exponent and its limbs, most significant first.
fn v(exp: i64, limbs: &[u64]) -> BigFloat {
    BigFloat::from_raw(Sign::Positive, exp, limbs.iter().rev().copied().collect())
}

#[track_caller]
fn check((r, st): (BigFloat, Status), expected: BigFloat, status: Status) {
    assert_eq!(
        (r.sign(), r.raw_exp(), r.limbs(), st),
        (
            expected.sign(),
            expected.raw_exp(),
            expected.limbs(),
            status
        )
    );
}

/// 2^130 + 2^66
fn big() -> BigFloat {
    v(131, &[1 << 63, 1 << 61])
}

#[test]
fn rounding_honors_radix_point_precision() {
    let fixed = fmt(1, Rounding::NearestEven);
    let (r, _) = BigFloat::from_f64(2.75).round_status(fixed);
    assert_eq!(r.to_f64(Rounding::NearestEven), 3.0);
    let (r, _) = BigFloat::from_f64(2.25).round_status(fixed);
    assert_eq!(r.to_f64(Rounding::NearestEven), 2.0);
}

#[test]
fn add_and_sub() {
    let f = fmt(1, Rounding::NearestEven);
    // 5 + 0.75 rounded to halves.
    check(
        v(3, &[0xa << 60]).add_status(&v(0, &[0xc << 60]), f),
        v(3, &[0xc << 60]),
        Status::INEXACT,
    );
    // Only `precision + 2` bits are added: the sticky bit stays in the
    // result, which is not reported as inexact.
    check(
        big().add_status(&v(0, &[1 << 63]), f),
        v(131, &[(1 << 63) | 1]),
        Status::empty(),
    );
    check(
        v(3, &[0xa << 60]).sub_status(&v(0, &[0xc << 60]), fmt(0, Rounding::TowardNegative)),
        v(3, &[1 << 63]),
        Status::INEXACT,
    );
}

#[test]
fn mul_div_sqrt() {
    let f = fmt(1, Rounding::NearestEven);
    check(
        big().mul_status(&v(0, &[1 << 63]), f),
        v(130, &[1 << 63, 1 << 61]),
        Status::empty(),
    );
    // Faithful multiplication only uses `precision + 2` bits of the inputs.
    let x = v(5, &[0xf000_0000_0000_0001]);
    check(
        x.mul_status(&x, fmt(3, Rounding::Faithful)),
        v(10, &[0xe1 << 56]),
        Status::INEXACT,
    );
    // The quotient has `precision + 2` bits plus a sticky bit, not inexact.
    check(
        big().div_status(&v(2, &[0xc << 60]), f),
        v(129, &[0xaaaa_aaaa_aaaa_aaaa, 0xd555_5555_5555_5555]),
        Status::empty(),
    );
    check(
        v(1, &[1 << 63]).div_status(&v(2, &[0xc << 60]), fmt(4, Rounding::NearestEven)),
        v(-1, &[0xa << 60]),
        Status::INEXACT,
    );
    check(
        big().sqrt_status(f),
        v(66, &[(1 << 63) | 1]),
        Status::empty(),
    );
    check(
        v(2, &[1 << 63]).sqrt_status(fmt(10, Rounding::NearestEven)),
        v(1, &[0xb5 << 56]),
        Status::INEXACT,
    );
}

#[test]
fn remainder_and_scaling() {
    check(
        v(4, &[0xb << 60]).rem_status(
            &v(2, &[0xc << 60]),
            fmt(1, Rounding::NearestEven),
            DivRemMode::NearestEven,
        ),
        BigFloat::from_raw(Sign::Negative, 1, vec![1 << 63]),
        Status::empty(),
    );
    check(
        v(2, &[0xe << 60]).mul_exp2_status(-3, fmt(2, Rounding::NearestEven)),
        v(0, &[1 << 63]),
        Status::INEXACT,
    );
    check(
        v(2, &[0xc << 60]).mul_pow_radix_status(10, -2, fmt(0, Rounding::NearestEven)),
        BigFloat::zero(Sign::Positive),
        Status::UNDERFLOW | Status::INEXACT,
    );
}

#[test]
fn transcendental_functions() {
    check(
        v(-1, &[1 << 63]).exp_status(fmt(1, Rounding::NearestEven)),
        v(1, &[0xc << 60]),
        Status::INEXACT,
    );
    check(
        v(6, &[0xa << 60]).exp_status(fmt(4, Rounding::TowardPositive)),
        v(58, &[0xd110_69cb_cb97_545c]),
        Status::INEXACT,
    );
    check(
        v(4, &[0xa << 60]).log_status(fmt(2, Rounding::TowardZero)),
        v(2, &[0x9 << 60]),
        Status::INEXACT,
    );
    check(
        v(1, &[1 << 63]).sin_status(fmt(8, Rounding::NearestEven)),
        v(0, &[0xd7 << 56]),
        Status::INEXACT,
    );
    check(
        v(10, &[1 << 63]).atan_status(fmt(0, Rounding::NearestAway)),
        v(2, &[1 << 63]),
        Status::INEXACT,
    );
    check(
        v(2, &[0xc << 60]).pow_status(&v(-1, &[1 << 63]), fmt(2, Rounding::NearestEven)),
        v(1, &[0xa << 60]),
        Status::INEXACT,
    );
    check(
        BigFloat::pi_status(fmt(3, Rounding::NearestEven)),
        v(2, &[0xc8 << 56]),
        Status::INEXACT,
    );
}

#[test]
fn parsing() {
    let parse = |s: &str, prec| {
        let o = libbeef::parse::ParseOptions {
            format: fmt(prec, Rounding::NearestEven),
            ..Default::default()
        };
        let (r, st, _) = BigFloat::parse_status(s, o).unwrap();
        (r, st)
    };
    check(parse("3.14159", 2), v(2, &[0xd << 60]), Status::INEXACT);
    // The conversion is only accurate to about `precision` bits.
    check(
        parse("123456789012345678901234567.875", 1),
        v(87, &[0xcc3d_fc00_0000_0000]),
        Status::INEXACT,
    );
}

/// libbf dereferences NULL when it overflows to the largest finite value of
/// 0 bits; libbeef returns zero.
#[test]
fn overflow_at_zero_precision() {
    let f = BigFormat {
        exp_bits: ExpBits::Bits(5),
        ..fmt(0, Rounding::TowardZero)
    };
    check(
        v(2, &[0xc << 60]).add_status(&v(100, &[1 << 63]), f),
        BigFloat::zero(Sign::Positive),
        Status::OVERFLOW | Status::INEXACT,
    );
}

/// libbf divides by zero there.
#[test]
#[should_panic(expected = "precision too small")]
fn faithful_exp_at_zero_precision() {
    let _ = v(-1, &[0xc << 60]).exp_status(fmt(0, Rounding::Faithful));
}
