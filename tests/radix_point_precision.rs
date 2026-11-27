//! `radix_point_precision` (`BF_FLAG_RADPNT_PREC`) is only meaningful for
//! rounding in libbf; other operations reject it.
use libbeef::format::Precision;
use libbeef::{BigFloat, BigFormat, Rounding};

const FIXED: BigFormat = BigFormat {
    precision: Precision::Bits(1),
    radix_point_precision: true,
    rounding: Rounding::NearestEven,
    exp_bits: libbeef::format::ExpBits::Max,
    subnormal: false,
};

fn x() -> BigFloat {
    // 2^130 + 1
    BigFloat::from_raw(libbeef::Sign::Positive, 131, vec![1 << 61, 1 << 63, 0])
        .normalize_and_round(BigFormat {
            precision: Precision::Infinite,
            ..BigFormat::BINARY64
        })
        .0
}

#[test]
fn rounding_honors_radix_point_precision() {
    let (r, _) = BigFloat::from_f64(2.75).round_status(FIXED);
    assert_eq!(r.to_f64(Rounding::NearestEven), 3.0);
    let (r, _) = BigFloat::from_f64(2.25).round_status(FIXED);
    assert_eq!(r.to_f64(Rounding::NearestEven), 2.0);
}

#[test]
#[should_panic(expected = "radix_point_precision")]
fn add_rejects_radix_point_precision() {
    let _ = x().add(&BigFloat::from_f64(0.5), FIXED);
}

#[test]
#[should_panic(expected = "radix_point_precision")]
fn mul_rejects_radix_point_precision() {
    let _ = x().mul(&BigFloat::from_f64(0.5), FIXED);
}

#[test]
#[should_panic(expected = "radix_point_precision")]
fn div_rejects_radix_point_precision() {
    let _ = x().div(&BigFloat::from_f64(3.0), FIXED);
}

#[test]
#[should_panic(expected = "radix_point_precision")]
fn sqrt_rejects_radix_point_precision() {
    let _ = x().sqrt(FIXED);
}

#[test]
#[should_panic(expected = "radix_point_precision")]
fn exp_rejects_radix_point_precision() {
    let _ = BigFloat::from_f64(0.5).exp(FIXED);
}
