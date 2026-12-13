//! Exact division and square root at `Precision::Infinite`.
//!
//! libbf cannot divide or take a square root at `BF_PREC_INF` (it fails with
//! `BF_ST_MEM_ERROR`); libbeef returns the exact result when there is one and
//! NaN with `INVALID_OP` otherwise. Exact results still go through the usual
//! rounding of the format, i.e. its exponent range.
use libbeef::format::{ExpBits, Precision};
use libbeef::{BigDecimal, BigFloat, BigFormat, Rounding, Sign, Status};

const INF: BigFormat = BigFormat {
    precision: Precision::Infinite,
    rounding: Rounding::NearestEven,
    exp_bits: ExpBits::Max,
    subnormal: false,
    radix_point_precision: false,
};

fn f(v: f64) -> BigFloat {
    BigFloat::from_f64(v)
}

#[test]
fn exact_division_of_huge_integers() {
    // 2^(2^32 + 64) / 1
    let a = BigFloat::from_raw(Sign::Positive, (1 << 32) + 65, vec![1 << 63]);
    let (q, st) = a.div_status(&BigFloat::from_u64(1), INF);
    assert!(st.is_empty());
    assert_eq!(q, a);
    let (q, st) = a.div_status(&BigFloat::from_u64(4), INF);
    assert!(st.is_empty());
    assert_eq!(q.raw_exp(), (1 << 32) + 63);
}

#[test]
fn exact_division_honors_the_exponent_range() {
    let fmt = BigFormat {
        exp_bits: ExpBits::Bits(11),
        ..INF
    };
    let (q, st) = f(2f64.powi(1023)).div_status(&f(2f64.powi(-10)), fmt);
    assert!(q.is_infinite());
    assert_eq!(st, Status::OVERFLOW | Status::INEXACT);
    let mut r = BigFloat::new();
    let st = r.set_div(&f(2f64.powi(1023)), &f(2f64.powi(-10)), fmt);
    assert!(r.is_infinite());
    assert_eq!(st, Status::OVERFLOW | Status::INEXACT);
}

#[test]
fn inexact_division_is_invalid() {
    let (q, st) = f(1.0).div_status(&f(3.0), INF);
    assert!(q.is_nan());
    assert_eq!(st, Status::INVALID_OP);
    let (q, st) = f(1.5).div_status(&f(0.375), INF);
    assert!(st.is_empty());
    assert_eq!(q.to_f64(Rounding::NearestEven), 4.0);
}

#[test]
fn exact_square_roots() {
    let (r, st) = f(0.25).sqrt_status(INF);
    assert!(st.is_empty());
    assert_eq!(r.to_f64(Rounding::NearestEven), 0.5);
    let (r, st) = f(2.25).sqrt_status(INF);
    assert!(st.is_empty());
    assert_eq!(r.to_f64(Rounding::NearestEven), 1.5);
    // sqrt(2^(2^32 + 64)) = 2^(2^31 + 32)
    let a = BigFloat::from_raw(Sign::Positive, (1 << 32) + 65, vec![1 << 63]);
    let (r, st) = a.sqrt_status(INF);
    assert!(st.is_empty());
    assert_eq!(
        r,
        BigFloat::from_raw(Sign::Positive, (1 << 31) + 33, vec![1 << 63])
    );
    let mut r = BigFloat::new();
    assert!(r.set_sqrt(&f(0.25), INF).is_empty());
    assert_eq!(r.to_f64(Rounding::NearestEven), 0.5);
}

#[test]
fn inexact_square_root_is_invalid() {
    let (r, st) = f(2.0).sqrt_status(INF);
    assert!(r.is_nan());
    assert_eq!(st, Status::INVALID_OP);
}

#[test]
#[should_panic(expected = "subnormal")]
fn subnormal_result_at_infinite_precision_panics() {
    // libbf asserts in `__bf_round`: a subnormal result has no meaning at
    // infinite precision.
    let fmt = BigFormat {
        exp_bits: ExpBits::Bits(11),
        subnormal: true,
        ..INF
    };
    // 2^-1074; `2f64.powi(-1074)` is 0 with compiler-rt, which overflows 2^1074.
    let _ = f(f64::from_bits(1)).mul_status(&f(0.5), fmt);
}

#[test]
fn normal_result_at_infinite_precision_with_subnormals() {
    let fmt = BigFormat {
        exp_bits: ExpBits::Bits(11),
        subnormal: true,
        ..INF
    };
    let (r, st) = f(3.0).mul_status(&f(0.5), fmt);
    assert!(st.is_empty());
    assert_eq!(r.to_f64(Rounding::NearestEven), 1.5);
}

#[test]
fn exact_decimal_division_with_many_digits() {
    let d = |s: &str| BigDecimal::parse_decimal(s).unwrap();
    // 1 / 2^60 has 60 fractional digits, more than libbf's dividend of
    // nb + 1 = 2 limbs gives.
    let two60 = d("1152921504606846976");
    let (q, st) = d("1").div_status(&two60, INF);
    assert!(st.is_empty());
    assert_eq!(
        q.to_decimal_string().unwrap(),
        "0.000000000000000000867361737988403547205962240695953369140625"
    );
    let (back, st) = q.mul_status(&two60, INF);
    assert!(st.is_empty());
    assert_eq!(back.to_decimal_string().unwrap(), "1");
    // A long dividend: (10^40 + 1) / 2^60.
    let a = d("10000000000000000000000000000000000000001");
    let (q, st) = a.div_status(&two60, INF);
    assert!(st.is_empty());
    assert_eq!(
        q.mul_status(&two60, INF).0.cmp_full(&a),
        core::cmp::Ordering::Equal
    );
    // 5^100 / 2^332: the divisor (6 limbs) has a 2-adic valuation of 332.
    let five100 = BigDecimal::from_i64(5).pow_u64(100);
    let two332 = BigDecimal::from_i64(2).pow_u64(332);
    let (q, st) = five100.div_status(&two332, INF);
    assert!(st.is_empty());
    assert_eq!(
        q.mul_status(&two332, INF).0.cmp_full(&five100),
        core::cmp::Ordering::Equal
    );
    // Still inexact: 1 / 3, 1 / (3 * 2^60).
    let (q, st) = d("1").div_status(&d("3"), INF);
    assert!(q.is_nan());
    assert_eq!(st, Status::INVALID_OP);
    let (q, st) = d("1").div_status(&d("3458764513820540928"), INF);
    assert!(q.is_nan());
    assert_eq!(st, Status::INVALID_OP);
}
