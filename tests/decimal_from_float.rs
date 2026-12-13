//! Regression tests for `BigDecimal::from_bigfloat` (`bfdec_from_f` in libbf).
use libbeef::format::{ExpBits, Precision};
use libbeef::{BigDecimal, BigFloat, BigFormat, Rounding, Status};

const MODES: [Rounding; 6] = [
    Rounding::NearestEven,
    Rounding::TowardZero,
    Rounding::TowardNegative,
    Rounding::TowardPositive,
    Rounding::NearestAway,
    Rounding::AwayFromZero,
];

fn digits(prec: u64, rounding: Rounding) -> BigFormat {
    BigFormat {
        precision: Precision::Digits(prec),
        rounding,
        ..BigFormat::DECIMAL64
    }
}

/// The exact decimal value of `x`, rounded once to `format`.
fn reference(x: &BigFloat, format: BigFormat) -> (BigDecimal, Status) {
    let exact = BigFormat {
        precision: Precision::Infinite,
        exp_bits: ExpBits::Max,
        subnormal: false,
        ..format
    };
    let (e, st) = BigDecimal::from_bigfloat(x, exact);
    assert!(st.is_empty());
    e.round_status(format)
}

fn check(x: &BigFloat, format: BigFormat) {
    let (got, got_st) = BigDecimal::from_bigfloat(x, format);
    let (want, want_st) = reference(x, format);
    assert_eq!(
        (got.to_decimal_string(), got_st),
        (want.to_decimal_string(), want_st),
        "{x:?} {format:?}"
    );
}

#[test]
fn directed_rounding_follows_the_sign() {
    // -0.1 is slightly below -0.1 in binary.
    let x = BigFloat::from_f64(-0.1);
    let (r, st) = BigDecimal::from_bigfloat(&x, digits(3, Rounding::TowardNegative));
    assert_eq!(r.to_decimal_string().unwrap(), "-0.101");
    assert_eq!(st, Status::INEXACT);
    let (r, st) = BigDecimal::from_bigfloat(&x, digits(3, Rounding::TowardPositive));
    assert_eq!(r.to_decimal_string().unwrap(), "-0.1");
    assert_eq!(st, Status::INEXACT);
}

#[test]
fn inexact_flag() {
    let (_, st) = BigDecimal::from_bigfloat(&BigFloat::from_f64(0.1), BigFormat::DECIMAL64);
    assert_eq!(st, Status::INEXACT);
    let (_, st) = BigDecimal::from_bigfloat(&BigFloat::from_f64(0.375), BigFormat::DECIMAL64);
    assert_eq!(st, Status::empty());
    // 2^70 has 22 digits, 10^20 = 2^20 * 5^20 has 21.
    let (_, st) =
        BigDecimal::from_bigfloat(&BigFloat::from_f64(2f64.powi(70)), BigFormat::DECIMAL64);
    assert_eq!(st, Status::INEXACT);
    let (_, st) = BigDecimal::from_bigfloat(&BigFloat::from_f64(1e20), BigFormat::DECIMAL64);
    assert_eq!(st, Status::empty());
    for x in [0.1, 0.375, 2f64.powi(70), 1e20, 1e300, 3e-300] {
        for rounding in MODES {
            check(&BigFloat::from_f64(x), digits(16, rounding));
            check(&BigFloat::from_f64(-x), digits(16, rounding));
        }
    }
}

#[test]
fn subnormal_results_are_rounded_once() {
    // 25 * 2^-13 = 0.0030517578125 with 3 digits and a subnormal quantum of
    // 10^-4: libbf rounds to 0.00305 first, then the tie to 0.0030.
    let format = BigFormat {
        exp_bits: ExpBits::Bits(3),
        ..digits(3, Rounding::NearestEven)
    };
    let x = BigFloat::from_f64(25.0 * 2f64.powi(-13));
    let (r, st) = BigDecimal::from_bigfloat(&x, format);
    assert_eq!(r.to_decimal_string().unwrap(), "0.0031");
    assert_eq!(st, Status::INEXACT | Status::UNDERFLOW);

    for exp_bits in [3, 4] {
        for rounding in MODES {
            let format = BigFormat {
                exp_bits: ExpBits::Bits(exp_bits),
                ..digits(3, rounding)
            };
            for k in 1..300_u32 {
                for sh in 0..40 {
                    let x = f64::from(k) * 2f64.powi(-sh);
                    check(&BigFloat::from_f64(x), format);
                    check(&BigFloat::from_f64(-x), format);
                }
            }
        }
    }
}

#[test]
fn far_below_the_subnormal_range() {
    let format = BigFormat {
        exp_bits: ExpBits::Bits(4),
        ..digits(3, Rounding::NearestEven)
    };
    let tiny = BigFloat::from_f64(2f64.powi(-1000));
    let (r, st) = BigDecimal::from_bigfloat(&tiny, format);
    assert!(r.is_zero());
    assert_eq!(st, Status::INEXACT | Status::UNDERFLOW);
    for rounding in MODES {
        let format = BigFormat { rounding, ..format };
        check(&tiny, format);
        check(&tiny.neg(), format);
    }
}
