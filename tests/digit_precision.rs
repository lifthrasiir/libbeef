//! `Precision::Digits(n)` given to a `BigFloat` operation means `n` digits of
//! the value's own radix, i.e. `n` bits, as `prec` does in libbf.
use libbeef::format::Precision;
use libbeef::parse::ParseOptions;
use libbeef::{BigFloat, BigFormat};

fn bits(fmt: BigFormat) -> BigFormat {
    let Precision::Digits(n) = fmt.precision else {
        unreachable!()
    };
    BigFormat {
        precision: Precision::Bits(n),
        ..fmt
    }
}

#[test]
fn digits_are_bits_for_binary_values() {
    let d = BigFormat::DECIMAL64;
    let b = bits(d);
    let x = BigFloat::from_f64(1.0 + 2f64.powi(-20));
    let y = BigFloat::from_f64(0.1);
    assert_eq!(x.round_status(d), x.round_status(b));
    assert_eq!(x.add_status(&y, d), x.add_status(&y, b));
    assert_eq!(x.mul_status(&y, d), x.mul_status(&y, b));
    assert_eq!(x.div_status(&y, d), x.div_status(&y, b));
    assert_eq!(x.sqrt_status(d), x.sqrt_status(b));
    assert_eq!(x.exp_status(d), x.exp_status(b));
    assert_eq!(x.log_status(d), x.log_status(b));
    assert_eq!(x.sin_status(d), x.sin_status(b));
    assert_eq!(x.atan_status(d), x.atan_status(b));
    assert_eq!(x.pow_status(&y, d), x.pow_status(&y, b));
    assert_eq!(BigFloat::pi_status(d), BigFloat::pi_status(b));
    let parse = |format| {
        BigFloat::parse_status(
            "3.14159265358979",
            ParseOptions {
                format,
                ..ParseOptions::default()
            },
        )
        .unwrap()
    };
    assert_eq!(parse(d), parse(b));
}

const PREC_INF: u64 = (1 << 62) - 1;

#[test]
fn bf_prec_inf_is_infinite_precision() {
    let inf = BigFormat {
        precision: Precision::Infinite,
        ..BigFormat::BINARY64
    };
    let bits_inf = BigFormat {
        precision: Precision::Bits(PREC_INF),
        ..BigFormat::BINARY64
    };
    let x = BigFloat::from_f64(1.5);
    let y = BigFloat::from_f64(0.375);
    assert_eq!(x.div_status(&y, bits_inf), x.div_status(&y, inf));
    assert_eq!(x.add_status(&y, bits_inf), x.add_status(&y, inf));
    assert_eq!(y.sqrt_status(bits_inf).1, y.sqrt_status(inf).1);
    assert!(x.exp_status(bits_inf).0.is_nan());
}

#[test]
#[should_panic(expected = "exceeds BF_PREC_INF")]
fn precision_beyond_bf_prec_inf_panics() {
    let fmt = BigFormat {
        precision: Precision::Bits(u64::MAX),
        ..BigFormat::BINARY64
    };
    let _ = BigFloat::from_f64(1.5).add(&BigFloat::from_f64(0.375), fmt);
}
