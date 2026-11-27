//! Exact formatting (`Display`, `{:x}`, `to_integer_string_radix`, ...) goes
//! through `bf_ftoa` and its subquadratic radix conversion.
use libbeef::{BigFloat, Integer, Sign};

#[test]
fn long_integers_round_trip() {
    let s = "9".repeat(200_000);
    let n = BigFloat::parse_decimal_integer(&s).unwrap();
    assert_eq!(n.to_string(), s);
    assert_eq!(n.to_decimal_integer_string().unwrap(), s);
    assert_eq!(Integer::parse_decimal_integer(&s).unwrap().to_string(), s);
    let h = "f".repeat(100_000);
    let n = BigFloat::parse_integer_radix(&h, 16).unwrap();
    assert_eq!(format!("{n:x}"), h);
    assert_eq!(n.to_integer_string_radix(16).unwrap(), h);
}

#[test]
fn exact_fractions() {
    let x = BigFloat::from_f64(-0.1);
    assert_eq!(
        x.to_string(),
        "-0.1000000000000000055511151231257827021181583404541015625"
    );
    assert_eq!(BigFloat::from_f64(2.5).to_string(), "2.5");
    assert_eq!(BigFloat::from_f64(5e-324).to_string().len(), 1076);
    assert_eq!(format!("{:>6}", BigFloat::from_f64(1.5)), "   1.5");
    assert_eq!(format!("{:#x}", BigFloat::from_f64(-255.0)), "-0xff");
    assert_eq!(format!("{:X}", BigFloat::from_f64(255.0)), "FF");
    assert_eq!(format!("{:b}", BigFloat::from_f64(1.5)), "1.5");
    assert_eq!(BigFloat::from_f64(1.5).to_integer_string_radix(10), None);
}

#[test]
#[ignore = "formats a 2^30-digit number"]
fn integers_beyond_2_pow_32_bits() {
    // 2^(2^32 + 64)
    let a = BigFloat::from_raw(Sign::Positive, (1 << 32) + 65, vec![1 << 63]);
    let s = format!("{a:x}");
    assert_eq!(s.len(), (1 << 30) + 17);
    assert!(s.starts_with("10000") && s.bytes().skip(1).all(|c| c == b'0'));
}
