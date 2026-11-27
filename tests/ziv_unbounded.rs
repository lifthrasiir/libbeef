//! libbf's Ziv loops have no iteration limit: hard-to-round cases still get
//! the correctly rounded result.
use libbeef::format::{ExpBits, Precision};
use libbeef::{BigFloat, BigFormat, Rounding, Sign};

#[test]
fn log_needing_more_than_65536_extra_bits() {
    let fmt = BigFormat {
        precision: Precision::Bits(53),
        rounding: Rounding::TowardZero,
        exp_bits: ExpBits::Max,
        subnormal: false,
        radix_point_precision: false,
    };
    // x = 1 + 2^-70000; log(x) is just below 2^-70000.
    let mut x = BigFloat::from_raw(Sign::Positive, -69999, vec![1 << 63]);
    x = x.add(
        &BigFloat::from_u64(1),
        BigFormat {
            precision: Precision::Infinite,
            ..fmt
        },
    );
    let (r, st) = x.log_status(fmt);
    assert!(st.contains(libbeef::Status::INEXACT));
    assert_eq!(
        r,
        BigFloat::from_raw(Sign::Positive, -70000, vec![u64::MAX << 11])
    );
}

#[test]
fn parse_needing_more_than_100000_extra_bits() {
    // 1 + 2^-53 (a binary64 midpoint) plus about 10^-40054.
    let s = format!(
        "1.00000000000000011102230246251565404236316680908203125{}1",
        "0".repeat(40000)
    );
    let x: f64 = BigFloat::parse(&s, Default::default())
        .unwrap()
        .0
        .to_f64(Rounding::NearestEven);
    assert_eq!(x, 1.0000000000000002);
}
