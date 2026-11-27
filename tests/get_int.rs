//! `bf_get_int32`, `bf_get_int64` and `bf_get_uint64`: truncation toward zero,
//! saturation with `INVALID_OP`, and the `BF_GET_INT_MOD` variants.
use libbeef::{BigFloat, Sign, Status};

fn f(v: f64) -> BigFloat {
    BigFloat::from_f64(v)
}

const INV: Status = Status::INVALID_OP;
const OK: Status = Status::empty();

#[test]
fn truncates_toward_zero() {
    assert_eq!(f(2.5).get_int64(), Some(2));
    assert_eq!(f(-2.5).get_int64(), Some(-2));
    assert_eq!(f(0.5).get_int64(), Some(0));
    assert_eq!(f(-0.5).get_int64(), Some(0));
    assert_eq!(f(-0.5).get_uint64(), Some(0));
    assert_eq!(f(7.9).get_uint64(), Some(7));
    assert_eq!(f(-7.9).get_int32(), Some(-7));
}

#[test]
fn saturates_like_libbf() {
    assert_eq!(f(1e30).get_int64_status(), (i64::MAX, INV));
    assert_eq!(f(-1e30).get_int64_status(), (i64::MIN, INV));
    assert_eq!(f(-9223372036854775808.0).get_int64_status(), (i64::MIN, OK));
    assert_eq!(f(9223372036854775808.0).get_int64_status(), (i64::MAX, INV));
    assert_eq!(BigFloat::nan().get_int64_status(), (i64::MAX, INV));
    assert_eq!(f(f64::INFINITY).get_int64_status(), (i64::MAX, INV));
    assert_eq!(f(f64::NEG_INFINITY).get_int64_status(), (i64::MIN, INV));
    assert_eq!(f(1e30).get_int64(), None);

    assert_eq!(f(-1.0).get_uint64_status(), (0, INV));
    assert_eq!(f(-1.0).get_uint64(), None);
    assert_eq!(
        f(18446744073709551616.0).get_uint64_status(),
        (u64::MAX, INV)
    );
    assert_eq!(
        f(18446744073709549568.0).get_uint64_status(),
        (18446744073709549568, OK)
    );
    assert_eq!(BigFloat::nan().get_uint64_status(), (u64::MAX, INV));
    assert_eq!(f(f64::NEG_INFINITY).get_uint64_status(), (0, INV));

    assert_eq!(f(-2147483648.5).get_int32_status(), (i32::MIN, OK));
    assert_eq!(f(2147483648.0).get_int32_status(), (i32::MAX, INV));
    assert_eq!(f(-2147483649.0).get_int32_status(), (i32::MIN, INV));
    assert_eq!(f(f64::NEG_INFINITY).get_int32_status(), (i32::MIN, INV));
}

#[test]
fn wrapping_variants() {
    // 2^64 + 5
    let x = BigFloat::from_raw(Sign::Positive, 65, vec![1 << 63, (1 << 63) | 2]);
    assert_eq!(x.get_int64_wrapping(), Some(5));
    assert_eq!(x.neg().get_int64_wrapping(), Some(-5));
    assert_eq!(x.get_int32_wrapping(), Some(5));
    assert_eq!(f(2.5).get_int64_wrapping(), Some(2));
    assert_eq!(f(f64::INFINITY).get_int64_wrapping(), None);
    assert_eq!(BigFloat::nan().get_int32_wrapping(), None);
}
