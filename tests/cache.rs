//! `clear_cache` (`bf_clear_cache` in libbf) frees the cached constants and
//! NTT tables, which are recomputed on demand.
use libbeef::format::Precision;
use libbeef::{clear_cache, BigFloat, BigFormat};

#[test]
fn values_are_recomputed_after_clearing() {
    let fmt = BigFormat {
        precision: Precision::Bits(100_000),
        ..BigFormat::BINARY64
    };
    let pi = BigFloat::pi(fmt);
    let sq = pi.mul(&pi, fmt);
    clear_cache();
    assert_eq!(BigFloat::pi(fmt), pi);
    assert_eq!(pi.mul(&pi, fmt), sq);
    clear_cache();
    clear_cache();
    assert_eq!(
        BigFloat::log2(fmt)
            .exp(fmt)
            .to_f64(libbeef::Rounding::NearestEven),
        2.0
    );
}
