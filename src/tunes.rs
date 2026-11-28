//! The operand lengths at which one algorithm gives way to another for the
//! same operation, all in limbs.
//!
//! Most of them depend on the machine, so there are three sets in `config`,
//! each noting the machine it was measured on. They are chosen at compile
//! time by the same `cfg` as the configuration of the NTT, which matters most
//! (the vectorized NTT is about twice as fast as the scalar one on x86-64):
//!
//! - x86-64 with AVX2 and FMA, which uses the vectorized NTT;
//! - other x86-64, which uses the scalar NTT;
//! - any other target, which uses the scalar NTT: measured on aarch64. Other
//!   architectures are not measured and share these values.
//!
//! If the NTT is ever chosen at run time instead, these must follow it.
//!
//! Each set is measured by timing both algorithms over a grid of operand
//! lengths in a release build, with the overrides below, and choosing the
//! parameters of each rule that minimize the mean slowdown against the
//! faster algorithm at each point. The division thresholds depend on the
//! multiplication ones, as the Newton division is made of products, so they
//! are measured after them.
//!
//! # Tuning
//!
//! When built with `--cfg libbeef_tune` (e.g. with
//! `RUSTFLAGS="--cfg libbeef_tune"`), which needs `std`, each value can be
//! overridden by an environment variable named after it, such as
//! `LIBBEEF_KARATSUBA_THRESHOLD=24`; a list is given comma-separated. The
//! variables are read once, at the first use of each value, which is then
//! reported on the standard error.

/// Each `fn name() -> T = default` is the value `default`, or with
/// `libbeef_tune` the environment variable `LIBBEEF_NAME` if set, which must
/// be at least `min` if given.
macro_rules! tunables {
    ($($(#[$attr:meta])* fn $name:ident() -> $ty:ty = $default:expr $(, min $min:expr)?;)*) => {$(
        $(#[$attr])*
        #[cfg(not(libbeef_tune))]
        #[inline(always)]
        pub(crate) fn $name() -> $ty {
            $default
        }

        $(#[$attr])*
        #[cfg(libbeef_tune)]
        pub(crate) fn $name() -> $ty {
            static VALUE: std::sync::OnceLock<$ty> = std::sync::OnceLock::new();
            *VALUE.get_or_init(|| tune::get(stringify!($name), $default, 0 $(+ $min)?))
        }
    )*};
}

tunables! {
    /// From how many limbs a division by one limb uses a precomputed
    /// reciprocal (libbf's `UDIV1NORM_THRESHOLD`), for both the binary and
    /// decimal limbs. libbf's value on all targets; not measured.
    fn udiv1norm_threshold() -> usize = 3;

    /// The shorter operand length from which Karatsuba is used.
    fn karatsuba_threshold() -> usize = config::KARATSUBA_THRESHOLD, min 2;

    /// See [`use_fft`].
    fn fft_mul_min_threshold() -> usize = config::FFT_MUL_MIN_THRESHOLD;
    /// See [`use_fft`].
    fn fft_mul_threshold() -> usize = config::FFT_MUL_THRESHOLD;
    /// See [`use_fft`].
    fn fft_mul_min_ratio() -> &'static [u8] = &config::FFT_MUL_MIN_RATIO;

    /// See [`use_divnorm_large`].
    fn divnorm_short_q_min_nq() -> usize = config::DIVNORM_SHORT_Q_MIN_NQ;
    /// See [`use_divnorm_large`].
    fn divnorm_short_q_min_nb() -> usize = config::DIVNORM_SHORT_Q_MIN_NB;
    /// See [`use_divnorm_large`].
    fn divnorm_balanced_min_len() -> usize = config::DIVNORM_BALANCED_MIN_LEN;
    /// See [`use_divnorm_large`]. The Newton reciprocal ends with a division
    /// of 5 limbs by 2, so this must be at least 3.
    fn divnorm_long_q_min_nb() -> usize = config::DIVNORM_LONG_Q_MIN_NB, min 3;
}

/// Whether a product of `na` by `nb` limbs, `na >= nb`, uses the NTT rather
/// than Karatsuba.
///
/// libbf uses the NTT from 100 limbs of the shorter operand, but it has no
/// Karatsuba. Karatsuba is faster for balanced operands up to some length;
/// the more unbalanced they are, the sooner the NTT wins, as its cost depends
/// on `na + nb` only. Below some length, Karatsuba wins at any ratio since
/// both costs are then linear in `na`.
///
/// So the NTT is never used below [`fft_mul_min_threshold`] limbs of `nb`,
/// and always used from [`fft_mul_threshold`] limbs. In between, it is used
/// from a ratio `na / nb` of `fft_mul_min_ratio()[i]` sixteenths, by 32
/// limbs of `nb` from the former.
#[inline]
pub(crate) fn use_fft(na: usize, nb: usize) -> bool {
    debug_assert!(na >= nb);
    let min = fft_mul_min_threshold();
    if nb < min {
        false
    } else if nb >= fft_mul_threshold() {
        true
    } else {
        na * 16 >= nb * fft_mul_min_ratio()[(nb - min) / 32] as usize
    }
}

/// Whether a quotient of `nq` limbs by a divisor of `nb` limbs is computed
/// with a Newton reciprocal (`mp_divnorm_large`) rather than by schoolbook
/// division.
///
/// libbf does so from 50 limbs of both. The reciprocal and the two products
/// cost about four multiplications of `min(nq, nb)` limbs, so it only pays
/// once multiplication is that much faster than the schoolbook product. With
/// a shorter quotient, the divisor is truncated to it while the schoolbook
/// cost stays `nq * nb`; with a longer one, the reciprocal is computed at
/// the length of the quotient while the schoolbook cost only grows linearly
/// with it.
///
/// So the Newton division is used
/// - with `nb >= 1.5 nq`, from [`divnorm_short_q_min_nq`] limbs of the
///   quotient and [`divnorm_short_q_min_nb`] limbs of the divisor;
/// - with `nq <= nb < 1.5 nq`, from [`divnorm_balanced_min_len`] limbs of
///   the quotient;
/// - with `nb < nq`, from [`divnorm_long_q_min_nb`] limbs of the divisor.
pub(crate) fn use_divnorm_large(nq: usize, nb: usize) -> bool {
    if 2 * nb >= 3 * nq {
        nq >= divnorm_short_q_min_nq() && nb >= divnorm_short_q_min_nb()
    } else if nb >= nq {
        nq >= divnorm_balanced_min_len()
    } else {
        nb >= divnorm_long_q_min_nb()
    }
}

/// Measured on AMD Ryzen 7 9700X (Zen 5), Windows 11, Rust 1.99.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod config {
    pub(super) const KARATSUBA_THRESHOLD: usize = 24;

    pub(super) const FFT_MUL_MIN_THRESHOLD: usize = 128;
    pub(super) const FFT_MUL_THRESHOLD: usize = 256;
    pub(super) const FFT_MUL_MIN_RATIO: [u8; (FFT_MUL_THRESHOLD - FFT_MUL_MIN_THRESHOLD) / 32] =
        [26, 18, 18, 18];

    pub(super) const DIVNORM_SHORT_Q_MIN_NQ: usize = 32;
    pub(super) const DIVNORM_SHORT_Q_MIN_NB: usize = 320;
    pub(super) const DIVNORM_BALANCED_MIN_LEN: usize = 384;
    pub(super) const DIVNORM_LONG_Q_MIN_NB: usize = 384;
}

/// Measured on AMD Ryzen 7 9700X (Zen 5), Windows 11, Rust 1.99.
#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "fma"))
))]
mod config {
    pub(super) const KARATSUBA_THRESHOLD: usize = 24;

    pub(super) const FFT_MUL_MIN_THRESHOLD: usize = 256;
    pub(super) const FFT_MUL_THRESHOLD: usize = 576;
    pub(super) const FFT_MUL_MIN_RATIO: [u8; (FFT_MUL_THRESHOLD - FFT_MUL_MIN_THRESHOLD) / 32] =
        [128, 56, 40, 36, 28, 24, 22, 20, 18, 18];

    pub(super) const DIVNORM_SHORT_Q_MIN_NQ: usize = 32;
    pub(super) const DIVNORM_SHORT_Q_MIN_NB: usize = 320;
    pub(super) const DIVNORM_BALANCED_MIN_LEN: usize = 512;
    pub(super) const DIVNORM_LONG_Q_MIN_NB: usize = 640;
}

/// Measured on Apple M4 (aarch64), macOS.
#[cfg(not(target_arch = "x86_64"))]
mod config {
    pub(super) const KARATSUBA_THRESHOLD: usize = 16;

    pub(super) const FFT_MUL_MIN_THRESHOLD: usize = 192;
    pub(super) const FFT_MUL_THRESHOLD: usize = 320;
    pub(super) const FFT_MUL_MIN_RATIO: [u8; (FFT_MUL_THRESHOLD - FFT_MUL_MIN_THRESHOLD) / 32] =
        [40, 28, 22, 18];

    pub(super) const DIVNORM_SHORT_Q_MIN_NQ: usize = 128;
    pub(super) const DIVNORM_SHORT_Q_MIN_NB: usize = 384;
    pub(super) const DIVNORM_BALANCED_MIN_LEN: usize = 560;
    pub(super) const DIVNORM_LONG_Q_MIN_NB: usize = 640;
}

/// The overrides of `libbeef_tune`.
#[cfg(libbeef_tune)]
mod tune {
    extern crate std;

    use alloc::boxed::Box;
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::fmt::Debug;

    pub(super) trait Tunable: Sized + Debug {
        fn parse(s: &str) -> Option<Self>;
        fn at_least(&self, min: usize) -> bool;
    }

    impl Tunable for usize {
        fn parse(s: &str) -> Option<Self> {
            s.trim().parse().ok()
        }
        fn at_least(&self, min: usize) -> bool {
            *self >= min
        }
    }

    impl Tunable for &'static [u8] {
        fn parse(s: &str) -> Option<Self> {
            let v: Option<Vec<u8>> = s.split(',').map(|x| x.trim().parse().ok()).collect();
            Some(Box::leak(v?.into_boxed_slice()))
        }
        fn at_least(&self, _: usize) -> bool {
            true
        }
    }

    pub(super) fn get<T: Tunable>(name: &str, default: T, min: usize) -> T {
        let var = String::from("LIBBEEF_") + &name.to_ascii_uppercase();
        let Ok(s) = std::env::var(&var) else {
            std::eprintln!("libbeef: {var} = {default:?}");
            return default;
        };
        match T::parse(&s) {
            Some(v) if v.at_least(min) => {
                std::eprintln!("libbeef: {var} = {v:?} (overridden)");
                v
            }
            _ => panic!("{var} = {s:?} is not a valid value (at least {min})"),
        }
    }
}
