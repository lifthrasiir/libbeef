use libbeef::format::{formats, StaticFormat};
use libbeef::{BigDecimal, BigFloat, BigFormat, Decimal, Float, FpCategory, Sign, Status};

#[test]
fn big_float_special_values_are_classified() {
    assert_eq!(BigFloat::new().classify(), FpCategory::Zero);
    assert_eq!(BigFloat::nan().classify(), FpCategory::Nan);
    assert_eq!(
        BigFloat::infinity(Sign::Negative).classify(),
        FpCategory::Infinite
    );
    assert!(BigFloat::zero(Sign::Negative).is_sign_negative());
}

#[test]
fn u64_constructor_matches_libbf_normalization_shape() {
    let one = BigFloat::from_u64(1);
    assert_eq!(one.raw_exp(), 1);
    assert_eq!(one.limbs(), &[1_u64 << 63]);

    let three = BigFloat::from_u64(3);
    assert_eq!(three.raw_exp(), 2);
    assert_eq!(three.limbs(), &[3_u64 << 62]);
}

#[test]
fn f64_constructor_uses_normalized_significand_shape() {
    let half = BigFloat::from_f64(0.5);
    assert_eq!(half.raw_exp(), 0);
    assert_eq!(half.limbs(), &[1_u64 << 63]);

    let one_and_half = BigFloat::from_f64(1.5);
    assert_eq!(one_and_half.raw_exp(), 1);
    assert_eq!(one_and_half.limbs(), &[3_u64 << 62]);
}

#[test]
fn static_format_converts_to_big_format() {
    assert_eq!(formats::Binary64::FORMAT, libbeef::BigFormat::BINARY64);
    assert_eq!(formats::Binary128::FORMAT, libbeef::BigFormat::BINARY128);
    assert_eq!(formats::Decimal64::FORMAT, libbeef::BigFormat::DECIMAL64);
}

#[test]
fn format_wrapper_conversion_is_noop() {
    type F64 = Float<formats::Binary64>;
    type F128 = Float<formats::Binary128>;

    let x = F64::from_big(BigFloat::from_u64(42));
    let y: F128 = x.into_format();
    let raw = y.into_big();

    assert_eq!(raw.raw_exp(), 6);
    assert_eq!(raw.limbs(), &[42_u64 << 58]);
}

#[test]
fn static_float_remainder_uses_its_format() {
    type F64 = Float<formats::Binary64>;

    let a = F64::from_big(BigFloat::from_f64(5.5));
    let b = F64::from_big(BigFloat::from_f64(2.0));
    let (value, status) = (a % b)
        .into_big()
        .to_f64_status(libbeef::Rounding::NearestEven);

    assert!(status.is_empty());
    assert_eq!(value.to_bits(), (5.5_f64 % 2.0).to_bits());
}

#[test]
fn static_float_transcendental_methods_use_their_format() {
    type F64 = Float<formats::Binary64>;

    let x = F64::from_big(BigFloat::from_f64(0.25));
    let y = x.exp().log();
    let value = y.into_big().to_f64(libbeef::Rounding::NearestEven);

    assert_eq!(value.to_bits(), 0.25_f64.exp().ln().to_bits());
}

#[test]
fn scaled_decimal_values_are_normalized() {
    assert_eq!(
        BigDecimal::from_scaled_i64(1250, 2),
        BigDecimal::from_scaled_i64(125, 1)
    );
}

#[test]
fn static_decimal_unary_methods_use_their_format() {
    type D64 = Decimal<formats::Decimal64>;

    let x = D64::from_big(BigDecimal::from_scaled_i64(144, 2));
    assert_eq!(x.sqrt().into_big(), BigDecimal::from_scaled_i64(12, 1));

    let y = D64::from_big(BigDecimal::from_scaled_i64(15, 1));
    assert_eq!(
        y.rint(libbeef::Rounding::NearestEven).into_big(),
        BigDecimal::from_i64(2)
    );
}

#[test]
fn static_decimal_binary_methods_use_digit_precision() {
    type D64 = Decimal<formats::Decimal64>;

    let a = D64::from_big(BigDecimal::from_i64(12_345_678_901_234_567));
    let b = D64::from_big(BigDecimal::from_i64(1));
    let (sum, status) = a.add_status(&b);

    assert_eq!(
        sum.into_big().to_decimal_string().as_deref(),
        Some("12345678901234570")
    );
    assert!(status.contains(libbeef::Status::INEXACT));
}

#[test]
fn to_string_radix_no_double_dot() {
    let val = BigFloat::from_f64(255.0);
    // Non-power-of-2 radix with multiple digits should not produce double dots
    for n_digits in 2..=8_u64 {
        let s = val
            .to_string_radix(10, n_digits, libbeef::Rounding::NearestEven, true)
            .unwrap();
        assert!(
            !s.contains(".."),
            "to_string_radix(10, {n_digits}, force_exp=true) produced double dot: {s:?}"
        );

        let s2 = val
            .to_string_radix(10, n_digits, libbeef::Rounding::NearestEven, false)
            .unwrap();
        assert!(
            !s2.contains(".."),
            "to_string_radix(10, {n_digits}, force_exp=false) produced double dot: {s2:?}"
        );
    }

    // Also test other non-power-of-2 radices
    for radix in [3_u8, 5, 6, 7, 9, 10, 12] {
        for n_digits in 1..=6_u64 {
            if let Some(s) =
                val.to_string_radix(radix, n_digits, libbeef::Rounding::NearestEven, true)
            {
                assert!(
                    !s.contains(".."),
                    "to_string_radix({radix}, {n_digits}, force_exp=true) produced double dot: {s:?}"
                );
            }
        }
    }
}

#[test]
fn logic_and_negative_with_wider_positive() {
    // -1 & x == x for any positive integer x (regression: the result length
    // must follow the positive operand when the other operand is negative)
    let a = libbeef::BigFloat::from_i64(-1);
    let b = libbeef::BigFloat::from_f64(79228162514264337593543950336.0); // 2^96
    let r = a.logic_and(&b);
    assert_eq!(r.cmp_total(&b), core::cmp::Ordering::Equal);
    // xor consistency: (-1 ^ x) == -(x + 1)
    let inf = libbeef::BigFormat {
        precision: libbeef::Precision::Infinite,
        ..libbeef::BigFormat::BINARY64
    };
    let x = libbeef::BigFloat::from_i64(-1).logic_xor(&b);
    let expected = b.add(&libbeef::BigFloat::from_i64(1), inf).neg();
    assert_eq!(x.cmp_total(&expected), core::cmp::Ordering::Equal);
}

#[test]
fn get_int64_is_exact_beyond_f64_mantissa() {
    let exact = libbeef::BigFormat {
        precision: libbeef::Precision::Infinite,
        ..libbeef::BigFormat::BINARY128
    };
    let two = BigFloat::from_i64(2);
    let pow2 = |e: i64| two.pow(&BigFloat::from_i64(e), exact);

    for v in [i64::MAX, i64::MIN, (1 << 60) + 1, -(1 << 60) - 1, 0, -1, 1] {
        assert_eq!(BigFloat::from_i64(v).get_int64(), Some(v));
    }
    // Out of range.
    assert_eq!(pow2(63).get_int64(), None);
    assert_eq!(
        pow2(63)
            .add(&BigFloat::from_i64(1), exact)
            .neg()
            .get_int64(),
        None
    );
    assert_eq!(pow2(10_000).get_int64(), None);
    assert_eq!(pow2(10_000).get_uint64(), None);
    // Truncated toward zero as in libbf, even when the integer part does not
    // fit in f64.
    let half = BigFloat::from_f64(0.5);
    assert_eq!(pow2(60).add(&half, exact).get_int64(), Some(1 << 60));
    assert_eq!(half.get_int64(), Some(0));
    assert_eq!(BigFloat::from_f64(-2.5).get_int64(), Some(-2));
}

#[test]
fn comparisons_order_multi_limb_mantissas_from_the_top() {
    use core::cmp::Ordering::{Greater, Less};
    let exact = libbeef::BigFormat {
        precision: libbeef::Precision::Infinite,
        ..libbeef::BigFormat::BINARY128
    };
    let pow2 = |e: i64| BigFloat::from_i64(1).mul_exp2(e);
    // Same exponent and two limbs each; `a` has the larger low limb but the
    // smaller high limb.
    let a = pow2(100).add(&BigFloat::from_i64(3), exact);
    let b = pow2(100)
        .add(&pow2(99), exact)
        .add(&BigFloat::from_i64(1), exact);
    assert_eq!(a.raw_exp(), b.raw_exp());
    assert_eq!(a.limbs().len(), 2);
    assert_eq!(b.limbs().len(), 2);

    assert_eq!(a.cmp_abs(&b), Less);
    assert_eq!(a.cmp_num(&b), Some(Less));
    assert!(a < b);
    assert_eq!(a.cmp_total(&b), Less);
    assert_eq!(a.neg().cmp_num(&b.neg()), Some(Greater));
    assert_eq!(a.neg().cmp_total(&b.neg()), Greater);

    // Total order puts every negative value below every positive one,
    // regardless of exponent.
    let neg_big = BigFloat::from_i64(-1000);
    let pos_small = BigFloat::from_f64(0.5);
    assert_eq!(neg_big.cmp_total(&pos_small), Less);
    assert_eq!(pos_small.cmp_total(&neg_big), Greater);
    assert_eq!(
        BigFloat::zero(Sign::Negative).cmp_total(&BigFloat::new()),
        Less
    );
    assert_eq!(
        BigFloat::nan().cmp_total(&BigFloat::infinity(Sign::Positive)),
        Greater
    );
}

#[test]
fn to_string_radix_large_digit_counts() {
    // Exercises the multi-limb radix conversion, where the remainder must be
    // reduced below the radix power using a correct magnitude comparison.
    let v = BigFloat::parse_decimal_integer("7920784407908279816464686391409708666910").unwrap();
    assert_eq!(
        v.to_string_radix(10, 40, libbeef::Rounding::TowardZero, false)
            .unwrap(),
        "7920784407908279816464686391409708666910"
    );
    // A zero radix limb in the middle.
    let w =
        BigFloat::parse_decimal_integer("10000000000000000000000000000000000000000000000000000")
            .unwrap();
    assert_eq!(
        w.to_string_radix(10, 53, libbeef::Rounding::TowardZero, false)
            .unwrap(),
        "10000000000000000000000000000000000000000000000000000"
    );
}

#[test]
fn overflow_to_max_finite_under_directed_rounding() {
    use libbeef::{BigFormat, Rounding};
    let two = BigFloat::from_i64(2);
    for rounding in [Rounding::TowardZero, Rounding::TowardNegative] {
        let f = BigFormat {
            rounding,
            ..BigFormat::BINARY64
        };
        let (r, st) = BigFloat::from_f64(f64::MAX).mul_status(&two, f);
        assert_eq!(st, libbeef::Status::OVERFLOW | libbeef::Status::INEXACT);
        assert_eq!(r.to_f64(Rounding::NearestEven), f64::MAX, "{rounding:?}");
    }
    let f = BigFormat {
        rounding: Rounding::TowardPositive,
        ..BigFormat::BINARY64
    };
    let r = BigFloat::from_f64(-f64::MAX).mul(&two, f);
    assert_eq!(r.to_f64(Rounding::NearestEven), -f64::MAX);

    // binary128: the largest finite value is (2 - 2^-112) * 2^16383.
    let f = BigFormat {
        rounding: Rounding::TowardZero,
        ..BigFormat::BINARY128
    };
    let r = BigFloat::from_f64(f64::MAX).mul_exp2(20000).round(f);
    assert_eq!(r.raw_exp(), 16384);
    assert_eq!(r.limbs(), &[0xffff_ffff_ffff_8000, u64::MAX]);
}

#[test]
fn to_f64_rounds_subnormals_and_extremes() {
    use libbeef::{BigFormat, Rounding, Status};
    // (value in units of 2^-1074 as num * 2^-shift, expected bits) under NearestEven.
    for (num, shift, bits) in [
        (3_u64, 1, 2_u64), // 1.5
        (3, 2, 1),         // 0.75
        (5, 3, 1),         // 0.625
        (15, 2, 4),        // 3.75
        (7, 1, 4),         // 3.5
        (1, 1, 0),         // 0.5, ties to even
        (0x48d15b, 2, 0x123457),
    ] {
        let v = BigFloat::from_u64(num).mul_exp2(-1074 - shift);
        let (r, st) = v.to_f64_status(Rounding::NearestEven);
        assert_eq!(r.to_bits(), bits, "{num:#x} * 2^-{shift}");
        assert_eq!(
            st,
            Status::UNDERFLOW | Status::INEXACT,
            "{num:#x} * 2^-{shift}"
        );
    }
    // Directed rounding at both ends of the range.
    let tiny = BigFloat::from_u64(1).mul_exp2(-1100);
    assert_eq!(tiny.to_f64(Rounding::TowardPositive).to_bits(), 1);
    assert_eq!(tiny.to_f64(Rounding::TowardZero).to_bits(), 0);
    let huge = BigFloat::from_u64(1).mul_exp2(2000);
    assert_eq!(huge.to_f64(Rounding::TowardZero), f64::MAX);
    assert_eq!(huge.to_f64(Rounding::NearestEven), f64::INFINITY);

    // Must agree with rounding to binary64 first.
    let rounds = [
        Rounding::NearestEven,
        Rounding::NearestAway,
        Rounding::TowardZero,
        Rounding::TowardPositive,
        Rounding::TowardNegative,
        Rounding::AwayFromZero,
    ];
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    for i in 0..4000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let e = (i % 2200) as i64 - 1150;
        let v = BigFloat::from_u64(x | 1).mul_exp2(e - 64);
        let v = if i % 3 == 0 { v.neg() } else { v };
        for rounding in rounds {
            let f = BigFormat {
                rounding,
                ..BigFormat::BINARY64
            };
            let (want, want_st) = v.round_status(f);
            let (got, got_st) = v.to_f64_status(rounding);
            assert_eq!(
                got.to_bits(),
                want.to_f64(Rounding::NearestEven).to_bits(),
                "{x:#x} * 2^{} {rounding:?}",
                e - 64
            );
            assert_eq!(got_st, want_st, "{x:#x} * 2^{} {rounding:?}", e - 64);
        }
    }
}

#[test]
fn constructors_give_canonical_limbs() {
    // As after `bf_normalize_and_round`: no low zero limbs.
    assert_eq!(BigFloat::from(1u128 << 64).limbs(), &[1 << 63]);
    assert_eq!(BigFloat::from(-(3i128 << 70)).limbs(), &[3 << 62]);
    assert_eq!(BigFloat::from(u128::MAX).limbs(), &[u64::MAX, u64::MAX]);
    assert_eq!(BigFloat::from_f64(1.0).limbs(), &[1 << 63]);
}

#[test]
fn normalize_and_round_keeps_special_values() {
    let fmt = libbeef::BigFormat::BINARY64;
    assert!(BigFloat::nan().normalize_and_round(fmt).0.is_nan());
    let (inf, st) = BigFloat::infinity(Sign::Negative).normalize_and_round(fmt);
    assert!(inf.is_infinite() && inf.sign() == Sign::Negative && st.is_empty());
    let (z, _) = BigFloat::zero(Sign::Negative).normalize_and_round(fmt);
    assert!(z.is_zero() && z.sign() == Sign::Negative);
}

#[test]
fn logic_ops_on_non_finite_values_are_invalid() {
    let five = BigFloat::from_i64(5);
    for x in [BigFloat::nan(), BigFloat::infinity(Sign::Positive)] {
        for (r, st) in [
            x.logic_and_status(&five),
            five.logic_or_status(&x),
            x.logic_xor_status(&x),
        ] {
            assert!(r.is_nan());
            assert_eq!(st, libbeef::Status::INVALID_OP);
        }
    }
}

#[test]
fn big_decimal_exposes_the_bfdec_api() {
    use core::cmp::Ordering;
    use libbeef::ftoa::{FormatStyle, ToStringOptions};
    use libbeef::parse::ParseOptions;
    use libbeef::{BigFormat, Precision, Rounding, Status};

    // Classification and the raw representation.
    assert_eq!(BigDecimal::new().classify(), FpCategory::Zero);
    assert_eq!(BigDecimal::nan().classify(), FpCategory::Nan);
    assert!(BigDecimal::zero(Sign::Negative).is_sign_negative());
    assert!(!BigDecimal::infinity(Sign::Positive).is_finite());
    let x = BigDecimal::from_u64(u64::MAX);
    assert_eq!(x.raw_exp(), 20);
    assert_eq!(
        x.limbs(),
        &[5_000_000_000_000_000_000, 1_844_674_407_370_955_161]
    );
    let raw = BigDecimal::from_raw(x.sign(), x.raw_exp(), x.limbs().to_vec());
    assert_eq!(raw, x);
    assert_eq!(BigDecimal::from(7_u64), BigDecimal::from_i64(7));

    // bfdec_round, including the radix-point precision.
    let pi = BigDecimal::parse_decimal("3.14159").unwrap();
    let f = BigFormat {
        precision: Precision::Digits(2),
        rounding: Rounding::NearestEven,
        ..BigFormat::DECIMAL64
    };
    assert_eq!(
        pi.round_status(f),
        (BigDecimal::from_scaled_i64(31, 1), Status::INEXACT)
    );
    let radpnt = BigFormat {
        radix_point_precision: true,
        ..f
    };
    assert_eq!(pi.round(radpnt), BigDecimal::from_scaled_i64(314, 2));

    // Comparisons, as bfdec_cmp, bfdec_cmp_full and bfdec_cmpu.
    let one = BigDecimal::from_i64(1);
    let minus_two = BigDecimal::from_i64(-2);
    assert!(minus_two < one);
    assert_eq!(minus_two.cmp_abs(&one), Ordering::Greater);
    assert_eq!(BigDecimal::nan().partial_cmp(&one), None);
    assert_eq!(BigDecimal::nan().cmp_total(&one), Ordering::Greater);
    assert_eq!(
        BigDecimal::zero(Sign::Negative).cmp_total(&BigDecimal::new()),
        Ordering::Less
    );

    // bfdec_atof with a format, stopping at the first unparsed byte.
    let opts = ParseOptions {
        format: f,
        ..ParseOptions::default()
    };
    let (v, st, n) = BigDecimal::parse_status("-1.25e1xyz", opts).unwrap();
    assert_eq!((v, st, n), (BigDecimal::from_i64(-12), Status::INEXACT, 7));
    assert!(BigDecimal::parse("xyz", opts).is_err());
    let hex = ParseOptions { radix: 16, ..opts };
    assert!(BigDecimal::parse("1", hex).is_err());

    // bfdec_ftoa.
    let v = BigDecimal::parse_decimal("-0.0000001234").unwrap();
    let free = ToStringOptions {
        style: FormatStyle::Free,
        ..ToStringOptions::default()
    };
    assert_eq!(v.to_string_with(free).unwrap(), "-1.234e-7");
    let js = ToStringOptions {
        js_quirks: true,
        ..free
    };
    assert_eq!(v.to_string_with(js).unwrap(), "-1.234e-7");
    assert_eq!(
        BigDecimal::from_i64(5).to_string_with(ToStringOptions {
            force_exponent: true,
            ..js
        }),
        Some("5e+0".into())
    );
    assert_eq!(
        BigDecimal::infinity(Sign::Negative).to_string_with(js),
        Some("-Infinity".into())
    );
    assert_eq!(
        v.to_string_with(ToStringOptions { radix: 16, ..free }),
        None
    );
    assert_eq!(format!("{v:E}"), "-1.234E-7");
    assert_eq!(format!("{:.1e}", BigDecimal::new()), "0.0e0");

    // get_int32 with its status.
    assert_eq!(
        BigDecimal::parse_decimal("3e9").unwrap().get_int32_status(),
        (i32::MAX, Status::OVERFLOW)
    );
}

#[test]
fn decimal_wrapper_compares_like_big_decimal() {
    type D64 = Decimal<formats::Decimal64>;
    let a = D64::from_u64(3);
    let mut b = D64::from_i64(-4);
    assert!(b < a);
    assert_eq!(b.cmp_abs(&a), core::cmp::Ordering::Greater);
    b.as_big_mut().neg_mut();
    assert!(b > a);
    assert_eq!(format!("{b:e}"), "4e0");
}

#[test]
fn bf_functions_without_a_type_are_exposed() {
    use libbeef::{get_fft_size, isqrt, BigFormat, Status};

    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    for a in [0, 1, 2, 3, 4, 15, 16, 17, u64::MAX, u64::MAX - 1, 1 << 63]
        .into_iter()
        .chain((0..10_000).map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x >> (x % 64)
        }))
    {
        let r = u128::from(isqrt(a));
        assert!(
            r * r <= u128::from(a) && u128::from(a) < (r + 1) * (r + 1),
            "isqrt({a})"
        );
    }

    for len in [2, 100, 10_000, 1_000_000] {
        let (dpl, nb_mods, fft_len_log2) = get_fft_size(len);
        assert!(u64::from(dpl) << fft_len_log2 >= len * 64, "{len}");
        assert!((3..=5).contains(&nb_mods));
    }

    // bf_mul_pow_radix in a power-of-two and another radix, and exactly.
    let three = BigFloat::from_u64(3);
    assert_eq!(
        three.mul_pow_radix(16, -2, BigFormat::BINARY64),
        BigFloat::from_f64(3.0 / 256.0)
    );
    let inf = BigFormat {
        precision: libbeef::Precision::Infinite,
        ..BigFormat::BINARY64
    };
    assert_eq!(
        three.mul_pow_radix_status(7, 30, inf),
        (BigFloat::from(3 * 7_u128.pow(30)), Status::empty())
    );
    assert_eq!(BigFloat::from_f64(-0.375).get_exp_min(), -3);
}

#[test]
fn infinity_divided_by_zero_is_infinite_without_status() {
    // libbf checks an infinite dividend before a zero divisor.
    let zero = BigFloat::zero(Sign::Positive);
    let inf = BigFloat::infinity(Sign::Negative);
    let (r, st) = inf.div_status(&zero, BigFormat::BINARY64);
    assert!(r.is_infinite() && r.is_sign_negative());
    assert_eq!(st, Status::empty());
    let mut r = BigFloat::new();
    let st = r.set_div(&inf, &zero, BigFormat::BINARY64);
    assert!(r.is_infinite() && r.is_sign_negative());
    assert_eq!(st, Status::empty());
}
