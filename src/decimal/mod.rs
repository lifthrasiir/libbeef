//! A translation of libbf's decimal floating point numbers (`bfdec_t`).

mod mp;

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};
use core::str::FromStr;

use crate::float::conv::{
    bf_convert_to_radix, bf_integer_from_radix, bf_integer_to_radix, bf_mul_pow_radix,
    parse_exponent, to_digit,
};
use crate::float::{
    exp_range_from_format, BigFloat, DivRemMode, FpCategory, RawExp, Sign, RAW_EXP_INF,
    RAW_EXP_NAN, RAW_EXP_ZERO,
};
use crate::format::{mul_log2_radix, BigFormat, Rounding, StaticFormat, BF_PREC_INF};
use crate::ftoa::{FormatStyle, ToStringOptions};
use crate::parse::{ParseFloatError, ParseOptions};
use crate::status::Status;

use mp::{
    clz_dec, fast_shr_dec, fast_shr_rem_dec, mp_add_dec, mp_add_ui_dec, mp_div1_dec, mp_div_dec,
    mp_mul1_dec_in_place, mp_mul_basecase_dec, mp_shl_dec, mp_shr_dec, mp_sqrtrem_dec, mp_sub_dec,
    mp_sub_ui_dec, BF_DEC_BASE, LIMB_DIGITS, MP_POW_DEC,
};

/// The unsigned integer type used for each digit-group in the decimal
/// representation: a limb holds 19 decimal digits.
pub type Limb = u64;

/// `LIMB_DIGITS` as a signed digit count.
const LD: i64 = LIMB_DIGITS as i64;

/// Arbitrary-precision decimal floating-point number.
///
/// Corresponds to `bfdec_t` in libbf. As in libbf, the value is stored as a
/// sign, a decimal exponent, and a significand of base-10^19 limbs whose most
/// significant digit is not zero. Supports NaN, infinities, and signed zeros.
///
/// ```
/// use libbeef::BigDecimal;
///
/// let x = BigDecimal::parse_decimal("3.14").unwrap();
/// let s = x.to_decimal_string().unwrap();
/// assert_eq!(s, "3.14");
/// ```
#[derive(Clone)]
pub struct BigDecimal {
    sign: Sign,
    exp: RawExp,
    limbs: Vec<Limb>,
}

/// The flags of libbf's internal operations at infinite precision: the given
/// rounding mode and the maximal exponent range.
fn internal(rounding: Rounding) -> BigFormat {
    BigFormat {
        rounding,
        ..BigFormat::INTERNAL
    }
}

/// libbf's `floor_div`.
fn floor_div(a: i64, b: i64) -> i64 {
    if a >= 0 {
        a / b
    } else {
        (a - b + 1) / b
    }
}

/// libbf's `get_limbz`: the limb at `idx`, or 0 out of range.
fn get_limbz(tab: &[u64], idx: i64) -> u64 {
    if idx < 0 {
        0
    } else {
        tab.get(idx as usize).copied().unwrap_or(0)
    }
}

/// libbf's `scan_digit_nz`: whether a digit between 0 and `bit_pos`
/// inclusive is not zero.
fn scan_digit_nz(tab: &[u64], bit_pos: i64) -> bool {
    if bit_pos < 0 {
        return false;
    }
    let pos = (bit_pos / LD) as usize;
    let shift = (bit_pos % LD) as usize;
    let (_, v) = fast_shr_rem_dec(tab[pos], shift + 1);
    v != 0 || tab[..pos].iter().any(|&t| t != 0)
}

/// libbf's `get_digit`: the digit at `pos`, or 0 out of range.
fn get_digit(tab: &[u64], pos: i64) -> u64 {
    if tab.is_empty() {
        // Also avoids an overflow of `floor_div` for the wrapped positions.
        return 0;
    }
    let i = floor_div(pos, LD);
    if i < 0 || i >= tab.len() as i64 {
        return 0;
    }
    let shift = (pos - i * LD) as usize;
    fast_shr_dec(tab[i as usize], shift) % 10
}

/// libbf's `bfdec_cmpu`: compares the absolute values.
fn cmpu(a: &BigDecimal, b: &BigDecimal) -> Ordering {
    if a.exp != b.exp {
        return a.exp.cmp(&b.exp);
    }
    let (a_len, b_len) = (a.limbs.len() as i64, b.limbs.len() as i64);
    let len = a_len.max(b_len);
    for i in (0..len).rev() {
        let v1 = get_limbz(&a.limbs, a_len - len + i);
        let v2 = get_limbz(&b.limbs, b_len - len + i);
        if v1 != v2 {
            return v1.cmp(&v2);
        }
    }
    Ordering::Equal
}

impl BigDecimal {
    /// Creates a new `BigDecimal` initialized to positive zero.
    ///
    /// Corresponds to `bfdec_init` in libbf.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::new();
    /// assert!(x.is_zero());
    /// ```
    pub const fn new() -> Self {
        Self::zero(Sign::Positive)
    }

    /// Creates a `BigDecimal` representing NaN (Not a Number).
    ///
    /// Corresponds to `bfdec_set_nan` in libbf.
    pub const fn nan() -> Self {
        Self {
            sign: Sign::Positive,
            exp: RAW_EXP_NAN,
            limbs: Vec::new(),
        }
    }

    /// Creates a `BigDecimal` representing positive or negative infinity.
    ///
    /// Corresponds to `bfdec_set_inf` in libbf.
    pub const fn infinity(sign: Sign) -> Self {
        Self {
            sign,
            exp: RAW_EXP_INF,
            limbs: Vec::new(),
        }
    }

    /// Creates a `BigDecimal` representing positive or negative zero.
    ///
    /// Corresponds to `bfdec_set_zero` in libbf.
    pub const fn zero(sign: Sign) -> Self {
        Self {
            sign,
            exp: RAW_EXP_ZERO,
            limbs: Vec::new(),
        }
    }

    /// Creates a `BigDecimal` from a 64-bit signed integer.
    ///
    /// Corresponds to `bfdec_set_si` in libbf.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_i64(42);
    /// assert_eq!(x.to_decimal_string().unwrap(), "42");
    /// ```
    pub fn from_i64(value: i64) -> Self {
        let mut r = Self::new();
        r.set_i64(value);
        r
    }

    /// Creates a `BigDecimal` from a scaled integer: `coefficient * 10^(-scale)`.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_scaled_i64(314, 2);
    /// assert_eq!(x.to_decimal_string().unwrap(), "3.14");
    /// let y = BigDecimal::from_scaled_i64(314, -2);
    /// assert_eq!(y.to_decimal_string().unwrap(), "31400");
    /// ```
    pub fn from_scaled_i64(coefficient: i64, scale: i32) -> Self {
        let mut r = Self::from_i64(coefficient);
        if !r.limbs.is_empty() {
            r.exp -= i64::from(scale);
        }
        r
    }

    /// Parses a decimal string into a `BigDecimal`, exactly.
    ///
    /// Accepts an optional sign, decimal digits with an optional `.`, and an
    /// optional `e`/`E` exponent, which must consume the entire input, as well
    /// as `nan`, `inf` and `infinity` (case-insensitive) with an optional sign.
    /// Corresponds to `bfdec_atof` in libbf with `BF_PREC_INF`.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::parse_decimal("3.14e2").unwrap();
    /// assert_eq!(x.to_decimal_string().unwrap(), "314");
    /// ```
    pub fn parse_decimal(input: &str) -> Result<Self, ParseFloatError> {
        Self::parse_full(input, BigFormat::INTERNAL)
    }

    /// Converts this `BigDecimal` to its exact decimal string representation,
    /// without an exponent.
    ///
    /// NaN and infinities produce `"NaN"`, `"inf"`, or `"-inf"`. Always
    /// returns `Some`. Corresponds to `bfdec_ftoa` in libbf with
    /// `BF_FTOA_FORMAT_FRAC` and as many fractional digits as needed.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_i64(-7);
    /// assert_eq!(x.to_decimal_string().unwrap(), "-7");
    /// ```
    pub fn to_decimal_string(&self) -> Option<String> {
        Some(alloc::format!("{self}"))
    }

    /// Adds two `BigDecimal` values, rounding the result according to `format`.
    ///
    /// Corresponds to `bfdec_add` in libbf.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let a = BigDecimal::parse_decimal("1.5").unwrap();
    /// let b = BigDecimal::parse_decimal("2.5").unwrap();
    /// let sum = a.add(&b, BigFormat::DECIMAL64);
    /// assert_eq!(sum.to_decimal_string().unwrap(), "4");
    /// ```
    pub fn add(&self, rhs: &Self, format: BigFormat) -> Self {
        self.add_status(rhs, format).0
    }

    /// Adds two `BigDecimal` values. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_add` in libbf.
    pub fn add_status(&self, rhs: &Self, format: BigFormat) -> (Self, Status) {
        add_internal(self, rhs, format.precision.prec(), format, false)
    }

    /// Adds a 64-bit signed integer to this `BigDecimal`.
    ///
    /// Corresponds to `bfdec_add_si` in libbf.
    pub fn add_i64(&self, b: i64, format: BigFormat) -> Self {
        self.add(&Self::from_i64(b), format)
    }

    /// Subtracts `rhs` from this `BigDecimal`, rounding the result according to `format`.
    ///
    /// Corresponds to `bfdec_sub` in libbf.
    pub fn sub(&self, rhs: &Self, format: BigFormat) -> Self {
        self.sub_status(rhs, format).0
    }

    /// Subtracts `rhs` from this `BigDecimal`. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_sub` in libbf.
    pub fn sub_status(&self, rhs: &Self, format: BigFormat) -> (Self, Status) {
        add_internal(self, rhs, format.precision.prec(), format, true)
    }

    /// Multiplies two `BigDecimal` values, rounding the result according to `format`.
    ///
    /// Corresponds to `bfdec_mul` in libbf.
    pub fn mul(&self, rhs: &Self, format: BigFormat) -> Self {
        self.mul_status(rhs, format).0
    }

    /// Multiplies two `BigDecimal` values. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_mul` in libbf.
    pub fn mul_status(&self, rhs: &Self, format: BigFormat) -> (Self, Status) {
        mul_internal(self, rhs, format.precision.prec(), format)
    }

    /// Squares this value (`self * self`), returning the result.
    ///
    /// See [`BigFloat::sqr`](crate::BigFloat::sqr) for why this method exists.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let x = BigDecimal::from_i64(7);
    /// let format = BigFormat::DECIMAL64;
    /// assert_eq!(x.sqr(format).get_int32(), Some(49));
    /// ```
    pub fn sqr(&self, format: BigFormat) -> Self {
        self.sqr_status(format).0
    }

    /// Squares this value, returning the result and status flags.
    ///
    /// See [`BigFloat::sqr_status`](crate::BigFloat::sqr_status) for why this method exists.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let x = BigDecimal::from_i64(7);
    /// let (result, status) = x.sqr_status(BigFormat::DECIMAL64);
    /// assert_eq!(result.get_int32(), Some(49));
    /// ```
    pub fn sqr_status(&self, format: BigFormat) -> (Self, Status) {
        self.mul_status(self, format)
    }

    /// Multiplies this `BigDecimal` by a 64-bit signed integer.
    ///
    /// Corresponds to `bfdec_mul_si` in libbf.
    pub fn mul_i64(&self, b: i64, format: BigFormat) -> Self {
        self.mul(&Self::from_i64(b), format)
    }

    /// Converts this `BigDecimal` to a 32-bit signed integer, truncating
    /// toward zero.
    ///
    /// Returns `None` if the value is NaN, infinite, or out of `i32` range.
    /// Corresponds to `bfdec_get_int32` in libbf.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_i64(42);
    /// assert_eq!(x.get_int32(), Some(42));
    /// let y = BigDecimal::parse_decimal("-2.5").unwrap();
    /// assert_eq!(y.get_int32(), Some(-2));
    /// ```
    pub fn get_int32(&self) -> Option<i32> {
        let (v, status) = self.get_int32_status();
        (self.is_finite() && status.is_empty()).then_some(v)
    }

    /// Converts this value to an `i32` like [`get_int32`](Self::get_int32),
    /// returning a saturated value and `OVERFLOW` instead of `None`.
    /// Corresponds to `bfdec_get_int32` in libbf, which (unlike `bf_get_int32`)
    /// returns `i32::MAX` for NaN and the saturated value for infinities
    /// without a status.
    ///
    /// ```
    /// use libbeef::{BigDecimal, Status};
    ///
    /// let x = BigDecimal::parse_decimal("-1e20").unwrap();
    /// assert_eq!(x.get_int32_status(), (i32::MIN, Status::OVERFLOW));
    /// ```
    pub fn get_int32_status(&self) -> (i32, Status) {
        let sign = u32::from(self.sign.is_negative());
        let top = || self.limbs[self.limbs.len() - 1];
        let (v, ret) = if self.exp >= RAW_EXP_INF {
            if self.exp == RAW_EXP_INF {
                (i32::MAX as u32 + sign, Status::empty())
            } else {
                (i32::MAX as u32, Status::empty())
            }
        } else if self.exp <= 0 {
            (0, Status::empty())
        } else if self.exp <= 9 {
            let v = fast_shr_dec(top(), LIMB_DIGITS - self.exp as usize) as u32;
            (
                if sign != 0 { v.wrapping_neg() } else { v },
                Status::empty(),
            )
        } else if self.exp == 10 {
            let v1 = fast_shr_dec(top(), LIMB_DIGITS - self.exp as usize);
            let v_max = i32::MAX as u32 + sign;
            if v1 > u64::from(v_max) {
                (v_max, Status::OVERFLOW)
            } else {
                let v = v1 as u32;
                (
                    if sign != 0 { v.wrapping_neg() } else { v },
                    Status::empty(),
                )
            }
        } else {
            (i32::MAX as u32 + sign, Status::OVERFLOW)
        };
        (v as i32, ret)
    }

    /// Divides this `BigDecimal` by `rhs`, rounding the result according to `format`.
    ///
    /// Corresponds to `bfdec_div` in libbf.
    pub fn div(&self, rhs: &Self, format: BigFormat) -> Self {
        self.div_status(rhs, format).0
    }

    /// Divides this `BigDecimal` by `rhs`. Returns the status flags as well.
    ///
    /// At [`Precision::Infinite`](crate::Precision::Infinite), as in libbf,
    /// a quotient that is not exact within a few more digits than the divisor
    /// gives NaN and `INVALID_OP`.
    ///
    /// Corresponds to `bfdec_div` in libbf.
    pub fn div_status(&self, rhs: &Self, format: BigFormat) -> (Self, Status) {
        div_internal(self, rhs, format.precision.prec(), format)
    }

    /// Computes the remainder of dividing this `BigDecimal` by `rhs`.
    ///
    /// Corresponds to `bfdec_rem` in libbf.
    pub fn rem(&self, rhs: &Self, format: BigFormat, mode: DivRemMode) -> Self {
        self.rem_status(rhs, format, mode).0
    }

    /// Computes the remainder of dividing this `BigDecimal` by `rhs`. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_rem` in libbf.
    pub fn rem_status(&self, rhs: &Self, format: BigFormat, mode: DivRemMode) -> (Self, Status) {
        let ((_, r), status) = self.divrem_status(rhs, format, mode);
        (r, status)
    }

    /// Computes both the integer quotient and remainder of dividing this
    /// `BigDecimal` by `rhs`, the remainder being rounded according to
    /// `format`. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_divrem` in libbf.
    pub fn divrem_status(
        &self,
        rhs: &Self,
        format: BigFormat,
        mode: DivRemMode,
    ) -> ((Self, Self), Status) {
        divrem(self, rhs, format.precision.prec(), format, mode)
    }

    /// Rounds this `BigDecimal` to the nearest integer according to the given rounding mode.
    ///
    /// Corresponds to `bfdec_rint` in libbf.
    pub fn rint(&self, rounding: Rounding) -> Self {
        self.rint_status(rounding).0
    }

    /// Rounds this `BigDecimal` to the nearest integer. Returns the status flags as well.
    ///
    /// As in libbf, a result that rounds to zero or from a value below one
    /// reports `UNDERFLOW`.
    ///
    /// Corresponds to `bfdec_rint` in libbf.
    pub fn rint_status(&self, rounding: Rounding) -> (Self, Status) {
        let mut r = self.clone();
        let status = r.round_prec(
            0,
            BigFormat {
                radix_point_precision: true,
                ..internal(rounding)
            },
        );
        (r, status)
    }

    /// Computes the square root of this `BigDecimal`, rounding according to `format`.
    ///
    /// Corresponds to `bfdec_sqrt` in libbf.
    pub fn sqrt(&self, format: BigFormat) -> Self {
        self.sqrt_status(format).0
    }

    /// Computes the square root of this `BigDecimal`. Returns the status flags as well.
    ///
    /// As in libbf, [`Precision::Infinite`](crate::Precision::Infinite) gives
    /// NaN and `INVALID_OP` for a positive operand.
    ///
    /// Corresponds to `bfdec_sqrt` in libbf.
    pub fn sqrt_status(&self, format: BigFormat) -> (Self, Status) {
        sqrt_internal(self, format.precision.prec(), format)
    }

    /// Raises this `BigDecimal` to the power of an unsigned 64-bit integer,
    /// exactly.
    ///
    /// Uses repeated squaring. Corresponds to `bfdec_pow_ui` in libbf.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_i64(3);
    /// let y = x.pow_u64(4);
    /// assert_eq!(y.to_decimal_string().unwrap(), "81");
    /// ```
    pub fn pow_u64(&self, exp: u64) -> Self {
        self.pow_u64_status(exp).0
    }

    /// Raises this `BigDecimal` to the power of an unsigned integer. Returns the status flags as well.
    ///
    /// Corresponds to `bfdec_pow_ui` in libbf.
    pub fn pow_u64_status(&self, b: u64) -> (Self, Status) {
        if b == 0 {
            return (Self::from_i64(1), Status::empty());
        }
        let f = internal(Rounding::TowardZero);
        let mut r = self.clone();
        let mut ret = Status::empty();
        let n_bits = 64 - b.leading_zeros();
        for i in (0..n_bits - 1).rev() {
            let (r2, st) = mul_internal(&r, &r, BF_PREC_INF, f);
            r = r2;
            ret |= st;
            if (b >> i) & 1 != 0 {
                let (r2, st) = mul_internal(&r, self, BF_PREC_INF, f);
                r = r2;
                ret |= st;
            }
        }
        (r, ret)
    }

    /// Converts this `BigDecimal` to a [`BigFloat`], rounding according to `format`.
    ///
    /// Corresponds to `bfdec_to_f` in libbf.
    // NOTE: questionable pub visibility
    pub fn to_bigfloat(&self, format: BigFormat) -> (BigFloat, Status) {
        if self.limbs.is_empty() {
            // NaN, infinities and zeros.
            return (
                BigFloat::from_raw(self.sign, self.exp, Vec::new()),
                Status::empty(),
            );
        }
        let len = self.limbs.len();
        let t = bf_integer_from_radix(&self.limbs, len as u64, 10);
        let t = if self.sign.is_negative() { t.neg() } else { t };
        bf_mul_pow_radix(
            &t,
            10,
            self.exp - len as i64 * LD,
            format.precision.prec(),
            format,
        )
    }

    /// Creates a `BigDecimal` from a [`BigFloat`], rounding according to `format`.
    ///
    /// Corresponds to `bfdec_from_f` in libbf. Unlike libbf, which does not
    /// support it, [`Precision::Infinite`](crate::Precision::Infinite)
    /// converts the value exactly.
    // NOTE: questionable pub visibility
    pub fn from_bigfloat(bf: &BigFloat, format: BigFormat) -> (Self, Status) {
        let a_limbs = bf.limbs();
        if a_limbs.is_empty() {
            // NaN, infinities and zeros.
            return (
                Self {
                    sign: bf.sign(),
                    exp: bf.raw_exp(),
                    limbs: Vec::new(),
                },
                Status::empty(),
            );
        }

        let mut prec = format.precision.prec();
        if prec == BF_PREC_INF {
            prec = exact_decimal_digits(bf);
        }

        // Make a positive number.
        let a1 = bf.abs();
        // UPSTREAM BUG: libbf rounds the magnitude in the given mode.
        let rounding = format.rounding.negated_if(bf.sign().is_negative());
        let (mut r1, mut e) = bf_convert_to_radix(&a1, 10, prec, rounding, false, 0);
        let (e_min, _) = exp_range_from_format(&format);
        if e < e_min && format.subnormal && !format.radix_point_precision {
            // UPSTREAM BUG: libbf rounds the `prec` digits again to the
            // subnormal precision below ("XXX: double rounding for subnormal
            // result"). Round once, to the digits above 10^(e_min - prec).
            // A result that rounds up to the normal range does so at `prec`
            // digits as well, so `e` is final otherwise.
            (r1, e) = bf_convert_to_radix(&a1, 10, prec, rounding, true, e_min);
        }
        // UPSTREAM BUG: libbf never reports an inexact conversion.
        let inexact = !is_integer_times_pow10(&a1, prec as i64 - e);
        if r1.is_zero() {
            return (Self::zero(bf.sign()), Status::INEXACT | Status::UNDERFLOW);
        }
        // 0 < r1 < 10^prec
        let l = (prec + LIMB_DIGITS as u64) / LIMB_DIGITS as u64;
        let pad = l as i64 * LD - prec as i64;
        let mut r = Self {
            sign: bf.sign(),
            exp: e + pad,
            limbs: bf_integer_to_radix(&r1, l, BF_DEC_BASE),
        };
        // No rounding is necessary, except for the radix point precision.
        let mut status = r.normalize_and_round_prec(prec, format);
        if inexact {
            status |= Status::INEXACT;
            if r.is_zero() || (r.is_finite() && r.exp < e_min) {
                status |= Status::UNDERFLOW;
            }
        }
        (r, status)
    }

    /// Returns this `BigDecimal` with the sign flipped.
    ///
    /// Corresponds to `bfdec_neg` in libbf.
    pub fn neg(&self) -> Self {
        let mut value = self.clone();
        value.neg_mut();
        value
    }

    /// Negates this value in place.
    pub fn neg_mut(&mut self) {
        self.sign = -self.sign;
    }

    /// Sets this value to the given `i64`, reusing the existing allocation.
    ///
    /// Corresponds to `bfdec_set_si` in libbf.
    pub fn set_i64(&mut self, v: i64) {
        self.set_ui(v.unsigned_abs());
        if v < 0 {
            self.sign = Sign::Negative;
        }
    }

    /// In-place addition. Returns the status flags.
    pub fn add_assign(&mut self, rhs: &Self, format: BigFormat) -> Status {
        let (result, status) = self.add_status(rhs, format);
        *self = result;
        status
    }

    /// In-place subtraction. Returns the status flags.
    pub fn sub_assign(&mut self, rhs: &Self, format: BigFormat) -> Status {
        let (result, status) = self.sub_status(rhs, format);
        *self = result;
        status
    }

    /// In-place multiplication. Returns the status flags.
    pub fn mul_assign(&mut self, rhs: &Self, format: BigFormat) -> Status {
        let (result, status) = self.mul_status(rhs, format);
        *self = result;
        status
    }

    /// In-place division. Returns the status flags.
    pub fn div_assign(&mut self, rhs: &Self, format: BigFormat) -> Status {
        let (result, status) = self.div_status(rhs, format);
        *self = result;
        status
    }

    /// Sets `self` to `a + b`, reusing the existing allocation. Returns the status flags.
    pub fn set_add(&mut self, a: &Self, b: &Self, format: BigFormat) -> Status {
        let (result, status) = a.add_status(b, format);
        *self = result;
        status
    }

    /// Sets `self` to `a - b`, reusing the existing allocation. Returns the status flags.
    pub fn set_sub(&mut self, a: &Self, b: &Self, format: BigFormat) -> Status {
        let (result, status) = a.sub_status(b, format);
        *self = result;
        status
    }

    /// Sets `self` to `a * b`, reusing the existing allocation. Returns the status flags.
    pub fn set_mul(&mut self, a: &Self, b: &Self, format: BigFormat) -> Status {
        let (result, status) = a.mul_status(b, format);
        *self = result;
        status
    }

    /// Sets `self` to `a / b`, reusing the existing allocation. Returns the status flags.
    pub fn set_div(&mut self, a: &Self, b: &Self, format: BigFormat) -> Status {
        let (result, status) = a.div_status(b, format);
        *self = result;
        status
    }

    /// In-place multiplication by an `i64`. Returns the status flags.
    pub fn mul_i64_assign(&mut self, b: i64, format: BigFormat) -> Status {
        let bf_b = Self::from_i64(b);
        self.mul_assign(&bf_b, format)
    }

    /// In-place addition of an `i64`. Returns the status flags.
    pub fn add_i64_assign(&mut self, b: i64, format: BigFormat) -> Status {
        let bf_b = Self::from_i64(b);
        self.add_assign(&bf_b, format)
    }

    /// In-place squaring (`self = self * self`). Returns the status flags.
    ///
    /// See [`BigFloat::sqr_assign`](crate::BigFloat::sqr_assign) for why this method exists.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let mut x = BigDecimal::from_i64(7);
    /// x.sqr_assign(BigFormat::DECIMAL64);
    /// assert_eq!(x.get_int32(), Some(49));
    /// ```
    pub fn sqr_assign(&mut self, format: BigFormat) -> Status {
        let (result, status) = self.sqr_status(format);
        *self = result;
        status
    }

    /// Reverse subtraction: sets `self` to `lhs - self`. Returns the status flags.
    ///
    /// See [`BigFloat::rsub_assign`](crate::BigFloat::rsub_assign) for why this method exists.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let mut x = BigDecimal::from_i64(3);
    /// let ten = BigDecimal::from_i64(10);
    /// x.rsub_assign(&ten, BigFormat::DECIMAL64);
    /// assert_eq!(x.get_int32(), Some(7));
    /// ```
    pub fn rsub_assign(&mut self, lhs: &Self, format: BigFormat) -> Status {
        let (result, status) = lhs.sub_status(self, format);
        *self = result;
        status
    }

    /// Reverse division: sets `self` to `dividend / self`. Returns the status flags.
    ///
    /// See [`BigFloat::rdiv_assign`](crate::BigFloat::rdiv_assign) for why this method exists.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat};
    ///
    /// let mut x = BigDecimal::from_i64(4);
    /// let twenty = BigDecimal::from_i64(20);
    /// x.rdiv_assign(&twenty, BigFormat::DECIMAL64);
    /// assert_eq!(x.get_int32(), Some(5));
    /// ```
    pub fn rdiv_assign(&mut self, dividend: &Self, format: BigFormat) -> Status {
        let (result, status) = dividend.div_status(self, format);
        *self = result;
        status
    }

    /// In-place square root. Returns the status flags.
    pub fn sqrt_assign(&mut self, format: BigFormat) -> Status {
        let (result, status) = self.sqrt_status(format);
        *self = result;
        status
    }

    /// Returns `true` if this value is NaN.
    ///
    /// Corresponds to `bfdec_is_nan` in libbf.
    pub const fn is_nan(&self) -> bool {
        self.exp == RAW_EXP_NAN
    }

    /// Returns `true` if this value is positive or negative infinity.
    ///
    /// No direct libbf equivalent (libbf uses `bfdec_is_finite` for the inverse check).
    pub const fn is_infinite(&self) -> bool {
        self.exp == RAW_EXP_INF
    }

    /// Returns `true` if this value is positive or negative zero.
    ///
    /// Corresponds to `bfdec_is_zero` in libbf.
    pub const fn is_zero(&self) -> bool {
        self.exp == RAW_EXP_ZERO
    }

    /// Returns `true` if this value is finite (not NaN or infinity).
    ///
    /// Corresponds to `bfdec_is_finite` in libbf.
    pub const fn is_finite(&self) -> bool {
        self.exp < RAW_EXP_INF
    }

    /// Returns `true` if the sign of this value is negative (including -0 and
    /// NaN with a negative sign). No direct libbf equivalent.
    pub const fn is_sign_negative(&self) -> bool {
        self.sign.is_negative()
    }

    /// Classifies this value into one of the [`FpCategory`] variants.
    /// No direct libbf equivalent.
    pub const fn classify(&self) -> FpCategory {
        match self.exp {
            RAW_EXP_NAN => FpCategory::Nan,
            RAW_EXP_INF => FpCategory::Infinite,
            RAW_EXP_ZERO => FpCategory::Zero,
            _ => FpCategory::Normal,
        }
    }

    /// libbf's `bfdec_set_ui`.
    fn set_ui(&mut self, v: u64) {
        self.limbs.clear();
        if v >= BF_DEC_BASE {
            self.limbs.extend([v % BF_DEC_BASE, v / BF_DEC_BASE]);
            self.exp = 2 * LD;
        } else {
            self.limbs.push(v);
            self.exp = LD;
        }
        self.sign = Sign::Positive;
        self.normalize_and_round_prec(BF_PREC_INF, BigFormat::INTERNAL);
    }

    /// libbf's `bfdec_round`. Cannot fail.
    fn round_prec(&mut self, prec: u64, format: BigFormat) -> Status {
        if self.limbs.is_empty() {
            return Status::empty();
        }
        self.round_inner(prec, format)
    }

    /// libbf's `bfdec_normalize_and_round`. `self` must be finite.
    fn normalize_and_round_prec(&mut self, prec1: u64, format: BigFormat) -> Status {
        let len = self.limbs.len();
        let mut l = len;
        while l > 0 && self.limbs[l - 1] == 0 {
            l -= 1;
        }
        if l == 0 {
            self.exp = RAW_EXP_ZERO;
            self.limbs.clear();
            return Status::empty();
        }
        self.exp -= ((len - l) * LIMB_DIGITS) as i64;
        self.limbs.truncate(l);
        // Shift to have the most significant digit non-zero.
        let shift = clz_dec(self.limbs[l - 1]);
        if shift != 0 {
            mp_shl_dec(&mut self.limbs, shift, 0);
            self.exp -= shift as i64;
        }
        self.round_inner(prec1, format)
    }

    /// libbf's `bfdec_get_rnd_add`: whether one must be added at digit `prec`
    /// (which can be `<= 0` for `bfdec_rint`), and the inexact status.
    fn get_rnd_add(&self, prec: i64, rnd_mode: Rounding) -> (bool, Status) {
        let tab = &self.limbs[..];
        let ld = tab.len() as i64 * LD;
        let digit0 = if rnd_mode == Rounding::Faithful {
            // Faithful rounding does not honor the INEXACT flag.
            true
        } else {
            // Starting limb for digit `prec + 1`.
            scan_digit_nz(tab, ld - 1 - prec.saturating_add(1).max(0))
        };

        // Get the digit at `prec`.
        let digit1 = get_digit(tab, ld - 1 - prec);
        let inexact = digit1 != 0 || digit0;

        let add_one = match rnd_mode {
            Rounding::TowardZero => false,
            Rounding::NearestEven => match digit1.cmp(&5) {
                Ordering::Equal if digit0 => true,
                // Round to even.
                Ordering::Equal => get_digit(tab, ld - 1 - (prec - 1)) & 1 != 0,
                Ordering::Greater => true,
                Ordering::Less => false,
            },
            Rounding::TowardNegative | Rounding::TowardPositive => {
                if self.sign.is_negative() == (rnd_mode == Rounding::TowardNegative) {
                    inexact
                } else {
                    false
                }
            }
            Rounding::NearestAway | Rounding::Faithful => digit1 >= 5,
            Rounding::AwayFromZero => inexact,
        };

        let status = if inexact {
            Status::INEXACT
        } else {
            Status::empty()
        };
        (add_one, status)
    }

    /// libbf's `__bfdec_round`: rounds to `prec1` digits, assuming `self` is
    /// non-zero and finite. `prec1` can be `BF_PREC_INF`. Cannot fail.
    fn round_inner(&mut self, prec1: u64, format: BigFormat) -> Status {
        // XXX: align to IEEE 754 2008 for decimal numbers ?
        let (e_min, e_max) = exp_range_from_format(&format);
        let mut l = self.limbs.len();
        let ld = l as i64 * LD;
        let prec1_i = prec1 as i64;

        let prec = if format.radix_point_precision {
            // `prec` is the precision after the decimal point.
            if prec1 != BF_PREC_INF {
                self.exp.saturating_add(prec1_i)
            } else {
                prec1_i
            }
        } else if self.exp < e_min && format.subnormal {
            // Restrict the precision in case of a potentially subnormal result.
            assert!(
                prec1 != BF_PREC_INF,
                "subnormal result at infinite precision"
            );
            prec1_i - (e_min - self.exp)
        } else {
            prec1_i
        };

        // Round to `prec` digits.
        let (add_one, mut ret) = self.get_rnd_add(prec, format.rounding);

        if prec <= 0 {
            if add_one {
                self.limbs.clear();
                self.limbs.push(BF_DEC_BASE / 10);
                self.exp += 1 - prec;
                return ret | Status::UNDERFLOW | Status::INEXACT;
            }
            *self = Self::zero(self.sign);
            return ret | Status::UNDERFLOW | Status::INEXACT;
        } else if add_one {
            // Add one starting at digit `prec - 1`.
            let bit_pos = ld - 1 - (prec - 1);
            let pos = (bit_pos / LD) as usize;
            let carry = MP_POW_DEC[(bit_pos % LD) as usize];
            if mp_add_ui_dec(&mut self.limbs[pos..l], carry) != 0 {
                // Shift right by one digit.
                mp_shr_dec(&mut self.limbs[pos..l], 1, 1);
                self.exp += 1;
            }
        }

        // Check underflow.
        if self.exp < e_min {
            if format.subnormal {
                // If inexact, also set the underflow flag.
                if ret.contains(Status::INEXACT) {
                    ret |= Status::UNDERFLOW;
                }
            } else {
                *self = Self::zero(self.sign);
                return ret | Status::UNDERFLOW | Status::INEXACT;
            }
        }

        // Check overflow.
        if self.exp > e_max {
            *self = Self::infinity(self.sign);
            return ret | Status::OVERFLOW | Status::INEXACT;
        }

        // Keep the digits starting at `prec - 1`.
        let bit_pos = ld - 1 - (prec - 1);
        let mut i = floor_div(bit_pos, LD);
        if i >= 0 {
            let shift = bit_pos.rem_euclid(LD) as usize;
            if shift != 0 {
                let t = &mut self.limbs[i as usize];
                *t = fast_shr_dec(*t, shift) * MP_POW_DEC[shift];
            }
        } else {
            i = 0;
        }
        // Remove the trailing zeros.
        let mut i = i as usize;
        while self.limbs[i] == 0 {
            i += 1;
        }
        if i > 0 {
            l -= i;
            self.limbs.copy_within(i.., 0);
        }
        self.limbs.truncate(l);
        ret
    }

    /// Parses the whole of `input` with Rust's conventions (see
    /// [`parse_decimal`](Self::parse_decimal)) and rounds it to `format`.
    fn parse_full(input: &str, format: BigFormat) -> Result<Self, ParseFloatError> {
        let (neg, rest) = match input.as_bytes().first() {
            Some(b'-') => (true, &input[1..]),
            Some(b'+') => (false, &input[1..]),
            _ => (false, input),
        };
        if rest.eq_ignore_ascii_case("nan") {
            return Ok(Self::nan());
        }
        if rest.eq_ignore_ascii_case("inf") || rest.eq_ignore_ascii_case("infinity") {
            return Ok(Self::infinity(Sign::from_negative(neg)));
        }
        let (value, _, consumed) =
            atof_internal(input.as_bytes(), format.precision.prec(), format, false)
                .ok_or_else(ParseFloatError::new)?;
        // libbf accepts an exponent marker without digits (`1e`), Rust does not.
        let exponent_without_digits =
            matches!(input.as_bytes().last(), Some(b'+' | b'-' | b'e' | b'E'));
        if consumed != input.len() || exponent_without_digits {
            return Err(ParseFloatError::new());
        }
        Ok(value)
    }

    /// The digits of `|self|` as by libbf's `bfdec_ftoa` with
    /// `BF_FTOA_FORMAT_FRAC`, `prec` digits after the decimal point and
    /// `rnd_mode`, for a finite `self`.
    fn ftoa_frac(&self, prec: u64, rnd_mode: Rounding) -> String {
        let mut s = String::new();
        let mut a1 = self.clone();
        a1.round_prec(
            prec,
            BigFormat {
                radix_point_precision: true,
                ..internal(rnd_mode)
            },
        );
        let n = a1.exp;
        if a1.is_zero() {
            s.push('0');
            if prec > 0 {
                s.push('.');
                s.extend(core::iter::repeat_n('0', prec as usize));
            }
        } else {
            let n_digits = prec as i64 + n;
            if n <= 0 {
                // 0.x
                s.push_str("0.");
                s.extend(core::iter::repeat_n('0', (-n) as usize));
                if n_digits > 0 {
                    output_digits(&mut s, &a1, n_digits as u64, n_digits as u64);
                }
            } else {
                output_digits(&mut s, &a1, n_digits as u64, n as u64);
            }
        }
        s
    }
}

impl BigDecimal {
    /// Creates a `BigDecimal` from a 64-bit unsigned integer.
    ///
    /// Corresponds to `bfdec_set_ui` in libbf.
    ///
    /// ```
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::from_u64(u64::MAX);
    /// assert_eq!(x.to_decimal_string().unwrap(), "18446744073709551615");
    /// ```
    pub fn from_u64(value: u64) -> Self {
        let mut r = Self::new();
        r.set_ui(value);
        r
    }

    /// Sets this value to the given `u64`, reusing the existing allocation.
    ///
    /// Corresponds to `bfdec_set_ui` in libbf.
    pub fn set_u64(&mut self, v: u64) {
        self.set_ui(v);
    }

    /// Returns the sign of this value.
    pub const fn sign(&self) -> Sign {
        self.sign
    }

    /// Returns the raw internal exponent: the decimal exponent of a finite
    /// non-zero value, whose significand is in `[0.1, 1)`, or a sentinel for
    /// zeros, infinities and NaN.
    pub const fn raw_exp(&self) -> i64 {
        self.exp
    }

    /// Returns a slice of the internal limbs of the significand, from the
    /// least significant one. Each limb holds 19 decimal digits (it is below
    /// `10^19`).
    pub fn limbs(&self) -> &[Limb] {
        &self.limbs
    }

    /// Constructs a `BigDecimal` directly from raw sign, exponent, and limbs.
    ///
    /// A normalized `BigDecimal` satisfies all of the following:
    ///
    /// - Every limb is below `10^19`.
    /// - The most significant digit of the last limb is not zero (the last
    ///   limb is at least `10^18`).
    /// - The first limb is not zero.
    /// - `exp` is the decimal exponent of the value with the significand in
    ///   `[0.1, 1)` (the convention of [`raw_exp`](Self::raw_exp)).
    ///
    /// Non-normalized inputs make the arithmetic produce incorrect results;
    /// [`normalize_and_round`](Self::normalize_and_round) normalizes any
    /// finite value whose limbs are below `10^19`.
    pub const fn from_raw(sign: Sign, exp: i64, limbs: Vec<Limb>) -> Self {
        Self { sign, exp, limbs }
    }

    /// Sets the raw exponent of this value.
    pub const fn set_exp(&mut self, exp: i64) {
        self.exp = exp;
    }

    /// Normalizes the internal representation and then rounds to `format`.
    /// Corresponds to `bfdec_normalize_and_round` in libbf, which requires a
    /// finite value; NaN and infinities are returned unchanged.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat, Sign};
    ///
    /// // 0.0000000000000000012 * 10^19 with a zero high limb.
    /// let raw = BigDecimal::from_raw(Sign::Positive, 19, vec![12, 0]);
    /// let (x, _) = raw.normalize_and_round(BigFormat::DECIMAL64);
    /// assert_eq!(x.to_decimal_string().unwrap(), "0.0000000000000000012");
    /// ```
    pub fn normalize_and_round(mut self, format: BigFormat) -> (Self, Status) {
        if !self.is_finite() {
            return (self, Status::empty());
        }
        let status = self.normalize_and_round_prec(format.precision.prec(), format);
        (self, status)
    }

    /// Returns the absolute value.
    pub fn abs(&self) -> Self {
        let mut value = self.clone();
        value.sign = Sign::Positive;
        value
    }

    /// Rounds this value to the given format.
    ///
    /// Corresponds to `bfdec_round` in libbf.
    ///
    /// ```
    /// use libbeef::{BigDecimal, BigFormat, Precision};
    ///
    /// let x = BigDecimal::parse_decimal("3.14159").unwrap();
    /// let f = BigFormat { precision: Precision::Digits(3), ..BigFormat::DECIMAL64 };
    /// assert_eq!(x.round(f).to_decimal_string().unwrap(), "3.14");
    /// ```
    pub fn round(&self, format: BigFormat) -> Self {
        self.round_status(format).0
    }

    /// Rounds this value to the given format, returning the status flags as
    /// well. Corresponds to `bfdec_round` in libbf.
    pub fn round_status(&self, format: BigFormat) -> (Self, Status) {
        let mut r = self.clone();
        let status = r.round_assign(format);
        (r, status)
    }

    /// Rounds this value in place to the given format. Returns the status
    /// flags. Corresponds to `bfdec_round` in libbf.
    pub fn round_assign(&mut self, format: BigFormat) -> Status {
        self.round_prec(format.precision.prec(), format)
    }

    /// Compares the absolute values of `self` and `rhs`, NaN being larger
    /// than any other value.
    ///
    /// Corresponds to `bfdec_cmpu` in libbf.
    pub fn cmp_abs(&self, rhs: &Self) -> Ordering {
        cmpu(self, rhs)
    }

    /// Compares `self` and `rhs` numerically, returning `None` if either is
    /// NaN. Corresponds to `bfdec_cmp` in libbf (and to `bfdec_cmp_eq`,
    /// `bfdec_cmp_le` and `bfdec_cmp_lt` through [`PartialOrd`]).
    pub fn cmp_num(&self, rhs: &Self) -> Option<Ordering> {
        if self.is_nan() || rhs.is_nan() {
            return None;
        }
        if self.is_zero() && rhs.is_zero() {
            return Some(Ordering::Equal);
        }
        Some(match (self.sign, rhs.sign) {
            (Sign::Negative, Sign::Positive) => Ordering::Less,
            (Sign::Positive, Sign::Negative) => Ordering::Greater,
            (Sign::Positive, Sign::Positive) => cmpu(self, rhs),
            (Sign::Negative, Sign::Negative) => cmpu(self, rhs).reverse(),
        })
    }

    /// Total ordering comparison: NaN is equal to itself and larger than
    /// any other value, and -0 is less than +0.
    ///
    /// Corresponds to `bfdec_cmp_full` in libbf.
    pub fn cmp_total(&self, rhs: &Self) -> Ordering {
        match (self.is_nan(), rhs.is_nan()) {
            (true, true) => return Ordering::Equal,
            (true, false) => return Ordering::Greater,
            (false, true) => return Ordering::Less,
            (false, false) => {}
        }
        match (self.sign.is_negative(), rhs.sign.is_negative()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => cmpu(self, rhs),
            (true, true) => cmpu(self, rhs).reverse(),
        }
    }

    /// Alias for [`cmp_total`](Self::cmp_total).
    /// Corresponds to `bfdec_cmp_full` in libbf.
    pub fn cmp_full(&self, rhs: &Self) -> Ordering {
        self.cmp_total(rhs)
    }

    /// Parses a decimal number from the start of `input`, returning the value
    /// and the number of bytes consumed. Corresponds to `bfdec_atof` in libbf.
    ///
    /// See [`parse_status`](Self::parse_status).
    pub fn parse(input: &str, options: ParseOptions) -> Result<(Self, usize), ParseFloatError> {
        Self::parse_status(input, options).map(|(v, _, n)| (v, n))
    }

    /// Parses a decimal number from the start of `input`, rounded to
    /// `options.format`, returning the value, the status flags and the number
    /// of bytes consumed. Corresponds to `bfdec_atof` in libbf.
    ///
    /// The radix must be 10 (or 0, which selects 10), and there are no radix
    /// prefixes; the prefix options and
    /// [`return_radix_exponent`](ParseOptions::return_radix_exponent) are
    /// ignored. With [`allow_nan_inf`](ParseOptions::allow_nan_inf), `nan`
    /// (without a sign) and `inf` (with an optional sign) are recognized
    /// case-insensitively, as in libbf. As in libbf, the exponent marker may
    /// lack digits (`1e` parses as 1). Returns an error if there are no
    /// digits.
    ///
    /// ```
    /// use libbeef::parse::ParseOptions;
    /// use libbeef::{BigDecimal, BigFormat, Status};
    ///
    /// let opts = ParseOptions { format: BigFormat::DECIMAL64, ..ParseOptions::default() };
    /// let (x, status, n) = BigDecimal::parse_status("0.12345678901234567890 rest", opts).unwrap();
    /// assert_eq!(x.to_decimal_string().unwrap(), "0.1234567890123457");
    /// assert_eq!(status, Status::INEXACT);
    /// assert_eq!(n, 22);
    /// ```
    pub fn parse_status(
        input: &str,
        options: ParseOptions,
    ) -> Result<(Self, Status, usize), ParseFloatError> {
        if !matches!(options.radix, 0 | 10) {
            return Err(ParseFloatError::new());
        }
        let format = options.format;
        atof_internal(
            input.as_bytes(),
            format.precision.prec(),
            format,
            options.allow_nan_inf,
        )
        .ok_or_else(ParseFloatError::new)
    }

    /// Converts this number to a string as described by `options`.
    /// Corresponds to `bfdec_ftoa` in libbf.
    ///
    /// The radix must be 10. As in libbf, both free styles print the exact
    /// value without trailing zero digits (the precision is ignored), the
    /// fixed style prints `precision` significant digits, and the fractional
    /// style `precision` digits after the decimal point. The exponential
    /// notation is used when forced, or by the fixed and free styles when the
    /// decimal exponent is below -5 or above the number of digits (plus 4 for
    /// the free styles).
    ///
    /// Returns `None` if the radix is not 10, if the precision is above
    /// `BF_PREC_INF`, or if the fixed style is requested without digits or
    /// with infinite precision.
    ///
    /// ```
    /// use libbeef::ftoa::{FormatStyle, ToStringOptions};
    /// use libbeef::BigDecimal;
    ///
    /// let x = BigDecimal::parse_decimal("1234.5").unwrap();
    /// let free = ToStringOptions { style: FormatStyle::Free, ..ToStringOptions::default() };
    /// assert_eq!(x.to_string_with(free).unwrap(), "1234.5");
    /// let exp = ToStringOptions { force_exponent: true, ..free };
    /// assert_eq!(x.to_string_with(exp).unwrap(), "1.2345e3");
    /// let fixed = ToStringOptions { style: FormatStyle::Fixed, precision: 3, ..free };
    /// assert_eq!(x.to_string_with(fixed).unwrap(), "1.23e3");
    /// let fixed = ToStringOptions { precision: 6, ..fixed };
    /// assert_eq!(x.to_string_with(fixed).unwrap(), "1234.50");
    /// let frac = ToStringOptions { style: FormatStyle::Fractional, precision: 3, ..free };
    /// assert_eq!(x.to_string_with(frac).unwrap(), "1234.500");
    /// ```
    pub fn to_string_with(&self, options: ToStringOptions) -> Option<String> {
        let prec = options.precision;
        let fmt = options.style;
        // UPSTREAM BUG: libbf does not support the fixed style without digits
        // (it prints a meaningless string) or with infinite precision (it
        // tries to output about 2^62 digits).
        if options.radix != 10
            || prec > BF_PREC_INF
            || (fmt == FormatStyle::Fixed && (prec == 0 || prec == BF_PREC_INF))
        {
            return None;
        }
        let mut s = String::new();
        if self.is_nan() {
            return Some("NaN".into());
        }
        if self.sign.is_negative() {
            s.push('-');
        }
        if self.is_infinite() {
            s.push_str(if options.js_quirks { "Infinity" } else { "Inf" });
            return Some(s);
        }
        if fmt == FormatStyle::Fractional {
            s.push_str(&self.ftoa_frac(prec, options.rounding));
            return Some(s);
        }

        let mut a1 = self.clone();
        let (n_digits, n_max) = if fmt == FormatStyle::Fixed {
            a1.round_prec(prec, internal(options.rounding));
            (prec as i64, prec as i64)
        } else {
            // `prec` is ignored.
            let prec = a1.limbs.len() as i64 * LD;
            let mut n_digits = prec;
            // Remove the trailing zero digits.
            while n_digits > 1 && get_digit(&a1.limbs, prec - n_digits) == 0 {
                n_digits -= 1;
            }
            (n_digits, n_digits + 4)
        };
        let mut n = a1.exp;
        if a1.is_zero() && fmt != FormatStyle::Fixed && !options.force_exponent {
            // Just output zero.
            s.push('0');
            return Some(s);
        }
        if a1.is_zero() {
            n = 1;
        }
        let n_digits_u = n_digits as u64;
        if options.force_exponent || n <= -6 || n > n_max {
            // Exponential notation.
            output_digits(&mut s, &a1, n_digits_u, 1);
            if options.js_quirks {
                s.push_str(&alloc::format!("e{:+}", n - 1));
            } else {
                s.push_str(&alloc::format!("e{}", n - 1));
            }
        } else if n <= 0 {
            // 0.x
            s.push_str("0.");
            s.extend(core::iter::repeat_n('0', (-n) as usize));
            output_digits(&mut s, &a1, n_digits_u, n_digits_u);
        } else if n_digits <= n {
            // No dot.
            output_digits(&mut s, &a1, n_digits_u, n_digits_u);
            s.extend(core::iter::repeat_n('0', (n - n_digits) as usize));
        } else {
            output_digits(&mut s, &a1, n_digits_u, n as u64);
        }
        Some(s)
    }
}

/// Shared implementation of `{:e}` and `{:E}` for decimal numbers.
fn fmt_exp(value: &BigDecimal, f: &mut fmt::Formatter<'_>, upper: bool) -> fmt::Result {
    if !value.is_finite() {
        let s = if value.is_nan() {
            "NaN"
        } else if value.sign.is_negative() {
            "-inf"
        } else {
            "inf"
        };
        return f.pad(s);
    }
    let style = |style, precision| ToStringOptions {
        precision,
        style,
        force_exponent: true,
        ..ToStringOptions::default()
    };
    let options = match f.precision() {
        Some(p) => style(FormatStyle::Fixed, (p as u64).saturating_add(1)),
        // The free style prints no digits for zero.
        None if value.is_zero() => style(FormatStyle::Fixed, 1),
        None => style(FormatStyle::Free, 0),
    };
    let mut s = value
        .abs()
        .to_string_with(options)
        .expect("valid decimal options");
    if upper {
        s = s.replace('e', "E");
    }
    f.pad_integral(!value.sign.is_negative(), "", &s)
}

/// Scientific notation with a lower-case `e`: the exact digits without a
/// precision, or `p` digits after the point (rounded to nearest-even) for
/// `{:.p$e}`. See [`BigDecimal::to_string_with`] for other layouts.
///
/// ```
/// use libbeef::BigDecimal;
///
/// let x = BigDecimal::parse_decimal("-1234.5").unwrap();
/// assert_eq!(format!("{x:e}"), "-1.2345e3");
/// assert_eq!(format!("{x:.2e}"), "-1.23e3");
/// ```
impl fmt::LowerExp for BigDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_exp(self, f, false)
    }
}

/// Like [`LowerExp`](fmt::LowerExp) but with an upper-case `E`.
impl fmt::UpperExp for BigDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_exp(self, f, true)
    }
}

/// The number of significant decimal digits that suffice to represent the
/// finite non-zero `bf` exactly.
fn exact_decimal_digits(bf: &BigFloat) -> u64 {
    let limbs = bf.limbs();
    let tz = limbs.iter().position(|&l| l != 0).unwrap_or(0);
    let k_bits = (limbs.len() * 64) as i64 - (tz as i64 * 64 + limbs[tz].trailing_zeros() as i64);
    // bf = m * 2^(exp - k_bits) with m an odd integer of k_bits bits.
    let exp = bf.raw_exp();
    let bits = if exp >= k_bits {
        exp
    } else {
        // bf * 10^f = m * 5^f is an integer, and log2(5) < 3.
        k_bits.saturating_add((k_bits - exp).saturating_mul(3))
    };
    mul_log2_radix(bits, 10, true, true).expect("exponent in range") as u64 + 1
}

/// Whether `a * 10^k` is an integer, for a finite, positive and non-zero `a`.
fn is_integer_times_pow10(a: &BigFloat, k: i64) -> bool {
    // a = m * 2^s with m an odd integer of m_bits bits.
    let limbs = a.limbs();
    let tz = limbs.iter().position(|&l| l != 0).unwrap_or(0);
    let m_bits = (limbs.len() * 64) as i64 - (tz as i64 * 64 + limbs[tz].trailing_zeros() as i64);
    let s = i128::from(a.raw_exp()) - i128::from(m_bits);
    if k >= 0 {
        // a * 10^k = m * 5^k * 2^(s + k), with m * 5^k odd.
        return s + i128::from(k) >= 0;
    }
    // a / 10^j = m / 5^j * 2^(s - j) needs 5^j | m, so 5^j <= m < 2^m_bits,
    // which fails when 5^j > 4^j >= 2^m_bits.
    let j = k.unsigned_abs();
    if s < i128::from(j) || j >= (m_bits as u64).div_ceil(2) {
        return false;
    }
    let m = BigFloat::from_raw(Sign::Positive, m_bits, limbs.to_vec());
    let pow5 = crate::float::conv::bf_pow_ui_ui(5, j, BF_PREC_INF, Rounding::TowardZero).0;
    m.rem(&pow5, BigFormat::INTERNAL, DivRemMode::TowardZero)
        .is_zero()
}

/// libbf's `output_digits` for decimal numbers: `n_digits >= 1` digits of
/// `a` from its most significant one, with a dot before the `dot_pos` digit
/// (`dot_pos == n_digits` does not display the dot).
fn output_digits(s: &mut String, a: &BigDecimal, n_digits: u64, dot_pos: u64) {
    let mut buf = [b'0'; LIMB_DIGITS];
    let mut pos = a.limbs.len() as i64;
    let mut buf_pos = LIMB_DIGITS as u64;
    let mut i = 0_u64;
    while i < n_digits {
        if buf_pos == LIMB_DIGITS as u64 {
            pos -= 1;
            let mut v = get_limbz(&a.limbs, pos);
            for b in buf.iter_mut().rev() {
                *b = b'0' + (v % 10) as u8;
                v /= 10;
            }
            buf_pos = 0;
        }
        let l = if i < dot_pos {
            dot_pos
        } else {
            if i == dot_pos {
                s.push('.');
            }
            n_digits
        };
        let l = (LIMB_DIGITS as u64 - buf_pos).min(l - i);
        let digits = &buf[buf_pos as usize..(buf_pos + l) as usize];
        s.push_str(core::str::from_utf8(digits).expect("ASCII digits"));
        buf_pos += l;
        i += l;
    }
}

/// libbf's `bf_atof_internal` for decimal numbers, which have no prefixes.
/// The `nan` and `inf` names are recognized (case-insensitively) if
/// `allow_nan_inf`. Returns the value, the status and the number of bytes
/// consumed, or `None` when there are no digits.
fn atof_internal(
    bytes: &[u8],
    prec: u64,
    format: BigFormat,
    allow_nan_inf: bool,
) -> Option<(BigDecimal, Status, usize)> {
    let starts_with = |p: usize, name: &[u8]| {
        bytes.len() >= p + name.len() && bytes[p..p + name.len()].eq_ignore_ascii_case(name)
    };
    if allow_nan_inf && starts_with(0, b"nan") {
        return Some((BigDecimal::nan(), Status::empty(), 3));
    }
    let mut p = 0;
    let mut is_neg = false;
    if p < bytes.len() && bytes[p] == b'+' {
        p += 1;
    } else if p < bytes.len() && bytes[p] == b'-' {
        is_neg = true;
        p += 1;
    }
    let p_start = p;
    if allow_nan_inf && starts_with(p, b"inf") {
        let sign = Sign::from_negative(is_neg);
        return Some((BigDecimal::infinity(sign), Status::empty(), p + 3));
    }

    // Skip the leading zeros.
    // XXX: could also skip zeros after the decimal point
    while p < bytes.len() && bytes[p] == b'0' {
        p += 1;
    }

    // The limbs from the most significant one.
    let mut tab = Vec::new();
    let mut cur_limb = 0_u64;
    let mut shift = LIMB_DIGITS;
    let mut has_decpt = false;
    let mut int_len = 0_i64;
    let mut digit_count = 0_i64;
    while p < bytes.len() {
        if bytes[p] == b'.' && (p > p_start || (p + 1 < bytes.len() && to_digit(bytes[p + 1]) < 10))
        {
            if has_decpt {
                break;
            }
            has_decpt = true;
            int_len = digit_count;
            p += 1;
            if p >= bytes.len() {
                break;
            }
        }
        let c = to_digit(bytes[p]);
        if c >= 10 {
            break;
        }
        digit_count += 1;
        p += 1;
        cur_limb = cur_limb * 10 + u64::from(c);
        shift -= 1;
        if shift == 0 {
            tab.push(cur_limb);
            shift = LIMB_DIGITS;
            cur_limb = 0;
        }
    }
    if !has_decpt {
        int_len = digit_count;
    }

    // Add the last limb and pad with zeros.
    if shift != LIMB_DIGITS {
        tab.push(cur_limb * MP_POW_DEC[shift]);
    }

    if p == p_start {
        return None;
    }

    // Parse the exponent, if any.
    let mut expn = 0;
    if p < bytes.len() && (bytes[p] == b'e' || bytes[p] == b'E') {
        p += 1;
        match parse_exponent(bytes, &mut p) {
            Ok(e) => expn = e,
            Err(exp_is_neg) => {
                // Exponent overflow.
                let sign = Sign::from_negative(is_neg);
                return Some(if exp_is_neg {
                    (
                        BigDecimal::zero(sign),
                        Status::UNDERFLOW | Status::INEXACT,
                        p,
                    )
                } else {
                    (
                        BigDecimal::infinity(sign),
                        Status::OVERFLOW | Status::INEXACT,
                        p,
                    )
                });
            }
        }
    }

    tab.reverse();
    let mut a = BigDecimal {
        sign: Sign::from_negative(is_neg),
        exp: expn + int_len,
        limbs: tab,
    };
    let ret = a.normalize_and_round_prec(prec, format);
    Some((a, ret, p))
}

/// libbf's `bfdec_add_internal`: `a + b`, or `a - b` if `b_neg`.
fn add_internal(
    a: &BigDecimal,
    b: &BigDecimal,
    prec: u64,
    format: BigFormat,
    b_neg: bool,
) -> (BigDecimal, Status) {
    let (mut a, mut b) = (a, b);
    let mut a_sign = a.sign.is_negative();
    let b_sign = b.sign.is_negative() ^ b_neg;
    let is_sub = a_sign ^ b_sign;
    let cmp_res = cmpu(a, b);
    if cmp_res == Ordering::Less {
        core::mem::swap(&mut a, &mut b);
        a_sign = b_sign;
    }
    // abs(a) >= abs(b)
    if cmp_res == Ordering::Equal && is_sub && a.exp < RAW_EXP_INF {
        // Zero result.
        let sign = Sign::from_negative(format.rounding == Rounding::TowardNegative);
        return (BigDecimal::zero(sign), Status::empty());
    }
    let a_sign = Sign::from_negative(a_sign);
    if a.limbs.is_empty() || b.limbs.is_empty() {
        if a.exp >= RAW_EXP_INF {
            if a.exp == RAW_EXP_NAN {
                // At least one operand is NaN.
                (BigDecimal::nan(), Status::empty())
            } else if b.exp == RAW_EXP_INF && is_sub {
                // Infinities with different signs.
                (BigDecimal::nan(), Status::INVALID_OP)
            } else {
                (BigDecimal::infinity(a_sign), Status::empty())
            }
        } else {
            // At least one zero and not subtract.
            let mut r = a.clone();
            r.sign = a_sign;
            let ret = r.normalize_and_round_prec(prec, format);
            (r, ret)
        }
    } else {
        let d = a.exp - b.exp;
        let d_limbs = ((d + LD - 1) / LD) as usize;

        // XXX: not efficient in time and memory if the precision is not
        // infinite
        let r_len = a.limbs.len().max(b.limbs.len() + d_limbs);
        let mut tab = vec![0_u64; r_len];
        tab[r_len - a.limbs.len()..].copy_from_slice(&a.limbs);
        let mut exp = a.exp;

        let b_shift = (d % LD) as usize;
        let b1: Cow<'_, [u64]> = if b_shift == 0 {
            Cow::Borrowed(&b.limbs)
        } else {
            let mut b1 = vec![0_u64; b.limbs.len() + 1];
            b1[1..].copy_from_slice(&b.limbs);
            b1[0] = mp_shr_dec(&mut b1[1..], b_shift, 0) * MP_POW_DEC[LIMB_DIGITS - b_shift];
            Cow::Owned(b1)
        };
        let b_offset = r_len - (b.limbs.len() + d_limbs);
        let b_end = b_offset + b1.len();

        if is_sub {
            let carry = mp_sub_dec(&mut tab[b_offset..], &b1, 0);
            if carry != 0 {
                let carry = mp_sub_ui_dec(&mut tab[b_end..], carry);
                assert!(carry == 0);
            }
        } else {
            let mut carry = mp_add_dec(&mut tab[b_offset..], &b1, 0);
            if carry != 0 {
                carry = mp_add_ui_dec(&mut tab[b_end..], carry);
            }
            if carry != 0 {
                tab.push(1);
                exp += LD;
            }
        }
        let mut r = BigDecimal {
            sign: a_sign,
            exp,
            limbs: tab,
        };
        let ret = r.normalize_and_round_prec(prec, format);
        (r, ret)
    }
}

/// libbf's `bfdec_mul`.
fn mul_internal(
    a: &BigDecimal,
    b: &BigDecimal,
    prec: u64,
    format: BigFormat,
) -> (BigDecimal, Status) {
    let (a, b) = if a.limbs.len() < b.limbs.len() {
        (b, a)
    } else {
        (a, b)
    };
    let r_sign = a.sign * b.sign;
    // Here b.len <= a.len.
    if b.limbs.is_empty() {
        if a.exp == RAW_EXP_NAN || b.exp == RAW_EXP_NAN {
            (BigDecimal::nan(), Status::empty())
        } else if a.exp == RAW_EXP_INF || b.exp == RAW_EXP_INF {
            if (a.exp == RAW_EXP_INF && b.exp == RAW_EXP_ZERO)
                || (a.exp == RAW_EXP_ZERO && b.exp == RAW_EXP_INF)
            {
                (BigDecimal::nan(), Status::INVALID_OP)
            } else {
                (BigDecimal::infinity(r_sign), Status::empty())
            }
        } else {
            (BigDecimal::zero(r_sign), Status::empty())
        }
    } else {
        let mut tab = vec![0_u64; a.limbs.len() + b.limbs.len()];
        mp_mul_basecase_dec(&mut tab, &a.limbs, &b.limbs);
        let mut r = BigDecimal {
            sign: r_sign,
            exp: a.exp + b.exp,
            limbs: tab,
        };
        let ret = r.normalize_and_round_prec(prec, format);
        (r, ret)
    }
}

/// libbf's `__bfdec_div`.
fn div_internal(
    a: &BigDecimal,
    b: &BigDecimal,
    prec: u64,
    format: BigFormat,
) -> (BigDecimal, Status) {
    let r_sign = a.sign * b.sign;
    if a.exp >= RAW_EXP_INF || b.exp >= RAW_EXP_INF {
        return if a.exp == RAW_EXP_NAN || b.exp == RAW_EXP_NAN {
            (BigDecimal::nan(), Status::empty())
        } else if a.exp == RAW_EXP_INF && b.exp == RAW_EXP_INF {
            (BigDecimal::nan(), Status::INVALID_OP)
        } else if a.exp == RAW_EXP_INF {
            (BigDecimal::infinity(r_sign), Status::empty())
        } else {
            (BigDecimal::zero(r_sign), Status::empty())
        };
    } else if a.exp == RAW_EXP_ZERO {
        return if b.exp == RAW_EXP_ZERO {
            (BigDecimal::nan(), Status::INVALID_OP)
        } else {
            (BigDecimal::zero(r_sign), Status::empty())
        };
    } else if b.exp == RAW_EXP_ZERO {
        return (BigDecimal::infinity(r_sign), Status::DIVIDE_ZERO);
    }

    let nb = b.limbs.len();
    let precl = if prec == BF_PREC_INF {
        // Infinite precision: return BF_ST_INVALID_OP if not an exact result.
        // The dividend is scaled by BASE^(n + nb - a.limbs.len()). With B the
        // divisor's limbs, A * BASE^d / B is an integer for an exact quotient
        // once 10^(19 * d) is a multiple of B / gcd(A, B) = 2^x * 5^y, and
        // x, y < 64 * nb as B < 2^(64 * nb).
        // UPSTREAM BUG: libbf has `nb + 1` limbs here ("XXX: check"), so that
        // d can be as small as nb, and misses exact quotients such as 1 / 2^60.
        let d = (64 * nb).div_ceil(LIMB_DIGITS);
        a.limbs.len() + d.saturating_sub(nb)
    } else if format.radix_point_precision {
        // Number of digits after the decimal point. The quotient is below
        // 10^(a.exp - b.exp + 1), so this gives `prec` digits after the
        // decimal point and at least 3 more for the rounding.
        let digits = (a.exp - b.exp).max(0) as u64 + 2 + prec + 2;
        digits.div_ceil(LIMB_DIGITS as u64) as usize
    } else {
        // Number of limbs of the quotient (2 extra digits for rounding).
        (prec + 2).div_ceil(LIMB_DIGITS as u64) as usize
    };
    let n = a.limbs.len().max(precl);

    let na = n + nb;
    let mut taba = vec![0_u64; na + 1];
    let d = na - a.limbs.len();
    taba[d..na].copy_from_slice(&a.limbs);
    let mut tab = vec![0_u64; n + 1];
    mp_div_dec(&mut tab, &mut taba, na, &b.limbs);
    // See if the remainder is non-zero.
    if taba[..nb].iter().any(|&t| t != 0) {
        if prec == BF_PREC_INF {
            return (BigDecimal::nan(), Status::INVALID_OP);
        }
        tab[0] |= 1;
    }
    let mut r = BigDecimal {
        sign: r_sign,
        exp: a.exp - b.exp + LD,
        limbs: tab,
    };
    let ret = r.normalize_and_round_prec(prec, format);
    (r, ret)
}

/// libbf's `bfdec_tdivremu`: `a` and `b` must be finite with `a >= 0` and `b
/// > 0`. Returns the integer `q = floor(a / b)` and `r = a - q * b`.
///
/// Like libbf, this works on the absolute values of `a` and `b` (libbf passes
/// shallow copies with cleared signs). Here the signs are left in place, which
/// gives the same quotient and remainder up to their signs, and cleared from
/// the results instead, so that neither operand has to be copied.
fn tdivremu(a: &BigDecimal, b: &BigDecimal) -> (BigDecimal, BigDecimal) {
    if cmpu(a, b) == Ordering::Less {
        let mut r = a.clone();
        r.sign = Sign::Positive;
        (BigDecimal::from_i64(0), r)
    } else {
        let rndz = internal(Rounding::TowardZero);
        let q = div_internal(
            a,
            b,
            0,
            BigFormat {
                radix_point_precision: true,
                ..rndz
            },
        )
        .0;
        let mut q = q;
        let r = mul_internal(&q, b, BF_PREC_INF, rndz).0;
        let mut r = add_internal(a, &r, BF_PREC_INF, rndz, true).0;
        // Neither is NaN, and an exact zero from `RNDZ` is already positive.
        q.sign = Sign::Positive;
        r.sign = Sign::Positive;
        (q, r)
    }
}

/// libbf's `bfdec_divrem`: `mode` is the rounding mode of the quotient,
/// which is an integer. The remainder is rounded with `prec` and `format`
/// (`prec` can be `BF_PREC_INF`).
fn divrem(
    a: &BigDecimal,
    b: &BigDecimal,
    prec: u64,
    format: BigFormat,
    mode: DivRemMode,
) -> ((BigDecimal, BigDecimal), Status) {
    if a.limbs.is_empty() || b.limbs.is_empty() {
        let q = BigDecimal::zero(Sign::Positive);
        return if a.exp == RAW_EXP_NAN || b.exp == RAW_EXP_NAN {
            ((q, BigDecimal::nan()), Status::empty())
        } else if a.exp == RAW_EXP_INF || b.exp == RAW_EXP_ZERO {
            ((q, BigDecimal::nan()), Status::INVALID_OP)
        } else {
            let mut r = a.clone();
            let ret = r.round_prec(prec, format);
            ((q, r), ret)
        };
    }

    let q_sign = a.sign * b.sign;
    let is_rndn = matches!(mode, DivRemMode::NearestEven | DivRemMode::NearestAway);
    let is_ceil = match mode {
        DivRemMode::TowardZero | DivRemMode::NearestEven | DivRemMode::NearestAway => false,
        DivRemMode::Floor => q_sign.is_negative(),
        DivRemMode::Ceil => !q_sign.is_negative(),
        DivRemMode::AwayFromZero => true,
        DivRemMode::Euclidean => a.sign.is_negative(),
    };

    // XXX: could improve to avoid having a large 'q'
    let (mut q, mut r) = tdivremu(a, b);

    if !r.limbs.is_empty() {
        let rndz = internal(Rounding::TowardZero);
        let do_sub_r = if is_rndn {
            let r1 = mul_internal(&r, &BigDecimal::from_i64(2), BF_PREC_INF, rndz).0;
            let res = cmpu(&r1, b);
            res == Ordering::Greater
                || (res == Ordering::Equal
                    && (mode == DivRemMode::NearestAway
                        // The exponent of a zero `q` wraps around as in C.
                        || get_digit(&q.limbs, (q.limbs.len() as i64 * LD).wrapping_sub(q.exp))
                            & 1
                            != 0))
        } else {
            is_ceil
        };
        if do_sub_r {
            q = add_internal(&q, &BigDecimal::from_i64(1), BF_PREC_INF, rndz, false).0;
            // `r - abs(b)`.
            r = add_internal(&r, b, BF_PREC_INF, rndz, !b.sign.is_negative()).0;
        }
    }

    r.sign = r.sign * a.sign;
    q.sign = q_sign;
    let ret = r.round_prec(prec, format);
    ((q, r), ret)
}

/// libbf's `bfdec_sqrt`.
fn sqrt_internal(a: &BigDecimal, prec: u64, format: BigFormat) -> (BigDecimal, Status) {
    if a.limbs.is_empty() {
        return if a.exp == RAW_EXP_NAN {
            (BigDecimal::nan(), Status::empty())
        } else if a.exp == RAW_EXP_INF && a.sign.is_negative() {
            (BigDecimal::nan(), Status::INVALID_OP)
        } else {
            (a.clone(), Status::empty())
        };
    }
    if a.sign.is_negative() || prec == BF_PREC_INF {
        return (BigDecimal::nan(), Status::INVALID_OP);
    }

    let prec1 = if format.radix_point_precision {
        (floor_div(a.exp + 1, 2).saturating_add(prec as i64)).max(1) as u64
    } else {
        prec
    };
    // Convert the mantissa to an integer with at least 2 * prec + 4 digits.
    let n = (2 * (prec1 + 2)).div_ceil(2 * LIMB_DIGITS as u64) as usize;
    let mut tab = vec![0_u64; n];
    let mut a1 = vec![0_u64; 2 * n];
    let a_len = a.limbs.len();
    let n1 = (2 * n).min(a_len);
    a1[2 * n - n1..].copy_from_slice(&a.limbs[a_len - n1..]);
    let mut res = if a.exp & 1 != 0 {
        mp_shr_dec(&mut a1, 1, 0) != 0
    } else {
        false
    };
    // Normalize so that a1 >= B^(2*n)/4. Not needed for n = 1 because
    // mp_sqrtrem2_dec already does it.
    let mut k = 0;
    if n > 1 {
        let mut v = a1[2 * n - 1];
        while v < BF_DEC_BASE / 4 {
            k += 1;
            v *= 4;
        }
        if k != 0 {
            mp_mul1_dec_in_place(&mut a1, 1 << (2 * k), 0);
        }
    }
    mp_sqrtrem_dec(&mut tab, &mut a1, n);
    if k != 0 {
        mp_div1_dec(&mut tab, 1 << k, 0);
    }
    if !res {
        res = a1[..n + 1].iter().any(|&t| t != 0);
    }
    if !res {
        res = a.limbs[..a_len - n1].iter().any(|&t| t != 0);
    }
    if res {
        tab[0] |= 1;
    }
    let mut r = BigDecimal {
        sign: Sign::Positive,
        exp: (a.exp + 1) >> 1,
        limbs: tab,
    };
    let ret = r.round_prec(prec, format);
    (r, ret)
}

impl fmt::Display for BigDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_nan() {
            return f.pad("NaN");
        }
        let mut buf = String::new();
        if self.sign.is_negative() {
            buf.push('-');
        }
        if self.is_infinite() {
            buf.push_str("inf");
        } else if self.is_zero() {
            buf.push('0');
        } else {
            // As many digits after the decimal point as there are. The lowest
            // limb is not zero.
            let mut low = self.limbs[0];
            let mut tz_digits = 0;
            while low.is_multiple_of(10) {
                low /= 10;
                tz_digits += 1;
            }
            let significant = self.limbs.len() as i64 * LD - tz_digits;
            let frac = (significant - self.exp).max(0) as u64;
            buf.push_str(&self.ftoa_frac(frac, Rounding::TowardZero));
        }
        f.pad(&buf)
    }
}

/// Parses a decimal floating-point literal.
///
/// Accepts the same syntax as [`BigDecimal::parse_decimal`].
///
/// ```
/// use libbeef::BigDecimal;
///
/// let v: BigDecimal = "3.14".parse().unwrap();
/// assert_eq!(v.to_decimal_string().unwrap(), "3.14");
/// ```
impl FromStr for BigDecimal {
    type Err = ParseFloatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_decimal(s)
    }
}

impl From<i8> for BigDecimal {
    fn from(value: i8) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<i16> for BigDecimal {
    fn from(value: i16) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<i32> for BigDecimal {
    fn from(value: i32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<i64> for BigDecimal {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<u64> for BigDecimal {
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl From<u8> for BigDecimal {
    fn from(value: u8) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<u16> for BigDecimal {
    fn from(value: u16) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<u32> for BigDecimal {
    fn from(value: u32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<i128> for BigDecimal {
    fn from(value: i128) -> Self {
        let mut r = Self::from(value.unsigned_abs());
        if value < 0 {
            r.sign = Sign::Negative;
        }
        r
    }
}

impl From<u128> for BigDecimal {
    /// Like libbf's `bfdec_set_ui` with three limbs.
    fn from(value: u128) -> Self {
        let base = u128::from(BF_DEC_BASE);
        let mut r = Self {
            sign: Sign::Positive,
            exp: 3 * LD,
            limbs: vec![
                (value % base) as u64,
                (value / base % base) as u64,
                (value / base / base) as u64,
            ],
        };
        r.normalize_and_round_prec(BF_PREC_INF, BigFormat::INTERNAL);
        r
    }
}

impl Default for BigDecimal {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for BigDecimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.exp {
            RAW_EXP_NAN => f.write_str("BigDecimal(NaN)"),
            RAW_EXP_INF => {
                if self.sign.is_negative() {
                    f.write_str("BigDecimal(-Inf)")
                } else {
                    f.write_str("BigDecimal(Inf)")
                }
            }
            RAW_EXP_ZERO => {
                if self.sign.is_negative() {
                    f.write_str("BigDecimal(-0)")
                } else {
                    f.write_str("BigDecimal(0)")
                }
            }
            _ => f
                .debug_struct("BigDecimal")
                .field("sign", &self.sign)
                .field("exp", &self.exp)
                .field("limbs", &self.limbs)
                .finish(),
        }
    }
}

impl PartialEq for BigDecimal {
    /// Numerical equality, as libbf's `bfdec_cmp_eq`: NaN is not equal to
    /// anything and the zeros are equal.
    fn eq(&self, other: &Self) -> bool {
        self.cmp_num(other) == Some(Ordering::Equal)
    }
}

/// Numerical ordering, as libbf's `bfdec_cmp_le` and `bfdec_cmp_lt`.
impl PartialOrd for BigDecimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.cmp_num(other)
    }
}

/// A decimal floating-point number with a format pinned at the type level.
///
/// Analogous to [`Float<F>`](crate::Float) for binary floats. The type
/// parameter `F` implements [`StaticFormat`] and determines precision and
/// rounding for arithmetic operations.
///
/// ```
/// use libbeef::decimal::Decimal;
/// use libbeef::formats::Decimal64;
/// use libbeef::BigDecimal;
///
/// let x = Decimal::<Decimal64>::from_big(BigDecimal::from_i64(10));
/// let y = Decimal::<Decimal64>::from_big(BigDecimal::from_i64(3));
/// let q = x.div(&y);
/// ```
pub struct Decimal<F> {
    value: BigDecimal,
    _format: PhantomData<F>,
}

impl<F> Clone for Decimal<F> {
    fn clone(&self) -> Self {
        Self::from_big(self.value.clone())
    }
}

impl<F> Decimal<F> {
    /// Creates a new `Decimal<F>` initialized to positive zero.
    pub const fn new() -> Self {
        Self::from_big(BigDecimal::new())
    }

    /// Wraps a [`BigDecimal`] in the typed `Decimal<F>` wrapper.
    pub const fn from_big(value: BigDecimal) -> Self {
        Self {
            value,
            _format: PhantomData,
        }
    }

    /// Unwraps this `Decimal<F>` into the underlying [`BigDecimal`].
    pub fn into_big(self) -> BigDecimal {
        self.value
    }

    /// Returns a reference to the underlying [`BigDecimal`].
    pub const fn as_big(&self) -> &BigDecimal {
        &self.value
    }

    /// Returns a mutable reference to the underlying [`BigDecimal`].
    pub const fn as_big_mut(&mut self) -> &mut BigDecimal {
        &mut self.value
    }

    /// Returns a NaN value in this format.
    ///
    /// Delegates to [`BigDecimal::nan`].
    ///
    /// ```
    /// use libbeef::Decimal;
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::nan();
    /// assert!(x.as_big().is_nan());
    /// ```
    pub const fn nan() -> Self {
        Self::from_big(BigDecimal::nan())
    }

    /// Returns an infinity with the given sign in this format.
    ///
    /// Delegates to [`BigDecimal::infinity`].
    ///
    /// ```
    /// use libbeef::{Decimal, Sign};
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::infinity(Sign::Positive);
    /// assert!(x.as_big().is_infinite());
    /// ```
    pub const fn infinity(sign: Sign) -> Self {
        Self::from_big(BigDecimal::infinity(sign))
    }

    /// Returns a zero with the given sign in this format.
    ///
    /// Delegates to [`BigDecimal::zero`].
    ///
    /// ```
    /// use libbeef::{Decimal, Sign};
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::zero(Sign::Negative);
    /// assert!(x.as_big().is_zero());
    /// ```
    pub const fn zero(sign: Sign) -> Self {
        Self::from_big(BigDecimal::zero(sign))
    }

    /// Creates a [`Decimal`] from a signed 64-bit integer.
    ///
    /// Delegates to [`BigDecimal::from_i64`].
    ///
    /// ```
    /// use libbeef::Decimal;
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::from_i64(42);
    /// assert_eq!(x.as_big().get_int32(), Some(42));
    /// ```
    pub fn from_i64(value: i64) -> Self {
        Self::from_big(BigDecimal::from_i64(value))
    }

    /// Creates a [`Decimal`] from a scaled signed 64-bit integer.
    ///
    /// The value represented is `coefficient * 10^(-scale)`. For example,
    /// `from_scaled_i64(314, 2)` produces `3.14`.
    ///
    /// Delegates to [`BigDecimal::from_scaled_i64`].
    ///
    /// ```
    /// use libbeef::Decimal;
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::from_scaled_i64(314, 2);
    /// assert_eq!(x.as_big().to_decimal_string(), Some("3.14".into()));
    /// ```
    pub fn from_scaled_i64(coefficient: i64, scale: i32) -> Self {
        Self::from_big(BigDecimal::from_scaled_i64(coefficient, scale))
    }

    /// Converts this `Decimal<F>` into a `Decimal<G>` with a different format type.
    /// Does not re-round the value.
    pub fn into_format<G>(self) -> Decimal<G> {
        Decimal::from_big(self.value)
    }

    /// Creates a [`Decimal`] from an unsigned 64-bit integer.
    ///
    /// Delegates to [`BigDecimal::from_u64`].
    pub fn from_u64(value: u64) -> Self {
        Self::from_big(BigDecimal::from_u64(value))
    }

    /// Compares the absolute values of `self` and `rhs`.
    /// Delegates to [`BigDecimal::cmp_abs`]. Corresponds to `bfdec_cmpu` in libbf.
    pub fn cmp_abs(&self, rhs: &Self) -> Ordering {
        self.value.cmp_abs(&rhs.value)
    }

    /// Compares `self` and `rhs` numerically, returning `None` if either is NaN.
    /// Delegates to [`BigDecimal::cmp_num`]. Corresponds to `bfdec_cmp` in libbf.
    pub fn cmp_num(&self, rhs: &Self) -> Option<Ordering> {
        self.value.cmp_num(&rhs.value)
    }

    /// Total ordering comparison that orders all values including NaN.
    /// Delegates to [`BigDecimal::cmp_total`]. Corresponds to `bfdec_cmp_full` in libbf.
    pub fn cmp_total(&self, rhs: &Self) -> Ordering {
        self.value.cmp_total(&rhs.value)
    }

    /// Alias for [`cmp_total`](Self::cmp_total).
    /// Corresponds to `bfdec_cmp_full` in libbf.
    pub fn cmp_full(&self, rhs: &Self) -> Ordering {
        self.cmp_total(rhs)
    }
}

impl<F: StaticFormat> Decimal<F> {
    /// Adds two decimal values using the format's precision and rounding.
    ///
    /// Delegates to [`BigDecimal::add`]. Corresponds to `bfdec_add` in libbf.
    pub fn add(&self, rhs: &Self) -> Self {
        self.add_status(rhs).0
    }

    /// Adds two decimal values. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::add_status`]. Corresponds to `bfdec_add` in libbf.
    pub fn add_status(&self, rhs: &Self) -> (Self, Status) {
        let (value, status) = self.value.add_status(&rhs.value, F::FORMAT);
        (Self::from_big(value), status)
    }

    /// Subtracts `rhs` from this value using the format's precision and rounding.
    ///
    /// Delegates to [`BigDecimal::sub`]. Corresponds to `bfdec_sub` in libbf.
    pub fn sub(&self, rhs: &Self) -> Self {
        self.sub_status(rhs).0
    }

    /// Subtracts `rhs` from this value. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::sub_status`]. Corresponds to `bfdec_sub` in libbf.
    pub fn sub_status(&self, rhs: &Self) -> (Self, Status) {
        let (value, status) = self.value.sub_status(&rhs.value, F::FORMAT);
        (Self::from_big(value), status)
    }

    /// Multiplies two decimal values using the format's precision and rounding.
    ///
    /// Delegates to [`BigDecimal::mul`]. Corresponds to `bfdec_mul` in libbf.
    pub fn mul(&self, rhs: &Self) -> Self {
        self.mul_status(rhs).0
    }

    /// Multiplies two decimal values. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::mul_status`]. Corresponds to `bfdec_mul` in libbf.
    pub fn mul_status(&self, rhs: &Self) -> (Self, Status) {
        let (value, status) = self.value.mul_status(&rhs.value, F::FORMAT);
        (Self::from_big(value), status)
    }

    /// Divides this value by `rhs` using the format's precision and rounding.
    ///
    /// Delegates to [`BigDecimal::div`]. Corresponds to `bfdec_div` in libbf.
    pub fn div(&self, rhs: &Self) -> Self {
        self.div_status(rhs).0
    }

    /// Divides this value by `rhs`. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::div_status`]. Corresponds to `bfdec_div` in libbf.
    pub fn div_status(&self, rhs: &Self) -> (Self, Status) {
        let (value, status) = self.value.div_status(&rhs.value, F::FORMAT);
        (Self::from_big(value), status)
    }

    /// Computes the remainder of dividing this value by `rhs`.
    ///
    /// Delegates to [`BigDecimal::rem`]. Corresponds to `bfdec_rem` in libbf.
    pub fn rem(&self, rhs: &Self, mode: DivRemMode) -> Self {
        self.rem_status(rhs, mode).0
    }

    /// Computes the remainder of dividing this value by `rhs`. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::rem_status`]. Corresponds to `bfdec_rem` in libbf.
    pub fn rem_status(&self, rhs: &Self, mode: DivRemMode) -> (Self, Status) {
        let (value, status) = self.value.rem_status(&rhs.value, F::FORMAT, mode);
        (Self::from_big(value), status)
    }

    /// Rounds this value to the nearest integer according to the given rounding mode.
    ///
    /// Delegates to [`BigDecimal::rint`]. Corresponds to `bfdec_rint` in libbf.
    pub fn rint(&self, rounding: Rounding) -> Self {
        self.rint_status(rounding).0
    }

    /// Rounds this value to the nearest integer. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::rint_status`]. Corresponds to `bfdec_rint` in libbf.
    pub fn rint_status(&self, rounding: Rounding) -> (Self, Status) {
        let (value, status) = self.value.rint_status(rounding);
        (Self::from_big(value), status)
    }

    /// Squares this value (`self * self`) using the format's precision and rounding.
    ///
    /// See [`BigFloat::sqr`](crate::BigFloat::sqr) for why this method exists.
    ///
    /// ```
    /// use libbeef::Decimal;
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::from_i64(7);
    /// assert_eq!(x.sqr().as_big().get_int32(), Some(49));
    /// ```
    pub fn sqr(&self) -> Self {
        self.sqr_status().0
    }

    /// Squares this value, returning the status flags as well.
    ///
    /// See [`BigFloat::sqr_status`](crate::BigFloat::sqr_status) for why this method exists.
    ///
    /// ```
    /// use libbeef::Decimal;
    /// use libbeef::formats::Decimal64;
    ///
    /// let x = Decimal::<Decimal64>::from_i64(7);
    /// let (result, status) = x.sqr_status();
    /// assert_eq!(result.as_big().get_int32(), Some(49));
    /// ```
    pub fn sqr_status(&self) -> (Self, Status) {
        let (value, status) = self.value.sqr_status(F::FORMAT);
        (Self::from_big(value), status)
    }

    /// Computes the square root using the format's precision and rounding.
    ///
    /// Delegates to [`BigDecimal::sqrt`]. Corresponds to `bfdec_sqrt` in libbf.
    pub fn sqrt(&self) -> Self {
        self.sqrt_status().0
    }

    /// Computes the square root. Returns the status flags as well.
    ///
    /// Delegates to [`BigDecimal::sqrt_status`]. Corresponds to `bfdec_sqrt` in libbf.
    pub fn sqrt_status(&self) -> (Self, Status) {
        let (value, status) = self.value.sqrt_status(F::FORMAT);
        (Self::from_big(value), status)
    }
}

impl<F: StaticFormat> FromStr for Decimal<F> {
    type Err = ParseFloatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        BigDecimal::parse_full(s, F::FORMAT).map(Self::from_big)
    }
}

impl<F> Default for Decimal<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F> fmt::Debug for Decimal<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Decimal").field(&self.value).finish()
    }
}

impl<F> fmt::Display for Decimal<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.value, f)
    }
}

impl<F> fmt::LowerExp for Decimal<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerExp::fmt(&self.value, f)
    }
}

impl<F> fmt::UpperExp for Decimal<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::UpperExp::fmt(&self.value, f)
    }
}

impl<F> PartialEq for Decimal<F> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<F> PartialOrd for Decimal<F> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<F> From<u64> for Decimal<F> {
    fn from(value: u64) -> Self {
        Self::from_u64(value)
    }
}

impl<F> From<BigDecimal> for Decimal<F> {
    fn from(value: BigDecimal) -> Self {
        Self::from_big(value)
    }
}

impl<F> From<Decimal<F>> for BigDecimal {
    fn from(value: Decimal<F>) -> Self {
        value.into_big()
    }
}

impl<F: StaticFormat> Add for Decimal<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Decimal::add(&self, &rhs)
    }
}

impl<F: StaticFormat> AddAssign for Decimal<F> {
    fn add_assign(&mut self, rhs: Self) {
        *self = Decimal::add(self, &rhs);
    }
}

impl<F: StaticFormat> Sub for Decimal<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Decimal::sub(&self, &rhs)
    }
}

impl<F: StaticFormat> SubAssign for Decimal<F> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = Decimal::sub(self, &rhs);
    }
}

impl<F: StaticFormat> Mul for Decimal<F> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Decimal::mul(&self, &rhs)
    }
}

impl<F: StaticFormat> MulAssign for Decimal<F> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = Decimal::mul(self, &rhs);
    }
}

impl<F: StaticFormat> Div for Decimal<F> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        Decimal::div(&self, &rhs)
    }
}

impl<F: StaticFormat> DivAssign for Decimal<F> {
    fn div_assign(&mut self, rhs: Self) {
        *self = Decimal::div(self, &rhs);
    }
}

impl<F: StaticFormat> Rem for Decimal<F> {
    type Output = Self;

    fn rem(self, rhs: Self) -> Self::Output {
        Decimal::rem(&self, &rhs, DivRemMode::TowardZero)
    }
}

impl<F: StaticFormat> RemAssign for Decimal<F> {
    fn rem_assign(&mut self, rhs: Self) {
        *self = Decimal::rem(self, &rhs, DivRemMode::TowardZero);
    }
}

impl<F> From<i8> for Decimal<F> {
    fn from(value: i8) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<i16> for Decimal<F> {
    fn from(value: i16) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<i32> for Decimal<F> {
    fn from(value: i32) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<i64> for Decimal<F> {
    fn from(value: i64) -> Self {
        Self::from_big(BigDecimal::from_i64(value))
    }
}

impl<F> From<u8> for Decimal<F> {
    fn from(value: u8) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<u16> for Decimal<F> {
    fn from(value: u16) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<u32> for Decimal<F> {
    fn from(value: u32) -> Self {
        Self::from_big(BigDecimal::from_i64(i64::from(value)))
    }
}

impl<F> From<i128> for Decimal<F> {
    fn from(value: i128) -> Self {
        Self::from_big(BigDecimal::from(value))
    }
}

impl<F> From<u128> for Decimal<F> {
    fn from(value: u128) -> Self {
        Self::from_big(BigDecimal::from(value))
    }
}

impl<F> Neg for Decimal<F> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::from_big(self.value.neg())
    }
}
