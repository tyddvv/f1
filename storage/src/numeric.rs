#![allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]

//! PostgreSQL-style exact arbitrary-precision `NUMERIC` / `DECIMAL` type.
//!
//! Mirrors PostgreSQL's `NumericVar` / `NumericLong` representation from
//! `src/backend/utils/adt/numeric.c`:
//! - Base `10_000` (`NBASE`), 4 decimal digits per `u16` digit (`DEC_DIGITS = 4`).
//! - Exact value (when finite):
//!   `sign * sum_{i=0}^{len-1}(digits[i] * 10_000^(weight - i))`.
//! - Leading and trailing zero base-10000 digits are stripped.
//! - Stored on disk inside a tuple as a 4-byte-aligned varlena value with
//!   `HEAP_HASVARWIDTH` set in `t_infomask`.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

/// Base used for each stored digit (`NBASE = 10_000`).
pub const NBASE: u32 = 10_000;

/// Number of decimal digits packed into a single base-10000 digit.
pub const DEC_DIGITS: usize = 4;

/// Maximum display scale (`dscale`) stored in the 14-bit field.
pub const NUMERIC_DSCALE_MAX: u16 = 0x3FFF;

/// Header flag bits for `n_header` (`sign` + special values), matching PostgreSQL.
const NUMERIC_POS: u16 = 0x0000;
const NUMERIC_NEG: u16 = 0x4000;
const NUMERIC_SPECIAL: u16 = 0xC000;
const NUMERIC_NAN: u16 = 0xC000;
const NUMERIC_PINF: u16 = 0xD000;
const NUMERIC_NINF: u16 = 0xF000;
const NUMERIC_HEADER_MASK: u16 = 0xF000;

/// Sign / special-value classification of a [`Numeric`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericSign {
    /// Positive or zero finite number.
    Positive,
    /// Negative finite number.
    Negative,
    /// IEEE-style `NaN`.
    NaN,
    /// Positive infinity (`Infinity`).
    PosInf,
    /// Negative infinity (`-Infinity`).
    NegInf,
}

/// Errors produced when parsing, decoding, or operating on a [`Numeric`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumericError {
    /// Input string is not a valid decimal number.
    InvalidFormat(String),
    /// Encoded byte buffer is too short or malformed.
    Truncated {
        /// Minimum bytes required.
        expected: usize,
        /// Bytes actually present.
        actual: usize,
    },
    /// A stored base-10000 digit is `>= 10_000`.
    InvalidDigit(u16),
    /// Display scale exceeds the 14-bit maximum (`16_383`).
    ScaleOverflow(usize),
    /// Undefined arithmetic operation (e.g. `Infinity + (-Infinity)`).
    UndefinedOperation,
}

impl fmt::Display for NumericError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumericError::InvalidFormat(s) => write!(f, "invalid numeric literal: {s:?}"),
            NumericError::Truncated { expected, actual } => {
                write!(
                    f,
                    "numeric truncated: expected at least {expected} bytes, got {actual}"
                )
            }
            NumericError::InvalidDigit(d) => write!(f, "invalid base-10000 digit: {d}"),
            NumericError::ScaleOverflow(s) => {
                write!(f, "numeric dscale {s} exceeds max {NUMERIC_DSCALE_MAX}")
            }
            NumericError::UndefinedOperation => write!(f, "undefined numeric operation"),
        }
    }
}

impl std::error::Error for NumericError {}

/// Exact arbitrary-precision decimal number using PostgreSQL's base-10000 layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Numeric {
    /// Sign or special value classification.
    pub sign: NumericSign,
    /// Exponent of `digits[0]` in base `10_000`.
    pub weight: i16,
    /// Display scale (decimal digits after the decimal point).
    pub dscale: u16,
    /// Base-10000 digits, each in `0..=9999` (no leading/trailing zero groups).
    pub digits: Vec<u16>,
}

impl Numeric {
    /// Returns zero with the requested display scale (`dscale`).
    pub const fn zero(dscale: u16) -> Self {
        Self {
            sign: NumericSign::Positive,
            weight: 0,
            dscale,
            digits: Vec::new(),
        }
    }

    /// Returns `NaN`.
    pub const fn nan() -> Self {
        Self {
            sign: NumericSign::NaN,
            weight: 0,
            dscale: 0,
            digits: Vec::new(),
        }
    }

    /// Returns positive infinity.
    pub const fn pos_inf() -> Self {
        Self {
            sign: NumericSign::PosInf,
            weight: 0,
            dscale: 0,
            digits: Vec::new(),
        }
    }

    /// Returns negative infinity.
    pub const fn neg_inf() -> Self {
        Self {
            sign: NumericSign::NegInf,
            weight: 0,
            dscale: 0,
            digits: Vec::new(),
        }
    }

    /// Returns `true` if this value is finite (not `NaN`, `+Inf`, or `-Inf`).
    pub const fn is_finite(&self) -> bool {
        matches!(self.sign, NumericSign::Positive | NumericSign::Negative)
    }

    /// Returns `true` if this finite value is numerically zero.
    pub fn is_zero(&self) -> bool {
        self.is_finite() && self.digits.is_empty()
    }

    /// Parses an exact decimal string without going through IEEE-754 floats.
    pub fn parse(input: &str) -> Result<Self, NumericError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(NumericError::InvalidFormat(input.to_string()));
        }
        if s.eq_ignore_ascii_case("nan") {
            return Ok(Self::nan());
        }
        if s.eq_ignore_ascii_case("infinity") || s.eq_ignore_ascii_case("+infinity") || s == "inf" {
            return Ok(Self::pos_inf());
        }
        if s.eq_ignore_ascii_case("-infinity") || s == "-inf" {
            return Ok(Self::neg_inf());
        }

        let (negative, rest) = if let Some(stripped) = s.strip_prefix('-') {
            (true, stripped)
        } else if let Some(stripped) = s.strip_prefix('+') {
            (false, stripped)
        } else {
            (false, s)
        };

        let mut parts = rest.split('.');
        let int_part = parts.next().unwrap_or("");
        let frac_part = parts.next();
        if parts.next().is_some() {
            return Err(NumericError::InvalidFormat(input.to_string()));
        }

        let frac_str = frac_part.unwrap_or("");
        if (int_part.is_empty() && frac_str.is_empty())
            || !int_part.bytes().all(|b| b.is_ascii_digit())
            || !frac_str.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(NumericError::InvalidFormat(input.to_string()));
        }

        if frac_str.len() > NUMERIC_DSCALE_MAX as usize {
            return Err(NumericError::ScaleOverflow(frac_str.len()));
        }
        let dscale = frac_str.len() as u16;

        // Pad integer part on the left and fractional part on the right to multiples of 4.
        let int_pad = (DEC_DIGITS - (int_part.len() % DEC_DIGITS)) % DEC_DIGITS;
        let frac_pad = (DEC_DIGITS - (frac_str.len() % DEC_DIGITS)) % DEC_DIGITS;

        let int_groups = (int_part.len() + int_pad) / DEC_DIGITS;
        let mut padded =
            String::with_capacity(int_pad + int_part.len() + frac_str.len() + frac_pad);
        for _ in 0..int_pad {
            padded.push('0');
        }
        padded.push_str(int_part);
        padded.push_str(frac_str);
        for _ in 0..frac_pad {
            padded.push('0');
        }

        let total_groups = padded.len() / DEC_DIGITS;
        let mut digits = Vec::with_capacity(total_groups);
        for i in 0..total_groups {
            let chunk = &padded[i * DEC_DIGITS..(i + 1) * DEC_DIGITS];
            let val: u16 = chunk
                .parse()
                .map_err(|_| NumericError::InvalidFormat(input.to_string()))?;
            digits.push(val);
        }

        let mut weight = int_groups as i32 - 1;
        let mut num = Self {
            sign: if negative {
                NumericSign::Negative
            } else {
                NumericSign::Positive
            },
            weight: weight.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            dscale,
            digits,
        };
        num.normalize_with_weight(&mut weight);
        Ok(num)
    }

    fn normalize_with_weight(&mut self, weight: &mut i32) {
        let mut start = 0;
        while start < self.digits.len() && self.digits[start] == 0 {
            start += 1;
            *weight -= 1;
        }
        if start > 0 {
            self.digits.drain(0..start);
        }
        while let Some(&0) = self.digits.last() {
            self.digits.pop();
        }
        if self.digits.is_empty() {
            self.sign = NumericSign::Positive;
            self.weight = 0;
        } else {
            self.weight = (*weight).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        }
    }

    /// Returns the negated value (preserving `NaN` and `0`).
    #[must_use]
    pub fn neg(&self) -> Self {
        let mut out = self.clone();
        out.sign = match self.sign {
            NumericSign::Positive if !self.is_zero() => NumericSign::Negative,
            NumericSign::Negative => NumericSign::Positive,
            NumericSign::PosInf => NumericSign::NegInf,
            NumericSign::NegInf => NumericSign::PosInf,
            other => other,
        };
        out
    }

    /// Exact decimal addition (no IEEE-754 rounding errors: `0.1 + 0.2 == 0.3`).
    pub fn add(&self, other: &Self) -> Result<Self, NumericError> {
        match (self.sign, other.sign) {
            (NumericSign::NaN, _) | (_, NumericSign::NaN) => return Ok(Self::nan()),
            (NumericSign::PosInf, NumericSign::NegInf)
            | (NumericSign::NegInf, NumericSign::PosInf) => {
                return Err(NumericError::UndefinedOperation);
            }
            (NumericSign::PosInf, _) | (_, NumericSign::PosInf) => return Ok(Self::pos_inf()),
            (NumericSign::NegInf, _) | (_, NumericSign::NegInf) => return Ok(Self::neg_inf()),
            _ => {}
        }

        let dscale = self.dscale.max(other.dscale);
        if self.is_zero() {
            let mut out = other.clone();
            out.dscale = dscale;
            return Ok(out);
        }
        if other.is_zero() {
            let mut out = self.clone();
            out.dscale = dscale;
            return Ok(out);
        }

        if self.sign == other.sign {
            let (mut weight, digits) = add_abs(self, other);
            let mut out = Self {
                sign: self.sign,
                weight: 0,
                dscale,
                digits,
            };
            out.normalize_with_weight(&mut weight);
            Ok(out)
        } else {
            match cmp_abs(self, other) {
                Ordering::Equal => Ok(Self::zero(dscale)),
                Ordering::Greater => {
                    let (mut weight, digits) = sub_abs(self, other);
                    let mut out = Self {
                        sign: self.sign,
                        weight: 0,
                        dscale,
                        digits,
                    };
                    out.normalize_with_weight(&mut weight);
                    Ok(out)
                }
                Ordering::Less => {
                    let (mut weight, digits) = sub_abs(other, self);
                    let mut out = Self {
                        sign: other.sign,
                        weight: 0,
                        dscale,
                        digits,
                    };
                    out.normalize_with_weight(&mut weight);
                    Ok(out)
                }
            }
        }
    }

    /// Encodes this `Numeric` into PostgreSQL-style binary bytes (without varlena length prefix).
    ///
    /// Layout:
    /// - Special values (`NaN`, `+Inf`, `-Inf`): 2 bytes (`n_header`).
    /// - Finite values: `n_header` (2 B) + `n_weight` (2 B LE) + `digits` (`2 * N` B LE).
    pub fn encode(&self) -> Vec<u8> {
        let header: u16 = match self.sign {
            NumericSign::NaN => return NUMERIC_NAN.to_le_bytes().to_vec(),
            NumericSign::PosInf => return NUMERIC_PINF.to_le_bytes().to_vec(),
            NumericSign::NegInf => return NUMERIC_NINF.to_le_bytes().to_vec(),
            NumericSign::Positive => NUMERIC_POS | (self.dscale & NUMERIC_DSCALE_MAX),
            NumericSign::Negative => NUMERIC_NEG | (self.dscale & NUMERIC_DSCALE_MAX),
        };

        let mut buf = Vec::with_capacity(4 + self.digits.len() * 2);
        buf.extend_from_slice(&header.to_le_bytes());
        buf.extend_from_slice(&self.weight.to_le_bytes());
        for &d in &self.digits {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf
    }

    /// Decodes a `Numeric` from bytes produced by [`Numeric::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, NumericError> {
        if bytes.len() < 2 {
            return Err(NumericError::Truncated {
                expected: 2,
                actual: bytes.len(),
            });
        }
        let header = u16::from_le_bytes(bytes[0..2].try_into().unwrap());
        if (header & NUMERIC_SPECIAL) == NUMERIC_SPECIAL {
            return match header {
                NUMERIC_NAN => Ok(Self::nan()),
                NUMERIC_PINF => Ok(Self::pos_inf()),
                NUMERIC_NINF => Ok(Self::neg_inf()),
                _ => Err(NumericError::InvalidFormat(format!("0x{header:04x}"))),
            };
        }

        #[allow(clippy::manual_is_multiple_of)]
        if bytes.len() < 4 || (bytes.len() - 4) % 2 != 0 {
            return Err(NumericError::Truncated {
                expected: 4,
                actual: bytes.len(),
            });
        }

        let sign = if (header & NUMERIC_HEADER_MASK) == NUMERIC_NEG {
            NumericSign::Negative
        } else {
            NumericSign::Positive
        };
        let dscale = header & NUMERIC_DSCALE_MAX;
        let weight = i16::from_le_bytes(bytes[2..4].try_into().unwrap());

        let num_digits = (bytes.len() - 4) / 2;
        let mut digits = Vec::with_capacity(num_digits);
        for i in 0..num_digits {
            let off = 4 + i * 2;
            let d = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
            if d as u32 >= NBASE {
                return Err(NumericError::InvalidDigit(d));
            }
            digits.push(d);
        }

        Ok(Self {
            sign,
            weight,
            dscale,
            digits,
        })
    }

    fn digit_at(&self, exp: i32) -> u16 {
        let idx = i32::from(self.weight) - exp;
        if idx < 0 {
            return 0;
        }
        self.digits.get(idx as usize).copied().unwrap_or(0)
    }
}

impl FromStr for Numeric {
    type Err = NumericError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for Numeric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.sign {
            NumericSign::NaN => return write!(f, "NaN"),
            NumericSign::PosInf => return write!(f, "Infinity"),
            NumericSign::NegInf => return write!(f, "-Infinity"),
            NumericSign::Negative => write!(f, "-")?,
            NumericSign::Positive => {}
        }

        if self.digits.is_empty() || self.weight < 0 {
            write!(f, "0")?;
        } else {
            let first = self.digits[0];
            write!(f, "{first}")?;
            for exp in (0..i32::from(self.weight)).rev() {
                write!(f, "{:04}", self.digit_at(exp))?;
            }
        }

        if self.dscale > 0 {
            write!(f, ".")?;
            let groups = (self.dscale as usize).div_ceil(DEC_DIGITS);
            let mut frac = String::with_capacity(groups * DEC_DIGITS);
            for g in 1..=groups {
                let exp = -(g as i32);
                let d = self.digit_at(exp);
                let chunk = format!("{d:04}");
                frac.push_str(&chunk);
            }
            frac.truncate(self.dscale as usize);
            write!(f, "{frac}")?;
        }

        Ok(())
    }
}

fn exponent_range(a: &Numeric, b: &Numeric) -> (i32, i32) {
    let a_min = i32::from(a.weight) - a.digits.len() as i32 + 1;
    let b_min = i32::from(b.weight) - b.digits.len() as i32 + 1;
    let max_exp = i32::from(a.weight).max(i32::from(b.weight));
    let min_exp = a_min.min(b_min);
    (min_exp, max_exp)
}

fn cmp_abs(a: &Numeric, b: &Numeric) -> Ordering {
    if a.is_zero() && b.is_zero() {
        return Ordering::Equal;
    }
    if a.is_zero() {
        return Ordering::Less;
    }
    if b.is_zero() {
        return Ordering::Greater;
    }
    if a.weight != b.weight {
        return a.weight.cmp(&b.weight);
    }
    let len = a.digits.len().max(b.digits.len());
    for i in 0..len {
        let da = a.digits.get(i).copied().unwrap_or(0);
        let db = b.digits.get(i).copied().unwrap_or(0);
        if da != db {
            return da.cmp(&db);
        }
    }
    Ordering::Equal
}

fn add_abs(a: &Numeric, b: &Numeric) -> (i32, Vec<u16>) {
    let (min_exp, max_exp) = exponent_range(a, b);
    let mut rev = Vec::with_capacity((max_exp - min_exp + 2) as usize);
    let mut carry: u32 = 0;

    for exp in min_exp..=max_exp {
        let sum = u32::from(a.digit_at(exp)) + u32::from(b.digit_at(exp)) + carry;
        if sum >= NBASE {
            rev.push((sum - NBASE) as u16);
            carry = 1;
        } else {
            rev.push(sum as u16);
            carry = 0;
        }
    }

    let mut weight = max_exp;
    if carry > 0 {
        rev.push(carry as u16);
        weight += 1;
    }
    rev.reverse();
    (weight, rev)
}

fn sub_abs(a: &Numeric, b: &Numeric) -> (i32, Vec<u16>) {
    // Caller guarantees |a| > |b|.
    let (min_exp, max_exp) = exponent_range(a, b);
    let mut rev = Vec::with_capacity((max_exp - min_exp + 1) as usize);
    let mut borrow: i32 = 0;

    for exp in min_exp..=max_exp {
        let mut diff = i32::from(a.digit_at(exp)) - i32::from(b.digit_at(exp)) - borrow;
        if diff < 0 {
            diff += NBASE as i32;
            borrow = 1;
        } else {
            borrow = 0;
        }
        rev.push(diff as u16);
    }

    rev.reverse();
    (max_exp, rev)
}
