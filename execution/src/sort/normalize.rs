//! Order-preserving key normalization for sorting (`SortKeyValue`).
//!
//! Encodes typed SQL values (booleans, signed integers, IEEE-754 floats,
//! variable-length byte/text strings, case-insensitive locale-folded text, and
//! `NULL`s) — including multi-column composite sort keys with mixed `ASC`/`DESC`
//! and `NULLS FIRST`/`NULLS LAST` — into a single byte vector whose unsigned
//! lexicographic (`memcmp`) order matches the exact logical sort order.

use crate::sort::tuplesort::{NullsOrder, SortDirection};

/// Typed SQL sort key value supporting order-preserving binary normalization.
#[derive(Debug, Clone, PartialEq)]
pub enum SortKeyValue {
    /// SQL `NULL`.
    Null,
    /// SQL `BOOLEAN` (`false < true`).
    Bool(bool),
    /// SQL `INT4` (32-bit signed integer).
    Int32(i32),
    /// SQL `INT8` (64-bit signed integer).
    Int64(i64),
    /// SQL `FLOAT8` (IEEE-754 double; `-0.0 == +0.0`, `NaN` sorts highest like PostgreSQL).
    Float64(f64),
    /// Raw `BYTEA` / `C`-collation `TEXT`.
    Bytes(Vec<u8>),
    /// ASCII case-insensitive normalized text (mirrors `strxfrm`/ICU collation sort keys).
    AsciiCaseInsensitive(String),
}

/// Normalizes a single [`SortKeyValue`] into an optional byte key whose raw
/// ascending byte order matches `(direction, nulls)`.
///
/// Returns `None` for [`SortKeyValue::Null`] so [`crate::sort::Tuplesort`]
/// handles null placement natively.
pub fn normalize_single_key(val: &SortKeyValue, direction: SortDirection) -> Option<Vec<u8>> {
    if matches!(val, SortKeyValue::Null) {
        return None;
    }
    let mut buf = Vec::new();
    encode_value_ascending(val, &mut buf, false);
    if direction == SortDirection::Desc {
        for b in &mut buf {
            *b = !*b;
        }
    }
    Some(buf)
}

/// Normalizes a multi-column composite sort key (e.g.
/// `ORDER BY col1 ASC NULLS LAST, col2 DESC NULLS FIRST`) into a single
/// unsigned-lexicographic byte vector.
///
/// Comparing two outputs of `normalize_composite_key` with plain `Ord::cmp`
/// (or feeding them to [`crate::sort::Tuplesort`] with `SortDirection::Asc`)
/// preserves the exact per-column direction, null ordering, and variable-length
/// boundaries without prefix ambiguity.
pub fn normalize_composite_key(cols: &[(&SortKeyValue, SortDirection, NullsOrder)]) -> Vec<u8> {
    let mut out = Vec::new();
    for &(val, dir, nulls) in cols {
        if matches!(val, SortKeyValue::Null) {
            let tag = match nulls {
                NullsOrder::NullsFirst => 0x00u8,
                NullsOrder::NullsLast => 0xFFu8,
            };
            out.push(tag);
        } else {
            out.push(0x80u8);
            let start = out.len();
            encode_value_ascending(val, &mut out, true);
            if dir == SortDirection::Desc {
                for b in &mut out[start..] {
                    *b = !*b;
                }
            }
        }
    }
    out
}

fn encode_value_ascending(val: &SortKeyValue, out: &mut Vec<u8>, composite: bool) {
    match val {
        SortKeyValue::Null => {}
        SortKeyValue::Bool(b) => out.push(u8::from(*b)),
        SortKeyValue::Int32(v) => {
            let flipped = v.cast_unsigned() ^ 0x8000_0000;
            out.extend_from_slice(&flipped.to_be_bytes());
        }
        SortKeyValue::Int64(v) => {
            let flipped = v.cast_unsigned() ^ 0x8000_0000_0000_0000;
            out.extend_from_slice(&flipped.to_be_bytes());
        }
        SortKeyValue::Float64(v) => {
            let encoded = encode_f64_ordered(*v);
            out.extend_from_slice(&encoded.to_be_bytes());
        }
        SortKeyValue::Bytes(bytes) => {
            if composite {
                encode_escaped_bytes(bytes, out);
            } else {
                out.extend_from_slice(bytes);
            }
        }
        SortKeyValue::AsciiCaseInsensitive(s) => {
            // Normalize ASCII letters to lowercase for primary collation order,
            // matching how strxfrm/ICU produces binary-comparable sort keys.
            let lowered: Vec<u8> = s.bytes().map(|b| b.to_ascii_lowercase()).collect();
            if composite {
                encode_escaped_bytes(&lowered, out);
            } else {
                out.extend_from_slice(&lowered);
            }
        }
    }
}

/// Encodes an IEEE-754 `f64` into a `u64` whose unsigned order matches
/// PostgreSQL's `float8` total order (`-Inf < negatives < -0.0 == +0.0 < positives < +Inf < NaN`).
#[inline]
fn encode_f64_ordered(v: f64) -> u64 {
    if v.is_nan() {
        return u64::MAX;
    }
    // Normalize -0.0 to +0.0 so they compare equal.
    let canonical = if v == 0.0 { 0.0f64 } else { v };
    let bits = canonical.to_bits();
    if (bits & 0x8000_0000_0000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    }
}

/// Escaped zero-terminated byte encoding for variable-length composite columns:
/// escapes `0x00` as `[0x00, 0xFF]` and terminates with `[0x00, 0x00]`,
/// preserving exact lexicographic order across arbitrary embedded NUL bytes.
fn encode_escaped_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        if b == 0x00 {
            out.push(0x00);
            out.push(0xFF);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}
