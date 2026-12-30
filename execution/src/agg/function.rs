//! SQL aggregate value types, aggregate specifications, and per-group
//! transition states (`AggStatePerTrans` / `AggStatePerGroup` in
//! `src/backend/executor/nodeAgg.c`).

use crate::sort::{NullsOrder, SortDirection, SortKeyValue};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::io::{self, Read, Write};

/// Runtime SQL value used for grouping keys and aggregate inputs/outputs.
///
/// Follows PostgreSQL `GROUP BY` / `ORDER BY` equality & ordering semantics:
/// - `-0.0 == +0.0`
/// - `NaN == NaN` and `NaN` sorts greater than `+Infinity`
/// - `NULL == NULL` for grouping equality
#[derive(Debug, Clone)]
pub enum AggValue {
    /// SQL `NULL`.
    Null,
    /// SQL `INT8` (64-bit signed integer).
    Int64(i64),
    /// SQL `FLOAT8` (IEEE-754 double).
    Float64(f64),
    /// SQL `TEXT`.
    Text(String),
    /// SQL `BYTEA`.
    Bytes(Vec<u8>),
}

impl AggValue {
    /// Canonical bit representation for `f64` (`-0.0` -> `+0.0`, any `NaN` -> canonical `NaN`).
    #[inline]
    fn canonical_f64_bits(v: f64) -> u64 {
        if v.is_nan() {
            0x7ff8_0000_0000_0000u64
        } else if v == 0.0 {
            0.0f64.to_bits()
        } else {
            v.to_bits()
        }
    }

    /// PostgreSQL total order for `f64` (`-Inf < negatives < 0.0 < positives < +Inf < NaN`).
    #[inline]
    fn cmp_f64(a: f64, b: f64) -> Ordering {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => {
                let ca = if a == 0.0 { 0.0 } else { a };
                let cb = if b == 0.0 { 0.0 } else { b };
                ca.partial_cmp(&cb).unwrap_or(Ordering::Equal)
            }
        }
    }

    /// Converts this value into a [`SortKeyValue`] for order-preserving key
    /// normalization in [`crate::sort::Tuplesort`].
    pub fn to_sort_key_value(&self) -> SortKeyValue {
        match self {
            Self::Null => SortKeyValue::Null,
            Self::Int64(v) => SortKeyValue::Int64(*v),
            Self::Float64(v) => SortKeyValue::Float64(*v),
            Self::Text(s) => SortKeyValue::Bytes(s.as_bytes().to_vec()),
            Self::Bytes(b) => SortKeyValue::Bytes(b.clone()),
        }
    }

    /// Estimated heap + stack memory usage in bytes (for `work_mem` accounting).
    pub fn mem_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::Text(s) => s.len(),
                Self::Bytes(b) => b.len(),
                Self::Null | Self::Int64(_) | Self::Float64(_) => 0,
            }
    }

    /// Converts numeric values to `f64` for `AVG` / mixed `SUM`.
    #[allow(clippy::cast_precision_loss)]
    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int64(v) => Some(*v as f64),
            Self::Float64(v) => Some(*v),
            Self::Null | Self::Text(_) | Self::Bytes(_) => None,
        }
    }
}

impl PartialEq for AggValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) => true,
            (Self::Int64(a), Self::Int64(b)) => a == b,
            (Self::Float64(a), Self::Float64(b)) => {
                Self::canonical_f64_bits(*a) == Self::canonical_f64_bits(*b)
            }
            (Self::Text(a), Self::Text(b)) => a == b,
            (Self::Bytes(a), Self::Bytes(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for AggValue {}

impl Hash for AggValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Null => {}
            Self::Int64(v) => v.hash(state),
            Self::Float64(v) => Self::canonical_f64_bits(*v).hash(state),
            Self::Text(s) => s.hash(state),
            Self::Bytes(b) => b.hash(state),
        }
    }
}

impl PartialOrd for AggValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AggValue {
    fn cmp(&self, other: &Self) -> Ordering {
        let rank = |v: &Self| match v {
            Self::Null => 0u8,
            Self::Int64(_) => 1,
            Self::Float64(_) => 2,
            Self::Text(_) => 3,
            Self::Bytes(_) => 4,
        };
        match (self, other) {
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Int64(a), Self::Int64(b)) => a.cmp(b),
            (Self::Float64(a), Self::Float64(b)) => Self::cmp_f64(*a, *b),
            (Self::Text(a), Self::Text(b)) => a.cmp(b),
            (Self::Bytes(a), Self::Bytes(b)) => a.cmp(b),
            _ => rank(self).cmp(&rank(other)),
        }
    }
}

/// Supported SQL aggregate functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggFunc {
    /// `COUNT(*)` — counts all rows including `NULL`s.
    CountStar,
    /// `COUNT(col)` — counts non-`NULL` values.
    Count,
    /// `COUNT(DISTINCT col)` — counts distinct non-`NULL` values.
    CountDistinct,
    /// `SUM(col)` — sums non-`NULL` numeric values (`Int64` or `Float64`).
    Sum,
    /// `AVG(col)` — arithmetic mean of non-`NULL` numeric values as `Float64`.
    Avg,
    /// `MIN(col)` — minimum non-`NULL` value.
    Min,
    /// `MAX(col)` — maximum non-`NULL` value.
    Max,
}

/// Specification of one aggregate expression in an [`crate::agg::AggNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AggSpec {
    /// Aggregate function to evaluate.
    pub func: AggFunc,
    /// Input column index (`None` for [`AggFunc::CountStar`]).
    pub col_idx: Option<usize>,
}

impl AggSpec {
    /// Convenience constructor for `COUNT(*)`.
    pub const fn count_star() -> Self {
        Self {
            func: AggFunc::CountStar,
            col_idx: None,
        }
    }

    /// Convenience constructor for a column aggregate (`COUNT`, `SUM`, `AVG`,
    /// `MIN`, `MAX`, `COUNT(DISTINCT)`).
    pub const fn new(func: AggFunc, col_idx: usize) -> Self {
        Self {
            func,
            col_idx: Some(col_idx),
        }
    }
}

/// Per-group running transition state (`AggStatePerGroupData` in `nodeAgg.c`).
#[derive(Debug, Clone)]
pub enum AggState {
    /// Running count for `COUNT(*)` / `COUNT(col)`.
    Count(i64),
    /// Distinct non-`NULL` set for `COUNT(DISTINCT col)`.
    CountDistinct(HashSet<AggValue>),
    /// Running sum (`None` until first non-`NULL` value arrives).
    Sum {
        /// Integer accumulator when all inputs so far are `Int64`.
        int_sum: i64,
        /// Floating accumulator used once any `Float64` is seen.
        float_sum: f64,
        /// Whether any `Float64` input was seen.
        is_float: bool,
        /// Whether at least one non-`NULL` input was seen.
        has_value: bool,
    },
    /// Running `(sum, count)` for `AVG(col)`.
    Avg {
        /// Running sum of non-`NULL` inputs.
        sum: f64,
        /// Number of non-`NULL` inputs.
        count: u64,
    },
    /// Running minimum value (`None` until first non-`NULL`).
    Min(Option<AggValue>),
    /// Running maximum value (`None` until first non-`NULL`).
    Max(Option<AggValue>),
}

impl AggState {
    /// Initializes an empty transition state for `func`.
    pub fn init(func: AggFunc) -> Self {
        match func {
            AggFunc::CountStar | AggFunc::Count => Self::Count(0),
            AggFunc::CountDistinct => Self::CountDistinct(HashSet::new()),
            AggFunc::Sum => Self::Sum {
                int_sum: 0,
                float_sum: 0.0,
                is_float: false,
                has_value: false,
            },
            AggFunc::Avg => Self::Avg { sum: 0.0, count: 0 },
            AggFunc::Min => Self::Min(None),
            AggFunc::Max => Self::Max(None),
        }
    }

    /// Advances the transition state with one input tuple (`advance_transition_function`).
    #[allow(clippy::cast_precision_loss)]
    pub fn advance(&mut self, spec: AggSpec, row: &[AggValue]) {
        if spec.func == AggFunc::CountStar {
            if let Self::Count(c) = self {
                *c += 1;
            }
            return;
        }

        let Some(idx) = spec.col_idx else {
            return;
        };
        let val = row.get(idx).unwrap_or(&AggValue::Null);
        if matches!(val, AggValue::Null) {
            return;
        }

        match self {
            Self::Count(c) => *c += 1,
            Self::CountDistinct(set) => {
                set.insert(val.clone());
            }
            Self::Sum {
                int_sum,
                float_sum,
                is_float,
                has_value,
            } => match val {
                AggValue::Int64(v) => {
                    *has_value = true;
                    if *is_float {
                        *float_sum += *v as f64;
                    } else {
                        *int_sum = int_sum.saturating_add(*v);
                    }
                }
                AggValue::Float64(v) => {
                    if !*is_float {
                        *float_sum = *int_sum as f64;
                        *is_float = true;
                    }
                    *has_value = true;
                    *float_sum += *v;
                }
                _ => {}
            },
            Self::Avg { sum, count } => {
                if let Some(v) = val.as_f64() {
                    *sum += v;
                    *count += 1;
                }
            }
            Self::Min(cur) => {
                if cur.as_ref().is_none_or(|existing| val < existing) {
                    *cur = Some(val.clone());
                }
            }
            Self::Max(cur) => {
                if cur.as_ref().is_none_or(|existing| val > existing) {
                    *cur = Some(val.clone());
                }
            }
        }
    }

    /// Combines a partial aggregate transition state from a parallel worker
    /// into `self` (`aggcombinefn` / `Finalize HashAggregate` in PostgreSQL).
    #[allow(clippy::cast_precision_loss)]
    pub fn combine(&mut self, other: &Self) {
        match (self, other) {
            (Self::Count(a), Self::Count(b)) => *a = a.saturating_add(*b),
            (Self::CountDistinct(a), Self::CountDistinct(b)) => {
                for v in b {
                    a.insert(v.clone());
                }
            }
            (
                Self::Sum {
                    int_sum: a_int,
                    float_sum: a_flt,
                    is_float: a_is_flt,
                    has_value: a_has,
                },
                Self::Sum {
                    int_sum: b_int,
                    float_sum: b_flt,
                    is_float: b_is_flt,
                    has_value: b_has,
                },
            ) => {
                if !*b_has {
                    return;
                }
                if !*a_has {
                    *a_int = *b_int;
                    *a_flt = *b_flt;
                    *a_is_flt = *b_is_flt;
                    *a_has = true;
                    return;
                }
                if *a_is_flt || *b_is_flt {
                    let av = if *a_is_flt { *a_flt } else { *a_int as f64 };
                    let bv = if *b_is_flt { *b_flt } else { *b_int as f64 };
                    *a_flt = av + bv;
                    *a_is_flt = true;
                } else {
                    *a_int = a_int.saturating_add(*b_int);
                }
            }
            (
                Self::Avg {
                    sum: a_sum,
                    count: a_cnt,
                },
                Self::Avg {
                    sum: b_sum,
                    count: b_cnt,
                },
            ) => {
                *a_sum += *b_sum;
                *a_cnt += *b_cnt;
            }
            (Self::Min(a), Self::Min(Some(b))) if a.as_ref().is_none_or(|cur| b < cur) => {
                *a = Some(b.clone());
            }
            (Self::Max(a), Self::Max(Some(b))) if a.as_ref().is_none_or(|cur| b > cur) => {
                *a = Some(b.clone());
            }
            _ => {}
        }
    }

    /// Finalizes the transition state into its scalar SQL output value
    /// (`finalize_aggregate`).
    #[allow(clippy::cast_precision_loss)]
    pub fn finalize(&self) -> AggValue {
        match self {
            Self::Count(c) => AggValue::Int64(*c),
            Self::CountDistinct(set) => {
                AggValue::Int64(i64::try_from(set.len()).unwrap_or(i64::MAX))
            }
            Self::Sum {
                int_sum,
                float_sum,
                is_float,
                has_value,
            } => {
                if !*has_value {
                    AggValue::Null
                } else if *is_float {
                    AggValue::Float64(*float_sum)
                } else {
                    AggValue::Int64(*int_sum)
                }
            }
            Self::Avg { sum, count } => {
                if *count == 0 {
                    AggValue::Null
                } else {
                    AggValue::Float64(*sum / (*count as f64))
                }
            }
            Self::Min(cur) | Self::Max(cur) => cur.clone().unwrap_or(AggValue::Null),
        }
    }

    /// Estimated memory footprint in bytes for `work_mem` accounting.
    pub fn mem_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match self {
                Self::CountDistinct(set) => set.iter().map(AggValue::mem_bytes).sum(),
                Self::Min(Some(v)) | Self::Max(Some(v)) => v.mem_bytes(),
                _ => 0,
            }
    }
}

/// Output row emitted by [`crate::agg::AggNode`]: grouping key values followed
/// by finalized aggregate values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRow {
    /// Grouping attribute values (`empty` for `AGG_PLAIN`).
    pub group_keys: Vec<AggValue>,
    /// Finalized aggregate results corresponding 1-to-1 with `aggs`.
    pub values: Vec<AggValue>,
}

/// Serializes a tuple row (`&[AggValue]`) into a compact length-prefixed binary
/// representation for spilling to disk (`HashAggregate` partitions / `Tuplesort`
/// payloads).
pub fn encode_row(row: &[AggValue]) -> Vec<u8> {
    let mut out = Vec::new();
    let _ = write_row(&mut out, row);
    out
}

/// Writes a serialized row directly into `writer`, returning bytes written.
pub fn write_row<W: Write>(writer: &mut W, row: &[AggValue]) -> io::Result<u64> {
    let mut written = 4u64;
    writer.write_all(&(row.len() as u32).to_le_bytes())?;
    for val in row {
        match val {
            AggValue::Null => {
                writer.write_all(&[0u8])?;
                written += 1;
            }
            AggValue::Int64(v) => {
                writer.write_all(&[1u8])?;
                writer.write_all(&v.to_le_bytes())?;
                written += 9;
            }
            AggValue::Float64(v) => {
                writer.write_all(&[2u8])?;
                writer.write_all(&v.to_bits().to_le_bytes())?;
                written += 9;
            }
            AggValue::Text(s) => {
                let bytes = s.as_bytes();
                writer.write_all(&[3u8])?;
                writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
                writer.write_all(bytes)?;
                written += 5 + bytes.len() as u64;
            }
            AggValue::Bytes(b) => {
                writer.write_all(&[4u8])?;
                writer.write_all(&(b.len() as u32).to_le_bytes())?;
                writer.write_all(b)?;
                written += 5 + b.len() as u64;
            }
        }
    }
    Ok(written)
}

/// Reads one binary-encoded row from `reader`, returning `Ok(None)` at EOF.
pub fn read_row<R: Read>(reader: &mut R) -> io::Result<Option<Vec<AggValue>>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let cols = u32::from_le_bytes(len_buf) as usize;
    let mut row = Vec::with_capacity(cols);
    for _ in 0..cols {
        let mut tag = [0u8; 1];
        reader.read_exact(&mut tag)?;
        let val = match tag[0] {
            0 => AggValue::Null,
            1 => {
                let mut buf = [0u8; 8];
                reader.read_exact(&mut buf)?;
                AggValue::Int64(i64::from_le_bytes(buf))
            }
            2 => {
                let mut buf = [0u8; 8];
                reader.read_exact(&mut buf)?;
                AggValue::Float64(f64::from_bits(u64::from_le_bytes(buf)))
            }
            3 => {
                let mut lbuf = [0u8; 4];
                reader.read_exact(&mut lbuf)?;
                let n = u32::from_le_bytes(lbuf) as usize;
                let mut buf = vec![0u8; n];
                reader.read_exact(&mut buf)?;
                let s = String::from_utf8(buf)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                AggValue::Text(s)
            }
            4 => {
                let mut lbuf = [0u8; 4];
                reader.read_exact(&mut lbuf)?;
                let n = u32::from_le_bytes(lbuf) as usize;
                let mut buf = vec![0u8; n];
                reader.read_exact(&mut buf)?;
                AggValue::Bytes(buf)
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid AggValue tag: {other}"),
                ));
            }
        };
        row.push(val);
    }
    Ok(Some(row))
}

/// Decodes a row from an in-memory byte slice.
pub fn decode_row(bytes: &[u8]) -> io::Result<Vec<AggValue>> {
    let mut cursor = io::Cursor::new(bytes);
    read_row(&mut cursor)?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "empty row buffer"))
}

/// Extracts grouping keys from `row` as normalized composite bytes for
/// [`crate::sort::Tuplesort`].
pub fn normalize_group_keys(group_cols: &[usize], row: &[AggValue]) -> Vec<u8> {
    let sort_vals: Vec<SortKeyValue> = group_cols
        .iter()
        .map(|&idx| row.get(idx).unwrap_or(&AggValue::Null).to_sort_key_value())
        .collect();
    let specs: Vec<(&SortKeyValue, SortDirection, NullsOrder)> = sort_vals
        .iter()
        .map(|v| (v, SortDirection::Asc, NullsOrder::NullsLast))
        .collect();
    crate::sort::normalize_composite_key(&specs)
}
