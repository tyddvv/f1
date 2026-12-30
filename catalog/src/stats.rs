//! PostgreSQL-style column statistics (`pg_statistic` / `pg_stats`).
//!
//! Mirrors `FormData_pg_statistic` from `src/include/catalog/pg_statistic.h`
//! and `compute_scalar_stats` from `src/backend/commands/analyze.c`.

#![allow(clippy::cast_precision_loss)]

use std::cmp::{Ordering, Reverse};
use std::collections::HashSet;
use std::fmt;

/// Default number of histogram buckets / MCV slots (`default_statistics_target` in PostgreSQL).
pub const DEFAULT_STATISTICS_TARGET: usize = 100;

/// Comparable scalar datum stored in MCV lists and equi-depth histogram bounds.
#[derive(Debug, Clone, PartialEq)]
pub enum StatValue {
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer (covers `INT4` and `INT8`).
    Int(i64),
    /// IEEE-754 double-precision float (`FLOAT8` / `NUMERIC` approximation).
    Float(f64),
    /// UTF-8 text string (`TEXT` / `VARCHAR`).
    Text(String),
}

impl StatValue {
    /// Converts numeric values (`Int` or `Float`) into an `f64` for histogram
    /// linear interpolation (`convert_to_scalar` in `selfuncs.c`).
    pub fn to_scalar_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            Self::Text(s) => Some(string_to_scalar(s)),
        }
    }
}

/// Maps a string prefix to a monotonic scalar in `[0.0, 1.0]` for histogram
/// interpolation, inspired by PostgreSQL's `convert_string_to_scalar`.
fn string_to_scalar(s: &str) -> f64 {
    let mut acc = 0.0_f64;
    let mut base = 1.0_f64 / 256.0;
    for &b in s.as_bytes().iter().take(8) {
        acc += f64::from(b) * base;
        base /= 256.0;
    }
    acc
}

impl PartialOrd for StatValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a.partial_cmp(b),
            (Self::Int(a), Self::Int(b)) => a.partial_cmp(b),
            (Self::Float(a), Self::Float(b)) => a.total_cmp(b).into(),
            (Self::Int(a), Self::Float(b)) => (*a as f64).total_cmp(b).into(),
            (Self::Float(a), Self::Int(b)) => a.total_cmp(&(*b as f64)).into(),
            (Self::Text(a), Self::Text(b)) => a.partial_cmp(b),
            _ => None,
        }
    }
}

impl fmt::Display for StatValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::Text(s) => write!(f, "'{s}'"),
        }
    }
}

/// Per-column statistics matching PostgreSQL's `pg_statistic` / `pg_stats`.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnStats {
    /// Fraction of column entries that are `NULL` (`stanullfrac`, in `0.0..=1.0`).
    pub null_frac: f64,
    /// Average width in bytes of non-null column values (`stawidth`).
    pub avg_width: usize,
    /// Distinct non-null value estimate (`stadistinct`):
    /// - `> 0.0`: absolute estimated number of distinct values.
    /// - `< 0.0`: negative fraction of `reltuples` (e.g. `-1.0` means unique).
    /// - `0.0`: unknown (planner falls back to default).
    pub n_distinct: f64,
    /// Most Common Values (`STATISTIC_KIND_MCV`): `(value, frequency)` pairs
    /// sorted by descending frequency. Frequencies are fractions of total rows.
    pub mcv: Vec<(StatValue, f64)>,
    /// Equi-depth histogram bounds (`STATISTIC_KIND_HISTOGRAM`) for non-MCV
    /// non-null values, sorted ascending. `k + 1` bounds define `k` equal-frequency
    /// buckets.
    pub histogram_bounds: Vec<StatValue>,
    /// Statistical correlation between physical row order and logical column
    /// order (`STATISTIC_KIND_CORRELATION`, in `-1.0..=1.0`).
    /// Used by `cost_index` to interpolate between sequential and random heap I/O.
    pub correlation: f64,
}

impl Default for ColumnStats {
    fn default() -> Self {
        Self {
            null_frac: 0.0,
            avg_width: 8,
            n_distinct: 0.0,
            mcv: Vec::new(),
            histogram_bounds: Vec::new(),
            correlation: 0.0,
        }
    }
}

impl ColumnStats {
    /// Resolves `n_distinct` into an estimated absolute distinct count given
    /// the relation's total row count (`reltuples`), matching PostgreSQL's
    /// `get_variable_numdistinct`.
    pub fn effective_ndistinct(&self, reltuples: f64) -> f64 {
        let non_null_rows = (reltuples * (1.0 - self.null_frac)).max(1.0);
        if self.n_distinct > 0.0 {
            self.n_distinct.min(non_null_rows)
        } else if self.n_distinct < 0.0 {
            (-self.n_distinct * reltuples).clamp(1.0, non_null_rows)
        } else {
            // PostgreSQL default fallback: DEFAULT_NUM_DISTINCT = 200.0
            200.0_f64.min(non_null_rows)
        }
    }

    /// Computes `ColumnStats` from a sample of column values, mirroring
    /// PostgreSQL's `ANALYZE` (`compute_scalar_stats` in `analyze.c`).
    pub fn from_sample(sample: &[Option<StatValue>], target_buckets: usize) -> Self {
        let total = sample.len();
        if total == 0 {
            return Self::default();
        }
        let target = target_buckets.max(1);
        let mut null_count = 0usize;
        let mut non_nulls: Vec<(usize, StatValue)> = Vec::with_capacity(total);
        let mut total_width = 0usize;

        for (idx, item) in sample.iter().enumerate() {
            match item {
                None => null_count += 1,
                Some(v) => {
                    total_width += estimate_value_width(v);
                    non_nulls.push((idx, v.clone()));
                }
            }
        }

        let null_frac = null_count as f64 / total as f64;
        if non_nulls.is_empty() {
            return Self {
                null_frac,
                avg_width: 0,
                n_distinct: 0.0,
                mcv: Vec::new(),
                histogram_bounds: Vec::new(),
                correlation: 0.0,
            };
        }

        let avg_width = (total_width / non_nulls.len()).max(1);

        // Sort non-nulls by value to compute frequencies, histogram, and correlation.
        let mut sorted = non_nulls.clone();
        sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));

        // Pearson correlation between original physical index and sorted rank.
        let correlation = compute_correlation(&sorted);

        // Count frequencies of distinct values.
        let mut counts: Vec<(StatValue, usize)> = Vec::new();
        for (_, val) in &sorted {
            if let Some(last) = counts.last_mut() {
                if last.0 == *val {
                    last.1 += 1;
                    continue;
                }
            }
            counts.push((val.clone(), 1));
        }

        let distinct_count = counts.len();
        let n_distinct = if distinct_count == non_nulls.len() {
            // Unique in sample -> store negative fraction like PostgreSQL.
            -(non_nulls.len() as f64 / total as f64)
        } else {
            distinct_count as f64
        };

        // Pick MCVs: values occurring more than once and above average frequency.
        let avg_freq = non_nulls.len() as f64 / distinct_count as f64;
        let mut mcv_candidates: Vec<(StatValue, usize)> = counts
            .iter()
            .filter(|(_, c)| *c > 1 && (*c as f64) >= avg_freq * 1.25)
            .cloned()
            .collect();
        mcv_candidates.sort_by_key(|a| Reverse(a.1));
        mcv_candidates.truncate(target);

        let mut mcv_set: HashSet<String> = HashSet::with_capacity(mcv_candidates.len());
        let mcv: Vec<(StatValue, f64)> = mcv_candidates
            .into_iter()
            .map(|(v, c)| {
                mcv_set.insert(v.to_string());
                (v, c as f64 / total as f64)
            })
            .collect();

        // Build equi-depth histogram from non-MCV values.
        let hist_vals: Vec<StatValue> = sorted
            .into_iter()
            .map(|(_, v)| v)
            .filter(|v| !mcv_set.contains(&v.to_string()))
            .collect();

        let histogram_bounds = if hist_vals.len() >= 2 {
            let num_buckets = target.min(hist_vals.len() - 1);
            let mut bounds = Vec::with_capacity(num_buckets + 1);
            for b in 0..=num_buckets {
                let pos = b * (hist_vals.len() - 1) / num_buckets;
                bounds.push(hist_vals[pos].clone());
            }
            bounds
        } else {
            Vec::new()
        };

        Self {
            null_frac,
            avg_width,
            n_distinct,
            mcv,
            histogram_bounds,
            correlation,
        }
    }
}

fn estimate_value_width(v: &StatValue) -> usize {
    match v {
        StatValue::Bool(_) => 1,
        StatValue::Int(_) | StatValue::Float(_) => 8,
        StatValue::Text(s) => s.len() + 4,
    }
}

/// Computes Pearson correlation between physical tuple position (`a.0`) and
/// sorted logical rank (`rank`), mirroring PostgreSQL's `compute_scalar_stats`.
fn compute_correlation(sorted: &[(usize, StatValue)]) -> f64 {
    let n = sorted.len();
    if n < 2 {
        return 1.0;
    }
    let n_f = n as f64;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_yy = 0.0;
    let mut sum_prod = 0.0;

    for (rank, (phys_idx, _)) in sorted.iter().enumerate() {
        let x = *phys_idx as f64;
        let y = rank as f64;
        sum_x += x;
        sum_y += y;
        sum_xx += x * x;
        sum_yy += y * y;
        sum_prod += x * y;
    }

    let num = n_f * sum_prod - sum_x * sum_y;
    let den_x = (n_f * sum_xx - sum_x * sum_x).max(0.0);
    let den_y = (n_f * sum_yy - sum_y * sum_y).max(0.0);
    let den = (den_x * den_y).sqrt();
    if den <= f64::EPSILON {
        0.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}
