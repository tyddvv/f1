//! PostgreSQL-style Bentley–McIlroy 3-way quicksort (`src/include/lib/sort_template.h`).
//!
//! Mirrors PostgreSQL's in-memory `qsort` specialization:
//! - **Small partitions (`len < 7`):** Direct insertion sort.
//! - **Pivot selection:** Median-of-3 for `len > 7`, and **Tukey's ninther**
//!   (median-of-3 of three median-of-3 triples) for `len > 40`.
//! - **3-way partitioning (`<`, `=`, `>`):** Elements equal to the pivot are
//!   swapped to the ends and then gathered into the middle, avoiding quadratic
//!   degradation on duplicate keys.
//! - **Presorted fast path:** If no swaps occurred during partitioning, runs an
//!   insertion-sort pass (finishing in `O(n)` on already/nearly sorted input)
//!   with a shift budget bail-out if the partition is not actually nearly sorted.
//! - **Tail-call elimination:** Recurses only on the smaller partition and loops
//!   on the larger partition, guaranteeing `O(log n)` stack depth.

use std::cmp::Ordering;

/// Packs the leading 8 bytes of `key` into a big-endian `u64` abbreviated key
/// (zero-padded on the right), mirroring PostgreSQL's `datum1` abbreviated key
/// optimization (`bttext_abbrev_convert`).
///
/// For any two byte slices `a` and `b`:
/// - `abbreviate_key_bytes(a) < abbreviate_key_bytes(b)` implies `a < b`
/// - `abbreviate_key_bytes(a) > abbreviate_key_bytes(b)` implies `a > b`
/// - Equality requires falling back to full slice comparison (`a.cmp(b)`).
#[inline]
pub fn abbreviate_key_bytes(key: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = key.len().min(8);
    buf[..n].copy_from_slice(&key[..n]);
    u64::from_be_bytes(buf)
}

/// Sorts `slice` in-place using PostgreSQL's Bentley–McIlroy 3-way quicksort.
pub fn pg_qsort_by<T, F>(slice: &mut [T], cmp: &mut F)
where
    F: FnMut(&T, &T) -> Ordering,
{
    if slice.len() <= 1 {
        return;
    }
    qsort_loop(slice, cmp);
}

/// Convenience wrapper sorting `slice` by its natural [`Ord`] order.
pub fn pg_qsort<T: Ord>(slice: &mut [T]) {
    pg_qsort_by(slice, &mut Ord::cmp);
}

#[inline]
fn med3<T, F>(s: &[T], a: usize, b: usize, c: usize, cmp: &mut F) -> usize
where
    F: FnMut(&T, &T) -> Ordering,
{
    if cmp(&s[a], &s[b]) == Ordering::Less {
        if cmp(&s[b], &s[c]) == Ordering::Less {
            b
        } else if cmp(&s[a], &s[c]) == Ordering::Less {
            c
        } else {
            a
        }
    } else if cmp(&s[c], &s[b]) == Ordering::Less {
        b
    } else if cmp(&s[c], &s[a]) == Ordering::Less {
        c
    } else {
        a
    }
}

/// Insertion sort for small subarrays (`len < 7`).
#[inline]
fn insertion_sort<T, F>(s: &mut [T], cmp: &mut F)
where
    F: FnMut(&T, &T) -> Ordering,
{
    for i in 1..s.len() {
        let mut j = i;
        while j > 0 && cmp(&s[j], &s[j - 1]) == Ordering::Less {
            s.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// Presorted-input insertion sort with a bounded shift budget.
///
/// Returns `true` if `s` is now completely sorted, or `false` if more than
/// `max_swaps` adjacent swaps were needed (bailing out back to quicksort).
fn partial_insertion_sort<T, F>(s: &mut [T], max_swaps: usize, cmp: &mut F) -> bool
where
    F: FnMut(&T, &T) -> Ordering,
{
    let mut swaps = 0usize;
    for i in 1..s.len() {
        let mut j = i;
        while j > 0 && cmp(&s[j], &s[j - 1]) == Ordering::Less {
            s.swap(j, j - 1);
            j -= 1;
            swaps += 1;
            if swaps > max_swaps {
                return false;
            }
        }
    }
    true
}

fn qsort_loop<T, F>(mut s: &mut [T], cmp: &mut F)
where
    F: FnMut(&T, &T) -> Ordering,
{
    loop {
        let n = s.len();
        if n < 7 {
            insertion_sort(s, cmp);
            return;
        }

        // Pivot selection: median-of-3, or Tukey's ninther for n > 40.
        let mut pm = n / 2;
        if n > 7 {
            let mut pl = 0;
            let mut pn = n - 1;
            if n > 40 {
                let d = n / 8;
                pl = med3(s, pl, pl + d, pl + 2 * d, cmp);
                pm = med3(s, pm - d, pm, pm + d, cmp);
                pn = med3(s, pn - 2 * d, pn - d, pn, cmp);
            }
            pm = med3(s, pl, pm, pn, cmp);
        }

        // Move pivot to index 0.
        s.swap(0, pm);

        // Bentley-McIlroy 3-way partition:
        // [0..pa) == pivot, [pa..pb) < pivot, [pb..=pc] unexamined,
        // (pc..pd] > pivot, (pd..n) == pivot.
        let mut pa = 1usize;
        let mut pb = 1usize;
        let mut pc = n - 1;
        let mut pd = n - 1;
        let mut swap_cnt = false;

        loop {
            while pb <= pc {
                match cmp(&s[pb], &s[0]) {
                    Ordering::Greater => break,
                    Ordering::Equal => {
                        s.swap(pa, pb);
                        pa += 1;
                        swap_cnt = true;
                    }
                    Ordering::Less => {}
                }
                pb += 1;
            }
            while pb <= pc {
                match cmp(&s[pc], &s[0]) {
                    Ordering::Less => break,
                    Ordering::Equal => {
                        s.swap(pc, pd);
                        pd -= 1;
                        swap_cnt = true;
                    }
                    Ordering::Greater => {}
                }
                if pc == 0 {
                    break;
                }
                pc -= 1;
            }
            if pb > pc {
                break;
            }
            s.swap(pb, pc);
            swap_cnt = true;
            pb += 1;
            if pc == 0 {
                break;
            }
            pc -= 1;
        }

        // Swap equal-to-pivot elements from the ends back into the middle.
        let r_left = pa.min(pb - pa);
        for i in 0..r_left {
            s.swap(i, pb - r_left + i);
        }
        let r_right = (n - 1 - pd).min(pd.saturating_sub(pc));
        for i in 0..r_right {
            s.swap(pb + i, n - r_right + i);
        }

        let left_len = pb - pa;
        let right_len = pd.saturating_sub(pc);

        // PostgreSQL's presorted check: if no swaps occurred during partitioning,
        // attempt a bounded insertion sort to finish already/nearly sorted runs in O(n).
        if !swap_cnt && partial_insertion_sort(s, 8, cmp) {
            return;
        }

        let (left_slice, rest) = s.split_at_mut(left_len);
        let right_start = rest.len() - right_len;
        let right_slice = &mut rest[right_start..];

        // Tail-call elimination: recurse on smaller side, loop on larger side.
        if left_len < right_len {
            if left_len > 1 {
                qsort_loop(left_slice, cmp);
            }
            if right_len <= 1 {
                return;
            }
            s = right_slice;
        } else {
            if right_len > 1 {
                qsort_loop(right_slice, cmp);
            }
            if left_len <= 1 {
                return;
            }
            s = left_slice;
        }
    }
}
