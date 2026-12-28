//! PostgreSQL-style in-memory Bloom filter (`src/backend/lib/bloomfilter.c`).
//!
//! Used in PostgreSQL core for space-efficient probabilistic set membership
//! testing (for example, `amcheck` heap-vs-index verification and BRIN Bloom
//! summaries):
//! - **Hashing:** Uses PostgreSQL's `hash_bytes_extended` (Bob Jenkins's
//!   `lookup3`, `src/common/hashfn.c`) to produce a 64-bit seeded hash split
//!   into two 32-bit components.
//! - **Kirsch–Mitzenmacher / Dillinger–Manolios Enhanced Double Hashing:**
//!   Derives `k` bit positions (`1 <= k <= MAX_HASH_FUNCS = 10`) from a single
//!   64-bit hash evaluation without running `k` independent hash functions.
//! - **Sizing:** Mirrors `bloom_create(total_elems, bloom_work_mem, seed)`,
//!   capping memory by `bloom_work_mem` and `2 * total_elems` bytes (16 bits
//!   per element) and choosing `k = clamp(round(ln(2) * m / n), 1, 10)`.
//! - **Zero False Negatives:** [`BloomFilter::lacks_element`] returns `true`
//!   only when an element is *definitely* absent, and `false` when it is
//!   *probably* present.

use std::f64::consts::LN_2;
use std::fmt;

/// Maximum number of hash functions (`MAX_HASH_FUNCS` in PostgreSQL's
/// `bloomfilter.c`).
pub const MAX_HASH_FUNCS: usize = 10;

/// Maximum bitset allocation in bytes (1 GiB, matching PostgreSQL's
/// `MaxAllocSize` cap for `bloom_filter`).
pub const MAX_BLOOM_BYTES: usize = 1024 * 1024 * 1024;

/// Errors returned by [`BloomFilter`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BloomFilterError {
    /// Attempted to union two Bloom filters with different dimensions, hash
    /// function counts, or seeds.
    IncompatibleFilters {
        /// Bitset size in bytes of the receiver filter.
        lhs_bytes: usize,
        /// Bitset size in bytes of the other filter.
        rhs_bytes: usize,
        /// Number of hash functions of the receiver filter.
        lhs_k: usize,
        /// Number of hash functions of the other filter.
        rhs_k: usize,
        /// Seed of the receiver filter.
        lhs_seed: u64,
        /// Seed of the other filter.
        rhs_seed: u64,
    },
}

impl fmt::Display for BloomFilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IncompatibleFilters {
                lhs_bytes,
                rhs_bytes,
                lhs_k,
                rhs_k,
                lhs_seed,
                rhs_seed,
            } => write!(
                f,
                "cannot union incompatible bloom filters: \
                 ({lhs_bytes} B, k={lhs_k}, seed={lhs_seed:#x}) vs \
                 ({rhs_bytes} B, k={rhs_k}, seed={rhs_seed:#x})"
            ),
        }
    }
}

impl std::error::Error for BloomFilterError {}

/// PostgreSQL's `hash_bytes_extended` (`src/common/hashfn.c`), implementing
/// Bob Jenkins's `lookup3` 64-bit seeded hash in safe Rust.
///
/// Produces a deterministic 64-bit hash where the low 32 bits are `c` and the
/// high 32 bits are `b`, matching PostgreSQL's `((uint64) b << 32) | c`.
pub fn hash_bytes_extended(data: &[u8], seed: u64) -> u64 {
    #[inline]
    fn mix(a: &mut u32, b: &mut u32, c: &mut u32) {
        *a = a.wrapping_sub(*c);
        *a ^= c.rotate_left(4);
        *c = c.wrapping_add(*b);

        *b = b.wrapping_sub(*a);
        *b ^= a.rotate_left(6);
        *a = a.wrapping_add(*c);

        *c = c.wrapping_sub(*b);
        *c ^= b.rotate_left(8);
        *b = b.wrapping_add(*a);

        *a = a.wrapping_sub(*c);
        *a ^= c.rotate_left(16);
        *c = c.wrapping_add(*b);

        *b = b.wrapping_sub(*a);
        *b ^= a.rotate_left(19);
        *a = a.wrapping_add(*c);

        *c = c.wrapping_sub(*b);
        *c ^= b.rotate_left(4);
        *b = b.wrapping_add(*a);
    }

    #[inline]
    fn final_mix(a: &mut u32, b: &mut u32, c: &mut u32) {
        *c ^= *b;
        *c = c.wrapping_sub(b.rotate_left(14));
        *a ^= *c;
        *a = a.wrapping_sub(c.rotate_left(11));
        *b ^= *a;
        *b = b.wrapping_sub(a.rotate_left(25));
        *c ^= *b;
        *c = c.wrapping_sub(b.rotate_left(16));
        *a ^= *c;
        *a = a.wrapping_sub(c.rotate_left(4));
        *b ^= *a;
        *b = b.wrapping_sub(a.rotate_left(14));
        *c ^= *b;
        *c = c.wrapping_sub(b.rotate_left(24));
    }

    let len = data.len();
    let init = 0x9e37_79b9u32
        .wrapping_add(len as u32)
        .wrapping_add(3_923_095);
    let mut a = init;
    let mut b = init;
    let mut c = init;

    if seed != 0 {
        a = a.wrapping_add((seed >> 32) as u32);
        b = b.wrapping_add(seed as u32);
        mix(&mut a, &mut b, &mut c);
    }

    let mut offset = 0usize;
    let mut remaining = len;

    while remaining > 12 {
        a = a.wrapping_add(u32::from_le_bytes(
            data[offset..offset + 4].try_into().unwrap(),
        ));
        b = b.wrapping_add(u32::from_le_bytes(
            data[offset + 4..offset + 8].try_into().unwrap(),
        ));
        c = c.wrapping_add(u32::from_le_bytes(
            data[offset + 8..offset + 12].try_into().unwrap(),
        ));
        mix(&mut a, &mut b, &mut c);
        offset += 12;
        remaining -= 12;
    }

    let tail = &data[offset..];
    if remaining > 0 {
        let mut word = [0u8; 12];
        word[..remaining].copy_from_slice(tail);
        a = a.wrapping_add(u32::from_le_bytes(word[0..4].try_into().unwrap()));
        b = b.wrapping_add(u32::from_le_bytes(word[4..8].try_into().unwrap()));
        c = c.wrapping_add(u32::from_le_bytes(word[8..12].try_into().unwrap()));
        final_mix(&mut a, &mut b, &mut c);
    }

    (u64::from(b) << 32) | u64::from(c)
}

/// Computes the optimal number of hash functions `k` for `total_elems` and
/// `bitset_bits`, clamped to `1..=MAX_HASH_FUNCS` (mirrors `my_bloom_power`
/// in PostgreSQL's `bloomfilter.c`).
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
pub fn optimal_k_hash_funcs(total_elems: u64, bitset_bits: usize) -> usize {
    let n = total_elems.max(1) as f64;
    let m = bitset_bits.max(1) as f64;
    let k = (LN_2 * (m / n)).round();
    if !k.is_finite() || k < 1.0 {
        1
    } else if k >= MAX_HASH_FUNCS as f64 {
        MAX_HASH_FUNCS
    } else {
        k as usize
    }
}

/// PostgreSQL-style in-memory Bloom filter (`bloom_filter` from
/// `src/backend/lib/bloomfilter.c`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomFilter {
    /// Number of hash functions (`1..=MAX_HASH_FUNCS`).
    k_hash_funcs: usize,
    /// Seed passed to [`hash_bytes_extended`].
    seed: u64,
    /// Total number of bits in `bitset` (`bitset.len() * 8`).
    bitset_bits: usize,
    /// Backing byte array storing the bit vector.
    bitset: Vec<u8>,
}

impl BloomFilter {
    /// Creates a new Bloom filter sized for `total_elems` within
    /// `bloom_work_mem_kb` KiB of memory, mirroring PostgreSQL's
    /// `bloom_create(total_elems, bloom_work_mem, seed)`.
    ///
    /// Allocates at most `min(bloom_work_mem_kb * 1024, max(total_elems * 2, 1))`
    /// bytes (capped at [`MAX_BLOOM_BYTES`]), and selects the optimal number of
    /// hash functions in `1..=MAX_HASH_FUNCS`.
    pub fn create(total_elems: u64, bloom_work_mem_kb: usize, seed: u64) -> Self {
        let work_mem_bytes = bloom_work_mem_kb.saturating_mul(1024).max(1);
        let elem_cap_bytes = usize::try_from(total_elems.saturating_mul(2))
            .unwrap_or(MAX_BLOOM_BYTES)
            .max(1);
        let bitset_bytes = work_mem_bytes.min(elem_cap_bytes).min(MAX_BLOOM_BYTES);
        let bitset_bits = bitset_bytes * 8;
        let k_hash_funcs = optimal_k_hash_funcs(total_elems, bitset_bits);

        Self {
            k_hash_funcs,
            seed,
            bitset_bits,
            bitset: vec![0u8; bitset_bytes],
        }
    }

    /// Creates a new Bloom filter with an explicit byte size and hash function
    /// count.
    ///
    /// # Panics
    ///
    /// Panics if `bitset_bytes == 0`, `bitset_bytes > MAX_BLOOM_BYTES`,
    /// `k_hash_funcs == 0`, or `k_hash_funcs > MAX_HASH_FUNCS`.
    pub fn with_size(bitset_bytes: usize, k_hash_funcs: usize, seed: u64) -> Self {
        assert!(
            bitset_bytes > 0 && bitset_bytes <= MAX_BLOOM_BYTES,
            "bitset_bytes must be in 1..={MAX_BLOOM_BYTES}"
        );
        assert!(
            (1..=MAX_HASH_FUNCS).contains(&k_hash_funcs),
            "k_hash_funcs must be in 1..={MAX_HASH_FUNCS}"
        );

        Self {
            k_hash_funcs,
            seed,
            bitset_bits: bitset_bytes * 8,
            bitset: vec![0u8; bitset_bytes],
        }
    }

    /// Creates a new Bloom filter sized for `expected_elems` and target false
    /// positive probability `fp_rate` (clamped to `(1e-9, 0.99)`).
    #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
    pub fn with_false_positive_rate(expected_elems: u64, fp_rate: f64, seed: u64) -> Self {
        let n = expected_elems.max(1) as f64;
        let p = fp_rate.clamp(1e-9, 0.99);
        let bits = ((-n * p.ln()) / (LN_2 * LN_2)).ceil().max(8.0);
        let bitset_bytes = ((bits as usize).div_ceil(8)).clamp(1, MAX_BLOOM_BYTES);
        let bitset_bits = bitset_bytes * 8;
        let k_hash_funcs = optimal_k_hash_funcs(expected_elems, bitset_bits);

        Self {
            k_hash_funcs,
            seed,
            bitset_bits,
            bitset: vec![0u8; bitset_bytes],
        }
    }

    /// Inserts `elem` into the Bloom filter (`bloom_add_element`).
    pub fn add_element(&mut self, elem: &[u8]) {
        let hash = hash_bytes_extended(elem, self.seed);
        let m = self.bitset_bits as u64;
        let mut a = (hash & 0xFFFF_FFFF) % m;
        let mut b = (hash >> 32) % m;

        for i in 1..=self.k_hash_funcs as u64 {
            let bit = a as usize;
            self.bitset[bit >> 3] |= 1u8 << (bit & 7);
            a = (a + b) % m;
            b = (b + i) % m;
        }
    }

    /// Returns `true` if `elem` is **definitely absent** from the filter, or
    /// `false` if it is **probably present** (`bloom_lacks_element`).
    pub fn lacks_element(&self, elem: &[u8]) -> bool {
        let hash = hash_bytes_extended(elem, self.seed);
        let m = self.bitset_bits as u64;
        let mut a = (hash & 0xFFFF_FFFF) % m;
        let mut b = (hash >> 32) % m;

        for i in 1..=self.k_hash_funcs as u64 {
            let bit = a as usize;
            if (self.bitset[bit >> 3] & (1u8 << (bit & 7))) == 0 {
                return true;
            }
            a = (a + b) % m;
            b = (b + i) % m;
        }

        false
    }

    /// Returns `true` if `elem` is probably in the filter (`!self.lacks_element(elem)`).
    pub fn may_contain(&self, elem: &[u8]) -> bool {
        !self.lacks_element(elem)
    }

    /// Returns the total number of `1` bits currently set in the bitset.
    pub fn bits_set(&self) -> usize {
        self.bitset
            .iter()
            .map(|&byte| byte.count_ones() as usize)
            .sum()
    }

    /// Returns the proportion of bits set in `[0.0, 1.0]` (`bloom_prop_bits_set`).
    #[allow(clippy::cast_precision_loss)]
    pub fn prop_bits_set(&self) -> f64 {
        self.bits_set() as f64 / self.bitset_bits as f64
    }

    /// Returns the theoretical false positive probability after inserting
    /// `num_inserted` distinct elements: `(1 - exp(-k * n / m))^k`.
    #[allow(clippy::cast_precision_loss)]
    pub fn estimated_fp_rate(&self, num_inserted: u64) -> f64 {
        let k = self.k_hash_funcs as f64;
        let n = num_inserted as f64;
        let m = self.bitset_bits as f64;
        (1.0 - (-k * n / m).exp()).powf(k)
    }

    /// Returns the total number of bits in the bitset (`m`).
    pub fn bitset_bits(&self) -> usize {
        self.bitset_bits
    }

    /// Returns the size of the bitset in bytes.
    pub fn bitset_bytes(&self) -> usize {
        self.bitset.len()
    }

    /// Returns the number of hash functions (`k`).
    pub fn k_hash_funcs(&self) -> usize {
        self.k_hash_funcs
    }

    /// Returns the hash seed used by this filter.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Resets all bits in the filter to zero.
    pub fn clear(&mut self) {
        self.bitset.fill(0);
    }

    /// Merges `other` into `self` using bitwise OR.
    ///
    /// Returns [`BloomFilterError::IncompatibleFilters`] if the two filters do
    /// not share the same size, hash function count, and seed.
    pub fn union_with(&mut self, other: &Self) -> Result<(), BloomFilterError> {
        if self.bitset.len() != other.bitset.len()
            || self.k_hash_funcs != other.k_hash_funcs
            || self.seed != other.seed
        {
            return Err(BloomFilterError::IncompatibleFilters {
                lhs_bytes: self.bitset.len(),
                rhs_bytes: other.bitset.len(),
                lhs_k: self.k_hash_funcs,
                rhs_k: other.k_hash_funcs,
                lhs_seed: self.seed,
                rhs_seed: other.seed,
            });
        }

        for (dst, &src) in self.bitset.iter_mut().zip(&other.bitset) {
            *dst |= src;
        }
        Ok(())
    }
}
