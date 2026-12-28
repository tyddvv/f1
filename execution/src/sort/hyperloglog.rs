//! PostgreSQL-style `HyperLogLog` cardinality estimator
//! (`src/backend/lib/hyperloglog.c`).
//!
//! Used by [`crate::sort::Tuplesort`] (`varstr_abbrev_abort`) to estimate the
//! distinct cardinality of abbreviated `datum1` prefixes vs. full keys and
//! dynamically abort abbreviation when prefix collisions are too high.

/// Default register bit width (`b = 10` -> `1024` registers, matching
/// PostgreSQL's `initHyperLogLog(&hll, 10)` in `varstr_sortsupport`).
pub const DEFAULT_HLL_BIT_WIDTH: u8 = 10;

/// Compact `HyperLogLog` cardinality estimator (`hyperLogLogState`).
#[derive(Debug, Clone)]
pub struct HyperLogLog {
    register_width: u8,
    alpha_mm: f64,
    registers: Vec<u8>,
}

impl Default for HyperLogLog {
    fn default() -> Self {
        Self::new(DEFAULT_HLL_BIT_WIDTH)
    }
}

impl HyperLogLog {
    /// Initializes a `HyperLogLog` state with `2^bit_width` registers
    /// (`bit_width` clamped to `4..=16`).
    #[allow(clippy::cast_precision_loss)]
    pub fn new(bit_width: u8) -> Self {
        let b = bit_width.clamp(4, 16);
        let m = 1usize << b;
        let alpha = match m {
            16 => 0.673,
            32 => 0.697,
            64 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / (m as f64)),
        };
        Self {
            register_width: b,
            alpha_mm: alpha * (m as f64) * (m as f64),
            registers: vec![0u8; m],
        }
    }

    /// Incorporates a 64-bit hash value into the estimator (`addHyperLogLog`).
    pub fn add_hash(&mut self, hash: u64) {
        let idx = (hash >> (64 - self.register_width)) as usize;
        let remaining = (hash << self.register_width) | (1u64 << (self.register_width - 1));
        let rho = (remaining.leading_zeros() + 1) as u8;
        if rho > self.registers[idx] {
            self.registers[idx] = rho;
        }
    }

    /// Incorporates arbitrary bytes into the estimator using a fast 64-bit
    /// FNV-1a + `SplitMix64` avalanche hash.
    pub fn add_bytes(&mut self, bytes: &[u8]) {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.add_hash(avalanche64(h));
    }

    /// Incorporates a 64-bit abbreviated key (`datum1`) into the estimator.
    pub fn add_u64(&mut self, val: u64) {
        self.add_hash(avalanche64(val));
    }

    /// Returns the estimated distinct cardinality (`estimateHyperLogLog`).
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate(&self) -> f64 {
        let m = self.registers.len() as f64;
        let mut sum = 0.0f64;
        let mut zeros = 0usize;

        for &reg in &self.registers {
            sum += 2.0f64.powi(-i32::from(reg));
            if reg == 0 {
                zeros += 1;
            }
        }

        let raw = self.alpha_mm / sum;

        // Small-range linear counting correction (standard Flajolet et al.).
        if raw <= 2.5 * m && zeros > 0 {
            m * (m / (zeros as f64)).ln()
        } else {
            raw
        }
    }
}

#[inline]
fn avalanche64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
