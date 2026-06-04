//! All simulator randomness flows through this seeded wrapper so that a given
//! seed produces an identical stream of draws across runs and platforms.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Deterministic RNG. Construct from a `u64` seed; identical seeds yield
/// identical draw sequences.
#[derive(Debug, Clone)]
pub struct DetRng {
    inner: ChaCha8Rng,
}

impl DetRng {
    pub fn from_seed(seed: u64) -> Self {
        DetRng {
            inner: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Sample a duration (microseconds) around `mean` with uniform `± jitter`.
    /// Returns at least 1 so durations never collapse to zero.
    pub fn duration(&mut self, mean: u64, jitter: u64) -> u64 {
        if jitter == 0 {
            return mean.max(1);
        }
        let lo = mean.saturating_sub(jitter);
        let hi = mean.saturating_add(jitter);
        self.inner.gen_range(lo..=hi).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = DetRng::from_seed(42);
        let mut b = DetRng::from_seed(42);
        for _ in 0..100 {
            assert_eq!(a.duration(1000, 250), b.duration(1000, 250));
        }
    }

    #[test]
    fn different_seed_different_stream() {
        let mut a = DetRng::from_seed(1);
        let mut b = DetRng::from_seed(2);
        let sa: Vec<u64> = (0..50).map(|_| a.duration(1000, 250)).collect();
        let sb: Vec<u64> = (0..50).map(|_| b.duration(1000, 250)).collect();
        assert_ne!(sa, sb);
    }

    #[test]
    fn duration_is_at_least_one() {
        let mut r = DetRng::from_seed(7);
        assert!(r.duration(0, 0) >= 1);
        for _ in 0..100 {
            assert!(r.duration(1, 5) >= 1);
        }
    }
}
