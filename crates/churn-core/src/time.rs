//! Logical simulation time in microseconds. No wall-clock is ever read.

use serde::{Deserialize, Serialize};

/// A point on (or span of) the logical clock, measured in microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Time(pub u64);

impl Time {
    pub const ZERO: Time = Time(0);

    pub fn saturating_add(self, micros: u64) -> Time {
        Time(self.0.saturating_add(micros))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_is_by_micros() {
        assert!(Time(1) < Time(2));
        assert_eq!(Time::ZERO, Time(0));
    }

    #[test]
    fn saturating_add_does_not_overflow() {
        assert_eq!(Time(u64::MAX).saturating_add(10), Time(u64::MAX));
        assert_eq!(Time(5).saturating_add(10), Time(15));
    }
}
