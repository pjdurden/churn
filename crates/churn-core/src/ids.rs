//! Stable identifiers for simulation entities.

use serde::{Deserialize, Serialize};

/// Identifies a worker. Stable for the worker's whole lifetime, including across
/// leave/rejoin (a rejoin reuses the same id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WorkerId(pub u32);

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "w{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_is_prefixed() {
        assert_eq!(WorkerId(3).to_string(), "w3");
    }

    #[test]
    fn ids_sort_numerically() {
        let mut ids = vec![WorkerId(2), WorkerId(0), WorkerId(1)];
        ids.sort();
        assert_eq!(ids, vec![WorkerId(0), WorkerId(1), WorkerId(2)]);
    }
}
