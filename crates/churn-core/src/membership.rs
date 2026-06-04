//! The current participant set the round policy reasons over. Always kept sorted
//! so that iteration order is deterministic.

use crate::ids::WorkerId;

#[derive(Debug, Clone, Default)]
pub struct Membership {
    members: Vec<WorkerId>,
}

impl Membership {
    pub fn new() -> Self {
        Membership {
            members: Vec::new(),
        }
    }

    /// Add a participant. No-op if already present. Keeps the set sorted.
    pub fn insert(&mut self, id: WorkerId) {
        if let Err(pos) = self.members.binary_search(&id) {
            self.members.insert(pos, id);
        }
    }

    /// Remove a participant. No-op if absent.
    pub fn remove(&mut self, id: WorkerId) {
        if let Ok(pos) = self.members.binary_search(&id) {
            self.members.remove(pos);
        }
    }

    pub fn contains(&self, id: WorkerId) -> bool {
        self.members.binary_search(&id).is_ok()
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Members in ascending id order.
    pub fn ids(&self) -> &[WorkerId] {
        &self.members
    }

    /// Smallest count that satisfies the quorum fraction `q` of the current set,
    /// rounded up. `quorum_size(1.0)` == `len()`.
    pub fn quorum_size(&self, q: f64) -> usize {
        let n = self.members.len() as f64;
        (n * q).ceil() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_is_idempotent_and_sorted() {
        let mut m = Membership::new();
        m.insert(WorkerId(2));
        m.insert(WorkerId(0));
        m.insert(WorkerId(2));
        assert_eq!(m.ids(), &[WorkerId(0), WorkerId(2)]);
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn remove_absent_is_noop() {
        let mut m = Membership::new();
        m.insert(WorkerId(1));
        m.remove(WorkerId(9));
        assert_eq!(m.len(), 1);
        m.remove(WorkerId(1));
        assert!(m.is_empty());
    }

    #[test]
    fn quorum_size_rounds_up() {
        let mut m = Membership::new();
        for i in 0..4 {
            m.insert(WorkerId(i));
        }
        assert_eq!(m.quorum_size(1.0), 4);
        assert_eq!(m.quorum_size(0.75), 3);
        assert_eq!(m.quorum_size(0.5), 2);
        // 4 * 0.6 = 2.4 -> ceil 3
        assert_eq!(m.quorum_size(0.6), 3);
    }
}
