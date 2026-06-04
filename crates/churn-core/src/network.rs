//! A coarse latency + bandwidth model. Phase 1 does not predict absolute
//! throughput; this exists to make collective and state-transfer durations a
//! deterministic function of membership size and byte volume, and to express
//! partitions (groups that cannot deliver to each other).

use crate::ids::WorkerId;
use crate::time::Time;

#[derive(Debug, Clone)]
pub struct Network {
    /// One-way base latency (microseconds) between any two reachable peers.
    base_latency: u64,
    /// Aggregate bandwidth in bytes per microsecond used for byte-volume transfers.
    bandwidth_bpus: u64,
    /// Active partition: a list of disjoint groups. Two workers can communicate
    /// only if they share a group. Empty ⇒ fully connected.
    partition: Vec<Vec<WorkerId>>,
}

impl Network {
    pub fn new(base_latency: u64, bandwidth_bpus: u64) -> Self {
        Network {
            base_latency,
            bandwidth_bpus: bandwidth_bpus.max(1),
            partition: Vec::new(),
        }
    }

    pub fn set_partition(&mut self, groups: Vec<Vec<WorkerId>>) {
        self.partition = groups;
    }

    pub fn clear_partition(&mut self) {
        self.partition.clear();
    }

    /// Can `a` deliver a message to `b` under the current partition?
    pub fn reachable(&self, a: WorkerId, b: WorkerId) -> bool {
        if a == b {
            return true;
        }
        if self.partition.is_empty() {
            return true;
        }
        self.partition
            .iter()
            .any(|g| g.contains(&a) && g.contains(&b))
    }

    /// Duration of an all-reduce-style collective over `n` participants moving
    /// `bytes` of payload: a `log2(n)`-depth latency term plus a bandwidth term.
    /// A lone participant (`n <= 1`) communicates with nobody, so the latency term
    /// is zero — only the (self-)bandwidth term remains.
    pub fn collective_duration(&self, n: usize, bytes: u64) -> Time {
        let depth = if n <= 1 {
            0
        } else {
            (usize::BITS - (n - 1).leading_zeros()) as u64
        };
        let latency_term = self.base_latency.saturating_mul(depth);
        let bw_term = bytes / self.bandwidth_bpus;
        Time(latency_term.saturating_add(bw_term))
    }

    /// Duration for a joiner to fetch `bytes` of shared state from one peer.
    pub fn transfer_duration(&self, bytes: u64) -> Time {
        Time(
            self.base_latency
                .saturating_add(bytes / self.bandwidth_bpus),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_connected_by_default() {
        let net = Network::new(100, 10);
        assert!(net.reachable(WorkerId(0), WorkerId(1)));
    }

    #[test]
    fn partition_blocks_cross_group_delivery() {
        let mut net = Network::new(100, 10);
        net.set_partition(vec![vec![WorkerId(0), WorkerId(1)], vec![WorkerId(2)]]);
        assert!(net.reachable(WorkerId(0), WorkerId(1)));
        assert!(!net.reachable(WorkerId(0), WorkerId(2)));
        assert!(net.reachable(WorkerId(2), WorkerId(2)));
        net.clear_partition();
        assert!(net.reachable(WorkerId(0), WorkerId(2)));
    }

    #[test]
    fn collective_duration_grows_with_n_and_bytes() {
        let net = Network::new(100, 10); // 10 bytes/us
        let d1 = net.collective_duration(2, 0); // depth 1 -> 100us
        let d2 = net.collective_duration(8, 0); // depth 3 -> 300us
        assert!(d2 > d1);
        let d3 = net.collective_duration(2, 1000); // +1000/10 = +100us
        assert_eq!(d3.0, d1.0 + 100);
    }

    #[test]
    fn collective_duration_has_no_latency_for_single_participant() {
        let net = Network::new(100, 10);
        // A lone participant talks to nobody: zero latency, only the bandwidth term.
        assert_eq!(net.collective_duration(1, 0), Time(0));
        assert_eq!(net.collective_duration(1, 1000), Time(100)); // 1000/10, no hop
        assert_eq!(net.collective_duration(0, 0), Time(0));
    }

    #[test]
    fn transfer_duration_includes_latency_and_bandwidth() {
        let net = Network::new(100, 10);
        assert_eq!(net.transfer_duration(1000), Time(100 + 100));
    }
}
