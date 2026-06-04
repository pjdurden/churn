//! The min-ordered queue of scheduled internal operations. Ordering key is
//! `(time, seq)`: earliest time first, ties broken by insertion order. This is
//! the heart of determinism — no wall-clock, no hashing, no address ordering.

use crate::ids::WorkerId;
use crate::time::Time;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// An internal scheduled operation (distinct from a trace `Event`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// A worker finished one inner step of the given round.
    InnerStepComplete { id: WorkerId, round: u64 },
    /// A worker's shared-state fetch finished; it can enter the outer step.
    JoinFetchComplete { id: WorkerId },
    /// A late joiner begins fetching shared state from a peer (bandwidth-modeled).
    JoinFetchStart { id: WorkerId },
    /// Periodic heartbeat tick for a worker.
    HeartbeatTick { id: WorkerId },
    /// The round's barrier deadline fired.
    BarrierDeadline { round: u64 },
    /// The modeled collective for a resolved round finished.
    CollectiveComplete { round: u64 },
    /// Apply scenario inject number `index`.
    Inject { index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Scheduled {
    time: Time,
    seq: u64,
    op: Op,
}

impl Ord for Scheduled {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; invert so the *smallest* (time, seq) pops first.
        other
            .time
            .cmp(&self.time)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for Scheduled {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
pub struct EventQueue {
    heap: BinaryHeap<Scheduled>,
    next_seq: u64,
}

impl EventQueue {
    pub fn new() -> Self {
        EventQueue {
            heap: BinaryHeap::new(),
            next_seq: 0,
        }
    }

    /// Schedule `op` to run at `time`. Insertion order is recorded so equal-time
    /// ops pop in the order they were scheduled.
    pub fn schedule(&mut self, time: Time, op: Op) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(Scheduled { time, seq, op });
    }

    /// Pop the earliest `(time, op)` or `None` if empty.
    pub fn pop(&mut self) -> Option<(Time, Op)> {
        self.heap.pop().map(|s| (s.time, s.op))
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pops_in_time_order() {
        let mut q = EventQueue::new();
        q.schedule(Time(30), Op::HeartbeatTick { id: WorkerId(0) });
        q.schedule(Time(10), Op::HeartbeatTick { id: WorkerId(1) });
        q.schedule(Time(20), Op::HeartbeatTick { id: WorkerId(2) });
        let times: Vec<Time> = std::iter::from_fn(|| q.pop().map(|(t, _)| t)).collect();
        assert_eq!(times, vec![Time(10), Time(20), Time(30)]);
    }

    #[test]
    fn ties_break_by_insertion_order() {
        let mut q = EventQueue::new();
        q.schedule(
            Time(10),
            Op::InnerStepComplete {
                id: WorkerId(0),
                round: 0,
            },
        );
        q.schedule(
            Time(10),
            Op::InnerStepComplete {
                id: WorkerId(1),
                round: 0,
            },
        );
        q.schedule(
            Time(10),
            Op::InnerStepComplete {
                id: WorkerId(2),
                round: 0,
            },
        );
        let ids: Vec<WorkerId> = std::iter::from_fn(|| {
            q.pop().map(|(_, op)| match op {
                Op::InnerStepComplete { id, .. } => id,
                _ => unreachable!(),
            })
        })
        .collect();
        assert_eq!(ids, vec![WorkerId(0), WorkerId(1), WorkerId(2)]);
    }

    #[test]
    fn empty_pops_none() {
        let mut q = EventQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.pop(), None);
    }
}
