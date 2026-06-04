//! An ordered list of trace events plus newline-delimited-JSON (JSONL) read/write
//! used for committed golden files. One event per line keeps git diffs readable.

use crate::event::Event;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Trace {
    events: Vec<Event>,
}

impl Trace {
    pub fn new() -> Self {
        Trace { events: Vec::new() }
    }

    pub fn push(&mut self, e: Event) {
        self.events.push(e);
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Serialize to newline-delimited JSON (one event per line, trailing newline).
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for e in &self.events {
            out.push_str(&serde_json::to_string(e).expect("Event serializes"));
            out.push('\n');
        }
        out
    }

    /// Parse newline-delimited JSON. Blank lines are ignored.
    pub fn from_jsonl(s: &str) -> Result<Trace, serde_json::Error> {
        let mut t = Trace::new();
        for line in s.lines() {
            if line.trim().is_empty() {
                continue;
            }
            t.push(serde_json::from_str(line)?);
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::WorkerId;
    use crate::time::Time;

    #[test]
    fn jsonl_round_trips() {
        let mut t = Trace::new();
        t.push(Event::WorkerJoined {
            at: Time(0),
            id: WorkerId(0),
        });
        t.push(Event::OuterStepResolved {
            at: Time(10),
            round: 0,
            participants: vec![WorkerId(0)],
        });
        let text = t.to_jsonl();
        assert_eq!(text.lines().count(), 2);
        let back = Trace::from_jsonl(&text).unwrap();
        assert_eq!(t, back);
    }

    #[test]
    fn from_jsonl_ignores_blank_lines() {
        let text = "\n\n";
        assert!(Trace::from_jsonl(text).unwrap().is_empty());
    }
}
