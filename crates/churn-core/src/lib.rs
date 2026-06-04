//! `churn-core` — a deterministic discrete-event simulator of elastic-membership
//! DiLoCo-style training. The engine owns time, membership, network, and events;
//! a [`Policy`] owns only the round decisions. Same seed + scenario ⇒ identical trace.

// Modules are added task-by-task; see docs/superpowers/plans for the build order.

pub mod time;
pub use time::Time;

pub mod rng;
pub use rng::DetRng;

pub mod ids;
pub use ids::WorkerId;

pub mod worker;
pub use worker::{Worker, WorkerState};

pub mod membership;
pub use membership::Membership;

pub mod network;
pub use network::Network;

pub mod event;
pub use event::Event;

pub mod trace;
pub use trace::Trace;

pub mod policy;
pub use policy::{Action, BarrierPlan, BaselinePolicy, Policy, RoundResolution};

pub mod scenario;
pub use scenario::{Inject, Scenario, WorkerSpec};

pub mod metrics;
pub use metrics::Metrics;

pub mod queue;
pub use queue::{EventQueue, Op};

pub mod sim;
pub use sim::Simulator;

pub mod straggler;
pub use straggler::{StragglerConfig, StragglerPolicy};

pub mod ab;
pub use ab::{ab_compare, AbResult};
