//! Flash-Next SSD hot-expert cache (autoengine, MIT).
//!
//! * `trace`: the decode routing trace the InferSSD CPU sink writes through a C ABI (`aec_trace_*`), enabled only by
//!   the environment variable `AE_EXPERT_TRACE=<file>`; without it every call is one relaxed atomic load.
//! * `model`: expert byte sizes per (layer, expert) from the sink's `experts.tsv`.
//! * `sim`: the tier simulator the offline profiler (`aec-analyze`) runs over a trace.

pub mod model;
pub mod policy;
pub mod rank;
pub mod sim;
pub mod trace;
