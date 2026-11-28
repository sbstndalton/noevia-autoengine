//! MTP verify batches through the InferSSD SSD sink (autoengine, MIT). Design: `research/VERIFY-BATCH-PLAN.md`.
//!
//! A verify batch is `ntok` (2..=4 in practice) consecutive decode rows: the last accepted token plus the drafts.
//! Per MoE layer the sink must load the *union* of the experts those rows route to once, then compute every
//! (expert, row) pair. This crate owns the decisions; the C++ sink only wires them in.
//!
//! * [`plan`]: union planning (`aeb_plan`), VRAM refill slot reservation (`aeb_reserve`) and splitting the GPU
//!   (expert, row) pairs into engine passes of at most 32 (`aeb_passes`).
//! * [`prefetch`]: ranked next-layer prefetch over all rows' hints (`aeb_prefetch`, `aeb_set_acceptance`).
//! * [`commit`]: after verify, which routes belonged to rejected rows, so expert heat and the tier's token
//!   counters advance by accepted tokens only (`aeb_begin`, `aeb_commit`, `aeb_heat_correction`, `aeb_get_counters`).
//! * [`mtp`]: where the MTP head's expert block lives (`aeb_mtp_policy`).
//! * [`mode`]: the verify path, row by row or one grouped union run (`aeb_verify_mode`, `AE_VERIFY_MODE`).
//! * [`trace`]: a reader for the `AECT0001` route trace written by `expert-cache`'s `aec_trace_route` (used by the
//!   `union-stats` analysis binary).
//!
//! The C header is `include/verify_batch.h`. Every C entry point validates its arguments and returns a negative
//! `AEB_E*` code instead of panicking (release builds use `panic = "abort"`).

pub mod commit;
pub mod ffi;
pub mod mode;
pub mod mtp;
pub mod plan;
pub mod prefetch;
pub mod trace;

/// Invalid argument (null pointer, ntok or k out of range, negative count).
pub const EINVAL: i32 = -1;
/// An expert id is outside `[0, n_held)`.
pub const ERANGE: i32 = -2;
/// `aeb_commit` without a matching open batch (wrong epoch or none open).
pub const ESTATE: i32 = -3;

/// Largest verify batch the planner accepts (multiplicities are `u8`; the engine path is designed for <= 4).
pub const MAX_NTOK: usize = 64;
/// Largest experts-per-token the planner accepts.
pub const MAX_K: usize = 64;
