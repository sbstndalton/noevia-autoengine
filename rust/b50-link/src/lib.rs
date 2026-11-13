//! b50-link: low-chatter transport layer for the two Arc Pro B50s (Battlemage, xe, Level Zero).
//!
//! Stage 0 (this crate today): `libb50link.so` as an LD_PRELOAD trace layer. It counts and times every
//! host wait, copy (by direction and device), kernel launch and submission that reaches Level Zero,
//! cut per llama decode pass (`llama_process` / `llama_decode`), plus the SYCL tensor-split allreduce.
//! `b50-report` turns the JSON lines into per-token / per-round tables; `b50-probe` measures what the
//! two cards can do (peer access, direct and host-bounced copies, event-ordered chains, wait latency).
pub mod trace;
pub mod ze;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod hook;
