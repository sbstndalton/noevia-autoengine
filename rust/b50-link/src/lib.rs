//! b50-link: low-chatter transport layer for the two Arc Pro B50s (Battlemage, xe, Level Zero).
//!
//! - trace (stage 0): `libb50link.so` as an LD_PRELOAD layer counting/timing host waits, copies, launches
//!   per decode pass. `b50-report` summarises; call sites via B50LINK_SITES.
//! - link (stage 2a): the event-ordered allreduce relay. C ABI (`b50l_*`, include/b50link.h) driven by thin
//!   ggml-sycl wiring behind GGML_SYCL_B50LINK=1; a relay thread does the D2H-wait + cross-copy + go-signal
//!   off the enqueue thread, so the host never blocks on the card-to-card exchange.
pub mod trace;
pub mod ze;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod hook;

pub mod link;
pub mod zeapi;
pub mod ring;
