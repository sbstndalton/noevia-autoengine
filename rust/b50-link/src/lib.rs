//! b50-link: low-chatter transport layer for the two Arc Pro B50s (Battlemage, xe, Level Zero).
//!
//! Default build = the step-2e SSD->pinned->GPU upload ring (`b50l_ring_*`), the piece the SSD expert tier links
//! against, and the li57 device-side tagged ring for the tensor-split allreduce (`b50l_devring_*`, devring.rs). Two optional pieces are behind features and off by default:
//!   - `trace`: the step-0 LD_PRELOAD Level Zero trace layer (`libb50link.so` + `b50-report`), for measuring
//!      host waits/copies/launches per decode pass. (Note: breaks oneMKL GEMM JIT under LD_PRELOAD; use on
//!      non-oneMKL paths only until fixed.)
//!   - `relay`: the step-2a event-ordered allreduce relay (`b50l_link_*`), parked (correct on HW, but the
//!      ring-reuse/timeline race needs a device-timeline-reset fix; see git history / STATE notes).
pub mod ze;
pub mod zeapi;
pub mod qgroups;
pub mod ring;
pub mod devring;
pub mod prof;
pub mod xchg;
pub mod xpipe; // council r1 item 5: chunked large-message exchange (GGML_SYCL_XCHG_CHUNKS)
#[cfg(test)]
mod xchg_sim; // no-GPU fault-injection harness of the exchange (b50-linkstall)
#[cfg(test)]
mod xpipe_sim; // no-GPU harness of the chunked exchange (two queues per simulated card)

#[cfg(feature = "trace")]
pub mod trace;
#[cfg(all(feature = "trace", target_os = "linux", target_arch = "x86_64"))]
pub mod hook;

#[cfg(feature = "relay")]
pub mod link;
