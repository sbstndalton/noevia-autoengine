//! b50-linkstall: fault-injection harness for the event-ordered exchange (xchg.rs) without a GPU.
//!
//! Two simulated cards are in-order queues (one thread each) that run the command stream the C++ wiring
//! (ggml-sycl b50link.cpp) enqueues per allreduce: D2H into the slot's out staging (then signal the D2H event),
//! H2D from the slot's in staging that waits device-side on the slot's go event. A pass is K allreduces whose
//! results a "kernel" accumulates; the pass output (the token) is the accumulator after the pass. A stall is an
//! op that blocks one card's queue for a while, so the relay sees the D2H as still running, exactly as on the
//! B50s. The engine/server policy is emulated around it: where the relay failure is checked (only at the next
//! graph compute = f205937, or also after the pass's synchronize = the fix) and what reaches the client.
use crate::xchg::tests::{cell, mock, new_cell, signal};
use crate::xchg::{Limits, Xchg};
use crate::ze::Handle;
use std::sync::atomic::Ordering::*;
use std::sync::mpsc;
use std::time::{Duration, Instant};

const N: usize = 64; // floats per allreduce
const K: usize = 6; // allreduces per pass (more than SLOTS: slots are reused within a pass, as on the 27B)
const SLOTS: usize = 4;

enum Op {
    Stall(Duration),
    Fill { dst: usize, val: f32 },
    Accum { acc: usize, src: usize },
    D2H { dst: usize, src: usize, ev: usize },
    H2D { dst: usize, src: usize, go: Option<usize>, done: usize },
    Fence(usize),
}

fn buf() -> usize {
    Box::leak(vec![0f32; N].into_boxed_slice()).as_mut_ptr() as usize
}

fn wait_cell(h: usize, limit: Duration, what: &str) {
    let end = Instant::now() + limit;
    while cell(h as Handle).load(Acquire) != 1 {
        assert!(Instant::now() < end, "simulated GPU hang: {what}");
        std::thread::sleep(Duration::from_micros(50));
    }
}

fn card(id: usize) -> mpsc::Sender<Op> {
    let (tx, rx) = mpsc::channel::<Op>();
    std::thread::Builder::new().name(format!("simcard{id}")).spawn(move || {
        for op in rx {
            // SAFETY: all buffers are leaked N-float arrays; staging is at least N*4 bytes.
            unsafe {
                match op {
                    Op::Stall(d) => std::thread::sleep(d),
                    Op::Fill { dst, val } => std::slice::from_raw_parts_mut(dst as *mut f32, N).fill(val),
                    Op::Accum { acc, src } => {
                        let a = std::slice::from_raw_parts_mut(acc as *mut f32, N);
                        let s = std::slice::from_raw_parts(src as *const f32, N);
                        a.iter_mut().zip(s).for_each(|(a, s)| *a += s);
                    }
                    Op::D2H { dst, src, ev } => {
                        std::ptr::copy_nonoverlapping(src as *const f32, dst as *mut f32, N);
                        signal(ev as Handle);
                    }
                    Op::H2D { dst, src, go, done } => {
                        if let Some(g) = go {
                            wait_cell(g, Duration::from_secs(60), "H2D waits on its go event");
                        }
                        std::ptr::copy_nonoverlapping(src as *const f32, dst as *mut f32, N);
                        signal(done as Handle);
                    }
                    Op::Fence(c) => {
                        signal(c as Handle);
                    }
                }
            }
        }
    }).unwrap();
    tx
}

/// Where the server learns about a relay failure.
#[derive(Clone, Copy, PartialEq)]
enum Check {
    NextCompute, // f205937: only at the start of the next graph compute
    SyncStatus,  // b50-linkstall: also llama_synchronize_status right after the pass (before sampling)
}

#[derive(Debug, PartialEq, Clone)]
enum Outcome {
    Token { exact: bool },
    Failed, // the request failed (HTTP 500), no token from this pass
    NoOutput,
}

struct Engine {
    x: Box<Xchg>,
    q: [mpsc::Sender<Op>; 2],
    h2d_done: Vec<[usize; 2]>,
    legacy_out: [usize; 2],
    legacy_in: [usize; 2],
    src: [usize; 2],
    dst: [usize; 2],
    acc: [usize; 2],
    legacy_calls: usize,
}

fn val(pass: usize, j: usize, card: usize) -> f32 {
    (pass * 100 + j * 10 + card + 1) as f32
}

impl Engine {
    fn new(limits: Limits) -> Engine {
        Engine {
            x: Xchg::with_limits(mock(), [0x1 as Handle, 0x2 as Handle], SLOTS, N * 4, limits).unwrap(),
            q: [card(0), card(1)],
            h2d_done: vec![[0, 0]; SLOTS],
            legacy_out: [buf(), buf()],
            legacy_in: [buf(), buf()],
            src: [buf(), buf()],
            dst: [buf(), buf()],
            acc: [buf(), buf()],
            legacy_calls: 0,
        }
    }

    /// ggml_sycl_comm_exchange_b50l: dst0 <- src1, dst1 <- src0.
    fn exchange(&mut self) {
        let nb = N * 4;
        // reuse guard: the slot's previous H2D copies must be complete
        let s = self.x.next_slot();
        for d in 0..2 {
            if self.h2d_done[s][d] != 0 {
                wait_cell(self.h2d_done[s][d], Duration::from_secs(60), "reuse guard");
            }
        }
        if let Some((s, sl)) = self.x.arm(nb) {
            let ev = [new_cell(0) as usize, new_cell(0) as usize];
            for d in 0..2 {
                self.q[d].send(Op::D2H { dst: sl.out[d] as usize, src: self.src[d], ev: ev[d] }).unwrap();
            }
            self.x.post(s, nb, [ev[0] as Handle, ev[1] as Handle]);
            for d in 0..2 {
                let done = new_cell(0) as usize;
                self.q[d].send(Op::H2D { dst: self.dst[d], src: sl.inp[d] as usize, go: Some(sl.go[d] as usize), done }).unwrap();
                self.h2d_done[s][d] = done;
            }
            return;
        }
        // legacy ggml_sycl_comm_exchange: host-waits both D2H copies, host memcpy across, H2D
        self.legacy_calls += 1;
        let ev = [new_cell(0) as usize, new_cell(0) as usize];
        for d in 0..2 {
            self.q[d].send(Op::D2H { dst: self.legacy_out[d], src: self.src[d], ev: ev[d] }).unwrap();
        }
        for e in ev {
            wait_cell(e, Duration::from_secs(60), "legacy D2H");
        }
        // SAFETY: leaked N-float host buffers; the H2D of the previous legacy call completed (in-order + the waits)
        unsafe {
            std::ptr::copy_nonoverlapping(self.legacy_out[1] as *const f32, self.legacy_in[0] as *mut f32, N);
            std::ptr::copy_nonoverlapping(self.legacy_out[0] as *const f32, self.legacy_in[1] as *mut f32, N);
        }
        for d in 0..2 {
            let done = new_cell(0) as usize;
            self.q[d].send(Op::H2D { dst: self.dst[d], src: self.legacy_in[d], go: None, done }).unwrap();
        }
    }

    /// Enqueue one pass (K allreduces); `stall` blocks card `c` before the D2H of allreduce `j`.
    fn enqueue_pass(&mut self, pass: usize, stall: Option<(usize, usize, Duration)>) {
        for d in 0..2 {
            self.q[d].send(Op::Fill { dst: self.acc[d], val: 0.0 }).unwrap();
        }
        for j in 0..K {
            for d in 0..2 {
                self.q[d].send(Op::Fill { dst: self.src[d], val: val(pass, j, d) }).unwrap();
            }
            if let Some((sj, c, dur)) = stall {
                if sj == j {
                    self.q[c].send(Op::Stall(dur)).unwrap();
                }
            }
            self.exchange();
            for d in 0..2 {
                self.q[d].send(Op::Accum { acc: self.acc[d], src: self.dst[d] }).unwrap();
            }
        }
    }

    fn synchronize(&self) {
        let f = [new_cell(0) as usize, new_cell(0) as usize];
        for d in 0..2 {
            self.q[d].send(Op::Fence(f[d])).unwrap();
        }
        for c in f {
            wait_cell(c, Duration::from_secs(90), "synchronize");
        }
    }

    /// The pass output is exact when each card accumulated the peer's K partial values.
    fn output_exact(&self, pass: usize) -> bool {
        (0..2).all(|d| {
            let want: f32 = (0..K).map(|j| val(pass, j, 1 - d)).sum();
            // SAFETY: leaked N-float buffer, both queues drained by synchronize
            unsafe { std::slice::from_raw_parts(self.acc[d] as *const f32, N) }.iter().all(|&v| v == want)
        })
    }
}

/// Run `passes` server iterations. `stall` = (pass, allreduce, card, duration). Passes in `no_output` are prompt
/// chunks without outputs: the server does not synchronize after them (the next pass is enqueued at once).
fn run(limits: Limits, check: Check, passes: usize, stall: Option<(usize, usize, usize, Duration)>,
       no_output: &[usize]) -> (Vec<Outcome>, Engine) {
    let mut e = Engine::new(limits);
    let mut out = Vec::new();
    for p in 0..passes {
        // ggml_backend_sycl_graph_compute: an earlier relay failure fails this compute (both versions)
        if e.x.take_failure() > 0 {
            out.push(Outcome::Failed);
            continue;
        }
        e.enqueue_pass(p, stall.filter(|s| s.0 == p).map(|s| (s.1, s.2, s.3)));
        if no_output.contains(&p) {
            out.push(Outcome::NoOutput);
            continue;
        }
        e.synchronize();
        if check == Check::SyncStatus && e.x.take_failure() > 0 {
            out.push(Outcome::Failed);
            continue;
        }
        out.push(Outcome::Token { exact: e.output_exact(p) });
    }
    e.synchronize();
    (out, e)
}

fn bad_tokens(out: &[Outcome]) -> usize {
    out.iter().filter(|o| **o == Outcome::Token { exact: false }).count()
}

const SEC4: Duration = Duration::from_secs(4);

/// The relay timing of f205937: it gave up on a D2H after 3 s.
fn f205937_limits() -> Limits {
    Limits { warn: Duration::from_secs(3), hang: Duration::from_secs(3) }
}

fn short() -> Limits {
    Limits { warn: Duration::from_millis(100), hang: Duration::from_millis(300) }
}

#[test]
fn sim_no_stall_all_tokens_exact() {
    let (out, e) = run(Limits::default(), Check::SyncStatus, 5, None, &[]);
    assert!(out.iter().all(|o| *o == Outcome::Token { exact: true }), "{out:?}");
    assert_eq!((e.x.err(), e.legacy_calls), (0, 0));
}

// The defect, reproduced: f205937's 3 s give-up + failure checked only at the next compute. A 4 s stall on card 1
// in pass 2 makes pass 2 deliver a token computed from zeroed exchange data; pass 3 then fails.
#[test]
fn sim_reproduces_f205937_bad_token_after_4s_stall() {
    let (out, _) = run(f205937_limits(), Check::NextCompute, 5, Some((2, 3, 1, SEC4)), &[]);
    assert_eq!(out[2], Outcome::Token { exact: false }, "{out:?}");
    assert_eq!(out[3], Outcome::Failed);
    assert_eq!(bad_tokens(&out), 1);
}

// The fix, part 1: the same 4 s stall with the default limits just delays the pass; every token is exact and the
// relay stays on.
#[test]
fn sim_4s_stall_default_limits_every_token_exact() {
    let (out, e) = run(Limits::default(), Check::SyncStatus, 5, Some((2, 3, 1, SEC4)), &[]);
    assert!(out.iter().all(|o| *o == Outcome::Token { exact: true }), "{out:?}");
    let st = e.x.stats();
    assert_eq!((e.x.err(), st.timeouts, st.stalls, e.legacy_calls), (0, 0, 1, 0));
}

// The fix, part 2: a stall past the hang limit (a "dead" card) fails the SAME pass at its synchronize, before any
// token from it; later requests run on the legacy exchange and are exact.
#[test]
fn sim_hang_fails_same_pass_zero_bad_tokens() {
    for (j, c) in [(0, 0), (3, 1), (K - 1, 0)] {
        let (out, e) = run(short(), Check::SyncStatus, 5, Some((2, j, c, Duration::from_secs(1))), &[]);
        assert_eq!(out[2], Outcome::Failed, "allreduce {j} card {c}: {out:?}");
        assert_eq!(bad_tokens(&out), 0, "{out:?}");
        assert!(out[3..].iter().all(|o| *o == Outcome::Token { exact: true }), "{out:?}");
        assert!(e.legacy_calls > 0, "legacy exchange after the failure");
        assert_eq!(e.x.take_failure(), 0, "reported once");
    }
}

// Same hang with f205937's check placement: one bad token (what the sync-path status removes).
#[test]
fn sim_hang_next_compute_check_leaks_one_bad_token() {
    let (out, _) = run(short(), Check::NextCompute, 5, Some((2, 3, 1, Duration::from_secs(1))), &[]);
    assert_eq!((out[2].clone(), bad_tokens(&out)), (Outcome::Token { exact: false }, 1), "{out:?}");
}

// A failure in a prompt chunk without outputs (no synchronize after it; the next chunk is enqueued while the stall
// runs) is caught at the next pass's synchronize: that pass fails, no token from invalid KV.
#[test]
fn sim_hang_in_chunk_without_output_caught_before_next_token() {
    let (out, _) = run(short(), Check::SyncStatus, 5, Some((1, 2, 1, Duration::from_secs(1))), &[1]);
    assert_eq!(out[1], Outcome::NoOutput);
    assert_eq!(out[2], Outcome::Failed, "{out:?}");
    assert_eq!(bad_tokens(&out), 0, "{out:?}");
    assert!(out[3..].iter().all(|o| *o == Outcome::Token { exact: true }), "{out:?}");
}

