
## 2026-11-12T21:45Z from agent-autoengine (owner approval needed; nothing applied)
1. **RLIMIT_MEMLOCK for io_uring registered buffers.**
   - Today: `ulimit -l` = 8192 KiB, so `IORING_REGISTER_BUFFERS` fails with ENOMEM beyond about four 2 MiB buffers. Measured in rust/nvme-bench.
   - Proposal: `memlock` unlimited (or 4 GiB) for user sebastian (/etc/security/limits.d), and for the engine containers `--ulimit memlock=-1`. The Strata launcher already uses that, and it is a container flag, not a host change.
   - Gain to measure: io_uring fixed buffers against the pread pool's 4.0–4.3 GB/s O_DIRECT.
2. **Docker seccomp blocks io_uring** in the engine containers. InferSSD now falls back to the pread pool (our fix c9ce66f1).
   - Option: a seccomp profile = Docker default + `io_uring_setup`, `io_uring_enter`, `io_uring_register`, for our engine containers only.
   - Needs the default profile JSON from moby; owner decision on loosening it.
3. **Incident 21:36Z:** the user systemd manager (and evalq) died, apparently under memory pressure, while a 104 GB model loaded through the SSD sink with `--memory=31g`.
   - Please check `journalctl -u systemd-oomd` and dmesg.
   - If oomd killed `user@1000.service`, consider `ManagedOOMMemoryPressure=` / `ManagedOOMPreference=avoid` for user@1000 (or excluding evalq.service), so a job's page-cache pressure cannot kill the queue.

## 2026-11-13T21:10Z from b50-link (owner reading; nothing built or applied)
Device-side signalling between the two B50s (li57 ring), what the s0 probe found, and what would unblock it.
1. **No peer access.** `zeDeviceCanAccessPeer` = 0 both ways, P2P props 0, `sharedCrossDeviceAllocCapabilities` = 0
   (GPU0 04:00.0 on root port 00:06.0 Gen5 x8, GPU1 08:00.0 on 00:06.1 Gen4 x4; each card behind its own switch).
   The kernel has CONFIG_PCI_P2PDMA=y, but the xe/L0 stack does not report peer access across these root ports.
   What could change it, for the owner to look into, not us: (a) a NEO/xe release that enables P2P for discrete
   BMG across root ports; (b) the root complex must forward P2P TLPs between 00:06.0 and 00:06.1 (Arrow Lake-HX
   P2P support is not documented: check the BIOS for "PCIe peer-to-peer"/ACS settings); (c) xe dma-buf export of
   VRAM + import on the other card (needs both drivers' P2P, same as (a)). Gain if it works: an exchange is a
   posted write into the peer's VRAM plus local spins; today's measured host path is 26 µs per 20 KB call isolated.
2. **GPU→host writes are not visible to the other card while the writing kernel runs** (default host USM,
   relaxed system-scope atomic store; the reader's loads go to memory at ~1.7 µs each). The likely cause is the
   write staying in the writer's L3. The userspace options still to test (probe v3, built and not run): an uncached /
   write-combined host allocation (`ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED`/`WRITE_COMBINED`) or a system-scope
   fence after the store. No kernel change is needed for those.
3. **Incident 20:12-21:xxZ: the GPU work of killed processes kept running.** Probe v1's spin kernels (thousands of
   work-items, each bounded to 2^24 loads on writes it could never see) outlived their watchdog-killed processes.
   Both GTs stayed in C0 with idle residency frozen, so other jobs (autoengine 046a, 0475) could not load. GPU0 is
   also production `noevia-inference-llama-1`. The xe driver did not pre-empt or kill the dead contexts' work.
   Owner options if it happens again (root, not done by us): wait for the bounded kernels; or a GT reset through
   xe debugfs (`/sys/kernel/debug/dri/<n>/gt0/force_reset`, if present in this kernel) on the affected card,
   with the noevia container on GPU0 stopped first; check dmesg for "xe ... job timeout / engine reset" first.
   Our side is fixed: spin kernels are now bounded to ~1.8 s with a sticky per-card abort, probes use a single
   work-item, < 1 s per kernel and one kernel in flight per card.
