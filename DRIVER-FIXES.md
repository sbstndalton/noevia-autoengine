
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
