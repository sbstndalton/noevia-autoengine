# CODE-READ: strata performance setup (bramvanoploo/strata-performance-setup @ 70f7341; bash plugin framework)
Read: plugins/tweaks/intel.sh (whole), plugins/tweaks/linux-core.sh (register list + the apply/explain bodies of cpu_performance, pcie_aspm, cstate_limit, iommu_pt), plugin file inventory.
Not read: hosts/strata.sh (3,369 lines of host config), nvidia.sh/amd.sh. This is a system-tuning installer, NOT inference code; value = a checklist of OS knobs that affect host<->GPU latency.
Clone: /srv/noevia-models/b50-scratch/code-read/strata-perf-setup. I only READ MS02 sysfs (no writes).

## P1. The knobs it sets (exact commands) and MS02's CURRENT state (read-only sysfs reads at 03:11 host time, 2026-11-24)
 | knob (plugin id) | command the plugin runs | MS02 now |
 | CPU idle depth (cstate_limit) | for s in /sys/devices/system/cpu/cpu*/cpuidle/state*: latency>10us => echo 1 > $s/disable | states POLL 0us, C1_ACPI 1us, C2_ACPI 127us, C3_ACPI 1048us all ENABLED |
 | governor/EPP (cpu_performance) | powerprofilesctl set performance; governor performance | intel_pstate active, governor powersave, EPP balance_performance |
 | PCIe ASPM (pcie_aspm) | echo performance > /sys/module/pcie_aspm/parameters/policy | policy [default] (BIOS/L1 allowed); both B50 report current_link_speed 2.5 GT/s x1 when idle (link downshifts when idle, retrains under load) |
 | GPU min freq (intel_gpu_perf) | echo max > .../gt_min_freq_mhz (i915) or device/tile0/gt0/freq0/min_freq (xe) | both cards min 1200 / max 2600 MHz (cur 2600 at the time of the read) |
 | P-core affinity (intel_pcore_pinning) | systemd CPUAffinity=/sys/devices/cpu_core/cpus | P-cores 0-7, E-cores 8-23; engine runs -t 4 -tb 16 / -t 16 unpinned; load average 2.4 from other users' jobs |
 | RAPL (intel_rapl) | write constraint_0_max_power_uw into power_limit_uw | long-term 200 W, short-term 75 W, max 55 W: not obviously limiting |
 | iommu=pt, THP | kernel params | cmdline has no iommu=pt; THP [madvise] |
## P2. Why this matters for OUR bottleneck
 RESULT-neon 21g: the CPU-miss path is LATENCY bound (4 threads == 16 threads, ~75-80 ms/pass for 49 split hand-offs; ~1.5 ms per hand-off while the bytes would take 0.1 ms). Every hand-off is a GPU->host->GPU round trip:
 (a) a core in C3 costs up to 1.05 ms to wake (the knob says disable states > 10 us); (b) an idle PCIe link in ASPM L1 / downshifted speed costs 10-100 us (+retrain) per burst of small transfers, 48 layers x several transfers per pass; (c) a GPU whose min freq is 1200 MHz
 clocks down while it waits ~57-61 ms/pass (gpu_wait) for the CPU and must ramp back, and HotRod notes "warm the clocks first: a 5 ms run measures the ramp" (INTEL.md profiling paragraph); (d) powersave/EPP balance_performance delays core frequency ramp for the bursty CPU lane.
## P3. Screen (zero code; needs root on MS02, so NOT done by this read-only job; for the engine agent / owner):
 One A/B on the 21f best config (49152-1, 24 tokens, ms/pass), all four changes at once, reversible at once:
   cstate: for s in /sys/devices/system/cpu/cpu*/cpuidle/state[23]; echo 1 > $s/disable   (revert: echo 0)
   EPP: for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; echo performance > $f   (revert balance_performance)
   GPU: for c in /sys/class/drm/card{0,1}/device/tile0/gt0/freq0; cat $c/max_freq > $c/min_freq   (revert 1200)
   ASPM: echo performance > /sys/module/pcie_aspm/parameters/policy   (revert default; may refuse at runtime -> then skip)
 ABORT: if ms/pass (median of 24 tokens, same sha 9a9617000341 prefix) is not < 0.95x baseline, stop; if it is, bisect the four. Exact (no engine change). Expected gain: unknown; plausible 5-25 ms/pass of 160-170 given the latency finding.
## P4. Not applicable / skip: zram, sysctl_tuning, numa_balancing, hugepages_1g (1 GiB pages could cut TLB misses on the 28 GiB host bank but needs boot params; test only after M1), kernel_mitigations_off (security, not ours to decide), nvidia/amd/jetson/macos/wsl2 plugins, pcie_acs_disable (P2P between the two B50 is not verified; the root-complex route may not exist across a Gen5 CPU port and a Gen4 chipset port).
## RANKED TOP-5 (strata-perf-setup)
1. P3 combined OS-latency screen (zero code; potentially the cheapest large win; exact).
2. EPP/governor alone (if 1 positive, keep only what pays).
3. cstate limit alone.
4. GPU min freq alone.
5. hugepages for the pinned bank (after arcint M2).
