#!/bin/bash
set -euo pipefail
sudo -n /usr/local/sbin/b50-host-revert
echo "=== Verified post-revert OS state ==="
echo "cpu0 governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "cpu0 epp:      $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null)"
echo "pcie aspm:     $(cat /sys/module/pcie_aspm/parameters/policy 2>/dev/null)"
for d in /sys/class/drm/card*/device/tile0/gt0/freq0; do
  echo "$d: min=$(cat $d/min_freq 2>/dev/null) max=$(cat $d/max_freq 2>/dev/null)"
done
echo "vm: swappiness=$(cat /proc/sys/vm/swappiness) vfs_cache_pressure=$(cat /proc/sys/vm/vfs_cache_pressure)"
