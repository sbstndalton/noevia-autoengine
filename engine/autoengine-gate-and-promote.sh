#!/usr/bin/env bash
# AE-2 dual-B50 lanes: gate and promote (noevia-autoengine engine/autoengine-gate-and-promote.sh).
#
#   --dry-run   (default) offline validation only: AE-1 + AE-2 checkers, derived lane INIs, the plan. No docker, no GPU,
#               no network, no live file touched. Refuses --confirm, --receipt and --force-override-blocked.
#   --staging   gates A-D on the staging project (LLAMA_PIN.json staging{}: ports 18084-18087, baseline :18088), then
#               teardown and a receipt JSON in $AE_GATE_DIR. A signal tears the staging lanes down; any non-zero exit
#               also runs staging-down from here (backup for a hard kill). Before EVERY phase (preflight, up, each gate, each gate-C
#               round and box cycle, the routing eval) it re-checks the 07:20-09:30Z UTC blackout, the maintenance lease
#               (pin maintenance.leaseFile, scope staging) and that the live engine is idle with readable xe fdinfo;
#               anything unreadable refuses (fail-closed). Refuses while a resident preset is unresolved.
#   --promote --receipt FILE --confirm
#               installs the lanes on live MS02 only with a passing receipt for exactly the current pin, compose and
#               lane INI sha256s (and a router commit for gate D), outside the blackout, with a promote-scope lease,
#               model-loader paused/stopped/repointed, and only when pin facade.ready is true. Backs up compose.b50.yaml
#               and models.ini first. Any failure after the single container is stopped (error, unhealthy lane, signal,
#               blackout, model-loader restarting it) rolls back by itself. Every other non-zero exit of the python
#               promote (a crash is rc 1, death by signal is 128+N) runs `recover` bound to this run's backup dir, which
#               rolls back only when that run's state.json says the stop had begun. Run it under setsid/systemd-run
#               with a log file; promote also appends its log to <backup dir>/promote.log.
#   --rollback --confirm
#               stops the lane containers and restores the single container: snapshots the current compose.b50.yaml +
#               models.ini, then restores them from the newest backup when they drifted. Refuses, changing nothing,
#               when that backup is missing. Never deletes model weights or volumes.
#   --rollback --staging
#               docker compose down for the staging project only (no -v).
#   --allow-test-clock
#               tests only: honour AE_NOW_UTC (HH:MM or YYYY-MM-DDTHH:MM[:SS]Z). Without it a set AE_NOW_UTC is refused,
#               and --staging/--promote stop before any docker call while a test clock is in use.
#
# Environment: AE_PIN, AE_GATE_DIR (default ~/noevia-work/agents/gate/ae2-lanes), AE_DOCKER (default docker),
# AE_NOW_UTC (tests, with --allow-test-clock), AE_LIVE_COMPOSE (read-only env parity source), AE_BASELINE_URL,
# AE_ROUTING_GATE_CMD (PR2 routing eval for gate D; must print a JSON verdict line), AE_RELOAD_TIMEOUT_SEC (may only lower
# the pin's restore.reloadTimeoutSec), AE_KEEP_STAGING=1, AE_GATE_LIB (tests only: the gate library to run).
# Exit: 0 ok, 1 refused/failed (or promote crashed and the recovery handler brought the single container back),
#       2 usage, 3 blackout, 4 staging guard refused / promote failed and rolled back,
#       5 promote failed and neither the auto-rollback nor the recovery handler brought the single container back (ALERT).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
PIN="${AE_PIN:-$HERE/LLAMA_PIN.json}"
export AE_GATE_DIR="${AE_GATE_DIR:-$HOME/noevia-work/agents/gate/ae2-lanes}"

MODE=""
STAGING=0
FORCE=0
CONFIRM=0
RECEIPT=""
TEST_CLOCK=0

# Never fails: after an SSH drop stdout is a dead pty (EIO) and set -e must not end the script before recovery runs.
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" 2>/dev/null || true; }
die() { log "REFUSE: $1"; exit "${2:-1}"; }
usage() { sed -n '2,/^set -euo pipefail/{/^#/p}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
set_mode() { [[ -z "$MODE" || "$MODE" == "$1" ]] || die "pick one of --dry-run / --staging / --promote / --rollback" 2; MODE="$1"; }
lib() {
  local flags=()
  [[ "$TEST_CLOCK" == 1 ]] && flags+=(--allow-test-clock)
  [[ "$FORCE" == 1 ]] && flags+=(--force-override-blocked)
  python3 "${AE_GATE_LIB:-$HERE/ae2-gate-lib.py}" --pin "$PIN" --root "$ROOT" --gate-dir "$AE_GATE_DIR" "${flags[@]}" "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) set_mode dry-run ;;
    --staging) STAGING=1 ;;
    --promote) set_mode promote ;;
    --rollback) set_mode rollback ;;
    --force-override-blocked) FORCE=1 ;;
    --allow-test-clock) TEST_CLOCK=1 ;;
    --confirm) CONFIRM=1 ;;
    --receipt) [[ $# -ge 2 ]] || die "--receipt needs a file" 2; RECEIPT="$2"; shift ;;
    --receipt=*) RECEIPT="${1#--receipt=}" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" 2 ;;
  esac
  shift
done
if [[ "$STAGING" == 1 && -z "$MODE" ]]; then MODE=staging; fi
if [[ "$STAGING" == 1 && "$MODE" != staging && "$MODE" != rollback ]]; then die "--staging goes alone or with --rollback" 2; fi
MODE="${MODE:-dry-run}"
if [[ -n "$RECEIPT" && "$MODE" != promote ]]; then die "--receipt only goes with --promote" 2; fi
if [[ "$CONFIRM" == 1 && "$MODE" != promote && "$MODE" != rollback ]]; then die "--confirm only goes with --promote or --rollback" 2; fi
if [[ "$FORCE" == 1 && "$MODE" != staging && "$MODE" != promote ]]; then die "--force-override-blocked only goes with --staging or --promote" 2; fi

no_test_clock() {
  # Real staging/promotion runs on the system clock only.
  if [[ "$TEST_CLOCK" == 1 || -n "${AE_NOW_UTC+x}" ]]; then
    die "test clock in use (--allow-test-clock / AE_NOW_UTC): --$MODE stops here, before any docker call" 2
  fi
}

validate() {
  local live extra=()
  # Read-only: when the live single-container compose is on this host, its 7 container env vars must equal the lanes'.
  live="${AE_LIVE_COMPOSE:-$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["rollback"]["compose"])' "$PIN")}"
  if [[ -r "$live" ]]; then extra=(--live-compose "$live"); else log "NOTE: $live not readable here; env parity checked against the pin only"; fi
  python3 "$HERE/check-ae1-config.py" --pin "$PIN" --root "$ROOT" -q
  python3 "$HERE/check-ae2-lanes.py" --pin "$PIN" --root "$ROOT" -q "${extra[@]}"
  python3 "$HERE/derive-lane-inis.py" --root "$ROOT" --check
}

blackout_guard() {
  local rc=0
  lib blackout || rc=$?
  if [[ "$rc" == 3 ]]; then
    if [[ "$FORCE" == 1 ]]; then
      log "WARN: --force-override-blocked: running inside the UTC blackout on explicit request"
    else
      die "UTC blackout 07:20-09:30Z: no staging or promotion now (use --force-override-blocked only on the owner's word)" 3
    fi
  elif [[ "$rc" != 0 ]]; then
    die "blackout check failed (rc $rc)" 2
  fi
}

case "$MODE" in
  dry-run)
    [[ "$CONFIRM" == 0 && -z "$RECEIPT" && "$FORCE" == 0 ]] || die "--dry-run takes no --confirm / --receipt / --force-override-blocked" 2
    log "AE-2 dry-run: offline validation (no docker, no GPU, no network, no live file)"
    validate
    lib plan
    if ! lib unresolved; then log "NOTE: --staging/--promote will refuse until every resident preset is set"; fi
    log "DRY-RUN PASS"
    ;;
  staging)
    blackout_guard
    validate
    lib unresolved || die "unresolved resident preset(s); set them in models.ini + LLAMA_PIN.json first"
    no_test_clock
    log "AE-2 staging: project $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["staging"]["project"])' "$PIN"), receipts in $AE_GATE_DIR"
    # The python side turns SIGTERM/SIGHUP/SIGINT into a staging teardown; the shell waits for it, then makes sure.
    trap 'log "signal received: waiting for staging-run to tear the staging lanes down"' INT TERM HUP
    rc=0; lib staging-run || rc=$?
    if [[ "$rc" != 0 ]] && ! [[ "$rc" == 1 && "${AE_KEEP_STAGING:-}" == 1 ]]; then
      log "staging-run ended with rc $rc: making sure the staging project is down"
      lib staging-down || log "ALERT: staging-down failed (rc $?); run --rollback --staging"
    fi
    exit "$rc"
    ;;
  promote)
    [[ -n "$RECEIPT" ]] || die "--promote needs --receipt FILE from a passing --staging run"
    [[ "$CONFIRM" == 1 ]] || die "--promote changes live MS02 inference; add --confirm"
    blackout_guard
    validate
    lib receipt-verify "$RECEIPT" || die "receipt does not match a passing gate run for the current files"
    lib facade-ready || die "the :18000 lane router (PR2) is not ready"
    no_test_clock
    # The python side turns SIGTERM/SIGHUP/SIGINT into its own rollback; the shell waits for it, then double-checks.
    RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"  # the run's backup dir name; recover reads only this run's state
    trap 'log "signal received: waiting for promote to finish its own recovery"' INT TERM HUP
    rc=0; lib --run-id "$RUN_ID" promote || rc=$?
    case "$rc" in
      0) ;;
      3) die "UTC blackout: promote refused before stopping the single container" 3 ;;
      6) die "promote refused before stopping the single container (nothing stopped)" 1 ;;
      4) log "promote failed; the auto-rollback restored the single container"; exit 4 ;;
      5) log "ALERT: promote failed and the auto-rollback did not bring the single container back healthy; run --rollback --confirm"; exit 5 ;;
      *) # 1 = uncaught crash, 128+N = killed by a signal, anything else unknown: recover is a no-op unless this run's
         # state.json says the stop had begun (stopping/starting), so it is always safe to run.
         log "promote ended abnormally (rc $rc): running the recovery handler for run $RUN_ID"
         rrc=0; lib --run-id "$RUN_ID" recover || rrc=$?
         if [[ "$rrc" != 0 ]]; then
           log "ALERT: recovery rc $rrc; run --rollback --confirm and check by hand"; exit 5
         fi
         log "recovery handler done for run $RUN_ID"; exit 1 ;;
    esac
    trap - INT TERM HUP
    ;;
  rollback)
    if [[ "$STAGING" == 1 ]]; then
      lib staging-down
    else
      [[ "$CONFIRM" == 1 ]] || die "--rollback changes live MS02 inference; add --confirm"
      lib rollback
    fi
    ;;
esac
