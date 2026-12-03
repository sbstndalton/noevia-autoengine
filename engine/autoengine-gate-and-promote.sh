#!/usr/bin/env bash
# AE-2 dual-B50 lanes: gate and promote (noevia-autoengine engine/autoengine-gate-and-promote.sh).
#
#   --dry-run   (default) offline validation only: AE-1 + AE-2 checkers, derived lane INIs, the plan. No docker, no GPU,
#               no network, no live file touched.
#   --staging   gates A-D on the staging project (LLAMA_PIN.json staging{}: ports 18084-18087, baseline :18088), then
#               teardown and a receipt JSON in $AE_GATE_DIR. Refuses inside the 07:20-09:30Z UTC blackout unless
#               --force-override-blocked, refuses while a resident preset is unresolved, and refuses while the live
#               engine holds VRAM (staging shares the cards).
#   --promote --receipt FILE --confirm
#               installs the lanes on live MS02 only with a passing receipt for exactly the current pin, compose and
#               lane INI sha256s, outside the blackout, and only when pin facade.ready is true. Backs up compose.b50.yaml
#               and models.ini first; rolls back by itself if a lane is not healthy.
#   --rollback --confirm
#               stops the lane containers and restores the single container (compose.b50.yaml + models.ini, from the newest
#               backup when they changed). Never deletes model weights or volumes.
#   --rollback --staging
#               docker compose down for the staging project only (no -v).
#
# Environment: AE_PIN, AE_GATE_DIR (default ~/noevia-work/agents/gate/ae2-lanes), AE_DOCKER (default docker),
# AE_NOW_UTC (HH:MM, tests), AE_LIVE_COMPOSE (read-only env parity source), AE_BASELINE_URL, AE_ROUTING_GATE_CMD (PR2 routing eval for gate D), AE_KEEP_STAGING=1.
# Exit: 0 ok, 1 refused/failed, 2 usage, 3 blackout.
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

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
die() { log "REFUSE: $1"; exit "${2:-1}"; }
usage() { sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
set_mode() { [[ -z "$MODE" || "$MODE" == "$1" ]] || die "pick one of --dry-run / --staging / --promote / --rollback" 2; MODE="$1"; }
lib() { python3 "$HERE/ae2-gate-lib.py" --pin "$PIN" --root "$ROOT" --gate-dir "$AE_GATE_DIR" "$@"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) set_mode dry-run ;;
    --staging) STAGING=1 ;;
    --promote) set_mode promote ;;
    --rollback) set_mode rollback ;;
    --force-override-blocked) FORCE=1 ;;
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
    log "AE-2 staging: project $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["staging"]["project"])' "$PIN"), receipts in $AE_GATE_DIR"
    lib staging-run
    ;;
  promote)
    [[ -n "$RECEIPT" ]] || die "--promote needs --receipt FILE from a passing --staging run"
    [[ "$CONFIRM" == 1 ]] || die "--promote changes live MS02 inference; add --confirm"
    blackout_guard
    validate
    lib receipt-verify "$RECEIPT" || die "receipt does not match a passing gate run for the current files"
    lib facade-ready || die "the :18000 lane router (PR2) is not ready"
    lib promote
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
