#!/bin/bash
# Start the engine view as a user process on 127.0.0.1:18771 (no systemd, no sudo).
cd "$(dirname "$0")" || exit 1
if ss -ltn | grep -q '127.0.0.1:18771 '; then echo "already listening on 18771"; exit 0; fi
python3 -I build_placement.py
nohup python3 -I engine_view.py >> engine_view.log 2>&1 &
echo $! > engine_view.pid
sleep 1; curl -s -m 3 http://127.0.0.1:18771/api/live | head -c 120; echo
