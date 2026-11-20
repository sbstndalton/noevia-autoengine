#!/bin/bash
# SenseNova-Loop-9B downloads (public HF, no token). Owner floor: 120 GB free on /srv/noevia-models.
set -u
D=/srv/noevia-models/candidates/hf-downloads/ladder-sensenova-loop-9b; mkdir -p $D
R=https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/resolve/main
for spec in "SenseNova-Loop-9B-Q4_K_M.gguf 5818631072 5528b06c41a92d0a2413e827ab08531be56b10f881606c6659361b5da507eeed" \
            "SenseNova-Loop-9B-Q8_0.gguf 9798648736 0db6188dbba93527cfd8e162ad6f8331593025d9f9b9e9a3e846a5faa601a0d1"; do
  set -- $spec; f=$1 size=$2 want=$3
  have=$(stat -c %s $D/$f 2>/dev/null || echo 0)
  free=$(df -B1 --output=avail /srv/noevia-models | tail -1)
  if [ $(( free - (size - have) )) -lt 120000000000 ]; then echo "$(date -u +%FT%TZ) SKIP_LOW_DISK $f"; continue; fi
  echo "$(date -u +%FT%TZ) START $f"
  for a in 1 2 3 4 5 6; do
    curl -sS -L -C - --retry 5 --retry-delay 5 -o $D/$f "$R/$f"; [ "$(stat -c %s $D/$f)" = $size ] && break; sleep 10
  done
  got=$(sha256sum $D/$f | cut -d' ' -f1)
  [ "$got" = $want ] && echo "$(date -u +%FT%TZ) OK $f" || echo "$(date -u +%FT%TZ) SHA_MISMATCH $f"
done
df -h /srv/noevia-models | tail -1
