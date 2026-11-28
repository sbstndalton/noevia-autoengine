#!/bin/bash
# Validates minifix: each original repo must FAIL (visible+hidden tests); the reference fix must PASS.
# Runs in the sandbox image with no network; scratch dir under logs/.
set -u; cd "$(dirname "$0")/.."; mkdir -p ../logs; W=$(mktemp -d -p "$PWD/../logs" mfx.XXXX)
for d in minifix/*/; do id=$(basename "$d")
  for mode in orig ref; do rm -rf "$W/r"; cp -r "$d/repo" "$W/r"; cp "$d/hidden_test.py" "$W/r/tests/test_zz_hidden.py"
    if [ $mode = ref ]; then ../.venv/bin/python - "$id" "$W/r" <<'EOF'
import sys; sys.path.insert(0, 'minifix_ref'); from refs import REF
from pathlib import Path
for k, v in REF[sys.argv[1]].items(): Path(sys.argv[2], k).write_text(v)
EOF
    fi
    docker run --rm --name eval-mfxcheck --network none --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 -v "$W/r":/work eval-sandbox:1 bash -c "cd /work && python -m pytest -q -p no:cacheprovider tests >/dev/null 2>&1"; rc=$?
    echo "$id $mode rc=$rc"
  done; done; rm -rf "$W"
