cd ~/noevia-work/autoengine
git fetch -q origin 2>/dev/null
keep="autoengine-live|wt/speed-ideas-3|wt/speed-ideas$|autoengine-b50-opus-s0|^/home/sebastian/noevia-work/autoengine$"
freed=0; removed=0; skipped=0
git worktree list --porcelain | awk '/^worktree /{p=$2} /^branch /{print p" "$2}' | while read p ref; do
  b=${ref#refs/heads/}
  echo "$p" | grep -qE "$keep" && { echo "KEEP $p"; continue; }
  tip=$(git rev-parse "$ref" 2>/dev/null)
  git branch -r --contains "$tip" 2>/dev/null | grep -q origin || { echo "NOT-PUSHED $b"; continue; }
  # in use by a process?
  if ls -l /proc/*/cwd 2>/dev/null | grep -q "$p"; then echo "IN-USE $p"; continue; fi
  s=$(du -sm "$p" 2>/dev/null | cut -f1)
  if git worktree remove "$p" 2>/dev/null; then echo "REMOVED ${s}MB $b"; else echo "DIRTY(kept) $b"; fi
done
git worktree prune
df -h / | tail -1
