#!/bin/bash
# Copy model files between MS02 and the N5 (DaServer) model store over the direct Thunderbolt link (20 Gbit/s),
# unencrypted, several streams at once. Copy only: deletes nothing on either side. Safe to re-run.
#   ./n5-archive.sh            push every folder of candidates/hf-downloads to the N5 archive
#   ./n5-archive.sh pull NAME  bring one folder back from the archive (for a model removed from MS02)
# How: starts a temporary rsync daemon on the N5, bound to the Thunderbolt address only (10.70.0.1:8730),
# limited to the archive folder and to MS02 (10.70.0.2), and stops it at the end. Nothing is left running
# and no N5 config is changed. ssh is used only to start and stop it. OpenCloud sync (its own ssh tunnel) is not touched.
set -u
SRC=/srv/noevia-models/candidates/hf-downloads
N5="ssh -o BatchMode=yes -o ConnectTimeout=8 -o HostKeyAlias=10.69.0.130 root@10.70.0.1"
ARCH=/mnt/nvme_pool/ai-models/ms02-archive
STREAMS=${STREAMS:-1}   # measured 2026-11-17: 1 stream 918 MB/s, 4 streams 733 MB/s (the N5 disk is the limit, not the link)
echo "$(date -u +%FT%TZ) START ${1:-push} ${2:-}"
$N5 "mkdir -p $ARCH/hf-downloads; cat > /tmp/ms02-archive-rsyncd.conf <<C
pid file = /tmp/ms02-archive-rsyncd.pid
address = 10.70.0.1
port = 8730
[archive]
  path = $ARCH
  read only = no
  uid = root
  gid = root
  hosts allow = 10.70.0.2
  use chroot = yes
C
[ -f /tmp/ms02-archive-rsyncd.pid ] && kill \$(cat /tmp/ms02-archive-rsyncd.pid) 2>/dev/null; sleep 1; rsync --daemon --config=/tmp/ms02-archive-rsyncd.conf" || { echo "could not start the N5 daemon"; exit 1; }
stopd(){ $N5 "kill \$(cat /tmp/ms02-archive-rsyncd.pid) 2>/dev/null; rm -f /tmp/ms02-archive-rsyncd.conf"; }
trap stopd EXIT
sleep 1
URL=rsync://10.70.0.1:8730/archive/hf-downloads
OPTS="-a --partial --inplace --whole-file --exclude=*.part --exclude=*.incomplete --exclude=.cache"
if [ "${1:-push}" = pull ]; then
  [ -n "${2:-}" ] || { echo "usage: $0 pull NAME"; exit 2; }
  ionice -c3 rsync $OPTS --info=stats1 "$URL/$2/" "$SRC/$2/"; rc=$?
else
  cd "$SRC" || exit 1
  rsync $OPTS --dirs --exclude="/*/**" ./ "$URL/" >/dev/null 2>&1
  ls -d */ | sed "s#/##" | xargs -P "$STREAMS" -I{} ionice -c3 rsync $OPTS "{}/" "$URL/{}/"; rc=$?
fi
echo "$(date -u +%FT%TZ) END rc=$rc"
exit $rc
