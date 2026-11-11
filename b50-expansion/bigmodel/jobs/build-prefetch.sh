# incremental build of the bigmodel prefetch patch on top of the upstream b50 build tree (same commit e97638707)
set -e
B=~/noevia-work/bigmodel/llama/src; U=~/noevia-work/llama-upstream/src
[ -d $U/build-b50/bin ] || { echo "upstream build tree missing"; exit 3; }
[ "$(git -C $U rev-parse HEAD)" = "$(git -C $B rev-parse HEAD~0 2>/dev/null || true)" ] || echo "note: upstream HEAD $(git -C $U rev-parse --short HEAD), ours $(git -C $B rev-parse --short HEAD)"
rsync -a --delete $U/build-b50/ $B/build-b50/
touch $B/ggml/src/ggml-cpu/ggml-cpu.c
docker rm -f bm-build >/dev/null 2>&1 || true
timeout -k 30 780 nice -n 10 docker run --rm --name bm-build --network none -e HOME=/tmp --cpus 12 -u $(id -u):$(id -g) -v ~/noevia-work/bigmodel/llama:/work --entrypoint bash dfd8e9bfdc67 -c "cd /work/src && cmake --build build-b50 --config Release -j 12 --target llama-server 2>&1 | tail -15"
~/noevia-work/bigmodel/bin/make-image.sh src llama-sycl:bigmodel-prefetch 2>&1 | tail -3
