#!/bin/bash
# host side: $1 = source dir, $2 = image tag; packages build-b50 into a copy of the base image
set -eo pipefail
S=~/noevia-work/llama-upstream/$1; T=$2; C=llama-up-pkg
docker rm -f $C >/dev/null 2>&1 || true
docker run --name $C --network none --entrypoint bash dfd8e9bfdc67 -c "rm -rf /app/* && mkdir -p /app"
docker cp $S/build-b50/bin/. $C:/app/
for f in $(find $S/build-b50 -name "*.so*" ! -path "*/CMakeFiles/*"); do docker cp -a $f $C:/app/ 2>/dev/null || docker cp $f $C:/app/; done
LDP=$(docker image inspect dfd8e9bfdc67 --format "{{range .Config.Env}}{{println .}}{{end}}" | sed -n "s/^LD_LIBRARY_PATH=//p")
docker commit --change "ENV LD_LIBRARY_PATH=/app:$LDP" --change "LABEL b50.source=$1 b50.commit=$(git -C $S rev-parse HEAD)" $C $T
docker rm -f $C
docker run --rm --network none --entrypoint /app/llama $T --version 2>&1 | tail -3
