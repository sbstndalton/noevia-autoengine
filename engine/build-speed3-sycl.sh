#!/bin/bash
# Run inside the N5 builder. The SDK archive is from the baseline image.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$here/.." && pwd)
build=${TMPDIR:-/tmp}/noevia-speed3-sycl
sdk=$build/sdk
out=$work/out/speed3-sycl
mkdir -p "$sdk" "$out" "$build/bin-v2"
if [[ ! -f $sdk/.unpacked ]]; then
    tar -xzf "$work/out/speed3-oneapi.tar.gz" -C "$sdk"
    touch "$sdk/.unpacked"
fi
if [[ ! -f $sdk/.compiler-link-unpacked ]]; then
    tar -xzf "$work/out/speed3-compiler-link.tar.gz" -C "$sdk"
    touch "$sdk/.compiler-link-unpacked"
fi

export ONEAPI_ROOT=$sdk/opt/intel/oneapi
compiler=$ONEAPI_ROOT/compiler/2026.1
dnn=$ONEAPI_ROOT/dnnl/2026.0
export MKLROOT=$ONEAPI_ROOT/mkl/2026.1
tbb=$ONEAPI_ROOT/tbb/2023.1
export PATH="$build/bin-v2:$compiler/bin:$PATH"
export LD_LIBRARY_PATH="$compiler/lib:$dnn/lib:$MKLROOT/lib:$tbb/lib/intel64/gcc4.8${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PKG_CONFIG_PATH="$sdk/usr/lib/x86_64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LIBRARY_PATH="$compiler/lib:$dnn/lib:$MKLROOT/lib:$tbb/lib/intel64/gcc4.8${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LDFLAGS="-L$compiler/lib -shared-intel ${LDFLAGS:-}"

ocloc=$(find "$sdk/usr/bin" -maxdepth 1 -type f -name 'ocloc-*' -print -quit)
loader=$(find "$sdk/usr/lib" "$sdk/lib" "$sdk/lib64" -name 'ld-linux-x86-64.so.2' -type f -print -quit 2>/dev/null || true)
test -x "$ocloc" && test -x "$loader"
runtime=$build/ocloc-runtime
mkdir -p "$runtime"
stdcxx=$(find "$sdk/usr/lib" "$sdk/lib" -type f -name 'libstdc++.so.6.*' -print -quit)
test -f "$stdcxx"
if [[ ! -e $runtime/libstdc++.so.6 ]]; then
    ln -s "$stdcxx" "$runtime/libstdc++.so.6"
fi
wrapper=$build/bin-v2/ocloc
if [[ ! -x $wrapper ]]; then
    {
        printf '#!/bin/bash\n'
        printf 'exec %q --library-path %q %q "$@"\n' "$loader" "$runtime:$sdk/usr/local/lib:$sdk/lib/x86_64-linux-gnu:$sdk/usr/lib/x86_64-linux-gnu" "$ocloc"
    } > "$wrapper.new"
    chmod +x "$wrapper.new"
    mv "$wrapper.new" "$wrapper"
fi

icpx --version
ocloc ids bmg_g21
if [[ ${1:-} == --probe ]]; then exit 0; fi
cmake -S "$here/llama" -B "$build/cmake-v4" \
    -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
    -DCMAKE_PREFIX_PATH="$compiler;$MKLROOT;$dnn;$tbb" -DCMAKE_SKIP_RPATH=ON \
    -DDNNL_DIR="$dnn/lib/cmake/dnnl" -DMKL_THREADING=tbb_thread \
    -DGGML_NATIVE=OFF -DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 \
    -DGGML_SYCL_MAX_PARALLEL_LINK_JOBS=3 -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build/cmake-v4" -j 4 --target ggml-sycl
source=$(readlink -f "$build/cmake-v4/bin/libggml-sycl.so")
cp "$source" "$out/${source##*/}.next"
mv "$out/${source##*/}.next" "$out/${source##*/}"
sha256sum "$out/"*.so.*

