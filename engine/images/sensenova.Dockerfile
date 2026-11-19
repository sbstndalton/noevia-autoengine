# SenseNova-Loop-9B: autoengine-llama:5f60181-master with libllama rebuilt from branch sensenova-loop (arch
# sensenova_loop, ported from OpenSenseNova/llama.cpp 24ea7bb; g++ on the N5, engine/build-sensenova-lib.sh).
# Copy-only layer, no compile on MS02. ggml and the server binaries stay the image's own.
FROM autoengine-llama:5f60181-master
COPY libllama.so.0 /app/libllama.so.0.9.0
