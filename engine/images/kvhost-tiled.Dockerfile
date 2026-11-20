FROM autoengine-llama:5f60181-master
COPY libllama.so.0.9.0 /app/libllama.so.0.9.0
COPY libggml-base.so.0.29.0 /app/libggml-base.so.0.29.0
COPY libggml-cpu.so.0.29.0 /app/libggml-cpu.so.0.29.0
