ARG BASE_IMAGE=autoengine-llama:5f60181-speed-r4-f
FROM ${BASE_IMAGE}
COPY libggml-sycl.so.0.29.0 /app/
