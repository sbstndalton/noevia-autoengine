ARG BASE_IMAGE=autoengine-llama:5f60181-speed-r3-e
FROM ${BASE_IMAGE}
COPY libggml-sycl.so.0.29.0 /app/
