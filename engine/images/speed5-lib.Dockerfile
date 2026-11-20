ARG BASE_IMAGE=autoengine-llama:5f60181-speed-r5-a
FROM ${BASE_IMAGE}
COPY libllama.so.0.9.0 /app/
