# KV hot/cold step (a): autoengine-llama:5f60181-master with libllama rebuilt from branch kv-hotcold (g++ on the N5,
# engine/build-kvhot-lib.sh). Copy-only layer, no compile on MS02. LLAMA_KV_HOST_LAYERS=N enables it (default off).
FROM autoengine-llama:5f60181-master
COPY libllama.so.0 /app/libllama.so.0.9.0
