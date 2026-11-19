# Expert tiers (research/EXPERT-TIERS.md): autoengine-llama:5f60181-master with libllama rebuilt from branch xtier
# (g++ on the N5, engine/build-xtier-lib.sh). Copy-only layer, no compile on MS02. AE_EXPERT_TIERS=1 enables it (default off).
FROM autoengine-llama:5f60181-master
COPY libllama.so.0 /app/libllama.so.0.9.0
