# How the router could later replace the production endpoint (NOT done; production untouched)

Today production chat inference on MS02 is `noevia-inference-llama-1`: llama-server's own router mode
(`--models-preset /config/models.ini --models-max 1`) on renderD128, published on 10.69.0.133:18000. That mode can only
spawn llama-server children, so it cannot serve Strata models. noevia-router is a drop-in OpenAI front with the same
"one model at a time" rule and an engine per model.

Steps, each owner-approved and outside the 04:05-04:25 / 08:00-08:30 windows:
1. Package: a small image (python:3.14-slim + router.py + engines/ + the Strata checkout and venv), or a systemd user
   unit on MS02. The router spawns `docker run`, so it needs the docker socket (as model-loader does) and /dev/dri for
   the Strata server's engine only through docker.
2. Translate models.ini: one [[models]] entry per preset (same GGUF, ctx, flags), engine = "llamacpp", through
   engines/llama.sh. Keep the production model names as `name`/`aliases` so noevia-web needs no change.
3. Run it beside production on a scratch port, replay synthetic chats (tools, streaming, long context), compare.
4. Cut over: stop the llama container's models.ini router, bind noevia-router to 10.69.0.133:18000 (needs
   `allow_non_loopback = true` and an API key / network policy - the prototype has neither), and keep the old container
   stopped (not removed) for rollback. Model-loader and the embed/rerank/laya containers are untouched.
5. Gaps to close first: per-request auth, /metrics passthrough for the model-loader's views, request queue limits,
   a swap policy for the Laya/embedding residents (they must stay outside the router: it unloads everything else
   it owns), and the GPU lock (the router must take ~/noevia-work/b50.lock while a model is loaded, or the evalq jobs
   must stop sharing the cards with production).
