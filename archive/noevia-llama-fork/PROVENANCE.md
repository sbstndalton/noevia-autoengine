# Archived Provenance: `sbstndalton/noevia-llama.cpp`

Consolidated into `sbstndalton/noevia-autoengine` as part of the 3-repo simplification (`noevia-macos`, `noevia`, `noevia-autoengine`).
The upstream `ggml-org/llama.cpp` git history (424 MB) was intentionally not duplicated here; active engine code lives in `engine/llama/`.

## Preserved Refs & SHAs (as of consolidation)
- `noevia/main` (default, tag `noevia-main-b12301-b7e5716`): `b7e57162ce4626366ed6e18849163ece071468a6`
- `noevia/b50-combo` (ancestor of `noevia/main`): `59945a57a9812d6d987e386ad58f7cfc058f4b62`
- `noevia/b50-up-cb44fdb1`: `63da5945c31133ee937e3b1f17e82da63c434e8d`
- `master` (pure upstream `ggml-org/llama.cpp` mirror): `5676dfbe01e7ebe0387913680eee0ed39bf4a363`
- `archive/inference-experiments`: `64eb6af7313e8b0abedc8403b963c334c3032f8a` (unique `b50-review-work/` files preserved here; full `noevia-inference-experiments` history preserved under `experiments/`)

## Preserved Artifacts
- `NOEVIA.md` and `AE-PORTS.md` from `noevia/main`
- `noevia-main-vs-master.patch`: full diff of `origin/master...origin/noevia/main` (22 files)
- `noevia-b50-up-cb44fdb1-vs-master.patch`: full diff of `origin/master...origin/noevia/b50-up-cb44fdb1`
- `b50-review-work/`: 15 source files from commit `64eb6af73` (excluding `.pyc`)
