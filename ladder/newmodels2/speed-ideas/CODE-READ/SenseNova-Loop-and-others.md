# SenseNova-Loop, unsloth llama.cpp, lemonade, laya, osaurus, Swiftlet — code read 2026-11-23
## SenseNova-Loop (OpenSenseNova/SenseNova-Loop, `src/sensenova_loop`, docs/inference.md)
A 9B MODEL, not an engine: 24 middle decoder layers executed twice (32 distinct layers -> 56 layer executions) with two-stream mHC; "56 execution-cache slots" (KV per EXECUTION, not per weight). Decode on a bandwidth-bound B50 re-reads the looped weights twice per token (no weight-traffic saving), KV doubles for looped layers. Verdict: not a speed idea for our two models; ignore (also confirmed by matrix #18).
## unsloth-llama (unslothai/llama.cpp)
Upstream llama.cpp mirror (head "Merge pull request #426 ... pinset-rpc-opcount"); its fork-specific code is RPC pinning, nothing for SYCL/MoE. Skip.
## lemonade, laya, osaurus, Swiftlet, tokenwing app, sfnx front end
lemonade = local server wrapper (C++ service); laya = ONNX decision model runtime (node); osaurus/Swiftlet = Swift/Metal apps. No engine mechanism for Arc/SYCL. Skipped on purpose (UI/agents/Apple).
