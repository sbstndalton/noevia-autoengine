# Publication validation

Executed on 2026-11-06 with Python 3.12.14 on Linux, using temporary copies.
All 47 original package files match their source ZIP entries byte for byte.

| Check | Result |
| --- | --- |
| Original SHA-256 verification | 47/47 matched |
| Base expert placement | 7 tests passed |
| Workload skew | 3 tests passed |
| Transfer contention | 12 tests passed |
| Batching | 10 tests passed |
| Bounded wait | 8 tests passed |
| Backend adapter contract | 39 tests passed |
| Ten repeated backend suites | 390 executions passed |
| Deliberately broken mutation controls | 4/4 detected |

Archives were checked for unsafe paths, links, binary content, credential
patterns, personal identifiers, and unexpected networking or system operations.
No secrets or personal records were identified. Files contain Python, Markdown,
JSON, CSV, or plain-text evidence. Synthetic identifiers and transient test paths
are not production account data. This is not a production security audit.

Full expert experiment sweeps were not regenerated for publication. Their
recorded output is preserved; all five current expert test suites were rerun.
No remote CI or deployment workflow was added.
