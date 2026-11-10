# Noevia inference experiments

Private archive of two isolated, standard-library Python experiments, saved separately from the Noevia application repository.

## Download and run

The complete 53-file source package, documentation, test runner, and recorded evidence are in [noevia-inference-experiments-publication.zip](noevia-inference-experiments-publication.zip).

After cloning or downloading the repository:

```sh
python -m zipfile -e noevia-inference-experiments-publication.zip experiments
python experiments/tools/run_checks.py
```

Requires Python 3.10+ and only its standard library. No packages, GPU, model downloads, or network service are required. Open `experiments/README.md` for reproduction commands and the package READMEs for assumptions and interpretation.

## Included work

- `synthetic_expert_tiering/`: expert placement across asymmetric transfer paths, workload skew, shared transfer bottlenecks, batching/coalescing, and bounded batch waits. Includes simulators, reports, held-out assessments, and CSV/JSON results.
- `backend_adapter_experiment/`: version-pinned synthetic inference adapter, upgrade/drain/rollback contracts, cancellation and effect-idempotency tests, mutation controls, and an integration plan.
- Root documentation, original artifact hashes, provenance, publication validation, and `tools/run_checks.py`.

All workloads, backends, hardware costs, and effects are synthetic. These are research prototypes, not hardware benchmarks or production-ready integrations. No existing Noevia repository was modified.

## Integrity and validation

Archive SHA-256: `9c12f46f41eca2743bd4013eedc69133acfc1b09434351bad7637bc21ceadeb9`

The ZIP contains 53 files, including 47 original package files preserved byte-for-byte. The check runner verifies those original hashes and executes all five expert-model test suites, the backend contract suite, ten repeated backend suites, and four mutation controls in temporary copies.

Latest rerun before publication: 40 expert-model tests and 39 backend tests passed; 390 repeated backend test executions passed; 4/4 mutation controls detected. Full expert sweeps were not regenerated during publication. See [validation](VALIDATION.md) and [source provenance](PROVENANCE.json).

The expanded source is packaged in the ZIP rather than individually listed in this initial repository commit. Keep the repository private. No license is granted.
