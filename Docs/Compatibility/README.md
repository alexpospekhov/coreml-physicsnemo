> **v2.0 GA Status:** All 32/32 PhysicsNeMo 2.1.1 registered architectures are verified in Swift + MLX (`qualified.tsv`), and 26/26 checkpoints (24 open-license `.aimodel` bundles + 2 fetch recipes) are verified on Core AI 1.0 GA (`COREAI_GA_24MODELS_VERIFICATION.json`). Notes below referring to the 8-package preview apply to the archived v0.1 baseline (`swift.tsv`, `weights.tsv`).

# PhysicsNeMo 2.1.1 compatibility ledger

The source baseline is NVIDIA commit `7e08f49f0af9af547f5834abbdcb7c486e2a4f32`. The ledger provides the denominator for the Swift framework port. Its rows include implementation-level names, imports, aliases and example assets, so the row count is not a count of models. [Pinned source](https://github.com/NVIDIA/physicsnemo/tree/7e08f49f0af9af547f5834abbdcb7c486e2a4f32)

- [Upstream declarations and examples](upstream.tsv) enumerates tracked Python modules, declarations, constructors, public methods, annotated fields, import bindings, all model entry points and every tracked file under examples. Stable IDs use qualified names with distinct prefixes for modules, entry points, v1 aliases and example files. The `source` column identifies a file and line on the pinned revision. Internal modules and test configuration files are retained as file rows. Individual private declarations, Python infrastructure dunders, foreign dependency imports and inherited copies of methods are outside the static declaration inventory. Constructors, calls and collection access are included. Upstream docstrings and source remain authoritative for behavioral semantics and per-model supported shapes.
- [Upstream tests and API docs](references.tsv) links import names and resolved aliases to upstream test files and Sphinx directives. Join by either the original symbol or canonical definition; for a member also look up its class. These links are evidence of a source reference. Running a test against the native implementation requires a separate result. A missing link indicates no directly indexed test or documentation reference.
- [Apple packages and Swift interfaces](swift.tsv) links public artifacts to existing Swift wrappers and fixed input/output shapes. A registry entry and its re-export can refer to the same implementation. The `inference-only` status identifies a wrapper for a trained configuration. The Swift target for an unmapped row is open. FourCastNet maps to PhysicsNeMo AFNO through an Earth-2 loader; three other weather packages have open checkpoint identities.
- [Weight terms and source cards](weights.tsv) records the preview card and upstream weight licence labels separately. The four pinned aerodynamic source cards report the NVIDIA Open Model License. The eight preview cards report Apache-2.0.
- [Weight provenance and outstanding checks](../PHYSICSNEMO_APPLE_COVERAGE.md) and [artifact hashes](../PHYSICSNEMO_APPLE_COVERAGE.json) cover the public Apple preview. Model source, code licence and trained weight terms are separate. For CorrDiff regression, CorrDiff diffusion and StormCast, exact upstream weight identity and applicable upstream terms require confirmation before claiming provenance. For other upstream classes, absence from this weight inventory means availability is unassessed.
- Operation/precision hints come from the lexical scope of each definition, including its documentation. Blank annotations or hints are unknown. Device conformance, indirect dependencies and operator-specific numerical limits require backend tests; the ledger currently contains no hardware qualification claims. Example assets are grouped with their recipes by path for v2.0 acceptance.

## Reproduce and check

Use Python 3.11 or later with a clean Git checkout of the upstream revision. The generator reads the Git tree, source AST, pyproject entry points, tests and Sphinx directives without importing NVIDIA modules. The aliases include the opt-in compatibility maps and lazy exports. Checkout modifications fail the source check. The public wrapper availability is checked in the local Apple repository.

```sh
python3 Tools/framework_inventory.py /path/to/physicsnemo --check
```

Omit `--check` to regenerate. To query outstanding work for a given package, filter `upstream.tsv` by `work_package` and `swift_status`. Source-level API additions and target revisions require reviewed ledger changes.

[Qualified configurations](qualified.tsv) associates an upstream symbol with the Swift implementation, the exact scope tested and a measurement file. A verified-config row represents the listed configurations. The generator checks the symbol, source path and receipt before propagating status to aliases. Other shapes, policies, hardware and model workflows need their own evidence.
