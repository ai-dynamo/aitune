---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# AGENTS.md

## Required rules for AI coding agents

1. Read the [required architecture reading](#required-architecture-reading) before planning, implementing, or
   reviewing an AITune code change. Use it to identify the public workflow and code that own the affected behavior.
2. Preserve [shared behavior across supported backends](#shared-behavior-and-backend-capabilities).
   Identify which tuning workflows and backend capabilities the change affects.
3. Read and follow the [coding guidelines](CODING_GUIDELINES.md) when writing or reviewing code.
4. Choose [unit and functional CI coverage](#choose-tests-for-the-behavior) for the behavior you are changing.
   Report local results and relevant checks that could not run. GitHub already shows routine CI results.
5. [Report gaps in the documentation](#documentation) with the affected section and a specific improvement.

## Development Commands

```bash
make install-dev          # editable install with all dev deps (uses --extra-index-url https://pypi.nvidia.com)
make lint                 # pre-commit, pyrefly, and functional-test metadata validation
make test                 # pytest (unit tests + doctests)
make coverage             # coverage report → htmlcov/
make docs-serve           # Fern docs dev server (run 'make fern-setup' first)

pytest tests/unit/path/to/test_file.py::test_name -v   # single test
pytest -k "keyword" -v                                  # filter by keyword
pytest --no-header -rN tests/unit/ -x                  # fail fast
```

## Choose tests for the behavior

| What the change affects | Where to test |
| --- | --- |
| A focused regression or observable contract that can be exercised without a real compiler or GPU | Add or extend a test in `tests/unit/`. Use the shared fixtures, toy models, and dummy backends below. The default `make test` also runs doctests under `aitune/`. |
| Public API behavior that depends on a real backend or CUDA | Use small, seeded models in [`tests/functional_ci/`](tests/functional_ci/AGENTS.md). Follow its backend selection, eager comparison, and feature-matrix rules. The [Functional CI GPU job](.github/workflows/ci.yml) runs this suite separately from `make test`. |
| A runnable example or application-level scenario that needs a full model, pretrained weights, or deployment | Follow the example's README and use the [example integration workflow](.github/workflows/dispatch.integration.yml) for CI coverage. |

For a suspected defect, first write a focused test that exercises the reported behavior through its normal entry
point. Add a functional test when reproducing it depends on a real backend or application workflow. Follow the
[contribution guide](CONTRIBUTING.md#validation-and-ci) when reporting local checks or requesting maintainer help.

## Documentation

Backend guides live under `docs/guides/backends/`. Example docs live in
`examples/*/README.md`, with `examples/README.md` as the catalog.
Do not hand-maintain duplicate copies under `docs/examples/`.

If a guide is missing or misleading during a task, report the file or section, what information was missing or
unclear, and the smallest change that would help the next contributor.

## Example Workflows

Do not create unit tests for code under `examples/`. Validate example behavior
through the functional workflows instead.

Functional-test variant arguments are passed to tuning and to `run_triton.sh`.
Each example's Triton script consumes the arguments needed for validation and
ignores unrelated arguments, such as a source selector used only during tuning.
Keep argument handling in the example; do not add example-specific filters to
the shared executor. Check required validation arguments explicitly.

## Public API discovery

Before proposing, prototyping, or changing a public API, including examples in design documents:

1. Read [API design](docs/internal/api_design.md) and find the relevant namespaces and signatures in the
   [generated API inventory](docs/internal/api_inventory.md). Distinguish current exports from proposed names.
2. Identify which workflows the change affects. Trace [explicit AOT](docs/internal/api_design.md#aot-workflow)
   and [automatic JIT](docs/internal/api_design.md#jit-workflow) separately for shared behavior.
   Distinguish the tuning workflow from the backend's compilation mode.
3. For backend selection or configuration, consult the [backend inventory](docs/internal/backend_inventory.md).
   To read just one entry from the current source, use
   `python3 scripts/generate_api_inventory.py --backend TorchInductorJitBackend` with the exported class name.
   Check runtime requirements, delegate behavior and validation in the linked source before choosing options.
4. Follow the links to the implementation, including default resolution and inherited behavior.
   Find an existing example and relevant tests for the high-level and granular paths. If no example
   exists, say so. Use the checked-out source if the inventory is stale.
5. Describe what callers can already compose, the specific gap, and the smallest extension that
   closes it. Show how existing calls, defaults and return values behave after the change.

When writing examples or recommending a workflow, start with the highest-level API that meets the
user's requirements. Explain the requirement behind each additional setting.

- **AOT.** Start with `inspect`, `wrap` and `tune`. Use the resolver for a shared objective or compilation
  constraint. Specify backends when the candidate set or build options matter. Introduce `ait.Module`
  when a boundary needs independent configuration.
- **JIT.** Use eager tuning when the first calls are representative. Raise `min_samples` when a known
  number of calls per module is sufficient. Choose deferred tuning when complete requests must finish
  recording first. Explain that `tune.deferred()` enables tuning on the next normal forward. For an
  unfamiliar workload, start with [JIT inspection](docs/guides/jit_inspect.md).

### Maintaining the inventories

- Keep signatures, defaults, capability declarations and option descriptions with their source definitions.
  Update [API design](docs/internal/api_design.md) when ownership or composition changes. For JIT,
  include changes to activation, inspection, readiness, fallback, strategy resolution or rank coordination.
  Keep proposals in their design documents until implemented.
- When changing backend exports, constraints, dependencies, dynamic shapes, delegate behavior or hardware
  support, review the usage notes and guide links in [backend_inventory.py](scripts/backend_inventory.py).
  Check `BACKEND_OPTIONS` and `RELATED` in [the generator](scripts/generate_api_inventory.py) for new supporting
  types. A freshness check cannot detect a change in behavior described only in prose.
- After authorized changes affecting either inventory, run `python3 scripts/generate_api_inventory.py`
  and review both generated Markdown files. Include the affected files with the change. Edit the sources
  and generator to correct generated content. For a read-only freshness check, use
  `python3 scripts/generate_api_inventory.py --check`.

## Architecture References

### Required architecture reading

Read all three references for AITune features, fixes, and code reviews. Use the references under
[Code map](#code-map) to trace the area affected by the change.

- [Why AITune](docs/learn/why_aitune.md) explains the problems AITune solves and what the application owns.
- [Core Concepts](docs/learn/concepts.md) explains tuning boundaries, representative inputs, graph specifications,
  and how a wrapped module uses a strategy and backend. It also compares the AOT and JIT tuning workflows.
- [Design Decisions](docs/guides/advanced/design_decisions.md#tune-at-module-boundaries) explains how AITune
  observes execution, wraps module boundaries, and shares recording and dispatch across tuning workflows.

AITune wraps PyTorch `nn.Module` subgraphs and compiles them with optimized backends.
The **AOT tuning workflow** uses explicit wrapping and `ait.tune()`, with inspection and checkpoint APIs
available.

In the **JIT tuning workflow**, enabling JIT patches `nn.Module.__init__`. AITune intercepts eligible
modules created while the patch is active. Existing instances are unaffected. Import `aitune.torch.jit.enable`
before constructing the model, or construct it inside `with prepare_for_jit_tuning():` using the context manager
from [`aitune.torch.jit.patcher`](aitune/torch/jit/patcher.py). Inference can run outside the block.
AITune records application calls and uses the JIT configuration to decide when to start tuning.

Use **backend build mode** or the specific backend name when describing how an implementation is prepared.
Backends declare `BuildMode.AHEAD_OF_TIME` or `BuildMode.JUST_IN_TIME`. For example, an AOT tuning run can
use Torch Inductor JIT, and a JIT tuning run can select Torch Inductor AOT. The `compilation` option in
`resolve_strategy()` filters backend candidates by build mode.

### Code map

- **AOT APIs and configuration:** `aitune/torch/tuning.py`, `aitune/torch/inspecting/`,
  and `aitune/torch/config.py`. See [Tuning Workflow](docs/guides/advanced/tuning_workflow.md)
  for sample gathering, candidate evaluation, and backend activation.
- **JIT activation, modes, and defaults:** See [JIT inspection](docs/guides/jit_inspect.md) and
  [JIT tuning](docs/guides/jit_tuning.md). Trace activation in `aitune/torch/jit/patcher.py`,
  settings in `config.py`, eager and deferred readiness in `patched_module.py`, and the deferred
  marker in `tune.py`. Check [JIT tests](tests/unit/torch/jit/) and [functional examples](tests/functional/pytorch/jit/).
- **Backends and lifecycle:** `aitune/torch/backend/backend.py`, backend implementations
  under `aitune/torch/backend/`, and `docs/guides/backends/`. See
  [Extending AITune](docs/guides/advanced/extending_aitune.md) for implementation examples and the
  [contribution checklist](CONTRIBUTING.md#contributing-a-backend-or-tuning-strategy) for repository changes.
- **Strategy selection and default candidates for each tuning workflow:** `aitune/torch/tune_strategy/`.
- **Module wrapping and state transitions:** `aitune/torch/module/` and
  `aitune/torch/module_registry.py`.
- **Execution graphs and mutable inputs:** `aitune/torch/module/`, especially `graph_spec.py` and
  `forward_effects_spec.py`. See [Execution Graphs](docs/guides/advanced/execution_graphs.md) for
  graph matching, dynamic shapes, and cache updates.
- **Checkpoint persistence:** `aitune/torch/checkpoint/`.
- **Input normalization:** `aitune/torch/dataloader.py`.
- **Profiling:** `aitune/torch/task/profiling/` contains internal backend profiling;
  `aitune/torch/performance/` contains the user-facing performance attribution profiler.
- **Tuning telemetry:** `aitune/torch/tune_data/`.
- **Dynamo serving:** `aitune/dynamo/` (requires `aitune[dynamo]`).
- **Runtime environment variables:** `aitune/utils/env_vars.py`. Inspection debug
  variables are parsed separately in `aitune/torch/inspecting/module_inspector.py`.

## Trace the change through the public workflow

Start from the public entry point and describe the expected behavior at the affected boundary. For a failure,
trace the path through inspection and wrapping, sample recording and graph matching, strategy selection, backend
build, and inference as far as the evidence requires. Identify the first stage where observed behavior diverges.
Use the smallest representative inputs that preserve the relevant shapes, state, or call sequence.

For behavior shared by AOT and JIT tuning, check the contract through both affected entry points. Use a focused
unit test where it can exercise the behavior. The [call-tree parity test](tests/unit/torch/call_tree/test_cross_mode.py)
compares call trees recorded by `ait.inspect()` and a test-only JIT adapter. It does not exercise production
JIT inspection. The [JIT inspection tests](tests/unit/torch/jit/test_inspect_module.py) use the production
patcher to check module hooks and inspection reports.

## Shared behavior and backend capabilities

Identify the shared contract and the affected tuning workflows and backend cases separately. Implement shared
behavior in the layer that owns the contract and keep compiler- or runtime-specific behavior in the backend that
owns it. Use existing capability declarations and lifecycle hooks when the behavior depends on backend support.

For shared GPU use cases, cover each affected tuning workflow across the functional CI `base` backend cases.
Use capability tags for features such as native artifact export. Represent known failures with scoped strict
`xfail` marks and a reason, following the [functional CI guide](tests/functional_ci/AGENTS.md#known-failures).
Add targeted coverage when an affected workflow, configuration, or topology falls outside the matrix.

## Code Style

Read and follow `CODING_GUIDELINES.md` before you write or review code. It contains the SPDX header,
the ruff and pyrefly rules, and the rules for layout, control flow, typing, errors, and tests.
Review the diff for rules that lint and type checking cannot enforce.

## Pull Requests

Follow the [contribution guide](CONTRIBUTING.md#pull-requests) and use the
[pull request template](.github/pull_request_template.md) to record validation and documentation impact.
Keep each pull request to one logical
change and about 400 changed lines, not counting generated files such as `uv.lock`. If a larger
change is not mechanical (a rename, a move, or a tool auto-fix), split it into a stack with `gh stack`.

## Test Fixtures

Key fixtures in `conftest.py` (all autouse unless noted):

- `module_registry_cleanup` — clears the global module registry after each test.
- `aitune_cache_dir` — isolates the AITune cache in a temporary path per test.
- `jit_cleanup` — calls `jit_reset()` before and after each test.
- `aitune_logging_setup` — initializes logging; set `AITUNE_TESTS_LOG_LEVEL=DEBUG`
  for verbose test logs.
- `torch_device` (not autouse) — selects the test device; override with
  `AITUNE_TESTS_USE_DEVICE`. Defaults to `cuda:0` if available, otherwise CPU.

Toy models live in `tests/toy_models/`. Dummy backends for strategy and unit tests
(`DummyBackend`, `SuccessBackend`, `FailureBackend`) live in `tests/toy_backends.py`.
