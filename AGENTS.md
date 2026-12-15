---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# AGENTS.md

This file provides guidance to AI coding agents working in this repository.

## Development Commands

```bash
make install-dev          # editable install with all dev deps (uses --extra-index-url https://pypi.nvidia.com)
make lint                 # pre-commit --all-files + pyrefly
make test                 # pytest (unit tests + doctests)
make coverage             # coverage report → htmlcov/
make docs-serve           # Fern docs dev server (run 'make fern-setup' first)

pytest tests/unit/path/to/test_file.py::test_name -v   # single test
pytest -k "keyword" -v                                  # filter by keyword
pytest --no-header -rN tests/unit/ -x                  # fail fast
```

Test paths are `aitune/` and `tests/unit/`; doctests run across production code.
Functional tests under `tests/functional/` require a GPU and real backends.

## Documentation

Backend guides live under `docs/guides/backends/`. Example docs live in
`examples/*/README.md`, with `examples/README.md` as the catalog.
Do not hand-maintain duplicate copies under `docs/examples/`.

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

Read the project foundations before changing tuning behavior or reviewing an architecture decision:

- [Why AITune](docs/learn/why_aitune.md) explains the problems AITune solves and what the application owns.
- [Core Concepts](docs/learn/concepts.md) explains tuning boundaries, representative inputs, graph specifications,
  and how a wrapped module uses a strategy and backend. It also compares the AOT and JIT workflows.
- [Design Decisions](docs/guides/advanced/design_decisions.md) explains why AITune tunes at module boundaries
  and lets users provide complete backend and strategy implementations through separate interfaces.

AITune wraps PyTorch `nn.Module` subgraphs and compiles them with optimized backends.
AOT mode uses explicit inspection, wrapping, tuning, and checkpoint APIs. JIT mode
patches modules at import time and controls tuning through JIT configuration.

Use these references when the task touches the corresponding area:

- **AOT APIs and configuration:** `aitune/torch/tuning.py`, `aitune/torch/inspecting/`,
  and `aitune/torch/config.py`. See [Tuning Workflow](docs/guides/advanced/tuning_workflow.md)
  for sample gathering, candidate evaluation, and backend activation.
- **JIT activation, modes, and defaults:** See [JIT inspection](docs/guides/jit_inspect.md) and
  [JIT tuning](docs/guides/jit_tuning.md). Trace activation in `aitune/torch/jit/patcher.py`,
  settings in `config.py`, eager and deferred readiness in `patched_module.py`, and the deferred
  marker in `tune.py`. Check [JIT tests](tests/unit/torch/jit/) and [functional examples](tests/functional/pytorch/jit/).
- **Backends and lifecycle:** `aitune/torch/backend/backend.py`, backend implementations
  under `aitune/torch/backend/`, and `docs/guides/backends/`.
- **Strategy selection and AOT/JIT backend defaults:** `aitune/torch/tune_strategy/`.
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

## Code Style

Read and follow `CODING_GUIDELINES.md` before you write or review code. It contains the SPDX header,
the ruff and pyrefly rules, and the rules for layout, control flow, typing, errors, and tests.

## Pull Requests

Follow the "Pull Requests" section in `CONTRIBUTING.md`. Keep each pull request to one logical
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
