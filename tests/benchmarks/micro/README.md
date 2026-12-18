---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Microbenchmarks

Measure CPU tensor flattening, output reconstruction, and restoration overhead.
These measurements exclude model execution and do not measure end-to-end inference.

The shared-dimension benchmark measures repeated `GraphSpec.batch_size_range()` calls
for 1, 8, and 32 cache layers. It excludes recording and the first lookup that builds
the graph's index of shared axes.

Run from the repository root:

```bash
python -m pytest -q -s -n 0 tests/benchmarks/micro \
    -o junit_family=legacy \
    --junitxml=microbenchmark-results.xml
```

Compare matching cases on the same idle machine and software environment, without
coverage. Results include repeated samples, median microseconds per call, and
environment details; no latency thresholds are enforced.

CI runs the **Microbenchmarks** job and uploads the `microbenchmark-results` artifact.
