---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Microbenchmarks

Measure CPU tensor flattening, output reconstruction, and restoration overhead.
These measurements exclude model execution and do not measure end-to-end inference.

Run from the repository root to write JSON and JUnit XML from the same measurements:

```bash
AITUNE_MICROBENCHMARK_RESULTS=microbenchmark-results.json \
python -m pytest -q -s -n 0 tests/benchmarks/micro \
    -o junit_family=legacy \
    --junitxml=microbenchmark-results.xml
```

CI uploads both files in the **Microbenchmarks** job's `microbenchmark-results` artifact.
Locally, set `AITUNE_MICROBENCHMARK_RESULTS` to a different path for each run you want
to keep. Pytest creates the parent directories and replaces the file at session end.
Omit the variable to skip JSON output. JSON reporting works without `--junitxml`.

## Compare runs

The JSON report has `schema_version` 1. Use runs with `exit_code` 0 for comparisons.
The `benchmarks` object contains only passing cases, keyed by the full pytest node ID
including parameter IDs. Match both the node ID and the operation name across runs.
For example, print one row per operation with its median in microseconds per call:

```bash
jq -r '.benchmarks | to_entries[] | .key as $case |
  .value.operations | to_entries[] | [$case, .key, .value.median_us] | @tsv' microbenchmark-results.json
```

Each operation includes the individual `samples_us` and their `median_us`. A higher
median means a slower operation. Reconstruction cases also report `preparation_us`
separately from repeated calls and, where applicable, `prepared_reconstruction`.

Check each case's `environment` before comparing timings. Match the CPU, software
versions, thread count, garbage collection settings, and timing parameters. CI sets
`environment.commit` from `GITHUB_SHA`. For local runs it defaults to `unspecified`.
Use an idle machine without coverage. The suite does not enforce latency thresholds.
