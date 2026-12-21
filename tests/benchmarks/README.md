---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Benchmarks

Benchmarks measure performance separately from correctness tests under `tests/unit/` and functional test suites.
They are excluded from default pytest discovery.

- [Microbenchmarks](micro/README.md) measure CPU tensor handling and the memory
  used by transfers, ONNX export and multi-graph tuning on CUDA. These measurements
  cover individual operations and cannot establish end-to-end inference throughput.
