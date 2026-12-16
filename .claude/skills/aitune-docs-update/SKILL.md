---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
name: aitune-docs-update
description: Audit and update AITune documentation, including API and backend references read directly from source
allowed-tools: Read, Write, Edit, Grep, Glob, Bash
license: Apache-2.0
---

# Update AITune documentation

With no arguments, audit documentation across the project. If a focus area is supplied in `$ARGUMENTS`,
prioritize it while scanning related guides and examples. For the release checklist, review API and backend
references against the release candidate, using changes since the previous release to focus the review.

## Review API and backend references

1. Read the [API design guide](../../../docs/internal/api_design.md), [API inventory](../../../docs/internal/api_inventory.md), and
   [backend source index](../../../docs/internal/backend_inventory.md). Compare the index with
   [backend exports](../../../aitune/torch/backend/__init__.py) and verify that the source and guide links resolve.
2. Read [torch exports](../../../aitune/torch/__init__.py) and relevant subpackage exports. Follow re-exports to
   definitions. Refresh inventory entries for changed exports, signatures, fields and source links. Keep supporting
   declarations that are used in documented workflows. Check config factories, inherited capabilities, delegates,
   and runtime validation as relevant. Treat defaults defined by optional dependencies as version dependent
   unless the source declares a fixed value.
3. Check AOT and JIT examples against the entry points they use. Update explanations when composition or
   behavior changes. Update the index when backend exports or paths change. Read source directly for exact
   declarations and keep the index focused on links.

## Report and edit

Report discrepancies with the affected section, supporting source, and proposed correction. Keep this phase
read-only. Apply corrections after the user approves them, or when the user has already requested the
specific edits. Recheck changed links and examples against the source.
