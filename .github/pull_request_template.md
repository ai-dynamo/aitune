<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->

## Summary

<!-- Explain what changed and why. For a feature or fix, describe the resulting behavior.
For docs, maintenance, or CI, identify the affected guide, dependency, tooling, or workflow.
Include design constraints or tradeoffs when relevant.
Link related issues when available. Use "Closes #123" only when this PR resolves the issue. -->

## Context (optional)

<!-- Include context that helps reviewers, such as the affected workflow, intended audience,
or how you encountered the issue or identified the improvement.
If the change involves a model or application, describe how it uses AITune.
Public links and relevant module structure, inputs, outputs, or cache behavior help reviewers understand the change.
If you prefer not to share model details, you can provide a small, runnable toy model that
reproduces the behavior with the relevant module structure, inputs, outputs, or cache updates.
Remove this section if it adds no context. -->

## Validation

<!-- List local commands and results. If CI covers everything, "CI only" is enough.
GitHub already shows routine CI results.
For bugs, include the smallest reproduction or a link, the expected and observed behavior, and where
the failure occurs if known.
For local GPU checks, include the tuning workflow, backend, and GPU.
Explain any relevant checks that could not run. If a maintainer needs to approve or start a run,
name the job and the action needed. -->

## Compatibility and documentation

<!-- Describe API, configuration, checkpoint, or behavior changes and any migration steps.
Link documentation updates, or state why none are needed. Write "None" if there is no impact. -->

## Checklist

- [ ] This PR contains one logical change; a larger scope or mechanical change is explained above.
- [ ] The validation section describes how this change was checked and any gaps, or explains why checks were unnecessary.
- [ ] If this PR adds or changes functions or methods, their docstrings follow `CODING_GUIDELINES.md`.
