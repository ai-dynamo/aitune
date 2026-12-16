---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Contributing"
---

Contributions are welcome, and they are much appreciated! Every little
helps, and we will always give credit.

When opening an issue, pull request, or discussion, follow the prompts in the applicable GitHub
form or template.

## Types of Contributions

### Report Bugs

Report bugs using the [bug report form](https://github.com/ai-dynamo/aitune/issues/new?template=bug_report.yml).

### Fix Bugs

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

### Implement Features

Look through the GitHub issues for features. Anything tagged with "enhancement" and "help wanted" is open to whoever would like to implement it.

### Write Documentation

NVIDIA AITune could always use more documentation, whether as part of
the official NVIDIA AITune docs, in docstrings, or even on the web in blog posts,
articles, and such.

### Submit Feedback

The best way to propose a feature is to use the
[feature request form](https://github.com/ai-dynamo/aitune/issues/new?template=feature_request.yml).
For questions or general feedback, use
[GitHub Discussions](https://github.com/ai-dynamo/aitune/discussions).

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible to make it easier to implement.

## Sign your Work

We require that all contributors "sign-off" on their commits. This certifies that
the contribution is your original work, or you have the rights to submit it under
the same license or a compatible license.

**Note:** Organization members are exempt from the DCO requirement; their commits
do not need to be signed off.

Any contribution from non-members which contains commits that are not Signed-Off
will not be accepted.

To sign off on a commit, you simply use the `--signoff` (or `-s`) option when committing your changes:
```
$ git commit -s -m "Add cool feature."
```

This will append the following to your commit message:

```
Signed-off-by: Your Name <your@email.com>
```

By doing this, you certify the below:

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

## Get Started!

Ready to contribute? Here's how to set up the `NVIDIA AITune` for local development.

1. Fork the `NVIDIA AITune` repo on GitHub.
2. Clone your fork locally:

```shell
$ git clone git@github.com:your_name_here/aitune.git
```

3. Create a virtual environment with Python 3.11 or newer, then install your local copy and development tools:

```shell
$ cd aitune/
$ python3 -m venv .venv
$ source .venv/bin/activate
$ make install-dev
$ pre-commit install
```

4. Create a branch for local development:

```shell
$ git checkout -b name-of-your-bugfix-or-feature
```

Now you can make your changes locally.

5. When you're done making changes, check that your changes pass the linters and
   tests:

```shell
$ make lint  # pre-commit, pyrefly, and functional-test metadata validation
$ make test  # unit tests and doctests in the active virtual environment
```

Unit tests and [`tests/functional_ci/`](tests/functional_ci/AGENTS.md) share the `test` dependency group,
including Transformers 5. Add small-model GPU coverage to `tests/functional_ci/`, which requires CUDA
and runs against real backends.

For runnable examples, follow the README in the [example catalog](examples/README.md) and use the
[example integration workflow](.github/workflows/dispatch.integration.yml) for CI coverage.

6. Commit your changes and push your branch to GitHub:

```shell
$ git add .
$ git commit -s -m "Your detailed description of your changes."
$ git push origin name-of-your-bugfix-or-feature
```

7. Submit a pull request through the GitHub website.

### Pull Request Guidelines

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, you should update the docs. Put
   your new functionality into a function with a docstring, and add the
   feature to the list in README.md.

## Agent-assisted Development

Claude Code, Codex, and other coding agents are welcome for repository work, but agent output is treated like any other contribution: review the diff, run the relevant checks, and keep changes scoped to the task.

Agents should read `AGENTS.md` before making changes and follow the repository commands, architecture notes, and source-of-truth rules documented there. Repository-specific agent skills live under `.agents/skills/`; when a matching skill exists, use it instead of improvising a parallel workflow.

Use `$aitune-docs-update` for full documentation refreshes so docs changes follow the repository audit workflow. Use `$aitune-commit` before creating commits so commit messages follow the repository's Conventional Commits convention.

## Code Style

Follow [CODING_GUIDELINES.md](https://github.com/ai-dynamo/aitune/blob/main/CODING_GUIDELINES.md). `make lint` checks the rules that tools can enforce.

## Validation and CI

Use the [pull request template](.github/pull_request_template.md) to record local commands and results.
GitHub already shows routine CI results. If CI covers all relevant checks, a brief note that you relied on CI
is enough.

- For a fix, include the smallest reproducible case and the expected and observed behavior.
- For a local GPU check, include the tuning workflow, backend, and GPU. Include dependency versions when they
  affect the result.
- If a relevant check could not run, explain why. If a maintainer needs to approve or start a run, name the
  job and the action needed. For example, an external pull request may need approval for the
  [Functional CI GPU job](.github/workflows/ci.yml) or a maintainer may need to start the
  [example integration workflow](.github/workflows/dispatch.integration.yml).

### Contributing a backend or tuning strategy

For changes to AITune itself, use this checklist alongside the implementation examples in
[Extending AITune](docs/guides/advanced/extending_aitune.md).

- For a backend, declare its build mode and supported execution modes. Check its supported input formats and give
  distinct configurations distinct cache keys. Describe compiler or runtime requirements in the backend guide.
- Check the backend lifecycle through the public tuning workflow. Verify activation, inference, and deactivation
  where applicable. If the backend supports checkpoint reload or artifact export, test those paths as well.
- For a strategy, keep defaults with the strategy that owns candidate selection. Expose workflow-specific
  configuration explicitly and test candidate selection, rejection, and failure behavior with controlled backends.
- Add focused unit coverage for the contract. Use [`tests/functional_ci/`](tests/functional_ci/AGENTS.md)
  when the change depends on a real backend. Identify the affected tuning workflows separately from the backend
  build modes they exercise.

## Pull Requests

Use the pull request template to explain the problem, the resulting behavior, and relevant
validation. Link related issues and state any compatibility changes or checks that were not run.

Keep each pull request small and focused:

- Make one logical change per pull request. Do not add unrelated cleanup.
- Aim for at most about 400 changed lines (added plus deleted). Do not count generated files,
  such as `uv.lock` and `pyrefly-baseline.json`.
- If a change is larger, split it into a stack of pull requests (see below).
- Mechanical changes, such as renames, moves, and tool auto-fixes, can be larger. Say this in the
  pull request description, and do not mix them with other changes.

**Why:** Reviewers find fewer defects when a review has more than about 400 lines. Small pull
requests are reviewed faster, and they are easier to revert.

### Stacked pull requests

A stack is a chain of pull requests. The bottom pull request targets `main`. Each pull request
above it targets the branch below it, so each review shows only one layer. The stack merges from
the bottom to the top. Put the base work at the bottom, for example a new API before the code that
uses it.

Use the [`gh stack`](https://github.com/github/gh-stack) GitHub CLI extension to create and manage
stacks. All branches of a stack must be in the `ai-dynamo/aitune` repository, so you need write
access. If you work from a fork, open one pull request at a time. Open the next one after the one
below it merges.

Install `gh stack` once:

```bash
gh extension install github/gh-stack
git config rerere.enabled true   # remember conflict resolutions between rebases
```

Create a stack and open draft pull requests:

```bash
gh stack init my-feature-api     # create the bottom branch
git commit -s -S -m "feat: add new API"
gh stack add my-feature-usage    # create the next branch on top
git commit -s -S -m "feat: use new API in tuning"
gh stack submit --auto           # push all branches and open draft pull requests
```

Manage the stack:

```bash
gh stack view --short            # show the branches and their pull requests
gh stack down                    # go to the branch below; `gh stack up` goes to the one above
gh stack rebase --upstack        # after you change a lower branch, rebase the branches above it
gh stack push                    # push all branches of the stack
gh stack sync                    # after main moves or a lower pull request merges: fetch, rebase, push
gh stack sync --prune            # same, and delete local branches of merged pull requests
gh stack merge <pr-number>       # merge this pull request and all unmerged ones below it
```

## Documentation

Follow the [docstring guidelines](CODING_GUIDELINES.md#comments-and-docstrings)
when adding or updating functions and methods.

Keep each documentation topic in one source location. Backend guides live under `docs/guides/backends/`, and runnable example documentation lives in `examples/*/README.md` with `examples/README.md` as the catalog. Do not hand-maintain duplicate copies under `docs/examples/`.

## Licensing

By contributing, you agree that your contribution is licensed under the
[Apache 2.0 License](https://github.com/ai-dynamo/aitune/blob/main/LICENSE). All participation is
also governed by the
[Code of Conduct](https://github.com/ai-dynamo/aitune/blob/main/CODE_OF_CONDUCT.md).

