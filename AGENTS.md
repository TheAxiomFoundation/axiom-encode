# Axiom Encode Agent Instructions

AI-assisted encoding infrastructure for Axiom RuleSpec YAML.

This file holds the repository's agent instructions for every tool. `CLAUDE.md` imports it, so add or change a rule here, never in `CLAUDE.md`.

## Quick Start

```bash
uv run axiom-encode encode "26 USC 21"
uv run axiom-encode validate path/to/rules.yaml
uv run axiom-encode eval-suite benchmarks/us_snap_eligibility_refresh.yaml
```

## Active Surface

- Package: `axiom-encode`
- Python module: `axiom_encode`
- CLI binary: `axiom-encode`
- Rule runtime repo: `axiom-rules-engine`
- Jurisdiction repos: canonical policy repositories such as `rulespec-us`, `rulespec-us-tn`, and `rulespec-us-nc`

The encoder emits RuleSpec YAML artifacts. Source documents are expected to live outside Git, with jurisdiction repositories keeping source registries and manifests that point to durable storage.

## Main Components

- `src/axiom_encode/cli.py` - public command surface
- `src/axiom_encode/harness/evals.py` - model eval, prompt, artifact, and benchmark-suite orchestration
- `src/axiom_encode/harness/validator_pipeline.py` - RuleSpec compile, CI, review, and oracle validation
- `src/axiom_encode/harness/backends.py` - Codex/OpenAI/Claude runner adapters
- `src/axiom_encode/harness/encoding_db.py` - local run/session logging
- `src/axiom_encode/supabase_sync.py` - telemetry sync

## Workflow Scope

- Use this repository's docs, CLI commands, RuleSpec specs, oracle registry, eval suites, and validation pipeline as the operating procedure for Axiom work.
- Name generated concepts per the applicable section of the naming contract, `axiom-rules-engine/docs/concept-naming.md` (executable rules, relations, tables/selectors, acronyms). Nothing in `encode --apply` updates the display acronym registries: when a change introduces a new acronym token, the PR author or reviewer flags it per the contract's Acronyms section and closes the flag by updating both registries or linking an owned follow-up.
- Do not use PolicyEngine workflow skills or PolicyEngine implementation skills for Axiom encoding, RuleSpec, corpus, or oracle-parity tasks. PolicyEngine is an oracle/comparison dependency here, not the workflow owner.
- If a reusable workflow is missing, add or propose an Axiom-specific skill or project instruction instead of borrowing a PolicyEngine skill.

## How Much of a Source to Encode

- **Primary sources only:** encode the law, the regulation or the agency document itself, never a summary of it.
- **Laws and regulations:** the unit is the section, or the numbered regulation. Encode it whole, with every part that states a rule. The rest of the Act isn't required.
- **Manuals, handbooks and other agency documents:** the smallest unit is one complete numbered page or section with all its parts. The document counts as encoded only when all its pages or sections are.
- **Drafts:** work may go part by part under a plan for the whole unit, but parts stay unsigned drafts until the unit is complete.
- **Reports:** name what is done, for example "page 1 of the manual". Never call a section, a manual or an Act encoded before it is.
- `axiom-encode encode` takes one stored citation at a time, so a single run can be smaller than the unit. Plan the runs for the whole unit first. No check refuses a partial unit yet.

## PR Discipline

- Every PR to `TheAxiomFoundation/axiom-encode` must go through `/cycle` or an equivalent review-fix loop before it is marked ready for review, and again before merge if substantive changes were made after review. Draft PRs may be opened before the cycle when needed to get CI or review context.
- A valid cycle means: request an independent review, fix actionable findings, rerun the relevant focused tests/checks, and repeat until there are no actionable findings or a documented blocker.
- A blocker permits stopping the cycle, but it does not permit merging with unresolved actionable findings unless the PR records an explicit user or maintainer override.
- Apply this even to prompt, oracle, harness, and validation changes. For docs-only changes, run a lightweight cycle and record the cycle outcome and checks in the PR description or final handoff comment.
- Do not merge encoder PRs while CI is red, stale, or still pending unless the user explicitly overrides that for an emergency.
- Every PR that fixes a validator false positive adds its failing candidate as a fixture in `tests/fixtures/us_replay_benchmark/` (public sources only; held-out cases, hand labels and private-corpus sources such as 12 CFR 1005/1006 never enter the repository), rewrites `snapshot.json` with `scripts/replay_us_failure_bundles.py snapshot --base-ref origin/main`, and explains in the PR body every change to other fixtures' findings. The required `replay benchmark` check fails on a replay error, on a clean fixture or control that becomes refused without a recorded reason, and on any finding that differs from the committed snapshot. See `docs/us-replay-benchmark.md`.

## PR Linkage

Every PR body to `TheAxiomFoundation/axiom-encode` carries two lines, which the `PR linkage` check (`src/axiom_encode/pr_linkage.py`) enforces:

```text
Encoding-Target: us/regulation/7/273/7
Fixes-Run: 42409703021
```

- When you open a PR that fixes a failing encode, fill both lines from the run you are fixing. `Encoding-Target` is the run's corpus citation path (the `citation` input; the last word of the run name), not a `.yaml` path. `Fixes-Run` is the `targeted-signed-reencode.yml` run id (or its `actions/runs` URL); for a local encode, write `local:<encoding_runs id>` (the `run_id` the encoder logs).
- List every encoding and run the PR fixes, comma-separated. CI checks that each signed run exists, is a `targeted-signed-reencode.yml` `workflow_dispatch` run on `main`, and that its citation is listed in `Encoding-Target`. That is the run's primary citation (the last word of the run name); list it also when the fix is for a dependent the run repaired, and list the dependent too.
- For generic work that fixes no particular encoding or run, write `Encoding-Target: none` and `Fixes-Run: none`. Do not omit the lines and do not guess a target.
- PRs opened by the encoder version-bump App are exempt.

## Local Checks

```bash
uv sync --locked --extra dev  # the locked set CI tests on; plain `uv sync` omits pytest and ruff
uv run ruff check pyproject.toml src/axiom_encode scripts tests
python -m compileall -q src/axiom_encode scripts
uv run pytest
```

Use focused tests for small changes, then broaden checks when the change touches shared encoder behavior.

A focused command for small RuleSpec validation or prompt changes:

```bash
uv run pytest -q tests/test_cli.py tests/test_rulespec_validation.py tests/test_evals.py -k "rulespec or prompt"
```

Run the full test suite with `uv run pytest` before publishing broad migration changes.

Tests that execute the real axiom-rules-engine take the `real_engine` fixture (`tests/real_engine.py`) and skip without an engine. CI's `real-engine` job builds the commit pinned in `.github/workflows/ci.yml` (`AXIOM_RULES_ENGINE_REF`) with `axiom-encode engine-bind`, which receipts the binary's bytes, and runs them with `AXIOM_REQUIRE_REAL_ENGINE=1`, which fails rather than skips them. To run them locally against that pin, from a checkout of it:

```bash
uv run axiom-encode engine-bind --axiom-rules-engine-path <engine checkout> --pin <pin>
AXIOM_RULES_ENGINE_ROOT=<engine checkout> AXIOM_RULES_ENGINE_REF=<pin> AXIOM_REQUIRE_REAL_ENGINE=1 uv run pytest -m real_engine
```
