# Prompt differential

`scripts/prompt_differential.py` compares the first-attempt encoder prompt
between a base commit and the working tree. It makes no model call.

## Why

One function builds the encoder prompt for every target. A change that is
meant for one jurisdiction, program or document form (new guidance, moved
text, a refactor of the builder) must not change the prompt of the other
targets. The differential is evidence for that: each listed request that the
change does not name is byte-identical. It is evidence for the listed
requests only (see Limits).

The differential adds to the one stored prompt
(`tests/fixtures/openai-prompt-b314efc8.txt`, one UK request on one backend,
checked by `tests/test_claude_api_context.py`). It does not replace it. The
differential stores no prompt: it renders both sides when it runs, so it can
cover many requests without a stored file for each.

## Use

```bash
# list the targets
uv run python scripts/prompt_differential.py targets

# render the working tree; print one hash and size per target
uv run python scripts/prompt_differential.py render

# a change that must not change any prompt (a refactor, a validator change)
uv run python scripts/prompt_differential.py compare --base-ref origin/main

# a change that is meant to change only some targets
uv run python scripts/prompt_differential.py compare --base-ref origin/main \
    --expect-changed tw-statute --diff-dir /tmp/prompt-diff
```

`compare` exits 0 when exactly the targets in `--expect-changed` differ. It
exits 1 when another target differs, when an expected target is
byte-identical, or when a render fails. It exits 2 when git cannot resolve
the base ref. `--diff-dir` writes one unified diff per changed target.

Put the output in the pull request body. For each changed target, say why
the lines changed.

## Targets

The targets are synthetic encode requests: a citation path, a target file
name and a few invented sentences. The sentences are not law text. They
carry only the structure that selects prompt branches: numbered paragraphs,
an exception, a table, a single rate, a form line, and text in German,
Chinese and Hebrew.

| Target | Selects |
|---|---|
| `uk-statute`, `uk-regulation` | UK legislation paths |
| `us-statute-tax` | U.S. Code title 26 |
| `us-statute-missing-dependency` | an exception that cites a section with no copied context |
| `us-statute-proration` | a fraction with a stated denominator |
| `us-cfr-snap` | a CFR section of the SNAP regulations, complete-source-unit mode |
| `us-cfr-snap-not-complete` | the same request without complete-source-unit mode |
| `us-state-manual`, `us-state-table` | a State manual block, a table page |
| `us-rate-only` | a path whose last segment is `rate`, with a percentage |
| `us-manual-dated-floor`, `us-manual-dated-expression-later`, `us-manual-dated-expression-only`, `us-manual-dated-effective-field`, `us-manual-dated-mid-month` | the start-date cases of a date-silent manual unit: the snapshot floor, an `expression_date` that differs, a missing `source_as_of`, an effective date in the row metadata, on the first day of a month and inside one |
| `us-manual-printed-date` | a manual unit that prints an ISO date |
| `de-statute`, `tw-statute`, `il-statute` | German, Taiwanese and Israeli statute paths and scripts |
| `ca-policy` | a form with numbered lines; a single-amount source |

Each request is built as the encode path builds it: the file name of the
target and the canonical reference prefix of its repository path. A target
can name text that its prompt must contain (`expects`). When that text is
gone, `render` and `compare` fail: the target no longer reaches the branch it
was added for, and its marker or its source must be updated.

Add a target when a change selects on something that no target has (a new
jurisdiction prefix, a new document form). Adding a target changes no
existing target.

## Limits

- It proves equality for the listed requests, not for every source. A branch
  of the builder that no target reaches is not covered. Not covered today:
  canonical-concept matches, provision-metadata injection, a request with no
  source metadata, amendment documents, and every branch that needs a policy
  repository or context files.
- It renders the cold first prompt with no context files. It does not
  render retry prompts, repair prompts, repo-augmented context or reviewer
  prompts.
- It compares prompts only. A change to a validator check needs the replay
  benchmark (`docs/us-replay-benchmark.md`).
- When the prompt of a target changes on purpose, equality proves nothing
  for that target. A measured comparison of encodes is then necessary.
