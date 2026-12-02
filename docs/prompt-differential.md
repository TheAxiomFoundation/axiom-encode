# Prompt differential

`scripts/prompt_differential.py` compares the first-attempt encoder prompt
between a base commit and the working tree. It makes no model call.

## Why

One function builds the encoder prompt for every target. A change that is
meant for one jurisdiction, program or document form (new guidance, moved
text, a refactor of the builder) must not change the prompt of the other
targets. The differential is the proof: every target that the change does
not name is byte-identical.

The repository has one stored prompt (`tests/fixtures/openai-prompt-b314efc8.txt`).
Every prompt change must refresh it, and two open pull requests that change
the prompt conflict on it. The differential stores nothing. It renders both
sides when it runs.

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
| `us-cfr-snap` | a CFR section of the SNAP regulations, complete-source-unit mode |
| `us-cfr-snap-not-complete` | the same request without complete-source-unit mode |
| `us-state-manual`, `us-state-table`, `us-rate-only` | a State manual block, a table page, a single-rate source |
| `de-statute`, `tw-statute`, `il-statute` | German, Taiwanese and Israeli statute paths and scripts |
| `ca-policy` | a form with numbered lines |

Add a target when a change selects on something that no target has (a new
jurisdiction prefix, a new document form). Adding a target changes no
existing target.

## Limits

- It proves equality for the targets listed, not for every source. A branch
  of the builder that no target reaches is not covered.
- It renders the cold first prompt with no context files. It does not
  render retry prompts, repair prompts, repo-augmented context or reviewer
  prompts.
- It compares prompts only. A change to a validator check needs the replay
  benchmark (`docs/us-replay-benchmark.md`).
- When the prompt of a target changes on purpose, equality proves nothing
  for that target. A measured comparison of encodes is then necessary.
