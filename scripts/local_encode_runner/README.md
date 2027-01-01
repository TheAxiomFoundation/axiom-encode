# Local encode runner

`runner.py` (serial runner 1.2.0) and `runner_parallel.py` (parallel runner
0.2.1) are the runner of the live local encode queue, copied byte for byte.
`axiom-encode contributor run` starts `runner_parallel.py` once per batch
(`docs/contributor-encode-queue.md`). Standard library only, Python 3.11+.

What the runner guarantees, per attempt: the installed trusted signing
supervisor runs `axiom-encode encode` on the Codex subscription login; each
worker has its own detached RuleSpec worktree, SQLite database, TMPDIR
outside every git repository and auth outbox; the child environment is built
from a few names (`HOME`, `USER`, `LOGNAME`, `LANG`, `PATH`, `TMPDIR`) and
never holds an API key; `--apply`, `--sync`, signing, pushing and publishing
are refused; a rate, usage or auth limit pauses every worker and does not use
the attempt.

`testing/` holds the runner's fake encoders. They never call a model and
never read a credential. `tests/test_contributor_kit.py` runs the kit with
the unchanged runner and the fake encoder.

| File | SHA-256 at the copy (2026-12-11) |
|---|---|
| `runner.py` | `f6d4973bbfa71d6d37cd02bc573aa9f73ddf7fea3a3bb21439443e59cc05efb7` |
| `runner_parallel.py` | `795c36aadb169c53cee5db309e47416e106afc6e29911c9955caad0e77df19cb` |
| `testing/fake_encoder.py` | `4dcbf3a5ab8dd6b767642cbfc6f623b4d2bf20234134362f356e6e9a03b1d97a` (one docstring line differs from the live copy: a machine-local path was removed) |
| `testing/fake_encoder_parallel.py` | `2c33fa9a773c64c8125a0bf9ec662b35431fd487031d1409756158cd0d43fcdd` |

Changed here since the copy: the outcome `context_incomplete`. The encoder's
pre-encode gate stops a manual block whose page is too long to show; the unit
is final, uses no attempt, and moves no `unknown`, pause or infrastructure
counter. The totals in the summary (`totals.attempts`, attempts by outcome)
count its record. The evidence copy also keeps `surrounding-context.txt`. The digests
above are those of the first copy.

Also changed here: the worklist column `required_imports`.

## Required imports of a unit

The optional worklist column `required_imports` lists the modules that the
encoding of the unit must import: checkout-relative paths, separated by `;`,
at most 16, for example `us-az/policies/des/faa5/x/block-3.yaml`. The runner
passes each path as `encode --required-import-rulespec-path`. The encoder
then shows the module to the model as a required import.

- No column or an empty cell: the command is the same as before.
- Each path must be a module in the unit's own jurisdiction, a regular 0644
  file at the HEAD commit of the policy repo, and not the unit's own target.
  The encoder has the same rule, so a State unit cannot list a federal module.
- The result record has `required_imports_used`: each path with the SHA-256
  of the file before the start of the encoder.
- A findings file (`review_findings`, `feedback_dir`) can name the imports in
  lines of the form `Required import: <path>`. If a file has such lines, they
  must name exactly the unit's list. A line that is almost this form is
  refused too. The runner never reads a path out of another sentence, and it
  does not check the findings files that it writes itself. A file without
  such lines states no list and is accepted.

The preflight checks this for every pending unit, and each attempt checks it
again. A problem stops the run before a model call.

The encoder checks that the result imports the listed modules only with
`--apply`, which this runner never uses. So a clean candidate of this runner
can lack a listed import (issue #3499).

From now on, a change to the runner lands here first, through a reviewed pull
request; the live queue then copies it. The files are excluded from a few
lint rules in `pyproject.toml` so that they stay identical to the live copy.
