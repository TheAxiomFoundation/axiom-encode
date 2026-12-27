# EncodeBench reference set

A fixed set of 40 source units that every installed encoder runtime runs
once, under the same pins, so that one row per runtime version gives a
like-for-like trend line of the encoder. The encoder track
([`encodebench-encoder-track.md`](encodebench-encoder-track.md)) pairs two
arms of one change; the reference set answers a different question: is the
installed encoder getting better from one runtime to the next?

The next version is designed in
[`encodebench-reference-v2.md`](encodebench-reference-v2.md).

Files:

| File | Content |
|---|---|
| `benchmarks/encodebench_reference_v1.expect.yaml` | pins, units, expectations (frozen) |
| `benchmarks/encodebench_reference_v1.starts.yaml` | start expectations of the same units; names the digest of the frozen file |
| `benchmarks/encodebench_reference_v1.yaml` | the suite manifest (same units, same order) |
| `scripts/encodebench_reference/run_reference.py` | the runner (one runtime, resumable) |
| `scripts/encodebench_reference/wrapper.py` | verification-only encode, logged |
| `src/axiom_encode/harness/encodebench_reference.py` | rule kind, audit, row, comparison, ledger |
| `src/axiom_encode/harness/encodebench_starts.py` | start expectations and the start audit |
| `src/axiom_encode/harness/encodebench_kit.py` | records and rows from an A/B kit folder |

## Frozen inputs

Chosen once on 2026-12-19. A change to a unit, a pin or an expectation is a
new suite version (v2), never an edit of v1.

| Pin | Value |
|---|---|
| corpus | `axiom-corpus` bb80d145, release `us-rulespec-2026-12-15-ecfr-273-4-stored-text` (has 7 CFR 273 paragraphs) |
| policy | `rulespec-us` main 53f9576c plus a two-file corpus pin commit (tree f3ec375b); `prepare-policy` makes the commit byte for byte (fixed author, date, message: a31e70dc) |
| rules engine | 89571cc2 |
| runner | `sol=codex:gpt-6.1-sol`, Codex CLI 0.159.0 (the same binary in every runtime since 0.2.2324; a different binary refuses) |
| mode | `repo-augmented` (the production default), `--require-complete-source-unit` |
| budget | one attempt, no escalation, no feedback or review retry, 900 s timeout |

## Units

40 units: 30 SNAP (16 federal regulation paragraphs, 14 Arizona manual
blocks), 3 SSI (federal statute), 5 TANF (Arizona cash assistance, Texas,
Georgia manuals), 2 Medicaid (federal training examples).

| Kind | Units | Right answer |
|---|---:|---|
| `computed_rule` | 14 | a substantive rule that has the listed conditions and values |
| `count_threshold` | 12 | the same, with a count, age or amount compared at the stated bound |
| `parameter_table` | 6 | every listed amount, on every listed effective date |
| `duty_control` | 5 | no substantive rule: refused, classified, or only staff-duty rules |
| `example_control` | 3 | no substantive rule; no number of the example as a rule value |

| Difficulty | Units | Meaning |
|---|---:|---|
| `passes` | 9 | gate pass and reviewer yes on 0.2.2446 at these pins |
| `known_cause` | 14 | failed for a cause that an open change addresses: ancestor-module import (#2678), count conditions (#2669), numeric recall (#2457, #2441), test obligations (#2448) |
| `settled` | 17 | the expected answer follows from the text; no prior signal used |

Selection rules: no unit has a module in the pinned policy tree (in
repo-augmented mode the encoder would see the answer); 21 units have a
stored 0.2.2446 attempt at exactly these pins, which seeds the first point.
Units reused from earlier kits: the count-threshold A/B (Arizona utility,
shelter, medical and cash-assistance blocks), the 7 CFR 273 paragraphs of
the Arizona queue at these pins, and SSI and TANF units of the US suite v0
and the queue.

## Expectations and the audit

Each unit records `expect.computed` (true: a correct encoding has a
substantive rule) and, for computed units, what the audit checks: values
(`any_of` or `all_of`, with optional comparators and an optional
`effective_from` that ties the numbers to one rule version), conditions (an
id and short name patterns), effective dates, and numbers the encoding must
not invent. The file holds ids, numbers and patterns only, no source text. A
small count ("more than one", "two or more") may be a fact predicate, so it
is a condition, not a value (the count-form rule of #2669 leaves those
wordings alone).

The audit reads a gate-pass module and never runs it:

| Finding | When |
|---|---|
| `value_missing` | no rule (no rule version of the value's date, when it gives one) holds the expected number, or one of an `all_of` list |
| `comparator_missing` | the number is there, but no formula that uses it has an expected comparator |
| `condition_missing` | nothing of the program rules matches the condition: formulas and names of substantive derived rules, parameter rules, deferred output ids (a declared input that nothing reads, or a staff-duty rule, does not count) |
| `effective_date_missing` | no rule version starts on an expected date |
| `invented_value` | a rule holds a number the unit must not invent (controls included) |
| `no_substantive_rule` | a computed unit whose module has only duties, examples or constants |
| `control_encoded` | a control unit whose module has a substantive rule; for a worked-example control also a module that encodes the example as rules |

The rule kind of a module (`substantive`, `mixed`, `duty_only`, `example`,
`other`) is the module-only form of the EncodeBench rule-kind classifier:
staff-duty rules by name and type, worked-example rules by example words
(and, for worked-example controls only, by person names read from the
source text), and readers inside the module.

Example: the Arizona utility block 4 lists five situations. A module that
encodes four of them and leaves out the shared-meter situation gets
`condition_missing:separate_units_shared_meter`, so its gate pass counts as
a wrong pass. In the count-threshold A/B, both gate passes of the Arizona
utility block 21 (worked examples) encoded the example persons as rules;
the audit marks them `control_encoded`.

### Start dates

The audit above does not see a start that nothing supports. A second audit checks
every `effective_from` of a gate pass and keeps its findings apart, so `correct`
and the trend line do not change:

| Finding | When |
|---|---|
| `start_without_basis` | the validator's start-basis rule refuses the start |
| `start_forbidden` | the start is on a forbidden date (`0001-01-01` for every unit) |
| `start_outside_only` | the unit lists its right dates and the start is on another one |

The rule needs the kept workspace of the attempt and the pinned corpus release.
The release is checked with the key file of the run's runtime or of the kit;
`--trust-roots <signing-trust-roots.json>` names another one. When an input is
gone or differs, the starts of that pass are "not measured" and the row says
why; the rest of the row does not change. The row gives `correct_v2` only when
every gate pass was measured. The starts of a stored queue row never are. A run
or kit row with unmeasured starts enters the ledger only with `--allow-partial`.

## Row

One row per run of one encoder commit. The origin is `run`, `stored` or `kit`:

| Field | Meaning |
|---|---|
| `attempts`, `infra_attempts` | measured encoder invocations; rate or auth failures, and stops because the Codex login could not be used (not measurements) |
| `units_measured` | units with a measured attempt; the counts below read only these |
| `context_incomplete` | units that the pre-encode gate stopped before any model call, because the rest of the manual page, or the sections above the unit, are too long to show |
| `gate_passes` | validator accepted the module |
| `substantive_passes` | gate passes whose module has a substantive rule |
| `reviewer_yes` | gate passes with reviewer yes |
| `audit_findings` | findings on gate passes, also by check |
| `wrong_passes` | gate passes with at least one finding |
| `audit_unmeasured` | gate passes whose module could not be read back; their `correct` is unknown |
| `controls.refused_correctly` | control units that were refused, classified (`non_computational`, `deferred_only`), or passed with no substantive rule and no finding; an error or a timeout is not a refusal |
| `correct` | computed units: substantive pass and no finding; control units: as `controls.refused_correctly` |
| `starts` | the start audit: gate passes measured and not measured (with the reason), findings by check, `correct_v2` (empty when a gate pass was not measured), and the code that decided the basis |
| `per_unit[].correct_v2` | `correct`, and no start finding; empty for a gate pass whose starts were not measured |
| `comparison` | paired with the previous row, or with the row that `--compare-to` names: per unit, exact McNemar on gate pass and on `correct`, over units measured in both; `previous` names the version, commit, origin and run id; `cross_origin` marks a pair of two origins (two runners) |
| `kit` | (kit rows) kit name, arm, run, the arm's encoder options, how they depart from the pins, freeze digest, and the encoder version that folded the row |
| `backfill` | (rows added after the fact) date, source kit and caveats |

A `context_incomplete` unit is no attempt and no failure: it is in no count
of the row and in no pair of a comparison. The fold needs the full proof from
the attempt's `encodings.db`: a non-zero exit, status `pre_encode_blocked`, the
enforced `context_incomplete` finding and a recorded count of zero attempts.
Anything less stays an error. The state is final, so the row needs no
`--allow-partial` for it. Such a row has no site file, which needs a result for
every unit.

A stored row reads queue attempts: the unit's earliest measured first
attempt of a run on that encoder version (an infra attempt is skipped; the
queue numbers its retry as the next attempt, and that retry counts when
every earlier attempt of the run was infra), with
the pinned corpus commit, a policy head whose tree is the pinned tree, the
pinned engine and model, no feedback, no sibling overlay and no target
module. A gate pass whose candidate file is gone, has no recorded digest or
no longer hashes to it is `audit_unmeasured`. The row is marked `stored`
and is never shown as a rerun. Its units without such an attempt are
`missing` and drop out of the pairing. A stored `context_incomplete` stop is a
note: its unit is `missing` too, and `stored_selection.left_out.note` counts it. A stored attempt ran under the queue
(signing supervisor, queue settings), a run attempt under the
verification-only wrapper; the comparison says so (`cross_origin`).

A kit row reads one run of one arm of a local A/B kit that ran the reference
units. The corpus, policy tree, rules engine, model, Codex binary and mode
must be the pinned ones, or the fold refuses. An encoder option or a time
limit of the arm is stated in `kit.pin_deviations`. A kit arm can be a draft
that never became a runtime, so a kit row is never the automatic previous row
and has no site file. A kit has its own runner, so a pair of a kit row and a
run row is `cross_origin`.

The rows go to a JSON-lines ledger outside Git. The key is the encoder commit
and the run id: three runs of one encoder are three rows, the same run twice
refuses, and one run id with two commits refuses. Rows from before this key
stay readable. The automatic previous row is the highest earlier version: a
run row before a stored one, then the row with the most measured units, then
the one added last. A row with unmeasured units refuses unless `--allow-partial`;
to replace such a row later, retire its line first. A complete run row can also write an
`encodebench.org/run/v1` suite-run file with a `reference` block, evidence
`local-unsigned` and the label "local run"; as on the local A/B path, this
needs `--publish-local-unsigned`. A row with unmeasured units (a stored
seed, an interrupted run) has no site file. The site file's id holds the
suite and the version only, so publish one run per version.

## Running it

```bash
R=/opt/axiom-verification-<version>
# once: pinned clones. The corpus clone also needs the untracked
# data/corpus/provisions tree and releases/<pinned release>/ (the encoder
# reads them locally; the runner refuses without them).
$R/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py \
  prepare-policy --repo <rulespec-us clone at 53f9576c>
# the run (resume: the same command)
$R/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py run \
  --runtime $R --run-dir <dir>/run-<version> --corpus <corpus clone> \
  --engine <rules-engine clone> --policy-repo <prepared clone> \
  --queue-dir <queue folder> --concurrency 4
# the row
python -m axiom_encode.harness.encodebench_cli reference \
  --run-dir <dir>/run-<version> --corpus <corpus clone> --ledger <dir>/ledger.jsonl \
  --row-out <dir>/row-<version>.json --site-run-out <dir>/site-<version>.json
# a stored seed
python -m axiom_encode.harness.encodebench_cli reference \
  --queue-results <runs>/*/results.jsonl --encoder-version <version> \
  --encoder-commit <commit> --policy-repo <policy clone> --corpus <corpus clone> \
  --ledger <dir>/ledger.jsonl
# one run of one arm of an A/B kit
python -m axiom_encode.harness.encodebench_cli reference \
  --kit <kit folder> --arm A --run r1 --ledger <dir>/ledger.jsonl \
  --compare-to <run id of the row to compare with>
```

`run --deadline <epoch seconds>` bounds the run to a window: no attempt
starts within `--min-start` seconds (default 300) of the deadline, and an
attempt still running at the deadline is stopped and moved to
`attempts-aborted/` (not a measurement; a resume runs it again).
`run --preflight` checks the pins, the subscription login, `freeze.json`
and the queue guard, and starts nothing.

**Eval mode only.** Each attempt is the runtime's own `encode` in its
verification-only mode through `wrapper.py`: no signing, no `--apply`, no
sync, no production attempt record; outputs stay in the run folder. The
environment is built from empty (no API keys; the wrapper refuses provider,
sync, signing and CI names). Before the run and before each attempt the
runner asks the runtime's Codex CLI for its login status and refuses unless
it reports a ChatGPT subscription login; the runner never opens the auth
file.
Unlike the A/B kits, the wrapper changes no encoder setting: the encoder
behaves as in production.

**Queue guard.** The run starts, and each attempt starts, only in one of
three modes, recorded per attempt (`queue_mode`):

| Mode | When | Concurrency |
|---|---|---:|
| `idle` | no queue process (chain driver, batch runner, local runner, contributor run, signing supervisor) and no other `axiom-encode encode` outside this run | 1 to 4 |
| `pause_window` | the queue folder holds a plain `PAUSE` and only the chain driver is alive (the batch runner does not read `PAUSE`, so it must have exited) | 1 to 4 |
| `share_login` | queue encodes run and `--share-login` is given | 1 to 2 |

A change of mode that is not allowed stops new attempts; the same command
resumes. The guard refuses when `pgrep` fails. The run holds an exclusive
lock on `<run-dir>/.lock`, so a second `run` on the same folder refuses.
SIGTERM, SIGINT or SIGHUP stops new attempts, stops the process groups of
the running attempts (SIGTERM, then SIGKILL after 10 s) and moves them to
`attempts-aborted/`.

**Sharing the login with the queue: not recommended.** A reference attempt
uses the subscription login in the user's Codex home: generation runs in a
temporary home whose `auth.json` links to it, and the reviewer runs in it
directly. Queue encodes run under the signing supervisor with a scratch
copy of the login. A token refresh in a reference attempt writes the
rotated token into the user's file while queue attempts still hold the
earlier copy, which the provider can refuse on their next refresh (an auth
failure in the queue). A rate limit also costs the queue a pause (30
minutes, doubling). The standing rule for A/B runs (no A/B shares the login
while the queue runs) applies here too. So run the set in an idle queue or
a held PAUSE window; `--share-login` exists for an explicit owner decision
and prints the risk. A reference attempt with a rate or auth signal, or one
whose encode stopped with `Codex was not started:` because it could not use
the login, is moved to `attempts-infra/`, retried on resume, and stops new
attempts; it is never an outcome.

Time: queue attempts at these pins take a median of 128 s; cold A/B
attempts about 240 s. 40 units are about 1.5 to 2.5 hours at concurrency 1,
about 1 hour at concurrency 2, and 30 to 45 minutes at concurrency 4.

## Not covered

- The audit is structural. It catches a missing value, comparator,
  condition or date; it cannot prove a module right. Gold cases
  (`encodebench-gold/v1`, behavioural) need a person's mapping per unit and
  can be added as v2 expectations.
- One rep per row. A single unit flip is noise; read the McNemar counts, and
  rerun a version (a new run id, a new row) when a decision depends on a
  small difference.
