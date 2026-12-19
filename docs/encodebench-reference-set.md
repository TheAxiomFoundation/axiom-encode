# EncodeBench reference set

A fixed set of 40 source units that every installed encoder runtime runs
once, under the same pins, so that one row per runtime version gives a
like-for-like trend line of the encoder. The encoder track
([`encodebench-encoder-track.md`](encodebench-encoder-track.md)) pairs two
arms of one change; the reference set answers a different question: is the
installed encoder getting better from one runtime to the next?

Files:

| File | Content |
|---|---|
| `benchmarks/encodebench_reference_v1.expect.yaml` | pins, units, expectations (frozen) |
| `benchmarks/encodebench_reference_v1.yaml` | the suite manifest (same units, same order) |
| `scripts/encodebench_reference/run_reference.py` | the runner (one runtime, resumable) |
| `scripts/encodebench_reference/wrapper.py` | verification-only encode, logged |
| `src/axiom_encode/harness/encodebench_reference.py` | rule kind, audit, row, comparison, ledger |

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
(`any_of` or `all_of`, with optional comparators), conditions (an id and
short name patterns), effective dates, and numbers the encoding must not
invent. The file holds ids, numbers and patterns only, no source text. A
small count ("more than one", "two or more") may be a fact predicate, so it
is a condition, not a value (the count-form rule of #2669 leaves those
wordings alone).

The audit reads a gate-pass module and never runs it:

| Finding | When |
|---|---|
| `value_missing` | no rule holds the expected number (or one of an `all_of` list) |
| `comparator_missing` | the number is there, but no formula that uses it has an expected comparator |
| `condition_missing` | no formula or name of a substantive derived rule matches the condition (a declared input that nothing reads, or a staff-duty rule, does not count) |
| `effective_date_missing` | no rule version starts on an expected date |
| `invented_value` | a rule holds a number the unit must not invent |
| `no_substantive_rule` | a computed unit whose module has only duties, examples or constants |
| `control_encoded` | a control unit whose module has a substantive rule |

The rule kind of a module (`substantive`, `mixed`, `duty_only`, `example`,
`other`) is the module-only form of the EncodeBench rule-kind classifier:
staff-duty rules by name and type, worked-example rules by example words or
by person names read from the source text, and readers inside the module.

Example: the Arizona utility block 4 lists five situations. A module that
encodes four of them and leaves out the shared-meter situation gets
`condition_missing:separate_units_shared_meter`, so its gate pass counts as
a wrong pass.

## Row

One row per runtime version and origin (`run` or `stored`):

| Field | Meaning |
|---|---|
| `attempts`, `infra_attempts` | measured encoder invocations; rate or auth failures (not measurements) |
| `gate_passes` | validator accepted the module |
| `substantive_passes` | gate passes whose module has a substantive rule |
| `reviewer_yes` | gate passes with reviewer yes |
| `audit_findings` | findings on gate passes, also by check |
| `wrong_passes` | gate passes with at least one finding |
| `controls.refused_correctly` | control units with no substantive pass |
| `correct` | computed units: substantive pass and no finding; control units: no substantive pass |
| `comparison` | paired with the previous row: per unit, exact McNemar on gate pass and on `correct`, over units measured in both |

A stored row reads queue attempts: the unit's first attempt of a run on that
encoder version, with the pinned corpus commit, a policy head whose tree is
the pinned tree, the pinned engine and model, no feedback, no sibling
overlay and no target module; the candidate file must still hash to its
recorded digest. It is marked `stored` and is never shown as a rerun. Its
units without such an attempt are `missing` and drop out of the pairing.

The rows go to a JSON-lines ledger outside Git (one row per version and
origin; a duplicate refuses). A complete run row also writes an
`encodebench.org/run/v1` suite-run file with a `reference` block; a row with
unmeasured units (a stored seed, an interrupted run) has no site file.

## Running it

```bash
R=/opt/axiom-verification-<version>
# once: pinned clones (corpus at the pinned commit, rulespec-us at the base)
$R/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py \
  prepare-policy --repo <rulespec-us clone at 53f9576c>
# the run (resume: the same command)
$R/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py run \
  --runtime $R --run-dir <dir>/run-<version> --corpus <corpus clone> \
  --engine <rules-engine clone> --policy-repo <prepared clone> \
  --queue-dir <queue folder> --share-login --concurrency 2
# the row
python -m axiom_encode.harness.encodebench_cli reference \
  --run-dir <dir>/run-<version> --corpus <corpus clone> --ledger <dir>/ledger.jsonl \
  --row-out <dir>/row-<version>.json --site-run-out <dir>/site-<version>.json
# a stored seed
python -m axiom_encode.harness.encodebench_cli reference \
  --queue-results <runs>/*/results.jsonl --encoder-version <version> \
  --encoder-commit <commit> --policy-repo <policy clone> --ledger <dir>/ledger.jsonl
```

`run --preflight` checks the pins, writes or checks `freeze.json` and the
queue guard, and starts nothing.

**Eval mode only.** Each attempt is the runtime's own `encode` in its
verification-only mode through `wrapper.py`: no signing, no `--apply`, no
sync, no production attempt record; outputs stay in the run folder. The
environment is built from empty (no API keys; the wrapper refuses provider,
sync, signing and CI names), the encoder uses the subscription login through
its own temporary `CODEX_HOME`, and the runner never reads the auth file.
Unlike the A/B kits, the wrapper changes no encoder setting: the encoder
behaves as in production.

**Sharing the login with the queue.** The queue runner refuses to start next
to another signing supervisor because they would share one login. The
reference run starts no supervisor, so it does not trigger that refusal, and
queue workers already share the login among themselves (each discards the
refreshed token). One more session at concurrency 1 or 2 is the same risk
class as one more queue worker. A rate limit costs the queue a pause (30
minutes, doubling) and can turn a queue attempt into an infra result, which
the queue retries; a reference attempt with a rate or auth signal is moved to
`attempts-infra/`, retried on resume, and stops new attempts. Neither side
counts a rate-limited attempt as an outcome, so neither distorts the other;
contention adds wall time and the risk of a timeout. Each attempt records the
number of live queue processes. With no queue process alive the run may use
concurrency up to 4; a queue that starts during the run stops new attempts
unless `--share-login` is set.

Time: queue attempts at these pins take a median of 128 s; cold A/B
attempts about 240 s. 40 units are about 1.5 to 2.5 hours at concurrency 1
and about 1 hour at concurrency 2.

## Not covered

- The audit is structural. It catches a missing value, comparator,
  condition or date; it cannot prove a module right. Gold cases
  (`encodebench-gold/v1`, behavioural) need a person's mapping per unit and
  can be added as v2 expectations.
- One rep per runtime. A single unit flip is noise; read the McNemar counts,
  and rerun a version (a new run id in a new ledger) when a decision depends
  on a small difference.
