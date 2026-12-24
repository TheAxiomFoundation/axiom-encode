# EncodeBench encoder track

EncodeBench has three tracks on one fact table:

| Track | Question | Command |
|---|---|---|
| `model` | Which model encodes best with this encoder? | `axiom-encode eval-board` (unchanged) |
| `judge` | Which reviewer finds planted defects? | `benchmarks/verifier/` (unchanged) |
| `encoder-version` | Is encoder B better than encoder A, same model, same units? | `encodebench_cli encoder-track` (new) |

The encoder track also reads the landing queue's attempt records, so the
queue and a suite run are reported the same way. Signed `eval-suite` outputs
run only where the eval signing broker is attached (the hosted signing
workflow); a local encoder A/B uses unsigned local A/B attempt records
instead ([Local A/B input](#local-ab-input-unsigned)). Nothing here calls a
model or the network.

## Fact table

One row per (unit, encoder version, runner, attempt), JSON lines, schema
`axiom-encode/encodebench-fact/v1` (`harness/encodebench_facts.py`):

- identity: input (`queue` / `eval-suite`), run, unit, attempt, encoder
  version and commit, runner, backend, model, corpus ref;
- tags (`tag_*`, below);
- one column per stage (`stage_*`): `pass`, `fail`, `not_reached`,
  `not_measured`; report-only stages use `findings` / `no_findings`. A
  recorded finding always fails its stage, also after a compile failure; an
  explicit queue `compile: no` is a compile failure;
- `first_failed_stage`, `outcome`, `gate_pass`, `failed_keys`,
  `unmapped_keys`;
- verdicts: `reviewer`, `record_review` (joined to exactly one row: the
  runner is settled first, named by the verdict or the only runner with rows
  for that unit and run, then the attempt within it; an ambiguous verdict, or
  two verdicts for one row, is refused),
  `oracle_class` (joined from an oracle-classification report);
- cost: `encode_invocations` (a count: 1 per queue row, 1 + retries per
  eval-suite case), `input_tokens`, `output_tokens`,
  `cache_read_tokens`, `wall_s`. The queue's `model_attempt_index` is kept
  as an ordinal (`model_attempt_index`) and never summed;
- pipeline repairs: `pipeline_repair_count` (deterministic staging and
  eval-repair steps that changed the model's module or test bytes in the
  attempt) and `pipeline_repairs` (their sorted distinct names). A gate pass
  with a count above 0 needed a pipeline repair. `null` means the input did
  not record repairs (results written before the record existed, queue
  records whose runner does not copy it, local A/B records), not zero.

```bash
python -m axiom_encode.harness.encodebench_cli facts \
  --queue-results <run>/results.jsonl ... \
  --eval-suite <suite output dir> ... \
  --corpus-provisions <corpus>/data/corpus/provisions \
  --programs-index programs.json --risk-index risk.json \
  --record-review reviews.json --oracle-classes oracle.json \
  --out facts.jsonl
```

Keep fact tables outside Git: they name units of local runs. They hold no
source text.

## Stages

`src/axiom_encode/data/encodebench_check_stages.json` places every declared
check id in exactly one stage. Pipeline order: `infra`, `generation` (an artifact was produced), `source_bound`,
`compile`, `structure`, `values`, `proof`, `tests`, then the report-only
`stating_text` (#2410) and `importer_interface` (#2432), then the advisory
`reviewer`, `record_review` and `oracle`. Checks that never run in an encode
(workflow, manifest and guard gates, waiver restates) are `out_of_encoder`.
Untyped messages are placed by message category, by
`classify_validation_issue` class, or by a listed class prefix. Anything else
is `unmapped`: it is counted and shown, never guessed.

`tests/test_encodebench.py` fails when the check registry gains an id that
the table does not place. To fix it, add the id to `checks` in the table.

## Tags

`harness/encodebench_tags.py`, deterministic, from the path and the source
text: jurisdiction; document class (path segment, or `table` when the text
is table-shaped); program (from a program-bundle index); difficulty signals
(characters, numbers, money and percent values, cross-references, table
lines, furniture risk when supplied) with size and risk tiers; rule form
(rule-based, multi-label, with the matched signals; `unknown` when nothing
matches); role (`new_leaf` / `replacement` when the queue recorded whether
the target exists). Two role facts are not computable from path and text and
stay `unknown`: whether a replaced module has readers, and whether it is on a
served program's benefit path.

## Reports

```bash
python -m axiom_encode.harness.encodebench_cli report --facts facts.jsonl \
  --slice encoder_version --slice tag_program --slice tag_doc_class \
  --review-slice encoder_version --out report.md --ops-row ops.json
```

Every rate prints its count, `n` and a Wilson 95% interval. A cell with
`n < --min-n` (default 20) prints `insufficient data`. Rows are in key order,
never ranked; the report lists only cells whose intervals do not overlap.
Each table names its truth source. `--ops-row` writes one JSON row
(`axiom-encode/encodebench-ops-row/v1`) for axiom.org `/ops`; there is no
separate dashboard. encodebench.org stays the public model board.

## Encoder-version comparison

```bash
python -m axiom_encode.harness.encodebench_cli encoder-track \
  --baseline out/a-r1 out/a-r2 out/a-r3 \
  --treatment out/b-r1 out/b-r2 out/b-r3 \
  --json-out ab.json --markdown-out ab.md
```

Each input is first folded alone by `fold_eval_board`, so all board checks
apply; a repeated input or eval-suite run is refused. The arms must then have
the same suite name, case identities, corpus release, runners (name, backend,
model) and execution identity apart from `axiom_encode`; the encoder identity
must differ between the arms and be the same inside each arm. A suite that
lists one canonical unit (corpus citation path) twice is refused. A suite
with several runners needs `--runner`: one comparison per runner, never
pooled across runners.

The complete persisted case identities (index, name, kind, canonical
citation, oracle, digest) must be equal across every input, as in
eval-board: a digest of the raw manifest citation alone does not prove that
two runs resolved it to the same unit. Admission bindings (source, frozen
context, engine, corpus, RuleSpec, options) must agree across every input of
both arms; only their encoder part may differ.

**What reaches generation, and how the fold proves it is equal in both
arms** (from the producer: `evals.py`, `cli.py` eval-suite):

| Generation input | Evidence compared |
|---|---|
| Source text of each case | corpus release identity + complete case identities |
| Suite-level `allow_context`, `mode`, `rulespec_dependency_roots`, per-case options (`allow_context`, `mode`, `oracle`, `policyengine_rule_hint`, `require_complete_source_unit`, `source_file`, `metadata_file`) | suite manifest bytes digest (`evidence.manifest.content_sha256`): must be equal |
| RuleSpec roots, toolchain, waivers, PolicyEngine runtime, rules engine | normalized execution identity minus `axiom_encode` |
| Runner backend and model | runner identities |
| Runner timeouts, retry policy, case budget, reviewer switch, admission options | normalized execution identity |
| Codex CLI binary | `codex_cli_version` / `codex_cli_sha256` on every generating row: one value per runner across all inputs |
| Claude CLI binary | not recorded by the producer: refused unless `--allow-unrecorded-runner-binary`, then listed as unverified |
| Admission bindings (source, frozen context, engine, corpus, RuleSpec, options) | merged across all inputs; only the `encoder` part may differ |
| Context files the encoder builds, the prompt | encoder code: the variable under test |
| Runner configuration and login (Codex home, Claude settings) | not recorded: always listed as an unverified input; the local A/B procedure holds them fixed |

An input the fold cannot compare is a refusal, except the inputs listed as
unverified, which the output names. A row without a trace still needs its
CLI binary: a missing trace does not prove the runner never ran. A scored
input whose row carries no admission identity lists that case as unverified.

**Absent fields.** No check is skipped because a field is absent:

- refused: a missing suite manifest digest, encoder or corpus identity, a
  malformed result row, a missing numeric-recall count, a malformed report
  record, malformed queue failure counts, an unclassified queue outcome;
- listed as unverified: an unrecorded local CLI binary (with the override),
  an absent admission identity in a scored input, runner configuration;
- evidence kept: a queue record with no validation status (database
  fallback) keeps every recorded failure and an explicit compile result; a
  timeout or unbound-source record keeps its recorded failures;
- not read as a pass: a CI refusal that no finding places leaves the CI
  stages `not_measured` (first failed stage `unlocated`); a record-review
  verdict that joins no row is counted as unjoined.

**Skip options and producer placeholders.** A step that did not run is never
read as a pass. The eval board accepts exactly two optional keys in the
eval-suite execution identity and refuses any other key, so this list is
closed for eval-suite inputs:

| Option or placeholder | What the producer records | Fact treatment |
|---|---|---|
| `skip_reviewers: true` (execution identity) | `generalist_review_pass: true`, no score, for every artifact | `reviewer: skipped`, `stage_reviewer: not_measured`; out of the reviewer-rate denominator |
| reviewer pass with no score (no skip flag) | the same placeholder; the CLI reads it as skipped | `reviewer: not_run`; out of the denominator |
| file without a content digest (`review-content/no-digest`), reviewers asked for | `generalist_review_pass: null`, no score, because no reviewer read the file | `reviewer: not_run`; out of the denominator |
| reviewer failure with no score | a reviewer that could not run or returned no review | `reviewer: error`; out of the denominator (as the queue's `error`) |
| `admission_score` (execution identity) | an opt-in admission scorer; does not change the four gates | not read by the fact table; the fold requires the same scoring presence and bindings in both arms |
| case `oracle: none` (manifest) | `policyengine_pass: null` | `stage_oracle: not_measured` |
| compile, CI, numeric recall | always run in the eval-suite lane; no skip option | absent fields are refused (above) |
| queue: reviewer placeholder (`reviewers_require_deterministic_pass` after a compile or CI refusal) | no score, so the CLI prints no review line; the queue records `absent` | `reviewer: not_run`, `stage_reviewer: not_reached` |
| queue: `--skip-reviewers`, `--dry-run`, `--skip-help-preflight` | `--skip-reviewers` is not in the queue runner's flag allow-list; a dry run and the help preflight write no attempt records | nothing to ingest |

The A/B fold compares the whole execution identity apart from the encoder,
so two arms whose skip options differ (for example `skip_reviewers` in one
arm only) are refused.

**Messages after which a later step did not run.** The producer skips a step
after these findings. Listed message patterns (`message_patterns` in the
stage table) are matched before the generic `schema` class, which would
otherwise place them in `compile`. The skipped step is never read as a pass:

| Finding | What did not run | Fact treatment |
|---|---|---|
| `<name>.test.yaml YAML parse failed`, `RuleSpec tests must be a YAML list of cases.`, `No tests found.` | the companion cases | `tests: fail` (the companion is the encoder's output) |
| companion checks that gate execution (companion coverage, test input assignment, filing status as input, exception and zero-branch coverage, scoped execution pairs) | the companion cases | `tests: fail` |
| a missing companion test file next to other CI findings, outside the complete-source-unit lane | the companion cases, silently (no `No tests found.`; `tests/no-suite` runs only in that lane) | eval rows without `require_complete_source_unit: true` and a CI refusal: `tests: not_measured` unless a finding places a tests failure; the queue always runs in the lane |
| a compile finding inside CI (compile failed or returned no artifact) | the companion cases (they run only on a compiled payload) | `tests: not_reached` |
| CI short circuit, anywhere in the issue list: `RuleSpec validation target is not canonical`, `RuleSpec YAML read failed`, `RuleSpec YAML artifacts are required.`, a rules-file `YAML parse failed` | every other CI check (the stages in the pattern's `prevents` list) | the finding's stage fails (`out_of_encoder` or `compile`); a failure appended from outside CI keeps its stage `fail`; every other prevented stage is `not_measured` or `not_reached`, never `pass` or `no_findings` |
| PolicyEngine failure with no score (zero comparable evidence, or the oracle could not run) | the comparison | `stage_oracle: not_measured`; a scored failure is `fail` |
| queue key `ci:schema` with a recorded compile pass | ambiguous: a rules-file schema finding or a malformed companion | not a compile failure; `tests: not_measured` unless a tests key places a failure; alone, the refusal is `unlocated` |

The queue records no message text, so the patterns apply to eval-suite
rows; queue keys use the class and check-id mappings, and a short-circuit
pattern also names its class prefix for queue keys.

The evaluator appends findings it computes outside CI after the CI issues,
so a CI short circuit can be followed by other findings. These are measured
independently of CI and keep their stage `fail`:

| Appended finding (evaluator) | Stage |
|---|---|
| numeric recall (`Source numeric value ... appears ...`) | `values` |
| numeric grounding (`Ungrounded generated numeric literal ...`) | `values` |
| proof source path unsliceable | `proof` |
| unsupported administrative aggregate entity | `structure` |
| PolicyEngine hinted output composition | `oracle_contract` |

The compile check (`compile_issues`, with amendment timing findings) is a
separate list and is not affected by a CI short circuit.

Statistics are per unit, and every unit weighs the same. Rep `i` of A pairs
with rep `i` of B.

- **Unit outcome:** each unit gets one paired outcome per arm: pass when it
  passes in more than half of its paired reps (with one rep, its only
  outcome; a half is not a majority). Rates, the difference, exact McNemar
  and a Newcombe paired 95% interval use these unit outcomes. Reps can
  therefore never narrow the interval: identical reps give the one-rep
  result. With fewer than 5 units the interval is "not supported".
- **Primary test:** the unit sign test on per-unit pass fractions, with the
  exact McNemar on unit outcomes beside it. The Newcombe interval is an
  approximation, not an inversion of the exact test. At small n they can
  disagree: 5 units that are all fixed give the interval [+38.6%, +100%],
  which excludes 0, while the exact p is 0.0625. The floor stays at 5 units
  because no fixed floor removes this in general (it can happen at larger n
  with few discordant units). Instead, the output flags every interval that
  excludes 0 while the exact test is not significant at 0.05, and the exact
  test decides.
- **Failures:** a timeout or an encode error is a failure, never dropped,
  because the eval output does not separate infrastructure failures from
  encoder failures. Artifact presence comes from the recorded evidence
  (bound output and metrics), not from the failure kind: an encode error
  that carries an artifact keeps its validation results. A labelled
  count conditional on both arms carrying an artifact, and the cell-level
  counts, are descriptive only.

The fact table uses the same rule: an eval-suite timeout or no-artifact
result fails the `generation` stage and counts in the gate-pass rate.

Queue outcomes are classified by the queue runner's own treatment: an
outcome that consumes the per-unit attempt budget or ends the unit is an
attempt, an outcome the runner repeats is infra, a record with no encoder
call is a note. An outcome not in this table is refused.

| Outcome | Producer treatment (queue runner) | Class | In rates |
|---|---|---|---|
| `clean_candidate` | `CLEAN`, terminal result | attempt | yes |
| `deferred_module`, `deferred_only` | `DEFERRED`, terminal result (a module with no rules) | attempt | no: counted apart (`deferred_module` column), never a gate pass |
| `non_computational` | terminal result (a gate-clean module that proves the unit encodes nothing) | attempt | no: counted apart (`non_computational` column), never a gate pass |
| `refused` | in `MODEL_OUTCOMES` (attempt budget) | attempt | yes, failure |
| `timeout` | in `MODEL_OUTCOMES` | attempt | yes, failure |
| `unknown` | in `MODEL_OUTCOMES` | attempt | yes, failure |
| `incomplete_output` | added to `MODEL_OUTCOMES` by the parallel runner (validated, companion test file missing) | attempt | yes, failure at `tests` |
| `infra_error`, `rate_limited`, `interrupted` | `NO_RESULT_OUTCOMES` (repeated) | infra | no |
| `already_cited_on_main`, `review_retry_not_run` | `NOTE_OUTCOMES` (attempt 0, no encoder call) | note | not a fact row |
| `context_incomplete` | final, no attempt budget: the pre-encode gate stopped before a model call | note | not a fact row |

A module with no rules is never a gate pass: it is never progress, and it
cannot land. Two changes matter when a series crosses them:

- From 2026-12-08 (bfe192cdd) the gate-pass rate, the stage shares and the
  ops summary leave `deferred_module` and `non_computational` rows out.
  Reports made before then counted a queue `deferred_module` attempt as a
  pass. The stored retro fact table (2,697 queue rows in 75 runs) has 132
  such attempts, in 37 runs. Its final retro report of 2026-12-06 shows
  49.6% (1325/2670); under the current rule the same rows give 47.0%
  (1193/2538), and per run the change is between 0 and -20.8 points
  (largest in small runs with many deferrals). The ops row's
  `tokens_per_gate_pass` goes from 175,000 to about 194,400 (+11%) on the
  same rows. (Earlier builds of that report, of 2026-12-05 and the morning
  of 2026-12-06, show 49.9% and 49.7% for other fact-table changes.)
- From the merge of the change that made it (2026-12-24 or later; the
  changelog entry names the release) the fact table's `gate_pass` column is
  also false for a queue `deferred_module` row. A queue `deferred_only` row
  and every eval-suite row with no rules (`eval_board.result_gate_pass`)
  were already false. Rates, the ops summary and the reference-set ledger
  do not change with it: they already left these rows out. Stored fact
  tables keep the value they were written with; read
  `gate_pass and not deferred_module` to compare across the change.

Follow the local A/B process (design file first, three or more reps, paired
arms started together, an accuracy audit of every pass that only one arm
has).

## Local A/B input (unsigned)

`eval-suite` needs a signing broker with the `eval_ed25519` capability,
which only the hosted signing workflow has (see
[`encodebench.md`](encodebench.md)). A local encoder A/B therefore runs the
`encode` command per unit, through the installed trusted runtime or a
verification-only wrapper around a source checkout, and the runner writes
one **local A/B attempt record** per unit attempt. The fold reads two sets
of these files with the same statistics, guards and output schema as the
`eval-suite` path (`score_encoder_track` is shared):

```bash
python -m axiom_encode.harness.encodebench_cli encoder-track --input local \
  --baseline a-r1.jsonl a-r2.jsonl a-r3.jsonl \
  --treatment b-r1.jsonl b-r2.jsonl b-r3.jsonl \
  --json-out ab.json --markdown-out ab.md
python -m axiom_encode.harness.encodebench_cli facts \
  --local-attempts a-r1.jsonl b-r1.jsonl --out facts.jsonl
```

**Trust.** The records are unsigned local measurements: nothing binds the
artifact, the validation result or the toolchain to signed evidence. Every
fold of them carries `evidence: "local-unsigned"`; the Markdown output, the
fact rows (`evidence` column), the sliced report (`Evidence:` line) and the
`/ops` row show it. `encoder-track --site-run-out` writes the public-board
run file; a local-unsigned run is refused there unless
`--publish-local-unsigned` is given, and is then labelled "local run
(unsigned local measurement)". The switch is off by default; whether the
public board shows local runs is an owner decision.

**The record** (`axiom-encode/encodebench-local-attempt/v1`; JSON schema
`src/axiom_encode/data/encodebench_local_attempt.schema.json`; validator
`validate_local_attempt`). One JSON object per line; one file is one run
(`run_id`) of one arm. Every field is required (`null` where allowed) and
unknown fields are refused. The JSON schema is structural (keys, types,
enums and the exit-code and digest if/then rules); `validate_local_attempt`
and `read_local_run` are the authority and refuse records the schema
accepts.

| Field | Content |
|---|---|
| `schema`, `evidence` | the schema id; always `local-unsigned` |
| `kind` | `attempt` (one encoder invocation) or `note` (no encoder call; `note` gives the reason, `attempt` is null, no later fields) |
| `suite.name`, `suite.manifest_sha256` | suite name and the digest of the manifest bytes |
| `arm`, `run_id` | arm label; one id per run (rep) |
| `unit` | `citation` (canonical corpus citation path, byte for byte as in the suite manifest; single internal ASCII spaces allowed, as in `7 AAC 45.400`; no leading, trailing or repeated spaces), `case_index` (1-based manifest position), `case_name`, `source_sha256` (source text given to the encoder), `generation_context_sha256` (every other generation input outside the encoder: context files, precedents, options) |
| `attempt` | ordinal of the measured attempt, 1..`attempt_budget`; an `infra` attempt uses no budget and carries the ordinal of the measured attempt it was trying to make. The file's line order is the invocation order |
| `encoder` | `commit` (40 hex), `version`, `worktree_clean` |
| `runner` | `name`, `backend`, `model`, `cli_version`, `cli_sha256` (both null when not recorded) |
| `context` | `corpus_release`, `corpus_sha256`, `rules_engine_commit`, `policy_repo_commit`, `mode`, `oracle` (`none` or `policyengine`), `require_complete_source_unit`, `skip_reviewers`, `reasoning_effort`, `attempt_budget`, `case_timeout_seconds` |
| `exit` | `status` (`ok`, `refused`, `error`, `timeout`, `infra`), `code` (`0` for `ok`; non-zero for `refused`: 1 under the local wrapper, 2 under the signing supervisor; non-zero or null for `error`, `timeout`, `infra`), `error`, `infra_kind`. With `context.oracle: policyengine` the encode requires the oracle: an oracle that did not pass refuses the candidate (exit 1 with a clean compile and CI), so that attempt is `refused`, and `ok` needs `oracle.status: pass` |
| `artifact` | `rulespec_sha256`, `tests_sha256` of the produced files (null when none) |
| `validation` | null exactly when there is no artifact; otherwise `compile_pass`, `compile_issues`, `ci_pass`, `ci_issues` (each finding `{message, check}`, the check id when recorded; CI issues include the findings the evaluator appends, in producer order), `ungrounded_numeric_count`, `source_numeric_occurrence_count`, `missing_source_numeric_occurrence_count`, `source_statement_report`, `importer_interface_report`, `companion_tests` (`present`, `case_count`), `reviewer` (`status` `pass`/`fail`/`error`/`not_run`/`skipped`, `score`), `oracle` (`status` `pass`/`fail`/`not_measured`, `score`) |
| `timing` | `started_at`, `wall_seconds` |
| `tokens` | `input`, `output`, `cache_read` (null when unknown) |

Cross-field rules make a record self-consistent, so no absent or
contradictory field can read as a pass: `ok` needs compile and CI to pass
and zero ungrounded numerics; `refused` needs a recorded refusal; `ci_pass`
true needs no CI and no numeric finding; compile issues are empty exactly
when compile passed; a reviewer score exists exactly for `pass`/`fail`;
`skipped` exactly when `context.skip_reviewers`; an oracle failure has a
score (no comparison is `not_measured`); `oracle` is `not_measured` when the
context has no oracle; `companion_tests.present` agrees with
`artifact.tests_sha256`, and a tests digest needs the RuleSpec digest;
`error`, `timeout` and `infra` exits describe the error, and only `infra`
has an `infra_kind`; the exit code matches the status (above); reviewer
scores are 0 to 10 and oracle scores 0 to 1; identifiers carry no
surrounding whitespace; `started_at` is ISO 8601 with an offset; identifiers carry no control,
format (zero-width, directional) or invisible characters and are in Unicode
NFC form. Within a file, a case index, a case name and a source digest each
name one unit.

**What the fold enforces** (the same rules as the `eval-suite` path):

| Rule | Local input |
|---|---|
| one input is one rep; no repeats | one `run_id` and one `arm` per file; a file or run id given twice is refused |
| same suite and manifest-level context | equal `suite.name` and `suite.manifest_sha256` in every input |
| same units | equal unit set and unit identity (case, source digest, generation-context digest) in every input; a citation with two identities or a case index with two units is refused |
| only the encoder differs | one `context` value in every record of both arms; one encoder (commit, version) per arm, clean worktree, different commits across arms |
| one model, one runner | equal runner sets (name, backend, model); several runners need `--runner` |
| same CLI binary | one (`cli_version`, `cli_sha256`) per runner across all attempts; an unrecorded Codex or Claude binary is refused unless `--allow-unrecorded-runner-binary` (then listed as unverified) |
| equal reps | the same number of runs per arm; rep `i` pairs with rep `i` |
| attempts | in file order per unit and runner, measured attempts are numbered 1..k (k <= `attempt_budget`) and each `infra` attempt carries the next measured ordinal; a gap or a repeated record is refused; no attempt may follow an `ok` attempt (a pass ends the unit); facts count `encode_invocations` 1 per attempt and keep `model_attempt_index` as an ordinal |
| the unit's cell | `pass` when its last measured attempt passed; `fail` only when it used all `attempt_budget` measured attempts without a pass; fewer measured attempts without a pass (an early stop, a rate-limit burst) is `incomplete`, and no measured attempt at all is `infra`. Both arms run with one `attempt_budget` (in `context`), so a unit either passes or exhausts the same budget in each arm |
| failures | an `error` or `timeout` exit is a failure, also without an artifact; the gate is `eval_board.result_gate_pass` on the converted row |
| partial runs | an `incomplete`, `infra` or `missing` cell (only notes, or a suite unit with no record) makes the run partial: refused unless `--allow-partial`, as on the `eval-suite` path; with it the cells are listed as unpaired and the Markdown headline shows `unpaired (excluded): n (PARTIAL RUN)`. An `incomplete` cell is a unit that has not passed yet, so excluding it removes only failures, and only from the arm that has it: it favours that arm. When any incomplete cell exists, the JSON (`worst_case_incomplete_as_fail`) and the Markdown also report the worst case, every incomplete cell counted as a failure (rates, difference, counts, McNemar, sign test), and the headline says the exclusion favours the arm that has them. `infra` and `missing` cells carry no outcome and have no worst case |
| suite manifest | required (`--suite-manifest`): the manifest bytes must hash to `suite.manifest_sha256` and its name match; every record unit must be a manifest case with the same index and name; manifest cases without records are partial cells. `--no-suite-manifest` folds without it: the headline then says "units NOT checked against a suite manifest" and the public-board run file is refused unless the same flag is given |
| evidence pooling | `facts` refuses `--local-attempts` together with queue or eval-suite inputs; `report` and the `/ops` row refuse rows that mix local-unsigned with any other evidence level |
| stage rules | fact rows use the `eval-suite` row rules (skip options, not-run messages, short circuits, appended findings); a recorded check id places a finding unless a not-run message pattern places it; a recorded companion test file lets the tests stage pass outside the complete-source-unit lane |

The statistics, the output schema and the per-unit table are those of the
`eval-suite` path; the tests run the comparability guards over both inputs.

**What the local runner must write.** One record per unit attempt, and one
`note` record for every suite unit it did not run, so that every input lists
the full unit set. The runner computes `source_sha256` and
`generation_context_sha256` before the encode, reads the validation fields
from the encode result (`EvalResult` metrics: `compile_pass`,
`compile_issues`, `ci_pass`, `ci_issues`, the numeric counts, the reports,
`generalist_review_pass`/`score`, `policyengine_pass`/`score`), records the
CLI binary digest and version of the runner it invoked, and writes the
artifact digests of the files the encode produced. A reviewer that did not
run is `not_run` (or `skipped` with `--skip-reviewers`), never a pass; the
`encode` command's placeholder review after a compile or CI refusal (a pass
with no score) is `not_run`. Stop a unit at its first `ok` attempt; do not
stop a unit early without a pass (it becomes an `incomplete` cell); write
one note for every suite unit that was not run; append the records in
invocation order (resuming a run appends to its file). The console summary of `encode` does not carry
the issue lists, so the runner reads them from the result (for example the
`--emit-final-rejected-candidate` issues file or the in-process result), not
from the printed lines.

**Records of a finished kit.** A kit that keeps every attempt in its own
folder gets its records from one shared command, after its `post.sh`:

```bash
python -m axiom_encode.harness.encodebench_cli kit-records --kit <kit folder>
```

It writes `records/<arm>-<run>.jsonl`, one file per run of one arm, and
`records/index.json` (digest, run id, encoder options and freeze digest per
file). It needs no change in the kit: it reads `config.json`, the unit list,
`freeze.json` and the attempt folders, and changes none of them, so the freeze
stays valid. `--check` builds and validates the records and writes nothing; it
also works before the run and then shows that every unit has its identity.
`suite.manifest_sha256` is the digest of the unit list. A unit without an
attempt has a note. An attempt that the runner stopped or voided, or that
has no `timing.json` yet, is only counted (`left_out`).

The command stops when the config or the unit list differs from the freeze,
when an attempt belongs to another freeze, arm, run or encoder or is a replay,
and when the encoder attested another source text. It reads kits that run
`encode`. A kit that replays a reviewer or a check on stored modules has no
encoder attempt and no record here. A unit with its own policy checkout or
time limit carries it in its `context`, so `encoder-track` refuses such a kit
(one `context` for all records).

## Truth sources

Strongest first; each report table names the one behind its metric.

1. Landed modules with a decided `comparable:*` oracle class that agree with
   PolicyEngine. A re-encode must reproduce their behaviour.
2. Planted traps with known answers (a grounding trap such as a section whose
   rates live elsewhere; single-leaf defects from the verifier mutator for
   the judge stages).
3. A small hand-checked gold set (format below).
4. Reviewer and record-review verdicts: advisory only.

Gate pass alone is "the validator accepted it". It is evidence of a correct
encoding only on truth units.

### Gold set format (no answers are committed yet)

One JSON file per unit under a private gold directory:

```json
{
  "schema": "axiom-encode/encodebench-gold/v1",
  "corpus_citation_path": "...",
  "corpus_release": "...",
  "checked_by": "<role, not a name>",
  "checked_on": "YYYY-MM-DD",
  "expected_outputs": [
    {"name_hint": "...", "kind": "parameter|derived|judgment",
     "cases": [{"inputs": {}, "period": "YYYY-MM", "expected": 0}]}
  ],
  "must_defer": ["branch label or excerpt locator"],
  "must_not_invent": ["value or condition that the text does not state"],
  "notes": "why each expectation follows from the text"
}
```

Gold cases are behavioural (inputs to expected outputs), not names: an
encoding passes a gold unit when a harness maps its outputs to the gold
outputs and every case matches. The mapping step is a person's decision per
unit and is recorded next to the gold file.

## US suite v0

`benchmarks/encodebench_us_v0.yaml` is the frozen US suite for the
encoder-version track. Settings accepted by the owner on 2026-12-05:

- every case runs cold with the complete-source-unit contract;
- one runner, `sol=codex:gpt-6.1-sol`, the same in both arms;
- the landing queue skips every suite citation
  (`benchmarks/encodebench_us_v0.holdout.txt`), so the suite stays unseen;
- a report cell needs at least 20 units.

The suite has 149 units: 120 never-tried units drawn by
`scripts/select_encodebench_suite.py` (seeded, stratified by program family,
document group, rule-form group and furniture-risk group) and 29 truth units.

**Truth units.** A candidate is a landed module with a decided exact
`comparable:*` oracle class. Its landed module was compared with
PolicyEngine-US 2.162.1 (commit 50af7fba) by the axiom-mappings parameter
verifier, at the RuleSpec commit the classes were computed on. A candidate
is a truth unit only when every decided comparable output was compared and
agreed. Of the first 30 candidates, 13 agreed, 3 disagreed, 5 were only partly
compared and 9 could not be compared (a `direct_variable` output needs a
household run, or the output is a derived rule). Over all 223 candidates
with a citation: 55 agree, 18 disagree, 26 partly compared, 53 not compared.
The selector draws the first 30 eligible candidates in seeded order with at
most 4 per jurisdiction; that cap leaves 29. A truth unit's metric is "the
re-encode reproduces the landed module's compared outputs" (truth source a).

**Test-obligation strata.** The first A/B (cut 1) conditions its
expectations on the validator's test obligations. Tagged with
`source_test_obligations` (from the change that adds it), the suite has
60 units with at least one exception-pair obligation (a random draw at the
pool share of 26% would give about 39) and 60 units with at least
one formula branch (pool share 28%). Both strata are above the minimum the
A/B design asked for (40 and 30), so the selection was not changed.

With 60 paired units, one rep, an exact two-sided McNemar test at 0.05, the
power to detect a fall of the exception-pair-missing rate from 61% to 30% is
0.90 if the two arms fail independently and 0.99 or more if the change
mostly fixes and rarely breaks (2% broken). For formula-branch-unwitnessed
falling from 76% to 45% the figures are 0.91 and 0.99 or more. These are
powers to detect the fall, not to show that the new rate is under the
target: at 60 units a 95% interval on a 30% rate is about 20% to 42%.

**Known properties of US suite v0** (recorded, not changed; inputs for the
v1 suite design):

- The suite leans to high furniture risk. Of the 120 sampled units, 73 come
  from the `r1plus` furniture-risk strata and 47 from `r0` (selection
  header). Over all 149 units the furniture-risk index gives 77 `r1plus`,
  50 `r0` and 22 without a score (mostly truth units).
- Its base gate-pass rate in cold mode is therefore low. In the first 20
  real attempts (smoke run, 2026-12-06) no unit passed, and 13 failed
  first at `values` (numeric recall).
- So the gate-pass headline has little power on this suite. The
  stage-level comparisons (stage fail rates, first failed stage) and the
  stratum comparisons carry the information; read them first.
- For v1: balance the furniture-risk strata, or report the gate-pass
  headline per stratum, so that the headline can move.
