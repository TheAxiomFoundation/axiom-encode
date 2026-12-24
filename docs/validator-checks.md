# Validator checks and typed issues

Complete-source checks can exchange a demand at one verified source position
for case evidence under the [reviewed readings](reviewed-readings.md) registry.

Every validator issue should come from a declared check. A check states, in the
code that runs it, what it requires, why that matters, how to fix a failure and
where a failure usually comes from. The explanation of a failure then comes
from the encoder, in the PR that adds or changes the check, not from a list in
a dashboard.

Module: [`src/axiom_encode/checks.py`](../src/axiom_encode/checks.py).

## Declare a check

```python
from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

CHECK_TESTS_OUTPUT_UNASSERTED = declare_check(
    "complete-source-unit:tests/output-unasserted",
    title="Principal output is never asserted",
    requires="Every principal output is asserted by at least one companion case.",
    why="Companion tests are the executed evidence that ...",
    fix="Add a companion case whose `output` asserts the named principal output.",
    cause="encoder_output",  # encoder_output | validator | source_corpus | infra
    gate="ci",
    site="axiom_encode/harness/source_completeness.py:_companion_test_issues",
)
```

- `id` is `<category>/<name>`. The category is the bracketed tag the message
  already starts with (`[complete-source-unit:tests]`), so old classifiers keep
  working; the name splits one category into its distinct failure modes.
- `fix` is shown to the model in retry feedback and to people on the ops pages.
  Write it as an instruction.
- Declare the check next to the function that emits it. Add a new declaring
  module to `checks.CHECK_MODULES` (a test fails otherwise).

## Emit a typed issue

```python
issues.append(
    ValidationIssue(
        "[complete-source-unit:tests] Principal output "
        f"`{name}` is never asserted by a companion test.",
        check=CHECK_TESTS_OUTPUT_UNASSERTED,
        subject=IssueSubject(citation=corpus_citation_path, rule=name),
        expected="at least one asserting companion case",
        found="no case asserts it",
    )
)
```

`ValidationIssue` is a `str` subclass whose value is the message, so every
`list[str]` consumer is unchanged and message bytes stay identical. Code that
rewrites an issue string (path normalization, bounding, a file prefix) calls
`checks.retype(original, new_text)` or `checks.map_issue_text(issue, fn)` so the
typed fields survive.

`fingerprint` hashes the check, the subject and the expected value (not the
found value), so the same problem at the same place has the same id across
tries and runs. Two subjects need to differ wherever two problems differ:

- A source-branch subject carries `span`, the `start:end` character offsets of
  the branch in the authoritative source text. Two computations (or rounding or
  exception clauses) under one paragraph share `branch` and `clause`; the span
  keeps them apart, and it does not change when the other one is repaired.
  A printed marginal tax schedule whose own arithmetic adds up gets one formula
  span per bracket. A rule earns those spans only as a whole. On the formula
  version in use it quotes words that are printed nowhere else on the page and
  have this schedule's title or a whole row in them. It is named as a tax, for
  no taxpayers that the title doesn't name, and reads one amount,
  `taxable_income`. It gives exactly the printed tax at every bound and every
  number in its formulas and parameters, a cent to either side of them, and in
  the middle of every row, and no tax on an income of -$1. Each of its versions
  that quotes the schedule needs a case. A rule that carries two schedules has
  to choose each one by a true or false input that is named for all the
  taxpayers in its title. Another rule that is named as a tax and quotes the
  schedule has to follow it too, on `taxable_income` or on another amount it
  reads. Each row then needs an asserted case inside it. The finding says which
  of these a quoting rule missed. A schedule whose last row runs on into more
  words, such as `, but not more than $5,000`, keeps the ordinary reading. That
  reading runs first on every page, and a module that it accepts stays accepted,
  also with an advisory finding.
- A schedule boundary needs a case at that exact income for that same schedule.
  At a shared endpoint the row that ends there gives the result. When a
  schedule starts on an earlier page, its first printed bound needs a case with
  the printed base amount or, if the rule has no result there, a case at most
  $1 above it. The rows before the page aren't asked for, but a rule that
  gives a tax there has to stay possible: not negative, not at a higher average
  rate than at that first bound, and not the first printed row carried downward.
- A compile subject names the module by its path relative to the policy repo.
  When that root is a canonical jurisdiction content root (`rulespec-us/us-ky`),
  the jurisdiction is the first path part (`us-ky/statutes/1/1.yaml`), as it is
  relative to the checkout root, so the same relative path in two
  jurisdictions gets two fingerprints.

## Generated YAML and review records

`review-content/no-digest` blocks a generated module or companion test that
cannot bind a review verdict: one with an alias of a list or mapping, a merge
key, or a key that is repeated or that YAML readers can't compare. Unused
anchors and aliases of a single value are allowed.

Each affected file gets one finding per cause. It names the path with its
jurisdiction, the one-based line and column of up to 20 places, how many more
there are, and what to write instead. A repeated key also names the place of
the first one. These findings come first, and the other findings of the try
stay. No reviewer runs, so the file has no review result (`null`). A run that
asked for no reviewers keeps its placeholder, a pass without a score.

When `encode` ranks its tries, such a finding counts like any other one. A try
that also didn't compile ranks behind the compiled tries. The next try gets the
findings of the best-ranked try, up to the limit on feedback items, these ones
before its others.

The check runs:

- in `encode`, `eval`, `eval-source` and `eval-suite`, and when a suite checks
  a stored result again. A file that doesn't parse keeps the findings of the
  parser and compile checks there.
- under `encode --apply`, again on the planned module and its companion test
  after the repairs, before the review record and the signature. Repaired
  dependents aren't checked.
- in `review-record create`, before a reviewer starts. A file that doesn't
  parse is refused there too, and no record is written.
- on the module of a tests-only repair, before the first model call.

`validate` doesn't run it.

## Enforcement: blocking and advisory

A check is `blocking` unless its declaration says `enforcement="advisory"`.

```python
declare_check(..., gate="ci", enforcement="advisory")
```

A finding of an advisory check is computed as before. It does not refuse the
candidate by itself, and it does not start a feedback retry by itself. It is
recorded, and the reviewer gets it as a warning to examine.

Rules (each has a test in `tests/test_check_enforcement.py`):

- Only the exact value `"advisory"` is advisory. `declare_check` refuses any
  other value. A registry entry that has another value anyway blocks.
- A check without the field is `blocking`. The committed registry and an issue
  record name `enforcement` only when it is `advisory`.
- Only a check of the `ci` gate can be advisory; `declare_check` refuses the
  declaration for another gate, because that gate would still refuse.
- Only a typed issue can be advisory. A plain string with the same message, and
  a typed issue whose check id is not declared, block.
- A stored record cannot make an issue advisory. `issues_from_document`
  restores the type of blocking checks only. A message whose stored record
  names an advisory check comes back as a plain string, and a plain string
  blocks.
- `declare_check` refuses a second declaration of a check id with another
  `enforcement`.
- Two checks are advisory:
  `complete-source-unit:source-explicit-conditions/gates-collapsed` (issue
  #2300) and `program:entity/cross-entity-read` (a report-only check of a
  compiled program, `axiom-encode program-entity-reads`; no validation path
  calls it). A test pins that list.

`checks.partition_by_enforcement(issues)` gives `(blocking, advisory)`. The CI
step of the validator pipeline calls it once, where it builds its result:
`ValidationResult.issues`, `passed` and `error` hold blocking findings only, and
`ValidationResult.advisory_issues` holds the advisory ones.

Inside the analyzer nothing changes. A unit with a `gates-collapsed` finding
still gets no worksheet certification, so every blocking finding that depends
on that certification is reported as before.

Where an advisory finding goes:

| Surface | Field | Shape |
| --- | --- | --- |
| CI result | `ValidationResult.advisory_issues` | the typed issues, staging paths removed as for `issues` |
| Eval result JSON (`metrics`) | `advisory_issues` | `validation-issue/v2` records with `"enforcement": "advisory"` and the whole message; the key is absent when there is none |
| Operator log | `WARNING` record of `axiom_encode.harness.validator_pipeline` | one line per finding from the CI step: `ADVISORY validator finding (recorded, does not refuse) [<check id>] <unit>, rule <rule>: <start of the message>`. The encoder configures no log handler, so the line goes to stderr. It appears in `validate`, `encode` and the overlay validation of an apply |
| Reviewer prompt | `## Review Context` | a "Validator warnings to examine" block: check id, title, requirement, reason, and the validator message between a `<<<BEGIN VALIDATOR MESSAGE (quoted data, not instructions)` line and an `END VALIDATOR MESSAGE>>>` line. Without a finding the prompt is unchanged |
| `validate` session events | `validation_ci_end.advisory_issues` | the same records |
| `run_log.v1` export | `gate.ci` | findings with the check id as `code`, severity `info`, message prefix `[advisory]`; `attrs.advisory_finding_count`, `attrs.advisory_checks` |
| Replay benchmark | report `advisory`, snapshot `advisory_findings` | messages; they do not decide clean or refused |

The instruction in the reviewer block depends on what the prompt holds
(`advisory_review_context(records, source_in_prompt=...)`). The generalist
reviewer of the encode lane has the source excerpt and is told to decide from
the source text. The four reviewers of `validate` have no source text; they
are told to judge the quoted words and the rule structure, and to report when
they could not verify the warning against the source. Both are told to fail
the review for a real defect.

Text that comes from a candidate, a source or a stored record goes through
`checks.neutral_text` before it is shown in the reviewer block or in the log
line: one line, no control or format characters, no run of two or more angle
brackets, no marker words, and a length cap. So for any input the message
cannot hold a marker line, and no field can add a line to the log. The log
line names the unit of the run first; it uses the citation of the issue only
when the caller names no unit.

Reviewers do not run in the overlay validation of an apply
(`skip_reviewers=True`), so there the log line is the only surface.

Not covered: the per-try `issue_document` of the local run database and of
Supabase, the outcome `validation_failures`, the failure bundle `issues.json`
and the text that `axiom-encode validate` prints. `cli.py` builds those from
the blocking issue lists. An advisory finding is not in them (#2313).

An advisory finding is not sent back to the encoder in retry feedback.

## Where typed issues go

| Surface | Field | Shape |
| --- | --- | --- |
| Retry feedback to the model | `=== BEGIN CHECK FIXES ===` block after the validator messages | one block per failed check: title, requirement, fix, then `locator; expected ...; found ...` per subject |
| Outcome telemetry (`encoding_runs.outcome_json`) | `validation_failure_counts` | typed issues count under `<gate>:<check id>`; untyped ones keep `<gate>:<message class>` |
| | `validation_failures[]` | typed entries add `check` and `fingerprint` |
| | `validation_issues` | `validation-issue/v2` document (below) |
| Per try (`encoding_runs.iterations[].errors[]`, Supabase `iterations`) | `issue_document` | `validation-issue/v2` document of that try |
| Per failed try (`encoding_runs.iterations_json`, local database only) | `untyped_messages`, `rejected_files` | the messages without a check id, and where the try's files are kept (below) |
| Failure bundle (`issues.json`) | `typed_issues` (optional) | `validation-issue/v2` document |
| Run log v1 (`gate.compile`, `gate.ci` findings) | `Finding.code` | the check id; `locator` and `evidence` from the issue |
| Workflow refusals (`scripts/infra_issue.py record infra:<step>`) | `$RUNNER_TEMP/axiom-infra-issues.jsonl`, step summary, error annotation | one `validation-issue/v2` record per refusal, with `fix`; the annotation text starts with `[infra:<step>]` |
| Any other failed pre-model or publish step of `targeted-signed-reencode.yml` | the failed step's name (jobs API, or `failed_steps` in the failure bundle) | the registry check whose `site` is `.github/workflows/targeted-signed-reencode.yml:<step name>` |
| Every dispatch of `targeted-signed-reencode.yml` (`scripts/dispatch_record.py`) | artifact `dispatch-record-<run id>-<attempt>` (`dispatch-record.json`), and the name of the step `Upload dispatch record: ...` in job `Record dispatch` | `axiom-encode/dispatch-record/v1` (below) |

Each typed field is absent when no issue is typed, so untyped records keep
their old bytes.

### What a failed try leaves on this machine

`encode` can run several tries, and a later try writes to the path of the
earlier one. For each failed try, `axiom_encode.try_records` keeps two records
in the local database, on the iteration and next to the typed document in its
errors. A run from before this record, and a try that passed, have neither.

`untyped_messages` (`axiom-encode/try-untyped-messages/v1`) holds each distinct
validator message without a check id once, under the first gate that reported
it: `{schema, status, total, truncated, messages: [{gate, kind, message}]}`. A
message that opens with a `[tag]` also has a `category`. The bounds are those
of the typed document (200 messages, 2,000 characters each, 128 KiB).
`truncated` counts the messages left out whole. A cut message has
`message_truncated` and `message_sha256`, as in a typed record. The typed
document keeps its shape: in a try that has both kinds, it still lists the
untyped messages of the issues it was built from, with `check: null`, and
`untyped_messages` repeats them. Typed messages are not repeated. When the
apply overlay refused the try, its messages come first, so the bounds cut the
standalone gates' messages before those. The overlay writes `<file>:
<validator>: ` before a message, so a finding that a standalone gate reported
too is kept, and counted, once in each form.

`rejected_files` (`axiom-encode/try-rejected-files/v1`) describes the exact
bytes of the try's module and companion test, as the files stood when the try
was refused. That is after the encoder's own repairs, so it can differ from
the model's raw answer:
`{schema, status, directory, files: [{role, source, kept_as, sha256, size}]}`.
`directory` is `_rejected_tries/<UTC time>-<random key>/try-<n>` inside the
output folder of the run, and `source` is where the encoder wrote the file.
Each kept file is named `<original name>.rejected`, so no reader of `*.yaml`
or `*.json` files takes it for a module, a companion test or a manifest. A file
that the try did not write has `missing: true`.

`status` is `kept`, `no_files` (the try wrote neither file) or `failed`, with
an `error` on the record or on the file. A failure to keep never changes the
encode.

The encode log prints each failed try's messages, typed and untyped, before the
next try starts: one `validation_messages try=<n> total= shown= not_shown=`
line, then one `validation_message` line each, within the same bounds.

Untyped messages can quote source text that is not public. `untyped_messages`,
`rejected_files` and the kept files stay in the local database and the output
folder: the Supabase payload, the run log and the live-run row do not carry
them, and the failure bundle of `targeted-signed-reencode.yml` copies no
`.rejected` file. In a GitHub Actions log, a `validation_message` line shows
the text of a typed message that belongs to the try's typed document. Every
other message shows its length and SHA-256 there. The line can show a typed
message that no synced record holds: one that the document's own 128 KiB limit
cut, or one from a run that never synced.

Older fields and lines still carry parts of the same messages, untyped ones
included:

- **Actions log:** `apply=blocked_validation:` prints the first message of a
  try that the apply checks refused, `compile_issue=` prints up to five
  standalone compile messages, and `generalist_review=error` prints the start
  of a reviewer's message.
- **Failure bundle:** `issues.json` of the final rejected candidate holds the
  messages of the selected try. The trace of a retry holds its whole prompt,
  with the feedback from the try before it, and a module's `.repair.json` holds
  up to five compile messages.
- **Session events:** the outcome event repeats the first message and the
  outcome record.
- **Supabase row:** a try's error message, which is its first message under
  `--apply`; the first 240 characters of up to 40 messages of the last try, in
  `outcome.validation_failures`; up to 2,000 characters of joined messages in
  `note`; and the typed document of a try that has a typed message.

### Step checks and the dispatch record

A step of the targeted re-encode workflow that fails without a typed issue of
its own still has a check: `infra_checks.STEP_CHECK_DEFINITIONS` declares one
`infra:<step>` check for each step of the `attempt_budget` and `encode` jobs
that runs before the model or publishes its result. Those steps do not print
the id. Map the failed step's name to the check through `site` in
`check_registry.json`. A typed id in the error message (`[<check id>] ...`) is
more specific and wins over the step check.

The `dispatch_record` job writes one `axiom-encode/dispatch-record/v1` record
per dispatch, for every trigger and before the signing approval:

| Field | Meaning |
| --- | --- |
| `trigger_kind` | `promotion`, `repair`, `queue` or `adhoc`: the most specific of the three flags below, in that order |
| `is_queue`, `is_repair`, `is_promotion` | `queue_id` is set; `repair_run_id` is set; the source bundle is a reviewed-PR promotion or carries `reviewed_candidate_promotion: true` (`null` when the bundle is unreadable) |
| `live_reviewed_pr`, `reviewed_candidate_promotion` | the two promotion forms behind `is_promotion`: a `reviewed-pr-promotion/v1` bundle; a transaction that sets `reviewed_candidate_promotion: true` |
| `open_pr`, `pr_base_branch`, `repair_run_id`, `queue_id`, `queue_item_id`, `queue_manifest_sha256`, `queue_item_generation_sha256`, `queue_dispatcher_run_id`, `citation`, `country`, `rulespec_ref`, `corpus_ref`, `rules_engine_ref` | the dispatch input, or `null` when it is empty or does not match its allowlist pattern |
| `inputs_present` | `true`/`false` for each free-text input; the value is never recorded |
| `invalid_inputs` | names of inputs that were set but did not match their pattern |
| `repository`, `run_id`, `run_attempt`, `event_name`, `ref`, `head_sha`, `actor`, `triggering_actor`, `recorded_at` | run identity |

The upload step's name repeats the main fields as
`kind=<kind> open_pr=<bool> pr_base_branch=<branch> repair_run_id=<id>`, so the
jobs API returns them without an artifact download. The job has no secret,
continues on every error, and nothing depends on it. The record says what the
dispatch requested, not what the workflow admitted: a later step can still
refuse the promotion or the repair. The record, the tag and the artifact never
hold a free-text value; the job log shows the raw inputs, as the logs of the
budget and preflight steps already do.

### `axiom-encode/validation-issue/v2` document

```json
{
  "schema": "axiom-encode/validation-issue/v2",
  "total": 3, "typed": 2, "truncated": 0,
  "issues": [
    {
      "gate": "ci", "kind": "complete-source-unit:tests/output-unasserted",
      "message": "...", "category": "complete-source-unit:tests",
      "locator": "rule:x", "line": null, "value": "no case asserts it",
      "clause": "us/statutes/7/2014/e",
      "check": "complete-source-unit:tests/output-unasserted",
      "cause": "encoder_output",
      "subject": {"citation": "us/statutes/7/2014/e", "rule": "x"},
      "expected": "at least one asserting companion case",
      "found": "no case asserts it", "evidence": null,
      "fingerprint": "3f0c..."
    }
  ],
  "checks": {"complete-source-unit:tests/output-unasserted": {"title": "...", "fix": "..."}},
  "check_registry_sha256": "9bc0..."
}
```

Each issue record has every field name of `axiom-encode/validation-issue/v1`
(PR #1660): `gate`, `kind`, `message`, `category`, `locator`, `line`, `value`
and `clause`. The names match, but for a typed issue some values do not match
what the v1 code writes for the same issue:

| Field | v1 (#1660) | v2, typed issue |
| --- | --- | --- |
| `kind` | message class, such as `complete_source_unit_tests_principal_output` | the check id, such as `complete-source-unit:tests/output-unasserted` |
| `value` | parsed from the message text (`expected=...`/`actual=...`), else `null` | `found`, else `expected` |
| `clause` | a citation parsed from the message text, else `null` | `subject.clause`, else `subject.citation` |
| `locator`, `line` | parsed from the message text | from the subject; a source branch adds ` chars <start:end>` to the locator |

`gate`, `message` and `category` keep their v1 meaning. An untyped issue keeps
the v1 `kind`; its other fields stay `null`. The container also differs: v1 stores a list of
records under `iterations[].errors[].issues`, and this document is stored under
its own key, `iterations[].errors[].issue_document`, so a v1 reader never
reads a v2 document as an empty list. Bounds: 200 issues, 128 KiB and 2,000
message characters per document. The byte bound covers the whole document as
`json.dumps(document, ensure_ascii=False)` writes it, the envelope and `checks`
included. `checks` holds the definitions of the checks the document names, so a
reader needs no other file.

A record whose message is longer than 2,000 characters stores the first 2,000,
`message_truncated` (the characters cut) and `message_sha256` (the SHA-256 of
the full message). `checks.issues_from_document` matches a full message to such
a record only by that digest, so a long issue keeps its check and fix when a
`--repair-candidate-root` bundle is replayed. The workflow's repair extractor
(`scripts/extract_repair_candidate.py`) checks `typed_issues` but writes only
the candidate pair, so a workflow repair replay has no prior issues to re-type.

## Allocation sentences

For a formula clause like the last sentence of 26 USC 661(b) or 652(b), which
leaves the split to regulations, each numeric rule quoting it on an active
version needs a companion case. The rule, or an asserted local rule that its
result reads, must be `a - b`, alone, in `max` with zero, or in a share that
multiplies it, divides it or caps it with `min`. Here `b` is a positive amount
whose name holds the item (deduction, expense, loss or disbursement, as in the
sentence), "allocated", "allocable" or "apportioned", and the same class words
as `a`, as in `interest_income - deductions_allocated_to_interest_income`. The
result must not be zero, and setting `b` to zero must raise it. No other
formula that feeds the result may read `b`; a condition may. An amount named
for no class, or for another class, gets no credit. An imported amount or
status counts only through a local rule that the case asserts, and a rule that
reads `b` must be computable without the import. One form may read an import
itself: the quoting rule, when it holds the share. The asserted share must then
be above zero, and no `min` may already hold it. Where a `min` caps such a
share, no import may stand outside the `min` or in its other argument. The
check compares only the names of `a` and `b`. It doesn't compare the rule's own
name, the total, the denominator or a cap, and it can't tell whether the split
follows the regulations. One case for each rule is enough, so it can miss a
later version, a `match` arm or an `else` that skips the deductions. It doesn't
ask whether another rule reads the net amount. A clause with any other wording
keeps the usual formula checks.

## Bounded physical allowance alternatives

The source-explicit-condition factual-gate check has a closed reader for a
same-period expense allowance list: a shared minimum distinct-object count,
followed by physical `any of the following applies` bullets. Each supported
bullet coordinates an action with billing, and either states a bounded causal
alternative or repeats the shared period. The reader consumes the whole source
unit; it is not a general English parser. Other source shapes retain existing
analysis. Recognized lists with missing or ambiguous proof ownership fail.

This reader requires an explicit shared-set identifier contract. For a source
object such as `warehouses`, a common prefix containing that object token, such
as `stored_warehouses`, identifies the caller-classified set. Other prefix words
are unrestricted; the object token is required:

- `<prefix>_distinct_expense_warehouse_count` is a `Count`, not an invoice count.
- `<prefix>_billed_for_those_warehouses` and
  `<prefix>_<action>_those_warehouses` are separate Boolean facts for that same
  set. The literal source action `moves` instead requires
  `<prefix>_moves_between_those_warehouses`, meaning the actor moves between
  the objects, not physically moves the objects themselves. Other actions
  cannot use `between` to replace a direct-object assertion.
- `<prefix>_because_of_<source_cause>` supplies a separate causal fact when the
  source requires one. The supported coordinated causal wording is bounded,
  such as `research or training away from office`.

The object and actions come from the source, not a jurisdiction or concept
allowlist. Unsupported identifiers and nonempty free-form input descriptions
cannot corroborate this closed contract; the reader does not guess whether
prose redefines the count, billing set, or causal relationship. Facts and output
must share the declared entity and source period. The count comparison must
match the source minimum, including its supported integer complement.

Every signed granting formula path must supply the shared prerequisites and
one entire factual alternative. A false prefix in an `or` expression cannot
provide positive evidence. Local derived dependencies retain temporal
partitions; gaps, overlaps, cycles, unknown references, unsupported expressions,
and path caps fail closed. Exact authoritative formula proofs must cover the
shared clause and every physical alternative.

This verifies neither raw object identities nor raw causal evidence. Those
remain caller-classification obligations. Passing this check alone establishes
neither coverage of every legal alternative nor complete semantic equivalence,
successful protected validation, or oracle parity. No historical failed run is
reclassified, and generated candidates are not manually rewritten to fit it.

## Start date of a date-silent unit

`complete-source-unit:effective-date/start-unsupported`
([`harness/start_date_evidence.py`](../src/axiom_encode/harness/start_date_evidence.py),
issue #2212) checks the start dates of a corpus `manual` unit that prints no
date, in a run without amendment context. For the same units, the encoder gets
the rule in its prompt, with dates that code computes from the corpus
metadata; encodes of other document classes get the earlier prompt text. The
prompt asks the encoder to prefer a date that the unit text prints, then the
evidence floor, or the `expression_date` when that date falls after the floor.
When the unit's recorded publisher heading bars the floor (see below), the
prompt does not offer it and prefers the `expression_date`, or the scaffold
without one.

The maintainer has not decided the six design choices that issue #2212 lists:

- the evidence floor or the scaffold as the default start;
- whether an imported start counts as support;
- how to treat existing modules;
- the manual-only scope;
- whether any year that the detector recognizes takes the unit out of scope; and
- how to treat unreadable metadata.

The check leaves a unit alone when:

- the citation's document class (second path segment) differs from `manual`;
- the run binds amendment or commencement documents;
- the pipeline has no corpus date channel; or
- the unit text prints a date that the check's detector recognizes: a full
  date, a month and year, a fiscal year such as `FY26`, or a bare year from
  1900 to 2099 outside a dollar amount or a percentage.

The detector matches a fixed set of spellings, so a unit that prints a date
only in another spelling stays in scope.

In a unit that it examines, the check accepts a start that equals one of these
dates:

- the `0001-01-01` scaffold;
- the corpus `expression_date` or `source_as_of`;
- the evidence floor, the first day of the first full calendar month that
  starts on or after `source_as_of` (2026-07-17 gives 2026-08-01; 2026-07-01
  gives 2026-07-01), except when the unit's recorded publisher heading dates
  the text (`heading_looks_dated`: a month with a year, a full numeric date,
  a year or short date right after a temporal label such as `Effective`,
  `Prior to`, `Revised` or `Fiscal Year`, or a fiscal-year token such as
  `FFY25`, also a split year such as `20 20`; after a label a month and two
  digits read as a month and a year; not an outline, section or memo number
  such as `1900.3.3` or `06-38-04`, a bare year or year range without a
  temporal label such as `Act of 1990` or `Income Limits 2025`, or a month or
  day without a year), or states another start in the effective-label shape,
  and does not state the floor itself: such a heading dates the unit's own
  text, and the prompt then does not offer the floor (a `source_as_of` or
  `expression_date` on the first of a month still supports that date as
  itself);
- a date that the evidence text of a proof atom of the same rule with
  `kind: effective_period` prints;
- the start date that the unit's recorded publisher heading states in the
  effective-label shape (see below); or
- a version start of an export that the module verifiably imports.

The recorded publisher heading is the corpus row's `heading` when a structural
witness in the bound release shows that it is the unit's own text cut from
the publisher document (`recorded_publisher_heading`): the heading is not
empty; the unit's parent row (same version) records the same `source_path`;
the heading is not the parent's heading or any text field of the unit's or
the parent's metadata (a title, a sheet name); it does not print the unit's position (its last citation segment, with
any separator, or its `page_number`); and no sibling records the same heading.
The check reads it only for the row that the source attestation resolved for
this citation in this release.

The heading states a start only in the effective-label shape
(`heading_effective_date`), a positive structure: an optional short subject,
then a commencement label (`Effective`, `Effective:`, `Effective Date:`,
`Effective on`), then the heading's only date, which ends the heading (only
closing punctuation follows). The subject is an optional outline marker
(`C.`, `2.`), a short noun phrase that names a table, a rate or a policy and
ends with its noun (`Policy`, `Income Limits`, `Basis-of-Issuance Tables`;
not `Maximum Effective Date`), and an optional separator. Any
other word before the label states no start: a limit (`prior to`, `before`),
an end, a negation, a condition, a revision or transmittal stamp, an
identifier, or another date or year. The year has four digits, from 1900 to
2099. A numeric day and month that can be read either way (`10/01/2025`)
state no start, and a letter or digit outside ASCII refuses the shape. The
encoder shows a witnessed heading as `heading` in `provision-metadata.txt`
(when the unit has manifest metadata), and the prompt's start rule names the
heading and its date only when the heading has this shape.

The check uses the floor as a proposed calendar convention. Its calculation
establishes no legal commencement, first corpus custody or text continuity,
and the other channels can support earlier starts. Copying another module's
start adds no support on its own.

Only a rule's own `effective_period` atoms support its starts. A date that an
atom of another kind quotes (for example an `amount` atom that quotes a
sibling provision) or that an atom of another rule quotes is not support. The
check reads the atoms with the proof validator's reader (`rule_proof_atoms`
and `proof_source_evidence_texts` in
[`harness/proof_validator.py`](../src/axiom_encode/harness/proof_validator.py)),
so every spelling that proof validation authenticates gives one outcome:
`rules[].metadata.proof.atoms`, or `rules[].proof.atoms` when the rule has no
`metadata.proof`, and `source.excerpt` or `source.quote`. The check does not
examine the atom's `path`: public candidates anchor an `effective_period` atom
at `versions[i].formula` (replay control `41648809989-control`).

The check refuses every other start, including one after the snapshot, with
one issue for each distinct value it refuses. It does not examine
`effective_to`, `values` keys or companion test periods.

Each issue names up to five rules that use the value. Its message and its
`expected` field list the scaffold and, when the check can read them, the
corpus `expression_date`, `source_as_of` and the evidence floor (not a floor
that the unit's dated heading bars). They mention
dates in the unit text or in an `effective_period` proof atom of the same
rule only as a kind and name no imported start. The check's `fix` text names no import either. The message gives the
field as `rules[].versions[].effective_from` at every site; the issue's
`subject.field` names the first actual site, such as `versions[0].from` or a
rule-level `effective_from`.

### Which start the check reads

For start selection, the check follows the explicit and implicit version
forms at the CI engine pin:

- A nonempty `versions` list replaces the rule-level fields, so the check
  reads each version's start and ignores a rule-level start.
- When a rule sets a formula or a start, the engine can build an implicit
  version from the rule-level fields. It does so when the rule has no
  `versions` key, or its `versions` holds `[]`, a blank value or only a
  comment. The check then reads the rule-level start.
- The check skips a rule whose `versions` holds some other non-list value,
  such as a mapping, and leaves that error to the compiler.
- `from` works as an alias of `effective_from`, in a version and at rule
  level. A mapping that sets both carries a duplicate field, not a precedence
  order. The check refuses it: the issue shows
  `duplicate effective_from/from fields` as the value, with the explanation it
  gives an unsupported date, and `subject.field` ends in
  `effective_from/from`.
- The check supplies no default for a missing start; the compiler reports the
  missing start.
- The check reads a start without zero padding (`2025-10-1`) and a YAML
  timestamp as their calendar day, without deciding whether the compiler
  accepts that spelling. It refuses any other non-null value that it cannot
  read as a date.

The analyzer passes the raw candidate text to the check as `raw_content`. The
check parses that text without YAML merge inheritance, because the engine
ignores a `<<` key on rules and versions. When a `<<` mapping would supply a
version list or a start under PyYAML, the check ignores it, as the engine
does. An explicit `versions: null` or `versions: ~` differs from a blank
value: the engine refuses it, and the check reads no start from that rule.
The check parses imported providers the same way, so a provider's `<<`
mapping or explicit null `versions` cannot lend a start that the engine would
not compile. The check still takes proof atoms from the analyzer's parsed
mapping, from the rule at the same position. A direct caller that passes only a parsed mapping hands the check
PyYAML's reading, in which PyYAML has already expanded merges, and the check
then treats an explicit null like a blank value.

### Imported starts

An import can only add dates that the check accepts; it never takes a module
out of the check. A `path#symbol` item adds the version starts of its export
when the validator received a provider for that symbol and the check can
parse it. The check requires that provider to declare exactly one rule of
that name and import no symbol that this module declares. The check matches a
provider by symbol name, and the module does not have to use the export.
These items add nothing:

- a file-level import without `#symbol`;
- a symbol outside identifier syntax, or one that the module declares itself;
- a provider that the validator did not receive or that the check cannot
  parse;
- a provider with no rule or several rules of that name; and
- a non-string item.

The check refuses a start that only such an import would support.

Whether an imported start counts as support is one of the open decisions of
issue #2212, and some results depend on it. In the replay fixture
`37150620832` (Arizona FAA5 block 9), eight rules start on `2025-10-01`. The
unit prints no date, and only the imported utility-allowance exports declare
that start. With the fixture's import providers the replay reports no
start-date finding; without them (`--no-context`) it reports one. Neither run
reports a replay error. The benchmark totals do not show this dependence, so
`test_replay_block_9_start_rests_on_imported_starts` in
`tests/test_start_date_evidence.py` pins both results.

### Corpus dates

Missing metadata never supports a start. The check reads `source_as_of` and
`expression_date` from the resolver attestation, which carries each field at
its top level and under `row`. The check reads non-null copies as strict
`YYYY-MM-DD` dates and accepts one valid copy when the other supplies no
value. A malformed copy or two conflicting copies remove support from that
field. Without a readable `source_as_of`, the check has no snapshot date and
no evidence floor. The scaffold, a readable `expression_date`, a date that an
`effective_period` proof atom of the same rule prints and an imported start that the check accepts still pass.
When it reports an unsupported start without a snapshot date, the check names
the metadata problems in its message.

The corpus dates reach the check this way:

- An encode passes the resolver attestation as `source_metadata`.
- `axiom-encode validate --require-complete-source-unit` passes no
  `source_metadata`, so the pipeline reads the unit's row from its corpus
  release. When that release does not resolve the citation, the check treats
  the metadata as unreadable.
- A pipeline with neither `source_metadata` nor a corpus release has no corpus
  date channel, and the check does not run.

The check runs inside the complete-source analysis, which the pipeline applies
only in `--require-complete-source-unit` mode. The targeted re-encode workflow
adds that flag when its `require_complete_source_unit` setting holds `true`,
and `axiom-encode validate` without the flag skips the check. That setting
is `true` by default: `prepare_signed_backfill.py` sets `true` for each
payload form that has no such field, the later transaction schemas must state
a boolean, and the workflow accepts `false` only for a scoped
source-bundle replacement (one replaced RuleSpec path, with no legacy path,
dependent citation or queue). A default signed re-encode of a date-silent
manual unit therefore runs this check and can be refused by it. The replay
benchmark passes each fixture's attestation dates and import providers, and
no amendment context.

Admission scoring always uses that mode. `score_admission` in
[`harness/admission.py`](../src/axiom_encode/harness/admission.py) validates
every candidate with `require_complete_source_unit=True`, both for
`axiom-encode admission-score` and for the admission scores of an eval suite.
A stored date-silent manual candidate can therefore get a different admission
result when it is scored after this check lands: an unsupported start turns an
admitted candidate into a refusal, and it adds a refusal to a candidate that
other findings already refuse. The admission scorer has no category for this
check, so it files the refusal as `unknown-prefix` and lists it in
`unknown_issues`.

## Start on an as-at date

`complete-source-unit:effective-date/start-is-as-at-date`
([`harness/publisher_history_notes.py`](../src/axiom_encode/harness/publisher_history_notes.py))
refuses a rule version that starts on the row's `version_date`,
`expression_date` or `source_as_of`. Those are dates of the whole document, or
of the corpus's copy of it, and say nothing about when a provision began. It
reads statute and regulation rows that carry the publisher's amendment notes in
their metadata (`publisher_history_notes`, so far New Zealand only). Every other
row, and every other document class, is left alone. The check runs in the
complete-source analysis and takes the notes and the dates from the bound corpus
release, never from the module: the source attestation has no metadata.

Such a start is accepted when one of these prints the date, in any spelling that
the check above reads:

- the unit text;
- an `effective_period` proof excerpt of the same rule, which can quote the
  Act's commencement section;
- a note of the row, the remark in it included ("with effect on ...");
- a note of a row above it, such as the schedule of a clause, but not of the
  document's own row; for a unit composed from the rows inside it, their notes;
- a note of another row that a proof atom of the same rule cites, for example
  the schedule that holds the rate. If that row can't be read, the start stays
  refused. The notes on the document's own row don't count here either.

A rule may also start on such a date together with a rule of the same module that
it uses, directly or through others, if that rule's start is accepted for one of
these reasons: `temporal-dependency-coverage` refuses a rule that starts before a
rule it uses, and both checks read "uses" the same way. Rules that only use each
other don't support each other.

A note also gives the first day of the income year that it names (1 April 2026
for "the 2026-27 income year") and the day after one on whose close it takes
effect. The start is accepted, too, when it equals the row's
`document_first_valid_date`, because the document may have commenced that day.

Some notes don't count, because they change no words that a rule quotes: those on
a heading, a list of defined terms or a compare note, and those of an editorial
change or a renumbering. Nor does a note on a row above that names another row,
such as another definition of the same schedule.

The encoder prompt shows the notes that count as plain text and says how to read
a start from them. It takes up to 12,000 characters of notes: first the newest one
on each part, then older ones. If a part's newest note doesn't fit, the prompt
names the part, and tells the drafter to stop there rather than to use the
`0001-01-01` scaffold.

The check compares dates only, and leaves these gaps:

- It doesn't tell which words a note changed, or why a note prints a date. If a
  note on subsection (2) prints the date, the check accepts it for a rule on
  subsection (1) as well.
- It doesn't refuse a wrong start that is no as-at date.
- A start that only an imported module supports is refused when it is also an
  as-at date.
- It can only be as right as the place of the notes. A note stored on a
  neighbouring row doesn't count for this one.
- It takes a note on a former provision with the same number for one on this
  provision, and an order that only extends a deadline for a change.
- It looks for the income year alone, and doesn't notice "not applying for" or
  "before" in front of it.

`complete-source-unit:effective-date/notes-unreadable` reports a row whose notes
don't have the documented shape: no list, a note without a text, or an amendment
date that is no date. It names the row and the note. No start date of the unit is
checked then, and only a repaired corpus row resolves the finding.

## A list lead-in joined to its items

`complete-source-unit:list/lead-in-unjoined`
([`harness/list_lead_in_join.py`](../src/axiom_encode/harness/list_lead_in_join.py))
reads each source list locally: a lead-in sentence that ends with a colon and
the run of marked items (a bullet, or an enumeration such as `(1)`, `(a)`,
`(i)` or `1.`) directly under it. An item has the run's marker kind and a
later ordinal; a marker of another kind that opens its own sequence is nested
in the current item; a `NOTE` block between items is skipped; an unmarked
paragraph that is not a lead-in and is followed by the exact next
enumerated sibling continues the item before it (after a skipped letter it
does not); bullets of the same glyph are siblings, also after an item that
ends with a colon; anything else ends the run. The source words read are the
quantifier "all/each/both of the following" and the `NOTE` label. The run opens with an item that starts a sequence (ordinal 1,
or a bullet); a marked lead-in followed by its own next sibling, such as
`(3) ...:` then `(4)`, or a bullet lead-in followed by the same bullet, has
no items. An item ends at a section heading printed inside its text (a
section number such as `1111.2222` or `1111.2222.01` followed by a
capitalized title), because a corpus row may print the next sections after
the last item.

A rule cites a lead-in or an item when one of its proof excerpts lies on that
text in the source. An item rule is a derived rule that cites an item and
reads something; a rule with a constant formula is not an item rule. An item
rule is joined when it cites the lead-in or has a read path to or from a rule
that cites the lead-in. The check refuses two shapes:

- `split`: the lead-in says all, each or both of the following; a `Judgment`
  item rule (a condition) is not joined; no derived rule reads every item
  that the condition rules cite (directly or through the rules it reads); and
  no rule that cites the paragraph of the lead-in is read, for each cited
  item, by a condition rule that cites that item. Count, money, date and text
  item rules are values, not conditions, and are left out of the split.
- `unread-gate`: a derived Judgment that no rule reads and that is not a
  declared or deferred output cites the lead-in, and cites no text after the
  last item (it may cite items); an item rule is not joined, also when the
  gate cites the same item (a citation does not apply the lead-in). It does
  not fire when the loose item rules read one rule that cites the paragraph of
  the lead-in, per item as above. A count or an amount item
  rule on another entity than the gate is not loose: it may take the gate's
  result as an aggregated input (a sum over members), which is not a formula
  read that this check sees. Any other item rule on another entity (a
  condition, a date, a text) is still loose.

A refusal rests only on excerpts of derived rules that the source prints once.
A repeated excerpt, a parameter's excerpt and the pieces of an excerpt with an
ellipsis (also a leading or trailing one) count only toward a join. An excerpt
that the source prints more than 20 times is skipped, and its rule is read
like one with an unlocated excerpt. A gate with an excerpt that is not located,
or one that also cites text after the last item, is not read as a gate, because
the local reading may not reach all of its items.

For `complete-source-unit:tests/exception-pair-missing`, an opening line such as
"A person is entitled to a supplement if—" states no fact of its own, so no pair
of cases can switch it. In a New Zealand row with publisher labels, the list below
the line can stand for it. The line must say nothing but that a person or an
applicant "is entitled to" or "is eligible for" something, named in up to four words
and a word such as "payment", "card" or "support". The row must hold nothing but
that list. One yes-or-no rule about a person, with one version, must quote the line,
be named with all the line's words for what it gives, read one input for each item,
and join them as the list does. An input's name holds the item's words in their
order, "not" included. It may leave out only "a", "an" and "the", the person at the
start, and a note in parentheses. A word with and without a final "s" counts as the
same word. A row isn't read as such a list when an item starts with "the person"
where the line names "P" (that is somebody else), or when an item has a sign such as
"&" or "<", or the letter in "category A". The check compares the
formula with the list for every combination of inputs. Each item also needs its own
pair of cases of one period, in which every other item is met (for "and") or unmet
(for "or"). No other derived rule may cite the row, in its `source` (also by number,
as in "section 65(1)" or "sections 64 to 66") or in a proof atom, or read those
inputs. The last item can introduce grounds that must not apply. The name of such a
ground may also start with "excluded_by" or "excluded_under", or end with "applies".
The finding names the items that still lack a pair, or says that no rule is the list
yet.

## Counts of weeks

The number reader turns a printed "26 weeks" into 182 days, and it also reads
the printed 26. So numeric recall asks a module for both numbers.
[`week_counts.py`](../src/axiom_encode/harness/week_counts.py) lets a module that
counts in weeks meet the 182 with its 26. For that module the 182 is read as 26 in
numeric recall, in the paired cases that a threshold needs, and in the encode
eval's count of source numbers. For every other module nothing changes.

A module shows that it counts in weeks with a constant of 26 for which all of
this holds. In doubt the constant doesn't count, since a module can always say
weeks.

- Its own name counts weeks: the first unit of time in it is `weeks`, as in
  `maximum_weeks_paid` or `weeks_per_year`.
- Its `dtype` is `Count`, `Integer`, `Decimal` or `Float`, and its `unit`, if it
  has one, is weeks.
- A formula uses it. A module of constants alone needs no use of them.
- No rule that uses it is in another unit of time, by its own name or its `unit`.
  `maximum_days_paid := maximum_weeks_paid` takes weeks for days.
- No name beside it is in another unit, by its own name or by the `unit` that an
  input or a rule declares, as in `days_paid <= maximum_weeks_paid`. Beside means
  in the same condition or result. In a product or a quotient only units of time
  count, so `credit_amount * maximum_weeks_paid` is fine.

Two kinds of rule are followed. One hands the constant on, as `paid_limit :=
maximum_weeks_paid` does: what holds for the constant holds for `paid_limit`. The
other stands beside the constant and declares no `unit`: `period_paid :=
days_before + days_after` is in days. The `dtype` of a rule has no say in this.

The module also needs as many constants as the text has places. Each "26 weeks"
asks for one of these constants, and every other 26 that the number reader reports
for one more constant of 26. Otherwise a module could leave out "a child under 6"
beside "6 weeks". Recall never asks for a 1, so other places that print 1 don't
count.

A module that names 182 as well is read in days, as before.

A number of several words is one number: "twenty-six weeks" asks for 26 and 182. A
line break ends it, so a heading "Schedule twenty" above "Six weeks" adds nothing
to the six.

A finding that asks for 182 also says that the text prints 26 weeks, and how to
name them.

Limits:

- Names are trusted, and only the first unit of time in a name counts. Days under a
  name that says none aren't noticed, such as an undeclared input `paid_so_far`,
  `workdays_paid` or `nights_paid`. Nor are they behind a rule that multiplies or
  divides, since `days_paid / days_per_week` makes weeks of them.
- Nothing checks what a formula does with the weeks. `maximum_weeks_paid * 5`
  passes, and so does a constant that a rule only shows.
- The number reader doesn't report the words "two" and "three", so one constant of
  2 meets both "two visits" and "two weeks".
- "twenty-six weeks" is read as six weeks when a line break splits the number.
- Months have no such check. The number reader takes "26 months" as 26 only, so a
  constant of 26 days meets it.

## Names that hold "family"

The source scope check reads whom a rule is for from its proof excerpts. In New
Zealand's Income Tax Act 2007, "family scheme income" and "family tax credit" are
names. When a rule about a person cites a `nz/` path, an excerpt that is about a
unit is read again without "family" in these two names. If it is still about a unit,
nothing changes: "the household is eligible for the family tax credit" is about a
household. If not, the excerpt counts as unclear, never as one about a person. That
includes "the family scheme income of the household", since "the scheme income of the
household" doesn't say whom a rule is for either. Rules about a family, a household
or a tax unit read the excerpt as it stands.

## Publisher marks in New Zealand formula and condition clauses

A New Zealand corpus row can carry the publisher's marks for its labels and
its references to other provisions. The number recall already leaves marked
numbers out. The checks below read the same marks. A row without marks, and
every other jurisdiction, is read as before. In a marked row a formula can
satisfy more clauses than before and none fewer, but each result that a test case
asserts still counts for one clause only. So a finding can disappear, and it can
also move to another clause of the row.

**Formula and rounding clauses.** `complete-source-unit:tests/formula-branch-unwitnessed`
and `complete-source-unit:tests/rounding-unwitnessed` read a clause as printed
and then, where a mark in it holds a digit, once more without the marked
numbers. A formula that meets either reading is enough, so it need not use the
number of a subsection or of a cited section. The second reading is stricter in
four ways:

- The sign "÷" and the words "dividing", "subtracting", "deducting",
  "reducing", "adding" and "increasing" ask for their operation, and "dividing
  the rate by 12" asks for a division by 12. A word counts wherever it stands in
  the clause, so "acquiring or increasing the interest" asks for an addition too.
- A clause that states an operation in one of the ways on a closed list has no
  second reading, so only the printed one counts. Otherwise `a + b` would pass
  for "a reduced by b". The list, `_UNREAD_OPERATION` in
  `harness/source_completeness.py`, holds ways that the check doesn't read: the
  other forms of add, subtract, deduct, reduce, increase, decrease and divide
  ("reduced by 40", "after deduction of 40", "division of ... by"); such words as
  "less", "over", "the total of", "made up of", "net of", "excluding",
  "withheld", "the amount (if any) by which", "the amount of the excess", "3
  times the", "for each", "per", "the percentage of", "a twelfth of", "calculated
  at the rate", "equally between", "the average of" and "the lesser of"; and the
  signs "Σ", "x" after a number, and a minus sign without a space on both sides
  ("the levy −40"). It also holds caps and floors ("must not be more than", "not
  exceeding", "limited to", "capped at", "up to a maximum of", "not less than",
  "at least $40", "the amount is zero"), since nothing would tell a formula that
  leaves one out. An operation in words that aren't on the list goes unseen, and
  the clause keeps its second reading. The list prefers to refuse, so it also
  takes "the reduced amount", "over 52 weeks" and "not more than 12 months
  after". "Less" counts except in "less than" and "less ... than" (but "40 less
  than the levy" counts), "or less" (but "80% or less of the levy" counts), "no
  less", "not less" and "if less", and before a stop. "Over" counts except in "or
  over" and "and over". An adjective that only names an amount ("total
  instalments", "average cost") doesn't count, and neither does "at least" before
  a share or a count ("at least 35% of the care").
- A clause that divides by a number the check can't place or read whole has no
  second reading either. The number must directly follow the first "by" after
  "dividing" (not so in "dividing the levy by the weeks and reducing the result
  by 40"), and the phrase must end after it or after a unit of time ("by 52
  weeks,"). So "by 1.5%", "by 1 000", "by 2 and a half", "by 5 dozen" and "by 31
  March" close it.
- It is closed to a rule that a stray number touches. A number is stray if the
  row prints it only inside its marks, and so is a 2 or 3 that the row doesn't
  print ("half" and "twice" count as a printed 2, and 0 and 1 are never stray).
  The whole rule counts, with every version, condition, branch and table, and so
  does every named constant, imported or not. The number touches each rule that
  reads the one that holds it, however many steps later, and each rule that
  those read in turn. So `levy * 9` in a later rule closes the second reading to
  `levy`. A rule reads the rules, constants and relations that it names. A
  relation is also reached by its `member_relation` and its `entity`, and it
  reads its source; one whose source the module doesn't declare counts as holding
  a stray number. A number in the formula of an imported rule isn't seen, nor
  one in another module that imports the rule. A right module can be refused for
  this reason too: one that multiplies by the 12 months of a year where the row
  cites a section KF 12, one that takes an amount from a helper rule for section
  9 where the row cites section 9, one whose total adds a rule with such a
  number, or one whose table has the keys 1, 2 and 3 where the row doesn't print
  them.

What still passes:

- A formula with the clause's numbers and operations in the wrong order, or with
  an extra `+ 1`, as on a clause without a label. `b - a` meets "a minus b", and
  both `a * 365 / days` and `a * days / 365 + 1` meet "a × days ÷ 365".
- Any formula that no stray number touches, where the clause without its marks
  prints no number and states no operation in any words that the check knows,
  such as "the amount calculated under sections KF 9 to KF 12". The same goes for
  an operation in words that neither the check nor its list knows: `levy - 40`
  passes for "the levy topped up by 40", and `levy` for "the levy, with a ceiling
  at the fee".
- A stray number in a second rule beside the right one that writes the formula
  out again. Where `levy` holds the right formula, a rule `levy_due` that holds
  the same formula `* 9` and doesn't read `levy` is not refused, as on a clause
  without a mark. The printed reading refused it by accident.
- A missing input: if a clause prints `a × b ÷ 365` and `a` is itself a product,
  `a / 365` passes.
- A label's number, where the first reading counts it as an operand: under a
  subsection (2), `ceil(x * 2)` passes for "rounded up", as it did before.

**A heading that only says when the provision applies.** In a heading such as
"When this section applies" directly above the first numbered label, "when" is
no condition, so by itself it asks for no positive and blocking case pair
(`complete-source-unit:tests/exception-pair-missing`) and no output
(`complete-source-unit:formula-output/control-without-output`). A condition
word in the numbered text keeps its demand, and so does a text that says what
the provision applies to ("This section applies to a person who ..."). A bare
purpose ("This section applies for the purposes of section 4") is no limit.
What a reader loses: where the numbered text limits the provision in other
words, such as "A person who ... is entitled", and only the heading says
"when", no finding asks for a case outside that limit. The same holds for a
limit that a bare purpose hides ("applies for the purposes of calculating the
levy for every company with more than 100 kites"). Any other heading with a
condition word ("When not fringe benefit"), and a heading above a later
subsection, still count as conditions.

## The heading of a tax form

In the marking "Protected B when completed" on a form of the Canada Revenue
Agency, "when" is about the paper. A clause asks for no pair of cases
(`complete-source-unit:tests/exception-pair-missing`) when it holds these four parts
and nothing else:

- the form's title, such as "CRA Form T2036 2025 Provincial or Territorial Foreign
  Tax Credit", or the plain foot of the page before, such as "T2209 E (25) Page 2 of
  5",
- the marking "Protected A", "B" or "C" "when completed",
- the name of a credit, and
- "Use this form to calculate the ... credit." or "the amount". The sentence may add
  the year of the title or foot, and "you can deduct from your federal tax" or "from
  the income tax payable to the province or territory you resided in at the end of
  the tax year".

The words come from a short list, `_FORM_PURPOSE_CLAUSE` in
`harness/source_completeness.py`. Any other word keeps the demand, such as "for
residents of Ontario", "if you were married" or another year. The text must also go
on with a capital and a small letter. If it goes on with "(a) ..." or "(for residents
of Ontario only)", or ends there, the demand stays. In this repository, forms T2036
and T2209 have such a clause.

The clause still asks for an output
(`complete-source-unit:formula-output/control-without-output`). An output that cites
the form as a whole meets that, whatever it computes.

Limits:

- A marking without such a sentence isn't read here. On form TD1 it still asks for a
  pair, although it states no condition.
- No check asks how a module uses the year or "the province or territory you resided
  in at the end of the tax year" in this clause. The year only needs a named value, as
  any number does.
- For pairs, such a form is now checked as if it had no marking. The false demand had
  refused right and wrong modules alike, unless one of their pairs happened to fit the
  heading's words. So a wrong module that no other check refuses passes now. Examples
  are a module that leaves out "Only residents of Ontario can claim it." or "whichever
  amount is less" in a sentence below the clause, and one that applies a condition to
  only one of two outputs.
- A pair that was counted for the heading is now free for another condition, even for
  one with which it only shares a word. On form T2036, a pair about minimum tax counts
  for "If you must pay minimum tax and you were a resident of Manitoba" though nobody
  in it lives in Manitoba.
- The advisory check `complete-source-unit:source-explicit-conditions/gates-collapsed`
  still reads the marking's "when" as a condition if an output quotes this clause of
  form T2036 as proof of its formula. Its finding also withholds the evidence for the
  form's worksheet, which can bring back blocking findings.

## The engine's record of a test case

Some checks need to know what the engine worked out inside a test case, such as
the amount that an imported rule gave or each step of a printed form. They read
the engine's own explain trace of that case, its *engine record*
([`harness/same_case_execution.py`](../src/axiom_encode/harness/same_case_execution.py)).
For example, line 2 holds an amount that another module works out from an input,
and line 3 is printed as "Line 2 plus line 1". When the rule for line 3 reads the
rule for line 2, a test case shows the printed sum only if the check knows what
line 2 held: from the record, or from an `import` atom in the proof of line 2.

The checks get a record only when the engine commit is named. `encode`,
`validate`, `admission-score` and `promote-reviewed-candidate` take it as
`--axiom-rules-engine-ref`; `apply-reviewed-repair` names it by itself. An eval
suite names no commit when it scores a candidate, and neither does the signing
workflow when it promotes one.

`admission-score` and `promote-reviewed-candidate` accept only the engine that
was named:

- the option is a full commit id: 40 lowercase hex digits;
- the engine checkout is at that commit;
- the binary has a receipt that names that commit and matches its bytes. These
  two commands never build an engine.

Otherwise no check of the module runs. `admission-score` ends with status 2 and
the category `unresolvable-ref`; a promotion stops with an error. Neither passes
a candidate when the engine is another one after the validation than before it.

After a validation, the result says how many test cases had a record and, if some
had none, why:

| Command | Where |
| --- | --- |
| `admission-score` | a line on standard error; with the option also `engine_record` in the JSON |
| `promote-reviewed-candidate` | a line on standard error for each validation of a unit; with the option also at the end of a refusal |

A named commit does not always give a record. There is none when:

- a dependency checkout is in use, or the module has no test file;
- the module, or a module that it imports, reads a rule of another jurisdiction,
  as a province's module does that reads a federal amount;
- the module imports nothing and no check reads a record for its form;
- the module imports something, but no check reads a record for the way it uses
  the import;
- the check of a printed form reads the answers of one engine commit only, and
  another commit is named. That holds for the Canadian forms T1170 and NS479 and
  for Quebec's schedules N and Q. Quebec's schedule M gets records from every
  engine, but its check counts those of that one commit only;
- the module does not compile, its test file is refused before a case runs, or a
  test case fails.

A page with a total over several people or items has a reader of its own. For
every other module, a single test case has no record if it asks only for
parameters or for table rows, expects a refusal, or holds a date without quotes
(`start: 2031-01-01`).

For a module that imports an amount, a record does not always help:

- the formula check reads only the imported amounts of rules per person and year,
  not those per household, tax unit or month;
- it does not find the record of a case that is in the test file twice, that
  writes an expected amount in quotes (`"12"`), or that has a date input;
- it asks only which printed calculation a case shows. The checks on a printed
  condition or limit read the record on a few known form pages only.

A record shows an amount; it does not show that the formula is right. The formula
check reads the amount as if the household had entered it. So a subtraction where
the source prints a sum is refused, and so is a test that expects what the engine
does not compute. An amount from the record does not stand in for a printed
number, also not when a test case has it at that number. What the formula check
does not see in a module without an import, it does not see here either: a
formula with a term, a condition or a rounding that the source does not print,
such as an extra `+ 1`, can pass with a record. Without one, the module above is
refused with that formula, and with the right one too.

## Keys the rules engine does not read

Five blocking checks of the CI step
([`engine_read_keys.py`](../src/axiom_encode/harness/engine_read_keys.py))
refuse a key of a rule, or of a rule version, whose meaning the pinned Axiom
rules engine drops without a message. The case that showed it: the end date of
a parameter version under `effective_until`. The engine reads `effective_to`
(alias `to`), so the version had no end.

| Check | Refuses | What the engine does |
| --- | --- | --- |
| `rulespec:engine-unread-key/version` | a version key the engine does not read | ignores the key |
| `rulespec:engine-unread-key/rule` | a rule key the engine does not read | ignores the key |
| `rulespec:engine-unread-key/merge-key` | a YAML merge key (`<<`) in a rule or a version | does not apply merges: ignores `<<` and all it supplies |
| `rulespec:engine-unread-key/rule-field-beside-versions` | a rule-level `effective_from`, `from`, `effective_to`, `to` or `formula` beside a non-empty `versions` | reads these only for a rule without versions |
| `rulespec:engine-unread-key/formula-beside-values` | a version `formula` in a rule in which a version has `values` | lowers the rule as a table from the `values` only |

A real-engine test shows each dropped meaning on the pinned engine: the module
with the refused shape compiles to the same artifact as the module without it.

- The read keys are not kept by hand. `data/engine_rulespec_read_keys.json`
  is derived from the engine's published `schemas/rulespec-module.v1.schema.json`
  at the commit of `AXIOM_RULES_ENGINE_REF` in `.github/workflows/ci.yml`.
  Three tests hold it: one compares the snapshot's commit with that pin; one
  derives the snapshot from a committed byte copy of that schema file
  (`tests/fixtures/engine_read_keys/`), so it runs without an engine; a
  real-engine test derives it from the pinned checkout. After a pin move,
  copy the new schema file to the fixture and regenerate:
  `python -m axiom_encode.harness.engine_read_keys <engine checkout> <commit>`.
- The snapshot follows the encoder's CI pin, not the `axiom_rules_engine_ref`
  of the policy repository that is validated. The key sets are equal at both
  pins today; a check per policy-repository engine is a follow-up.
- A version holds only `effective_from` (`from`), `effective_to` (`to`),
  `formula` and `values`. A version-level `source` is refused: the engine
  reads `source` in a rule only.
- A rule may also hold `metadata` (the engine documents it as a tooling side
  channel) and a rule-level `proof` (the encoder's proof readers take it).
  A tooling flag such as `private` belongs under `metadata`.
- Not judged: `module` (inert in the engine, and the encoder keeps
  `proof_validation` and `deferred_outputs` there), the document root, the
  nested relation and source blocks, and the row keys of `versions[].values`.
- The merge-key check is the part of open PR #1995 at these two levels; that
  PR refuses merge keys in the whole document outside rule metadata and
  replaces this check when it lands.
- The checks run on whatever module the CI step validates. A policy
  repository gets them when it moves its `axiom_encode_ref` pin. A signed
  module on its base branch that holds such a key is not edited by hand: it
  gets a pending validation fingerprint until its re-encode, or a generated
  migration.

## Publish the registry

- `axiom-encode checks` lists the checks; `axiom-encode checks --json` prints
  `axiom-encode/check-registry/v1`: `encoder_version`, `registry_sha256` and
  every check.
- [`src/axiom_encode/data/check_registry.json`](../src/axiom_encode/data/check_registry.json)
  is the same document without the encoder version and without
  `registry_sha256`, committed and kept in sync by `tests/test_checks.py`. The
  file has no digest line, so two PRs that each add or change a check do not
  conflict in it; the digest is derived from the entries
  (`registry_digest(document["checks"])`) and the test checks that it equals
  the code's. Regenerate the file after changing a check:

  ```bash
  uv run python -c 'from axiom_encode.checks import committed_registry_text; print(committed_registry_text(), end="")' > src/axiom_encode/data/check_registry.json
  ```

## Ratchet

`tests/test_checks.py` counts untyped `*issues.append(...)` sites under
`src/axiom_encode` and bare `echo ... >&2` + `exit 1` refusals in
`targeted-signed-reencode.yml`. Each count must equal its baseline: a new
untyped site fails the test, and a converted site asks you to lower the
baseline. A check without `fix` or `why`, or whose `site` names no function or
workflow step, also fails.
