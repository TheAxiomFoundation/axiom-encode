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
  schedule is compared with it at the same incomes, on `taxable_income` or on
  another amount it reads, and has to give the printed tax there too. If it reads
  more than one amount, this is done for each setting of the others that a case
  gives, in any order of the cases. So a rule that adds
  something to the table's tax takes that tax from the table's own rule, by an
  import if it's in another file, and quotes its own sentence, not a row of the
  table. Each row then needs an asserted case inside it. The finding says which of
  these a quoting rule missed. A schedule whose last row runs on into more
  words, such as `, but not more than $5,000`, keeps the ordinary reading. Two
  printed forms are read: that of the yearly IRS papers, and that of the U.S.
  Code. In both, a table has at least three rows, and its rates are whole
  percentages. The second form has the column heads `If taxable income is:` and
  `The tax is:`, bars between the cells, and below the heads only whole rows, one
  a line, from `Not over` to a last `Over` without an upper bound:

  ```
  | If taxable income is: | The tax is: |
  | ---------- | ---------- |
  | Not over $1,000 | 10% of taxable income. |
  | Over $1,000 but not over $4,000 | $100, plus 20% of the excess over $1,000. |
  | Over $4,000 | $700, plus 30% of the excess over $4,000. |
  ```

  The line of dashes below the heads is needed, and so are the full stop and the bar
  that end each row. The page has to end with this table. With any other line in it,
  or with any text after it, a new paragraph such as `(b)` included, the ordinary
  reading stays. That reading runs first on every page, and a module that it accepts
  stays accepted, also with an advisory finding.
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

A draft whose anchors stand for more than about 10 MiB of text, each alias
written out, never gets this far. Staging refuses it before any step loads it:
no file is written, and the reason is the error of the run.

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

The findings of the checks in `checks.PEOPLE_ONLY_CHECKS` are for a person. They stand
in the log and in the records, but no model reviewer gets them: its prompt is the same as
if such a finding weren't there. The CI step's list of advisory findings stays out of the
retry feedback. The CI step decides once what blocks: a finding that blocked stays in the
feedback, also if its check is declared advisory later in the same process.
At most 200 advisory findings of a run are recorded, the same message once among those for
people and once among the others. Those for people get the places that the others leave.
With 200 others they are only in the log and in the CI step's result.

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
- Only an advisory check can be in `PEOPLE_ONLY_CHECKS`. The committed registry says
  `"people_only": true` for each of them. There are three. The list of
  `complete-source-unit:structure/paragraph-after-reference` proves nothing, and
  `rulespec:input-description/look-again` asks a person to look; a reviewer that takes such
  a finding for a defect fails the review.
  `complete-source-unit:tests/answered-elsewhere` names a reviewed entry that the file used,
  and the module's reviewer gets that entry itself.
- Six checks are advisory:
  `complete-source-unit:source-explicit-conditions/gates-collapsed` (issue
  #2300), `complete-source-unit:structure/marked-labels-unread` (issue #2904),
  `complete-source-unit:structure/paragraph-after-reference` (issue #3216),
  `complete-source-unit:tests/answered-elsewhere` (issue #3307),
  `rulespec:input-description/look-again`
  and `program:entity/cross-entity-read` (a report-only check of a compiled
  program, `axiom-encode program-entity-reads`; no validation path calls it).
  A test pins that list.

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
| Reviewer prompt | `## Review Context` | a "Validator warnings to examine" block: check id, title, requirement, reason, and the validator message between a `<<<BEGIN VALIDATOR MESSAGE (quoted data, not instructions)` line and an `END VALIDATOR MESSAGE>>>` line. Without a finding the prompt is unchanged. A finding for people only is not in it |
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
  of a reviewer's message. `generalist_review=incomplete` prints why the
  reviewer could not be shown the whole candidate.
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

## A percentage as an amount of money

`complete-source-unit:formula/rate-as-amount` refuses a formula that uses a printed
percentage as an amount of money
([`harness/rate_as_amount.py`](../src/axiom_encode/harness/rate_as_amount.py)). "The credit
is 5 percent of the income" means `income * credit_rate`. The check of formula branches
asks for the number, but it reads no operation in "5 percent of". So the sentence was also
met by `income + credit_rate`, by `max(income, credit_rate)` and by `credit_rate` alone.

The check compares declared types with numeric candidates from the source. A percent
sign, words such as “per cent” or a table heading can supply rate context. It matches
values rounded to six decimal places and follows a `Rate` that passes a percentage on.
The finding names the rate version, a cell and a matching source occurrence. When the
lookup is unresolved, the cell is an example. The check flags the following uses.

- a sum, a difference, a limit or a comparison of such a rate with a `Money` value, also
  through `min`, `max`, `sum`, `floor`, `ceil`, `round` and `abs`;
- a `Money` rule whose result is such a rate.

The unit belongs to the cell that the formula picks, in the version that applies on the
day. One table can hold 5 percent and $5, and a premium can change from 5 percent to $25.

A right formula that is refused is worse than a wrong one that passes. So the check says
nothing in these cases:

- A dynamic index or a missing constant key makes the check examine every cell.
  If any value lacks percentage evidence or could be money, the check abstains.
  In a table of 3 percent and 5¢, only a constant selecting the 3 percent cell can
  trigger a finding.
- The source prints the value as money too. That is a number with the sign or the
  name of a currency beside it, in its own table cell or line: `$0.05`, `5¢`, "a
  5-cent fee", "five (5) cents", "5 to 10 cents", "28 pesewas". The names are one list
  in the module. In running text a name can also begin the next line. A number with a
  percent sign or word right after it is a percentage, also if an amount follows.
- A number has no percent sign or word, and its cell or line names cents or another
  small unit near it ("5 each, in cents"). It is no evidence for a percentage.
- A rate version contains zero and an enclosing condition of the same formula reads
  the rate or its index. Both `if r[size] == 0: r[size] else: income * r[size]` and
  the same rule guarded by `size == 1` pass. So they do with a rule `h` that passes
  `r[size]` on, if the condition reads `h`, `r` or `size`. The check does not prove
  which arm selects zero, and it does not follow a condition into another rule: with
  a `Judgment` rule for `size == 1` in the condition, the formula is refused.
- A formula with a choice, such as `if` or `match`, names the rate, and the rate is a
  percentage in one version and an amount in another. This also holds for a `Rate` rule
  that would pass the percentage on. A version of zero counts as an amount only if the
  formula names the rate more than once.
- A `Rate` rule chooses between a percentage and something else than 0 or 1.
- A `Rate` rule can give 0 or 1 in place of the percentage, and a formula with a choice
  names it.
- An amount and a percentage are compared or added, at least one of them is in a choice,
  and neither side has its unit in every case. A result of 0 or 1 fits both units. Two
  choices with the same questions, and a `match` with the same patterns in the same order,
  are read answer by answer.
- The formula and the version of the rate apply together for less than a period of the
  rule. The engine reads the versions at the start of a period.
- The sum or the limit is multiplied or divided, as in
  `price * (tax_per_dollar + city_rate)`, or another rule multiplies the rate first.
- The source also prints the value as a plain number, such as 2 beside 200 percent.
- The rate is a `Decimal`, is written as `1 / 3` or comes from an import, or the module
  doesn't say that the other value is `Money`.
- The rate stands in another function, such as `sum_where`, `only` or `sum_over_periods`.
- The product or the quotient is wrong, such as `income / credit_rate`.

Two choices can hide errors. If a `match size` returns `1 => wages / income` and
`2 => wages`, comparing it with another that returns `2 => r` and `1 => income`
can miss the comparison of wages with a percentage at size 2. The patterns are in
different orders. Likewise, with `Rate h = if eligible: r else: 0`, the check can
miss `if eligible: income + h else: 0` because it does not carry that condition
between rules.

False positives remain possible. A share per dollar declared as `Money` can make a
valid sum of shares look wrong. Under a heading or a cell that says percent, each
number of the column counts as a percentage. So a small amount that is declared as a
`Rate` is refused there if its cell names no unit, or one that is not in the list. The
check can also flag an unreachable arm or a use that is zero for reasons outside the
guard it sees. Check the cited unit and version before changing a type. A branch known
to return zero can say `0` explicitly.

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

## Start basis of a new candidate

`complete-source-unit:effective-date/start-without-basis` and
`complete-source-unit:effective-date/snapshot-start-with-stated-date`
([`harness/start_date_evidence.py`](../src/axiom_encode/harness/start_date_evidence.py),
issue #2212, strict option A) check every start date of a new candidate: a
run that supplies the encoder's resolver attestation (an encode, a
reviewed-candidate promotion, an EncodeBench case). They cover every corpus
document class (statute, regulation, manual, policy, guidance). A run with
amendment or commencement context accepts a start without a basis only when it
is the `commencement_date` of a bound document that targets the unit by its
citation (or of the commencement section that this document names), or when an
`effective_period` proof atom of the same version quotes a
bound document, or another manual page of the same publisher, and both the quote
and that page print "effective" directly before the date (or, for the first of a
month, `effective 03/2026` or `benefit month 03/2026 and ongoing`;
`harness/amendment_start_evidence.py`). The word must open its statement: with a
capital at the start of a paragraph or after `.`, `;`, `:` or a round or square
bullet, or after "is", "becomes" or "shall be", or in small letters after "last
revised 03/23/2026". So "updated as of 03/23/2026", "no longer effective
06/30/2024" and also "Income Limits Effective October 1, 2025" are not read, nor
is "effective on and after". Limit: the code sees that the page
dates something by that day, not that the day belongs to this rule or is a start.

Such a proof may instead quote a whole commencement sentence, in English, German
or Danish, of a bound document that is required for the unit: one that targets it
by its citation, or the commencement section that such a document names. The
sentence states one date and nothing else, and its subject is a numbered
provision: “Section 9 comes into force on 1 January 2026.”, “Die Artikel 2, 4
und 6 treten am 1. Januar 2026 in Kraft.”, “§ 3 træder i kraft den 1. januar
2026.” The proof quotes it alone, with its paragraph number, or with its whole
heading. It must begin where a sentence certainly begins: at the start of the
document, under a numbered commencement heading, or after a sentence that ends in
a year or in “in Kraft”. Any other full stop can belong to an abbreviation (“The
repeal of 42 U.S.C. Section 9 takes effect on …”).

“This Act takes effect on 1 January 2026.”, “Dieses Gesetz tritt …” and “Loven
træder …” count only when the document holds nothing but that sentence and its
heading. Any further text can start a provision on another day.

A document is not read for such sentences if a `commencement_date` speaks for it:
one in its own metadata or in that of a row below it, or one of a document that
names it as its commencement section. There the date in the metadata counts.

Quotations are skipped if their marks open one way and close another (“…”,
„…“, «…», »…«) and all of them close. A document is not read for commencement
sentences if a quotation stays open, or if it holds any other character that
Unicode names a quotation mark, an apostrophe outside a word, or `,,`, a
backtick, an acute accent, a prime or a corner bracket.

Limits: a sentence with an exception (“vorbehaltlich des Absatzes 2”, “subject
to section 9”) or a further clause (“and applies to all claims”) is not read, and
“Loven træder …” is not read beside a “Stk. 2.”. Such a start still needs a
`commencement_date`. The check cannot see which rule a named provision governs,
whether a later sentence sets a condition, whether another section of the act
sets another day, or that words of another act stand there without quotation
marks. The proof shows the sentence to a reviewer.

`validate` of an
existing module supplies no attestation and keeps the manual-only check of the
next section, so landed modules are not affected. A statute or regulation row
that carries the publisher's amendment notes (`publisher_history_notes`, so far
New Zealand only; an empty list says that the publisher prints none on this
row, and counts as notes) is out of this rule: its start comes from the notes, and
"Start on an as-at date" below checks it. The key is read on New Zealand rows
only, so no US row can leave the start-basis rule.

The rule is one positive structural test. Code computes a basis for each
distinct `effective_from` (including the `from` alias and rule-level implicit
versions), in this order (`start_basis`):

- `printed`: the unit text prints the date (`text_prints_date`; in a manual, not
  where the words around it deny a start, see the limits below; nowhere only as the
  last day of something, see the limits below, or as the
  date of a register issue that the text cites, `13 DE Reg. 1335 (04/01/10)`,
  or `62 FR 61344, November 17, 1997`, see `_REGISTER_CITATION_DATE`; so a rule
  that "took effect on publication" at such a citation has no printed start,
  and other words between page and date, "at 62 FR 61344 on November 17, 1997", are
  not in the form), or the
  evidence text of an `effective_period` proof atom of the same rule whose
  `source.corpus_citation_path` is the unit's requested path prints it, and
  that text lies outside the unit text (`start_date_proof_texts`, such as a
  source history). An evidence text inside the unit text adds nothing: the
  unit text is read already, and a fragment cut from it can print a date the
  text does not (`March 2026` cut from `15 March 2026`). An outside text is
  read alone, without a month with a year or a day-first date at its very
  start, which may have lost its day number (`excerpt_prints_date`). An atom
  that cites another unit, the stored parent of a slice, or no unit, is no
  support (`page_line` below is the one exception). Month names are read with
  their capital (capitalized or in capitals; May only as `May`, because "may" is a verb), and a day-first
  date reads with `of` and a four-digit year (`the 15th day of March, 2026`
  prints the 15th, not the first of March). A month with a year (`March 2026`,
  `03/2026`) prints the first of that month only directly after an explicit
  date label (`ISSUE DATE`, `Effective Date`, `Revision Date`, in any case,
  with or without a colon), or after a text that dates a start or an edition:
  one of `effective`, `revised`, `rev`, `updated`, `issued`, `dated`,
  `beginning`, `starting` or `commencing` (`effective March 2026`, `Rev.
  3/2026`), or `(for the) benefit month of`. The dating text must open its
  clause: directly in front of it stands the start of the text, a blank line, a
  character that is no letter, or a form of `be` or `become`. After any other
  text the month prints nothing (`the end of March 2026`, `mid-March 2026`,
  `the fifteenth day of March, 2026`, `through March 2026`, `in March 2026`,
  `no longer effective March 2026`, `from March 2026`, `as of March 2026`, `for
  the month of March 2026`, `(03/2026)`). A date derived from a printed one
  (the day after it, also the day after the end of a printed period, or the
  first day of a printed year or fiscal year) is not printed.
- `heading`: the unit's witnessed publisher heading states it in the
  effective-label shape (manual units, as in the next section).
- `metadata`: the unit's corpus row metadata states it in a date field
  (`EFFECTIVE_DATE_FIELDS`: `effective_date_printed`,
  `source_document_effective_date`, `latest_register_effective_date`,
  `regulation_effective_date`, `rule_effective_date`, `manual_effective_date`,
  `effective_date`, `effective_start`; `CURRENCY_DATE_FIELDS`:
  `manual_revision_date`, `compiled_through_date`, `nmac_current_through`; a
  strict `YYYY-MM-DD` value). Where the publisher prints a month without a day, the
  field holds the first day of the next month, and `<field>_month_only` the printed
  month (`YYYY-MM`); a marker of another month, or without its field, makes the date
  no basis. An `expression_date` alone is no basis, because it does not say what it is:
  the Arkansas SNAP manual has the day of its file name, 18 NYCRR the day of the
  download, a Missouri memo its own day although its rule starts a month later. It is
  one only when it differs from `source_as_of` and the row says that it states a start:
  `expression_date_kind` is `section-effective` or `document-effective`, or the row has
  no kind and the date is January 1 of its `tax_year`. The kind `section-revision` is
  read as a `manual_revision_date`, with the same conditions. Every other kind is no
  basis. No published row has a kind yet. An `expression_date` that is the day of a server
  date of the same row is no basis: `SERVER_DATE_FIELDS` (`source_last_modified`,
  `source_file_modified`, `original_last_modified`, `source_index_updated`) hold
  the day on which the publisher's server or index last changed the file. A named
  date field with the same date still is one (a `manual_revision_date` under its own
  condition, below). An `expression_date` that differs from `source_as_of` bars the
  snapshot as before, so such a unit has no corpus start unless its text, its
  heading or a named field gives one. The check reads the unit's own row and does
  not say that the page states no date: a page can print the date of a section in
  another row ("Effective Date: 12/15/2025"). It also does not see a server or
  edition date that no field of the row names, or that stands in a field outside this
  closed list (`updated`, `source_updated_at`, `page_last_updated`). The start rule of the
  prompt does not know these refusals yet, so it can still offer such a date; the issue
  names it.
  A `CURRENCY_DATE_FIELDS` date is no basis
  while an `EFFECTIVE_DATE_FIELDS` field states a date, readable or not, or
  a note in `EFFECTIVE_DATE_NOTE_FIELDS` prints one: the effective date
  dates the text (`start-without-basis` names this case).
- `page_line`: the last line of the unit's Arizona manual page states it (see
  "The last line of an Arizona manual page" below).
- `revision`: it is the row's `manual_revision_date`, a printed line proves that
  day, and no other field
  of the lists above, heading label or "effective" text states the same date. This is read
  first, also when the page prints the date, so the record tells a revision
  date from an effective date. The date can belong to a whole chapter or volume
  and be years later than the page's own label: the Kentucky SNAP manual has
  2026-07-01 on a page that prints "R. 6/15/26". So it counts only when the unit's
  own text prints the day, or when the row records the printed line of its section
  (`section_date_text`, with that day) and the row that prints it
  (`section_date_citation_path`; that row of the release must hold the line). The
  corpus says that the line belongs to the section; the check does not. Without
  this proof the day is no basis, also not through an equal `expression_date`; a
  start-date proof atom that prints it still counts. A field that holds another
  day than its line (a line that prints only a month) is refused until the check
  reads the kind of the date. The day must stand as it must for `printed`: not
  as a register issue or a manual number, and not only with words that deny a
  start (`before`, `until`, also `current through`).
  The date is no basis either, also not
  through an equal `expression_date`, while the unit text prints "effective"
  directly before a full date (`effective_date_phrases`): that date dates the
  rule that it stands with, and a rule outside that part then has no start. The
  prompt and the issue name the refused date. Limits, all on the strict side or
  in the label only: a start in other words that falls on the revision date
  ("applications taken on or after 10/25/2025") is also recorded as `revision`,
  and is refused beside an "effective" date; an end ("no longer effective June
  30, 2024") and a date in an example count as an effective date. A slice is
  read alone: an "effective" date in the parent's lead-in is not seen.
- `unchanged_since`: it is exactly the date since which the corpus proves the
  row's text unchanged
  ([`harness/text_unchanged_since.py`](../src/axiom_encode/harness/text_unchanged_since.py)).
  The corpus compared the publisher's version of the section on every date of
  eCFR's change list and wrote the first day of the unbroken period, with its
  evidence, as `text_unchanged_since` on the row. The proved date takes the
  place of the snapshot: it is a basis only when nothing else states a date
  (the conditions of `snapshot` below), and then the snapshot is barred. A
  proof that gives a unit no date, because of the text above it or because the
  unit is a slice or composed, changes nothing: the snapshot stands or falls
  as it does without the field. A field of any other form is no proof and bars
  the snapshot. No earlier and no later day has
  this basis. The value must be one object with exactly the known keys, a
  known comparison method and the exact eCFR addresses of the row's own
  section on that day, and its period must end on the row's `source_as_of`.
  Every row from the section down to the unit must be stored with its text, and
  the text above the unit must be proven and must print no date (a bare year
  counts, as it does in the unit text), because a
  dated lead-in ("Beginning October 1, 2026, the following apply:") dates the
  paragraphs under it. eCFR prints a section's footnotes behind its last
  paragraph. In one exact form ("[n] For guidance, see ... the DOJ Interim
  Guidance published", with the publication day and the `FR` citation) they
  bar only a unit that can cite one of them: when it, its heading or the text
  above it prints a number of a footnote anywhere but in a paragraph marker
  or inside a longer number, or prints the word "footnote" (eCFR prints the
  same reference as `[1]` and as a bare `1`). A bare number that is glued to
  another digit (`in 19961`) is not seen; no 273.4 paragraph has one. They must be the last text of
  the section, one per block, numbered from `[1]` without a gap, each number
  printed in the section. In any other form they count for every unit of the
  section. A slice of a stored row and a unit composed of several
  rows have no such date: the text above a slice is not separated from it, and
  a row that was removed shows in none of the others. The date is a fact about
  text ("in force at least since"), not an effective date, and it does not say
  that no statute overrides the text. The encoder prompt and the issue of a
  unit that has such a date name it; the general text of the two checks does
  not, because the model reads that text for every unit.
- `snapshot`: it is `source_as_of` or the evidence floor, and nothing states
  a date: the unit text prints none (`text_prints_any_date`: every form that
  a metadata string can print, from one shared pattern set, and also a bare
  year and a two-digit-year numeric date), no heading
  recorded on the unit's row dates the unit's text, witnessed or not (it
  states no start, `heading_effective_date`, and does not look dated,
  `heading_looks_dated`), the row metadata was read and states none (no
  stated field, no field that is not a readable date, no note in
  `STATED_DATE_NOTE_FIELDS` that prints a date, and no other string, at any
  depth, that holds an ISO date other than `source_as_of` or prints a date in
  any other form (`metadata_text_prints_date`: a calendar date, a month with
  a year (also joined by a dash or slash: `03-2026`, `March-2026`), a fiscal
  year, or a short date after a temporal label such as `Rev. 10-24`; a bare
  year is not a date there, so a section number or an identifier does not
  count, and a numeric date needs a four-digit year or is a slash date with
  a valid month and day (`3/1/26`), so a memo number such as `PM 06-24-07`
  does not count); only the capture
  fields in
  `MECHANICAL_DATE_FIELDS`, a value that is exactly the ISO `source_as_of`,
  on a US Code row the top-level `created_date`, the day the page was last saved
  (`sitemap_lastmod`), a capture note and the row's own section number are exempt), and the `expression_date` equals
  `source_as_of`. For a statute or regulation, the headings and own text of the
  stored rows above the unit print no start word ("beginning", "begins",
  "commencing", "commences", "starting", "starts", "effective", "operative",
  "takes effect", "into
  force", "from", "after", "as of") with a full date, or a month with its year,
  after `source_as_of`: "Beginning October 1, 2026, the following apply:" starts the
  paragraphs under it too. Text that cannot be separated from its paragraphs, as
  for a slice, is read whole, and rows that cannot be read bar the snapshot; a
  parent that has no stored row says nothing. An end reads as a start here ("does
  not apply after September 30, 2027"): it takes the capture day away, and it bars
  a carried start before it. An earlier or a
  yearly date above takes nothing away. A manual block has no stored row above
  it, so the opening text of its page is not seen (#3015).

A title can take a `metadata`, `revision`, `unchanged_since` or `snapshot` date
away (`title_refusal`). It is the heading of the unit's own stored row, or of a
stored row that its path runs through, and it ends in one closed form: "for" or a
dash, a month with its year, and then nothing or "Payment Levels" ("... Payment
Programs for January 2018", "... for 01/09 Payment Levels"; the numeric month
needs "Payment Levels"). The unit is silent about its year, and the date of the
web page says nothing about the amounts. Such a date is refused:

1. when it is not in the 12 months from the title month;
2. when the release holds a section beside it with the same title without the
   section number and a later month that has begun on `source_as_of`. The first
   day of the title month itself is not refused.

The snapshot needs both of its dates to pass: a page captured in July for a title
month of August gets no snapshot start. A `carried` start must pass too.

A start that the unit text or its heading states is not judged, except the row's
revision date, which is `revision` also when the page prints it. "Effective on or
after September 1, 2008", "July 2026 edition: ..." and a period with two months
("October 1981 - March 1982") are not in the form. The issue names the refusal;
the start rule of the prompt does not, so it can still offer such a date. Limits: a table that stays in force for more than 12 months gets no
start from a later page date, also when the release holds no later table. A title
that names a calendar year ("Exhibit of values for CY 2006") is not in the form,
so its values can still get the page date. Statutes and regulations are not read.

`sitemap_lastmod`, a top-level key, is the day on which the publisher last saved
the page, from the site's sitemap. It is exempt where the date is `source_as_of` or earlier
and the row has no `archive_timestamp`. A later date bars. So does every copy from a web
archive: the page can have been saved again after the copy was made, on the same day too.

A capture note is a top-level `discovered_via` or `access_note` string: how the
corpus found or fetched the document. An ISO date directly after a lead that the
ingest writes (`gap list `, `needs-closure-`, `confirmed by agent `,
`docs/ingest-runs/`, the list `_CAPTURE_DATE`) is the date of that work. The note
still bars when it prints any other date or year, and on a row whose heading,
`title`, `source_url` or citation path prints a year other than the snapshot. The
row's own section number is a top-level value that equals the last segment of
the row's citation path on a statute or regulation row and is a hyphenated
number (`12-6-1110`); a last number from 1900 to 2099 can be a year and bars.

`created_date` is a capture field only when its value is one ISO date and the
row's `source_url` is an `http` or `https` URL whose network location, parsed
from the URL, is exactly `uscode.house.gov` (a valid port may follow; a user
part or a backslash does not count): the US Code ingest writes there the date
its USLM file was made. On any other row, with any other value, or with no
`source_url`, it stays a stated date, because another ingest writes an
enactment date under that name. Another field with the same value stays a
stated date too. The resolver reads `source_url` beside the
row identity; it is never part of the row identity or the source attestation.

The unit's row is the attested one. The attestation must name the request
(`requested_corpus_citation_path`) and the bound release; the row is read at
the attested resolved path. A sliced unit (a paragraph of a stored section)
therefore reads the row of its stored parent. A composed unit (a container
whose text is built from its child rows) also reads every attested component
row, found by its full row identity: what any of them states counts as the
unit's metadata, and when one of them cannot be read, the metadata is unread.
The dates of a component row count as the unit's own row dates do: a
component `expression_date` that differs from that row's `source_as_of` is a
stated date (`component_rows.expression_date`) and a basis only when its row says that
it states a start, and a component row whose
`source_as_of` differs from the unit's, or whose dates are not ISO dates,
states a date that is no basis (`component_rows.source_as_of`). Each bars
the snapshot.
The validator, the encoder prompt and the promotion manifest writer build the
evidence with the same function (`candidate_start_date_evidence`).

**The last line of an Arizona manual page** (owner decision 2026-12-24). The last
block of a page of the Arizona DES manual can print `last revised MM/DD/YYYY
effective MM/DD/YYYY`, with or without `;` before `effective`. That date is a
start for a rule of another block of the page (`corpus_page_line`,
`StartDateEvidence.page_line_refusal`, `_cites_page_line`) when all of these
hold:

- The unit is one whole block `us-az/manual/des/faa<number>/<page>/block-<N>`. No
  other State, manual or document class has this basis.
- The page is read from the bound release, as the unit's metadata is: the unit is
  the attested row, every block of the page stands in the unit's provisions file
  (same file and digest), and the blocks are numbered 1 to N without a gap, with
  N as the `block_count` of each row.
- `last revised` stands once on the page, and the last nonblank line of block N is
  exactly the line above, with two real dates.
- No other text of the page (each block, the unit too, and the headings of the
  blocks and of the page) prints a start word with a date: `effective`, `begin`,
  `start`, `commence`, `as of`, `on and after`, or `On or after` with a capital,
  before a full date, a month and day without a year, a year, a month name,
  a fiscal year or the COLA; `effective` also after the date. The reader stops at a
  semicolon, at a period before a capitalized word, and after 80 characters (40 when
  the date stands first). Such a text can state another start, so no block of
  the page gets a start from the line. A date without a start word (the year of an
  Act, a tax that is due each October) refuses nothing in the other blocks.
- The effective date is not after `source_as_of`. The rule uses no clock: a later
  date is a future start for the captured text.
- The date is not `0001-01-01`, `1974-01-01`, `1990-01-01` or `2024-01-01`.
- The unit's own text prints no date and no words that date a start (the wide
  reader `carry_date_spans`), and no heading on its row dates it. A date of the
  block goes first. The last block prints the line itself, so there the date is
  `printed`.
- An `effective_period` proof atom of the same rule cites block N and quotes the
  whole line. The quote is compared as proof validation compares it (equal up to
  whitespace). A text that stands in block N gives no start when an atom quotes it
  under the unit's own path. An invented or altered quote there can still name a
  `printed` start: this check does not compare an own-path quote with the unit
  text, and proof validation refuses that quote.

The line is also a barrier. While a page prints it, the snapshot, an
`unchanged_since` date, the `expression_date` (there the revision date) and a `manual_revision_date` of the row
are no basis, and a replacement carries no start. This is also so when the line gives no start: two lines, a
second start date, another form, a line in another place, a future date, or a page
that is not whole. Another form is any block that prints `revised`, `revision`,
`rev.` or `updated` with a date and `effective` (also `eff.`, `effect`) with a date, in any order. The
words without a date (`was last revised to be effective`) are no barrier. A page
with only `last revised <date>` stays as it was. In the pinned corpus 7 pages with
89 blocks print the line; 81 blocks get a start from it, the 7 last blocks print it
themselves, and one block names the year of an Act, so the line gives it no start.

Only the prompt of a unit on such a page changes: it names the date, the path of
block N and the exact quote. A unit with amendment documents gets the same
sentence, after the commencement date that those documents give; a start there
passes with the line or with the documents. For a unit that the line does not date,
the prompt and the issue say that the line is no basis, and why, without its date
(the last block prints the line itself, so there they quote it). `validate` of a landed module never reads the line. The shape
check of a promotion manifest reads no citation, so it admits `page_line` for any
module; only the candidate check above ties it to an Arizona page. The kind of
the date is always `unclear`: the line dates a version of the page and does not
show when a rule began.

Anything else has no basis: the `0001-01-01` scaffold, a date that equals a
start of a context, precedent or imported module (the match adds nothing),
and a start that is not a readable date. Every unproven case is no basis:
row metadata that cannot be read for the attested row bars the snapshot.

A snapshot date refused because something states a date is
`snapshot-start-with-stated-date`; every other refused start is
`start-without-basis`. Each issue names the bases the unit offers, with
their dates, and the reasons the snapshot is barred.

The encoder gets the same rule in its prompt for the same units, with the
bases computed by the same code. It prefers a printed date, then the
heading's date, then a stated metadata date, then the date of the page's last
line, then the floor. Of the stated
metadata dates it names the effective-date fields first and the revision or
current-through fields only when no effective-date field states a date; when
the fields of that group disagree, it names no single date (each stated date
is still a basis), and without a stated field it names the `expression_date`
when the row says that it states a start. For a unit with an `unchanged_since`
basis it names that date in the place of the floor. When no basis gives a
start, the prompt asks for an unresolved-context blocker. The earlier prompt line
"Prefer the earliest scaffold date ... copied precedent" is gone: a copied
date is never offered as a start, in any document class.

The basis is also a signed record. A reviewed-candidate promotion manifest can
carry `start_basis`, one entry per stated start (`rule`, `field`,
`effective_from`, `basis`, `kind`), computed by
[`start_basis_manifest.py`](../src/axiom_encode/start_basis_manifest.py) from
the validator's evidence. The module bytes do not carry it. The verifier
admits the field and checks its shape (`manifest:start-basis/shape`: a real
calendar date, a start field of the form `versions[N].effective_from`,
`versions[N].from` or a rule-level `effective_from`/`from`, a `kind` that the
basis can have, and no `(rule, field)` pair twice); the writer is off until the
RuleSpec repositories pin an encoder whose verifier admits it. The verifier
still admits a record without any `kind`, from before the field existed (#2782).

The basis says where the date stands. The `kind` says what the date is
(`start_kind`). It decides nothing: the same starts pass and fail without it.

- `effective`: a stated effective date. `Effective`, `Effective Date` or `eff.`
  stands directly in front of the printed date, or the witnessed heading states
  it, or the metadata field `effective_date` or `effective_start` does on a row
  that is one instrument: a `policy`, `guidance` or `rulemaking` row, such as a
  memorandum, a notice or a plan amendment. On a manual row the label
  `Effective Date` doesn't count, because it is mostly the stamp of the current
  page version (Montana, Connecticut, Georgia, Louisiana). `Effective October 1,
  2025` counts there too. A row with the `document_subtype` `state_plan` or
  `qc_technical_documentation` isn't an instrument: there the field holds the
  first day of the plan year or of the data year.
- `version`: the date of this version of the text, which does not show when the
  rule began. `Issue Date`, `Revision Date`, `Last revised` or `Last updated`
  stands directly in front of it, a field in `CURRENCY_DATE_FIELDS` states it
  (also a current-through date), or the basis is `revision` or
  `unchanged_since`.
- `snapshot`: the basis is `snapshot`.
- `unclear`: nothing above shows the kind. This is the kind of an
  `expression_date` alone, because the corpus writes printed effective dates,
  revision and publication dates and even file dates there. It is a basis only
  when the row says that it states a start; the kind stays `unclear` then too.

Every other metadata field with an effective date gives `unclear`, because it
dates a page version or a whole book, and the corpus copies it to each row of the
document. `effective_date_printed` is the start of the current version of a POMS
section, `rule_effective_date` that of a whole Colorado rule,
`regulation_effective_date` that of a whole Rhode Island part;
`source_document_effective_date` and `manual_effective_date` date an edition of a
manual, and `latest_register_effective_date` the latest change anywhere in
Delaware's chapter 9000. `effective_date` and `effective_start` give `unclear` on
a statute, regulation or manual row, where they date the current text of a
section or of a whole chapter (Nebraska, Utah).

A label counts only when it opens its clause. It does not count:

- in a sentence: `the change is effective July 1, 2024` can be an example;
- behind another label without a date (`Issue Date: Effective Date: 8/1/2020
  9/1/2020`), or behind any other word with a colon (`Published: Effective:`),
  except `Note:` and `as follows:`, which open a rule;
- behind `supersedes` or `superseded` in the same sentence, because the date can be
  that of the older document (`Supersedes Chapter 7 of the SNAP Manual, Effective
  7/13/2017`);
- behind a negation (`not (yet) effective`) or an end, also over a full stop
  (`repealed, effective`, `Repealed. Effective`), and behind a repeal also with
  its law in between (`Repealed. 1991, No. 186, s. 8(b), eff. May 7, 1992`);
- for `effective`, behind the number or date of a revision, version, release or
  transmittal, because the label then dates the page version: `Revision 25-4;
  Effective Oct. 1, 2025` (the Texas handbooks), `Release Date: 04/04/2022
  Effective Date: 04/04/2022` (the Wisconsin handbooks);
- for `effective`, in front of a period that is still open, which dates the
  current version: `Effective Dates: 08/08/2023 - Present` (the header of a POMS
  section);
- where the text in front is cut off, at the start of an outside proof text or of
  the 64 characters that are read, unless a word stands in front of the label: the
  cut may have removed `no longer`.

A date with both labels is `effective`, except on a manual row, where `Effective
Date` doesn't count. The label does not show that the date
belongs to this rule: a labelled date of another document that the page names
counts too.

Known limits of the kind. The check reads the few words in front of the label
from lists (`_LABEL_NOT_OF_DATE`, `_REVISION_STAMP`), so these still give
`effective`:

- a page header or section stamp that is labelled `Effective Date` and names no
  revision (`EFFECTIVE DATE: 10/01/2024 PAGE 3`), on a row that isn't a manual row:
  the date can be that of the page version;
- a proof text that is cut inside a word or behind the end that matters (`ed,
  effective October 1, 2024` out of `Repealed`, or `by Laws 2024, c. 5, eff. October
  1, 2024` behind `Repealed`): any letter in front of the label counts as a word;
- a stamp in other words, without a number, or behind the date (`TN 74,
  effective`, `Change 5, effective`, `Revision A, effective`, `Effective
  10/1/2024 (Rev. 24-4)`);
- an older version, a draft or another word that the lists don't name (`Previous
  rate, effective October 1, 2024`, `Draft, effective October 1, 2024`);
- an end that the list doesn't name (`No longer in force, effective October 1,
  2024`), or that stands farther from the label (`Ended for all households,
  effective October 1, 2024`; a repeal more than 64 characters before the date);
- dates in front of their labels (`11/1/2024 Effective Date 10/1/2024 Issue
  Date`): each date gets the label of the date before it.

The other way round, a true effective date can read `unclear`, for example behind
a colon (`Income limits: Effective October 1, 2024`), behind `Effective Date` on a
manual row that states the policy's own date (`Effective Date: 10/01/2016 Revised:
10/06/2025` in Georgia's child care manual), behind a sentence that
closes with an end, or in the metadata of a session law, which is a statute row.

Migration and re-sign do not reach this rule. The retired-source-metadata
migration measures each module with `static_ci_findings`, and the waiver audit
and the cascade fingerprint run `validate`; none of them supplies a source
attestation or turns on the complete-source analysis that holds the check. An
existing module of main with a start that has no basis is re-signed as on
base.

The two reviewed lanes that change a module of main differ (owner decision
2026-12-21). `apply-reviewed-repair` is not a new encode: it passes the
verified bytes of the signed predecessor module to the target's validation
(`repair_predecessor_rulespec`), and a start that is byte-equal to the
predecessor's start of the same rule and the same version is carried
(`carried_start_sites`): the same rule index and label, the same field
(`versions[N].effective_from`, `versions[N].from` or the rule-level field),
the same date for the engine, and the same scalar text, style and tag in the
YAML. Every changed, added or moved start is a new candidate's start and gets
the full rule; a repair with no signed predecessor, or one that cannot be
read, carries nothing, and so does a file (candidate or predecessor) where
two rules share a label (a repeated name, or a name such as `rules[2]` that
is also the label of an unnamed rule). A reviewed-replacement promotion is a
new encode: its validation gets no repair predecessor, and every start needs a
basis.

One start of a replacement may have the basis `carried` (owner decision
2026-12-24): the start of the replaced module, kept because the source states
no start (`replacement_carry_refusal`). All of these hold:

- The lane is the reviewed-replacement promotion, and the start has none of
  the other bases. A new module has no replaced module and carries nothing
  (except in the encode of one paragraph of a split, below, which signs nothing).
- Both modules write the date once, for the one rule with the same name, at
  the same version and the same start key. A changed name, a moved date, a
  rule without a name and a file with a repeated name carry nothing.
- The new module writes every start that the replaced module has for this rule,
  and leaves the end date (`effective_to`) of each version as it is, absent
  or not: when a later version ends, an open earlier one applies again. A rule with
  versions from 2008 and 2015 that becomes one version from 2008 would give
  today's content to the years before 2015. An old start that is no readable
  date counts too. The cost: a wrong old start or two equal old versions cannot
  be corrected while the other starts of that rule are carried. The check
  compares dates, not content: a replacement that writes today's formula at
  every old start passes, and the reviewer must read each version.
- The date is a real date, never the `0001-01-01` scaffold.
- The date is not `1974-01-01`, `1990-01-01` or `2024-01-01`. Earlier encodes wrote these
  dates by default (894 rule versions of 26 USC on main start on `1990-01-01`), so no module carries them, with or without a reading
  record. The cost: a module whose real start is one of these dates needs
  another basis (a printed date, the heading or the metadata).
  `manifest:start-basis/shape` refuses the label `carried` on these dates and the scaffold
  too.
- `2008-10-01` needs a statement. Earlier encodes also wrote it by default (129
  rule versions in 41 of the 44 modules of 7 USC on main), but some rules did
  start on it. A replacement carries it only when a
  [reviewed record](reviewed-readings.md#reviewed-date-readings) states that this
  rule was in force on that date (`in_force`). 7 USC 2017(a) and 2012(j) need no
  statement (owner decision 2026-12-24). The record must also cover every date
  that the text prints. The same holds with amendment documents.
- The date is not a capture date of the release (`source_as_of`, or the first of
  the month after it), with or without a reading record: only the `snapshot`
  basis supports it. The check does not know the capture date of an older
  release. Three statute modules on main with such a date were found so far and
  are in `doubtful_starts.json`. A start on the first of January can be a tax
  year or a capture date, and the module does not say which.
- The unit is not a manual unit. A later `validate
  --require-complete-source-unit` has no attestation and no replaced module, and
  it refuses a start without support in a manual unit that prints no date
  (`effective-date/start-unsupported`). It leaves statutes, regulations and
  policies alone. (The shared `validate` workflow of the RuleSpec repositories
  does not set that flag.)
- The replaced module is not in
  [`doubtful_starts.json`](../src/axiom_encode/data/doubtful_starts.json). The
  file lists landed modules that reviews found to have a start without support,
  such as the Arizona pages that start on the date of the page capture. It is
  not complete: a module that is not in it was not shown to have a good start.
- The source is silent on dates: the snapshot has no barrier, the unit has no
  amendment or commencement documents, and no `effective_period` proof text of
  the rule prints a date, in the new or in the replaced module, whatever unit
  the text cites. The day on which the publisher last saved the page
  (`sitemap_lastmod`) bars the carry only where it bars the snapshot.
- The text above the unit was read, and it prints no start word with a date after
  the carried start, also when the unit itself prints a date. The reader is the
  one of the `snapshot` basis: headings and own texts of the stored rows above. A
  month with its year counts from its first day here. No record lifts this.
  Limits: a parent that has no stored row says nothing; a year without a month
  ("fiscal year 2021") and a date more than 30 characters after the start word
  are not seen; "after October 2020" counts as a start in October, and "after
  September 30, 2020" as one on that day; an end ("does not apply after September 30, 2027", "begin on or
  before December 31, 2020") reads as a start and refuses the carry; so does a
  dated sibling paragraph where the text above cannot be separated from it.

For the unit text and the proof texts, a wider reader decides here
(`carry_date_spans`). It also sees year ranges (`1994-95`, `2008/2009`), dates
without separators (`20081001`), `10.1.08`, `MAY 1`, days in words (`October
first`, `the first day of October`), `date of enactment`, and `takes effect`,
`shall apply`, `effective` or `beginning` next to a time (`effective on the first
day of the month`). The snapshot basis of a new module does not use it. On a
sample of 1,899 corpus units, 14 of the 1,245 silent units (1.1 percent) are no
longer silent for a carried start; on a wider sample of 21,728 units, 148 of
8,211 (1.8 percent).

A date that the unit text prints is lifted as a barrier in one case only: a
[reviewed date reading](reviewed-readings.md#reviewed-date-readings) of this
rule and this exact text gives, for every printed date, the reason why it is no
start of the rule. No record lifts a date in the heading, the corpus metadata,
an amendment document or a proof text.

In a unit with amendment or commencement documents a start without a basis needs
the support of a bound document, as above, and its manifest has no label. No start
is carried there: neither the replaced module nor a statement replaces the
document. A replacement of such a unit is also refused a start without a basis of
its own that is `0001-01-01`, `1974-01-01`, `1990-01-01` or `2024-01-01`, that is
`2008-10-01` without the statement above, or that a listed module already had. A
real commencement on one of these dates that only the document prints is refused
too. Nothing compares the old and the new periods of such a unit.

The signed manifest labels the start `carried`, and `manifest:start-basis/shape`
admits that basis only in a manifest with a reviewed-replacement receipt. The
run log names each carried start and says when the formula at that start
changed. While the writer of `start_basis` is off,
the lane gives validation no replaced module, so no start is carried.
`carried` says where the date is from; it does not say that the source supports
it. So the kind of a carried start is always `unclear`.

A local replacement trial (`encode --replace-rulespec-path --replacement-trial`)
gives the module that it replaces to its own prompt and validation, with the
writer on or off: it signs nothing, and the promotion checks each start again.
The prompt then lists the starts that may be carried (`offered_carried_starts`:
rule name, field, date and any end date; all starts of a rule, or none when one
is refused), and asks for the carried start only where no printed or heading
date states one. With amendment documents the trial, like the promotion,
refuses the default dates, `2008-10-01` without a reviewed statement, and the
old starts of a listed module. An `--apply` encode, a move to another path and
every new module get neither the text nor the module, except the encode of one
paragraph of a split, below. The offer reads the whole
evidence of the validation, also the title months that the rest of the prompt
leaves out. A unit with an `unchanged_since` basis is offered nothing: that proof
is a metadata date.

An encode of one paragraph of a split (`encode --split-section-file`) gives the
landed section as the replaced module in the same way. Only the names that the
section places in that paragraph may then carry a start.

Known limits of the rule:

- A date in the surrounding text (`surrounding-context.txt`: the parent's own
  text or the other blocks of a manual page) is no basis, except the last line
  of an Arizona manual page (`page_line` above). It is a barrier only as
  a later start above the unit, for the snapshot and for a carried start. Any other
  page that states "effective 09/02/2025" in another block gives its date-silent
  blocks no start from that date: they start at the snapshot or at a metadata
  date, which can be later than the true start. The prompt says the same.
- The reader of a second start date on an Arizona manual page knows the start words
  above only. A date without one of them in another block is not seen as a second
  start: "Implementation date: 05/01/2026", "10/01/2025 - 09/30/2026", "This rule
  applies 05/01/2026", "Applications filed on or after 05/01/2026", "from 5/1",
  "until 9/30". In the unit's own text each full date refuses the line.
- The month in a title above the unit ("... for October 2026") does not refuse the
  date of an Arizona page line, as it refuses other corpus dates. No Arizona page of
  the release of 2026-12-26 has such a title.
- A revision date in one block and an effective date in another block are not seen
  as another form of the line, so they do not bar the snapshot.
- `created_date` is a capture field only on US Code rows (an http(s) URL on
  the host `uscode.house.gov`). On every other row it stays a stated date, because the
  P.L. 119-21 ingest writes the enactment date of the law under that name; a
  date-silent unit on such a row has no snapshot basis.
- The unit text and the metadata strings use different date readers. The unit
  text bars the snapshot when it prints any date or a bare year
  (`text_prints_any_date`), so a date-silent paragraph that names a year
  ("taxable years beginning after 2025") loses the snapshot. In the metadata
  strings a bare year is no date (`metadata_text_prints_date`), so a section
  number or an identifier does not bar the snapshot; in a metadata note every
  year counts.
- The year of an Act's name (`the Railroad Retirement Act of 1974`) or of a
  public law citation is a stated year: it bars the snapshot of the unit text.
  In one text the Act only names a program, in another its enactment is the
  start ("effective on the date of enactment of the ... Act of 2008", 7 U.S.C.
  2016(f)(3)). Three forms show that the Act only names a law, and there its year
  is no date (`_ACT_NAME_YEAR`): programs, payments, benefits, allowances,
  assistance or requirements `under` the named Act or a section or title of it;
  `defined in` or `described in` a section of it; and `in accordance with` a
  section of it. The year must be 2019 or earlier, because a rule of this decade
  often starts with the Act that it names. A listed word anywhere in the unit
  that can date something (`effective`, `enacted`, `amended`, `after`, `now`; the
  list `_CAN_DATE_WORDS` holds stems and only narrows) keeps every Act year a
  stated year. A date-silent unit with another form of an Act year has no basis
  from the snapshot; two stored pages are such dead ends
  (`us-in/manual/dfr/snap-tanf-program-policy-manual/page-240` and `page-271`).
  Limit: a dating phrase with no listed word beside an accepted form is not seen
  (`approved`, `implemented`).
- In a manual, the words directly in front of a printed date can deny a start on it
  (`_words_deny_start`, #2941). Code has to read every place that prints the date.
  Either one of them is an end: "before", "prior to", "until", "through", "by", "no
  later than", "1/1/2024 to", or a negated beginning ("no longer effective", "does not
  begin"). "Shall not begin prior to August 1, 2016" is no end, and neither is a day
  with "effective date" right behind it: both name the first day. So "prior to July 1,
  2004 ... on or after July 1, 2004" gives no start: the page holds two rules, and
  code cannot tell which one the start belongs to. Or the places tell of one person:
  "entered on 5/16/80 ... beginning 5/16/80", both inside a sentence. One place in any
  other form keeps the date here, such as "effective", "Beginning January 1, 2011, we" or
  the first day of a period. A
  single line break is a wrap, and a blank line ends the sentence.
  Limits: a date that no word denies counts whatever it is for ("Paid July 1, 2024", a
  birth date, "after December 31, 1996", "not eligible until January 3, 2000"). A
  right start is refused where the page prints it only as the border between two
  rules, or only as the end of the old one. It then needs another basis. Every other
  document class is read without this rule.
- In every document class a date is no printed start when each place that prints it
  makes it the last day of something (`_prints_last_days_only`): "through September
  30, 2009", or an end verb with the last day of a month ("shall expire not later than
  December 31, 2028", "beginning January 1, 2024 and ending December 31, 2025"). The
  rule behind it starts on the next day. Not read, because the day can be the first
  day of the next rule: "before January 1, 2026" and "expires July 1, 2025"; because it
  begins something: "tax years that end December 31, 1995 and thereafter" and "each
  July 1 through July 1, 2027". Limits, where the date still counts: a deadline ("shall,
  not later than September 30, 2006, establish"), words between the verb and the date
  ("expires at midnight on"), "until", "to", a dash, "expired", "ended" and "through
  the close of" in front of the day, "from ... and ending", a day that a sentence in
  the 240 characters in front of it names as a day of each year, and a proof quote that
  prints the same day a second time where the quote is cut.
- In every document class a date is no printed start when each place that prints it is a
  last day (above), or one where nothing says what the date is
  (`_says_nothing_of_the_date`):
  - **The number of a notice stands directly in front of it**, wherever it is in the
    text (`_NOTICE_NUMBER`): the memos of the Missouri manual ("IM-65 July 12, 2023"),
    the bulletins in the page heads of the Michigan manuals ("BPB 2026-002 1-1-2026"),
    the change notices of North Carolina ("Change #02-2024 October 01, 2024") and the
    page heads of the Arkansas manuals ("SNAP MANUAL 07/01/02"). In the first three
    forms the day can also stand on the next line, when nothing else stands on that
    line.
  - **It stands behind a bare title** (`_is_title_line`): the line holds only titles or
    numbers of documents, each with a date behind it ("2271 Definition of a Resource
    07/01/97", "Executive Order 14389 of February 20, 2026").

  The day can be the day of a memo: IM-143 has December 5, 2022, and its rule starts on
  January 1, 2023. In North Carolina it is the day of the last revision of the section,
  which is too late for its older rules. A start on such a day needs a corpus field that
  says what the day is; a revision date of the corpus is proved by such a line. A word
  for the date keeps it ("Effective", "Revised", "Reissued", "R.", "In Effect",
  "Issue"): on the line of the title or in a column head directly above it, or directly
  in front of the number of the notice, in its sentence. So a sentence that has the word
  farther away loses the day: "Effective under IM-65, July 12, 2023", "As stated in the
  SNAP Manual, October 1, 2025 is the first day". Also kept: a period ("October 1, 2025,
  through September 30, 2026"), a date alone in its line (but not directly below such a
  number) or table cell, or in front of its title, an item of a list ("(1) July 1,
  2029"), and a single word ("Washington, July 23, 2026"). A table title with a date
  behind it ("Payment Standards October 1, 2025", "Section 5 January 1, 2024") is read
  as a bare title, so its start needs another basis. Not seen: a bare title in front of
  running text, one of more than 24 words or on a line of more than 160 characters, a
  line with a full stop at its end, a stamp whose day is broken in two by other text (it
  prints no date), and a two-digit year in a number without "#" or "No." ("Change 02-24
  October 1, 2024").
- A manual number has the shape of a date (`WAG 06-20-00`, `PM 03-02-00`). It
  is read as a number, so it bars no snapshot and supports no start, only where
  the unit's row names the prefix (`text_number_forms.py`, #2781): a metadata key
  `<name>_toc_url` with a value links the contents of a manual, and the prefix is
  the initials of that name (`workers_action_guide_toc_url` gives `WAG`). The
  prefix must stand directly in front of the number. Limits: the second number
  of a list (`PM 03-02-00, 03-11-00`), `WAG: 03-01-09` and a prefix behind an
  hour (`3:00 PM 06-20-00`) stay dates, and `validate` of an existing module, which reads no row,
  reads every such number as before.
- A range of years is a stated date and bars the snapshot (#2790): two full
  years, the later one last (`2006-2008`), or a year and the last two digits of
  the next one (`2026-27`, `2024/25`). It supports no start. `2025-39` and
  `2010-02` are no range, and neither is a range directly behind `U.S.C.` or
  `sections`. Any other number of this shape is read
  as years and closes the snapshot: an act, memo, ruling or form number
  (`P.A. 2025-26`), an ID range, or an income bracket (`1901-1903`).
- A year behind a hyphen (`As added by P.L.260-2013`, the Indiana form) is not
  read, so a statute with no other date is date-silent and gets the snapshot.
- The unit text also reads these as dates, so they bar the snapshot: an
  Indiana public law number with a law number from 1 to 12
  (`P.L.9-2024`), a dotted section number that is a valid date
  (`2020.10.05 TIME STANDARDS`), a range of section or list numbers after
  "through" (`2-15 through 2-70`, `3.6.17 through 3.6.20`), a list number
  after "calendar year" (`calendar year 11.`), and a fraction, an hour range
  or an age range at a line end or after a temporal word (`1/12`, `6-12`).
- A day of a month without a year (`(October 1)`, `1 October`, `the 15th day of
  April of each year`) bars the snapshot, also when it only names a yearly
  deadline. A list number before a month name reads the same (`Example 3 Jan`).
- The capitals `MAY 1, 2026` print no date: `MAY` can be the verb.
- The snapshot basis has two values, `source_as_of` and the evidence floor.
  When a metadata field restates `source_as_of` exactly, both values stay a
  basis, as for any unit that states nothing.
- The repair carry trusts the rule's index and label. A repair that writes
  new content under the same name at the same index keeps the carried start,
  and so does a new unnamed rule at the index of an unnamed predecessor rule
  (owner decision: the same rule is the same index and label).
- The date readers do not see every date. For the snapshot basis, `1994-95` and
  `2008/2009` count as silent. For a carried start, these do: a year in words
  (`nineteen hundred ninety-six`), a month alone (`each October`), `(10/08)`
  inside a sentence, `'08` alone, and the words `effective date` when nothing
  says that it is the date of this law.
- A basis names the place of a date, not its kind. `printed` and `metadata` say
  where the date was found; they do not say that it is an effective date. A
  version date (the issue or revision date of this version of the section) gets
  the same basis as a stated effective date. The `kind` in the signed record
  tells them apart where a label or a metadata field shows it
  ([#2782](https://github.com/TheAxiomFoundation/axiom-encode/issues/2782)). The
  issue stamps of the Minnesota Combined Manual are `printed` and `version`. The
  dates of `us-az/manual/des/faa3/arizona-residency/block-3` and
  `us-md/manual/dhs/snap/210-income/block-3` have no basis now: they stand only in
  the `expression_date`, and only the row's notes name them revision dates.
- The issue date on a Minnesota Combined Manual page (`ISSUE DATE 08/2020`) is
  the date of that version of the section (its `kind` is `version`); the rule
  itself can be older. A reader of 20 sampled pages found no page that states
  another start for its rules (19 of 20; one is a fragment and unclear), and no
  page (0 of 20) that shows that its rules began on the issue date. 2,781 corpus
  rows carry the stamp.
- A printed date is accepted without a check of its role. The EncodeBench
  window has two known wrong passes: the date of an example person
  (`us/manual/ssa/poms/si/00502.108/block-2`), and the end date of a rule used
  as its start (`us/manual/ssa/poms/si/01130.680/block-3`). The class is
  larger. In the corpus, at least 15 months after `beginning` date an example
  person, and 5 of the 11 after `starting` stand in sample letters. A date with
  a day counts after any text (`no longer effective March 1, 2026`).
- The month rule sees one word in front of the dating word, not the sentence.
  `no longer effective March 2026` prints nothing only in that exact form.
  These still print: `will no longer be effective March 2026`, `shall not be
  effective`, `shall cease to be effective`, `repealed, effective`, `[Rescinded]
  Effective`, `The benefit ends, effective`, and `non–effective` with an en
  dash. A date label has no condition on the text in front, so these print too:
  `no longer the effective date March 2026`, `Expired issue date 03/2026`,
  `Proposed effective date: March 2026`, `Non-effective date March 2026`, and
  the date of the first column under a table header `Expiration Date Effective
  Date`. In the published corpus none of the 1,045 months after a dating word
  and none of the 2,885 after a label is negated or ended.
- A day-first date without `of` also reads a number that belongs to the text in
  front: `Volume 1 March 2009` prints 1 March 2009, and `Page 1 JULY 2020`
  prints 1 July 2020. In the corpus, about 40 of the 43 such dates (33 rows)
  take a page, volume, version or section number as the day. A two-digit year
  counts, except in front of a four-digit year (`Payment 2 June 15, 2026`
  prints the 15th only). So table text such as `1st April 15 2nd June 15`
  prints 1 April 2015 (29 dates), and the Nevada manual, which stamps some
  pages with the year first (`13 Nov 01` is 1 November 2013), prints 13
  November 2001 (288 of its 722 stamps, or up to 297 with the 9 unclear stamps
  `10 Nov 06`). With `of`, a number in front reads the same
  (`Section 16 of October 2029`); no corpus row has that.
- The month rule also refuses right dates. Compared with the reader without it,
  5,113 month dates on 3,369 corpus rows no longer print a first of the month
  (a date that a row prints more than once counts once). 1,319 of these rows
  have an Oregon edition stamp (`(07/2026)`) and state the same date in their
  metadata, which is a basis only while the row says what it is. A blind reader classed a random 40 of the 5,057
  dates that an earlier form of the rule refused: 4 are the start of a rule, 11
  are a version date, and 25 are no start. So about 1 in 10 of the lost dates is
  a real start, and none of the 4 is the row's `expression_date`. 8 of the 11
  version dates are, and keep a `metadata` basis; the other 3 are Massachusetts
  page footers.
- By the text in front, the lost dates stand after (rows; one row can count
  twice) a parenthesis 1,431, `in` 687, `for` 218, `through` 192, `after` 125,
  `prior to` 112, `from` 109, `since` 59 and `on or after` 2, and after a dating
  word that does not open its clause (`amounts effective January 2026`):
  `beginning` 79, `effective` 66, `revised` 48, `starting` 18, `issued` 10,
  `dated` 6, `updated` 2. `as of` (67) and `for the month of` (18) are no
  dating text, because most of their dates are no start. About 10 of the 55
  dates lost with these forms are one, such as `As of June 2023`
  (`us-ny/policy/otda/tanf-state-plan-2024-2026/page-12`) and `$70.00 as of
  July 2023` (`us-wa/regulation/388/388-478/388-478-0055`).
- `benefit month of` must open its clause too. That refuses one example month in
  the corpus (`Earned income is added for the benefit month of April 2009`,
  `us-ks/manual/dcf/keesm/keesm9371/block-1`). It also refuses right starts:
  `Effective for the benefit month of March 2026`, `Effective with the benefit
  month of` and `Beginning with the benefit month of` print nothing. No corpus
  row has these forms with a date.
- 254 units have no basis at all because of the month rule (49 of the 3,369
  rows did not resolve and are not counted). 58 are rows of 42 U.S.C. 61 are
  Massachusetts pages (106 CMR): 60 have only the footer stamp `3/2018`, and one
  has `3/2018` and `11/2018`. The fix for them is in the corpus, which should
  store the stamp as `manual_revision_date`
  ([axiom-corpus#1106](https://github.com/TheAxiomFoundation/axiom-corpus/issues/1106)).
  Some of the units are current tables with a start:
  `us-il/manual/dhs/csmm/134674/block-6` (an allowance table with an `Effective
  Date` column) and
  `us-fl/manual/dcf/ess-program-policy-manual/appendix-a-10-federal-benefit-rates/page-1`.
- At least seven landed modules have a start that only a month form in the unit
  text states and that the month rule no longer prints:
  `us/statutes/42/415/b.yaml` (1979-01-01),
  `us/policies/ssa/cola/2026.yaml` (2026-01-01),
  `us/policies/ssa/poms/si/02005.001/block-28.yaml` (five example months),
  `us-il/policies/dhs/csmm/25-06-01.yaml` (1983-08-01 and 2002-01-01, from
  `us-il/manual/dhs/csmm/19812`), and the modules of
  `us-de/regulation/title-16/4000-financial-responsibility/4007.2`
  (2002-10-01), `us-fl/manual/dcf/ess-program-policy-manual/`
  `appendix-a-12-state-funded-programs-eligibility-standards/page-1`
  (2025-01-01) and `us-wa/regulation/388/388-478/388-478-0055` (2023-07-01).
  The number is a minimum, because about 14,700 citations of landed modules did
  not resolve in the count. `validate` does not change for these modules; a new
  encode loses the printed basis.
- The generator prompt does not state the month rule, so a model can offer a
  start that the check refuses.
- An Illinois manual memo number in the unit text (`WAG 06-20-00`, `PM
  03-02-00`) reads as a date, in both directions: it bars the snapshot (on
  2,909 of 7,700 Illinois manual rows it is the only date form;
  `us-il/manual/dhs/csmm/33527/block-1` and `61206/block-1` are stored dead
  ends), and it can support a wrong start (`2000-06-20` from `WAG 06-20-00`).
  Tracked in
  [#2781](https://github.com/TheAxiomFoundation/axiom-encode/issues/2781).
- A range of years joined by a hyphen or a slash (`2026-27`, `2006-2008`,
  `2024/2025`) is no date for the unit text reader unless a label such as `FY`
  stands in front, so it does not bar the snapshot. In 59 corpus rows it is the
  only date form. Tracked in
  [#2790](https://github.com/TheAxiomFoundation/axiom-encode/issues/2790).

Three forms of a year in the unit text are not read, because the whole citation
proves a section number. The first (`_SECTION_NUMBER_YEAR`) is a single section
number, which is `section`, the number, then a letter label without a
space in front (`section 2015(d)`, `section 2020(aa)`), `of this title`, or
`of the <Name> Act`, with no blank line between the parts. The second
(`_SECTION_LIST`) is a list that `of this title` or `of the ... Act` closes
(`sections 2015, 2025(e)(1), and section 2012(m)(4) of this title`): a number
with a letter label or its own word `section` is a section, and a bare one only
after `sections` when every number has four digits and the one `and` or `or`
stands before the last number (a list of more than 21 numbers is not read); before `the Act` without a name one member needs
a letter label. The third (`_US_CODE_NUMBER_YEAR`) is a U.S. Code number before
a letter label or `et seq.` (`7 U.S.C. 2014(d)`). `section
2015` alone, `section 2015 (as amended)`, `section 2024(FY)`, `this section
2015(d)`, `sections 2015 and 2016` without a close, `section 5, 2026 and
section 6 of this title`, `sections 1601 and 1602, 2024, and section 1603 of
this title`, `(26 U.S.C. 1986)` and `Form 2024` stay
years, and in a metadata note every year counts. A text that labels a yearly table in the same form (`SNAP section
2026(a) rates`) is read as a section number.

Run the tests of this rule with
`uv run --offline --python 3.13 --extra dev python -m pytest -q tests/test_start_date_basis.py`
(the worktree `.venv` has no pytest; `--extra dev` installs it from the
local cache).

## Start date of a date-silent unit

`complete-source-unit:effective-date/start-unsupported`
([`harness/start_date_evidence.py`](../src/axiom_encode/harness/start_date_evidence.py),
issue #2212) checks the start dates of a corpus `manual` unit that prints no
date, in a run without amendment context, when `validate` checks an existing
module (no resolver attestation). A new candidate is checked by the start-basis
rule of the previous section instead, and its prompt states that rule.

For new candidates, the start-basis rule answers four of the six design
choices that issue #2212 lists (floor or scaffold: the floor only when nothing
states a date, never the scaffold; imported starts: no support; manual-only
scope: every class; unreadable metadata: no snapshot). For existing modules,
this check keeps the earlier answers to all six:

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

When a rule reads imported values in a condition or as a plain result, the finding also
names them as a possible reason, since a test case can't set such a value directly. It doesn't work out
whether an import is the reason.

## Source labels inside a U.S. Code unit

The Code numbers the parts of a section in one order: (a), (1), (A), (i), (I),
(aa), (AA). So the form of a label says at which level it stands. For a unit
`us/statute/...`, a rule's `source:` is read as a whole
(`harness/us_code_source_labels.py`) when it begins with a full citation of the
unit or of a part of it, and then holds only:

- **labels with one possible place:** in `42 USC 18795a(c)(4), (A)(i)-(ii)` the
  part is (c)(4)(A), because (A) is a subparagraph. A label can stand at most one
  level below the last citation. `(p)(1)` after `170(p)` restates its parent.
- **the name of the level, `including` and `chapeau`:** `including paragraphs (1)
  and (2)`, `chapeau and (B)`. After `including`, a label stands below the
  provision before that word.
- **at the end, a remark in lower case:** `proviso`, `second sentence, security`. It
  holds no number, no label and no usual word for a part of the law, so
  `subsection b` and `and note` are no remarks. The words come from a short list, so
  `hipaa`, `cfr` or `appendix` still counts as a remark.

If every part lies in the unit, the scope check doesn't refuse the label. The
complete-source check counts the parts for a derived output, but not when a remark
follows, because the remark may narrow them. Everything else keeps the reading that
it had: another section or subsection, an exclusion (`except paragraph (2)`), a
label with two possible places (`152(b)(3)(B), (i)`), a word with a capital letter.

A label in the unit says nothing about the content of the rule.

## Printed columns by household size

On a page that holds only complete income tables by household size, the
whole-source check works out what each output gives for every printed size and for
two sizes above the last row. It uses the module's own formulas, as they stand on
the date from which the module's table has the printed amounts. An output whose
amounts are those of one printed column reads that column. There are three
`complete-source-unit:structure/branch-unencoded` findings:

- **Quotation:** the proof excerpts that a rule takes from this page, all its
  versions together, name other columns only. The rule is the output, or the table
  with the column's amounts. An excerpt that names several columns, such as the
  whole heading line, is no evidence against any of them. A wrong excerpt beside a
  right one of the same rule isn't found.
- **Names:** two outputs each say the column that the other one reads, such as a
  `net_income_limit` with the gross amounts and a `gross_income_limit` with the
  net amounts. One odd name alone is left alone, and so are the names of tables.
- **Further members:** for one or two members above the last row, the output gives
  more than the last printed amount, but not that amount plus the printed step for
  each of them. With $1,871 at size four and a step of $349, size six is $2,569.
  Only an output that no other formula of the module names is asked for this. What
  another rule goes on with may be a part of the calculation.

"Gross" may also mean a column of which only the percentage is printed. A dollar
amount is no percentage: `$2,130` doesn't name the 130% column.

The check says nothing about an output that it can't work out from the household
size and one table alone: one that needs another input or an import, or that
combines two tables. It doesn't look at a formula version that starts after the
table's. An output that stays at the last printed amount above the last row, or
gives nothing there, gets no finding about further members. The other two findings
still apply to it. The check doesn't read the companion cases, and it adds nothing
where the checks before it already refuse the module.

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

## Evidence that another clause needs

`complete-source-unit:tests/formula-branch-unwitnessed` wants evidence of its own for each
computation clause. What counts as one piece of evidence depends on the rule:

- A rule without `if` or `match` in any version gives one in each case that shows the
  computation, except when it gives a result that the check can establish as zero.
  An asserted zero alone does not establish that result. For example, if the check
  cannot resolve imported income, it may count a credit calculated from that income
  for 26 weeks and again for 13 weeks. Multiplying by zero weeks establishes zero
  even without the income.
- A rule with `if` or `match` in any version gives one for each different computation,
  however many cases reach it. That holds for its versions without `if` too. Two branches
  with the same computation give one together. A computation with a rate that changes over
  time can give one for each rate that the clause prints.
- If the first line of a clause prints a range that the check can read, such as "if the
  income is more than $1,000", each qualifying case counts once among clauses settled
  by cases. The same case can also show a computation for an ordinary clause in a rule
  with branches.

So a formula can fit a clause while all evidence that fits is assigned to other clauses.
The finding then says that instead of "no executed case reaches it". It names the rules,
how each kind of evidence counts, and the clauses that hold it, in the order of the law.
It names three of them at most and gives the number of the others. Each is cut to 80
characters, so long clauses can look alike. Which clause holds what follows the order of
the rules and cases in their files, and the text of the computation inside one rule with
branches. So the words are the same in each run.

If no case has this clause apply yet, the finding asks for one, with a result other than
zero if the text of the law permits that. A formula that fits isn't proof: the clause may be
meant for a branch that is missing, wrong or untested. One more case can show such an
error, but it needn't. A case that returns zero cannot normally supply this
evidence. Another case may satisfy the check without showing that the clause applies.

A list of items can be read as a clause of its own, such as "In the formula, … net income
is …, calculated using the formula in section ME 3". A right module whose only fitting
formula stands in one branch lacks evidence for it. Once a case tests every alternative
and limit of the list, the printed formula can stand in a rule without branches that
quotes the formula and the list, and the rule with the condition reads that rule. It
still needs a case of its own for each clause that it is evidence for.

## Formulas on a line of their own

Where the official page prints a formula as a picture and the corpus has a checked
transcription, the stored text gives it as a line: "Formula (ER25SE06.014, verified
official image): full month's benefits * (31 - date of application) / 30 = allotment"
(7 CFR 273.10(a)(1)(iii)(A)). The formula check
(`complete-source-unit:tests/formula-branch-unwitnessed`) reads such a line whole, from the
colon to the equals sign, and the words between two signs are one name. So the file's formula
needs each step of the line in its place, with the printed numbers. "Number of days in month",
printed twice, is one name at both places. The checks on rounding (`tests/rounding-unwitnessed`)
and on amounts below zero (`tests/negative-clamp-unwitnessed`) compare a formula with the clause
in the same way, but look for an explained letter in the clause only. A sentence on rounding
beside the line keeps its own demand (`tests/rounding-formula-absent`).

The formula stands in one rule without `min` or `max` inside or around it. It can be one
branch of an `if`, and an outer `floor` or `ceil` is no step. If the page says more about one
of the amounts, such as "the date of application for someone applying on the 31st of a month
is the 30th", a rule of its own holds that amount, and the formula reads it.

The page can print the general formula right above: "X = (a * b) / c". It asks for nothing
of its own if all of this holds:

- It stands directly above the line with words, in the same clause, and no other formula line
  does.
- Its letters, the result's included, are different single letters. The operands are joined
  only by multiplication and division, in the same order as in the line with words. There, a
  bracket such as "(31 - date of application)" is one operand if it only adds or subtracts.
- The text explains no letter in one of these ways: a line that begins with "where"; the
  letter with "is", "are", "means", "equals", "represents", "stands", "denotes" or "refers"
  behind it, or with "=", a colon or a dash, also inside a bracket; or a letter in quotes.

The clause is read like any other sentence if the line goes on behind the result, has one
letter as a name before the equals sign, a step in words ("half of the fee"), an "x" among
the words of a name, a percent sign, a comma in a number, a bracket without a sign before it
or a sign other than `+ - * / ( )`, or only one operation. The same goes for a clause with
two such lines in words, or with more arithmetic beside the line.

Whoever reviews the file checks by hand that each name holds the amount printed at its place,
that the rules behind these names add no step of their own, and that each sentence on an
amount beside the formula, such as the 31st that counts as the 30th, has its rule and a case
of its own with the right result, because the check asks for none of this.

## Counts of rows

A rule can count related rows, for example the days on which something holds:
`count_where(day_of_person, day_counted)`. The formula check
(`complete-source-unit:tests/formula-branch-unwitnessed`) can't count rows
itself. Without more help it refuses a formula that uses such a number, however
many test cases assert it.

If the engine commit is named, the check takes the number from the engine's
record of the same case. All of this must hold:

- The file has no imports, and every test case passes in the engine.
- The number is an `Integer` rule of its own, in every version exactly
  `count_where(<relation>, <rule>)`. The relation has two slots: first the entity of
  the row, then the entity that counts. The rule that picks the rows is a `Judgment`
  of the row's entity.
- The number is the number of the case's own rows for which the engine says that the
  row rule holds. A case of the same period has a row that isn't counted. Otherwise
  the number could be the count of all rows.
- The clause names its result, prints one product with signs, ends with a full stop
  and says nothing more: "The credit for a year is calculated using the formula:
  yearly amount × days ÷ 365." A factor in words can't be a divisor.
- The rule for the amount has no `rounding`, and in every version its formula is
  exactly that product: each printed factor once, joined by `*` and `/`, without
  brackets, conditions or anything else. The order, white space and comments don't
  matter. A number has the printed digits: `365.0` isn't 365. A rule that is the
  same number in all its versions can stand for it.
- Exactly one factor is the count that the engine's record names, the same rule in
  every version. No other factor reads a count or related rows, in any version and
  in any part, whether or not a case reaches it.
- The names of the rule and of its factors have all the words that the clause prints
  for them. "Amount", "for the year", "of a person" and the like don't count for the
  result: `yearly_share` fits "the share for the year".
- Each version of the rule, and of every rule that it reads, has a case of its own
  that asserts the amount and has such a record. If one version has none, the clause
  stays refused. This also holds for an old version of a number like 365.
- Every rule for the clause, also a rule that only shares its section, meets all this
  or is read by a rule that does. No rule in the file
  has a `source_relation`, because one of the type `sets` swaps the formula of another
  rule. Each rule that the amount reads has its formulas in `versions`, without `values`.
- With the recorded number, the formula gives the amount that the engine gave.

No other check reads the number. A right file can stay refused, for example with
`len(<relation>)` (it counts all rows, as a file would that drops the law's test for a
row), a product of two counts, signs in words ("multiplied by"), brackets, a limit, a
comma, percent or currency sign at a number, words such as "from" or "less" in a
factor, `tables` in a test case, or YAML anchors.

What the check can't judge: whether the row rule is the test that the law gives,
whether the rule is the amount that the clause names, and whether a factor with a
fitting name is the right one. The same is true when the number of rows is an
input.

The product must appear at the clause's position in the source. A recorded
count cannot show that a condition just before the product holds. If the
preceding clause ends in a semicolon and starts with “if”, “where”, “when”,
“in the case of”, “for a”, “for an”, “for any” or “provided that”, the check
refuses the record. A label such as “(a)” or “1.” before the condition
leaves it in force. A share with its own label such as “(b)” starts a separate
item. A full stop followed by whitespace ends the sentence, even after a
number or a single letter. A number on a line of its own separates a heading
from the text below it.

The check reads only the last clause before the product. It misses other
openings and can mistake a list item for a condition. It does not read a
sentence after the product.
A formula that takes the number of days as an input is unchanged.

## Names that hold "family"

The source scope check reads whom a rule is for from its proof excerpts. When a
rule about a person cites a `nz/` path, the check rereads a unit excerpt without
"family" in "family scheme income", "family scheme activity" and "family tax credit".
These longer names need no marks. The check also treats “family scheme” itself
as a name in “entitlement under the family scheme” when the cited path starts
with `nz/statute/act/public/2007/0097/` (Income Tax Act 2007) and the same
row has at least one publisher mark in the bound corpus release.
An independent reference to a unit still counts.
For example, "the household is eligible for the family tax credit" is about a
household. Otherwise the excerpt counts as unclear, never as one about a person. That
includes "the family scheme income of the household", since "the scheme income of the
household" doesn't say whom a rule is for either. Rules about a family, a household
or a tax unit read the excerpt as it stands.

## A unit's result that rests on a test of one member

"A budgetary unit gets the deduction if at least one member is 60 years or older or has
a verified disability" gives a unit the result and tests a member. The source scope
check accepts such an excerpt for a rule on `Person` with the dtype `Judgment`, when all
of this is true:

- A rule about the unit in the same file asks for at least one member that passes this
  rule: `count_where(relation, rule) >= 1` or `> 0`. The 1 can be a parameter of the
  file. Another count, a sum, or a count of a rule that reads this one is not enough.
- The excerpt is one sentence of a closed form (`_ONE_MEMBER_CONDITION`): the unit; its
  result, which is "eligible", or a deduction, credit, allowance or benefit with the
  words "standard", "excess", "medical" and "shelter" only; "if", "when" or "that has";
  "at least one member"; and an age, a disability or the receipt of a named benefit,
  joined by "or".
- Each other excerpt is a piece of that sentence, or it is one sentence that names a
  person with a state ("participants who have medical expenses") and holds no unit and no
  word of a fixed list, such as income, resources or limit (`_CAN_TEST_THE_UNIT`).

Every other rule and excerpt is read as before. Limits, still refused: a true judgment
about the member in a file without a rule that counts it, a member test in other words
("is a fleeing felon"), and a result in other words ("is disqualified"). Not seen, as
before: the check reads the excerpts and not the formula, so a formula of such a
judgment that also reads an income of the unit gives no finding here. Another excerpt can
test the unit in words that the list does not hold ("Medical expenses of persons who are
elderly must exceed $35 a month"). The words around the count are not read either, so
`not (count_where(relation, rule) >= 1)` is a count.

## Roman numerals in U.S. Code units

For `complete-source-unit:structure/branch-unencoded`, a clause ending in
“this clause (ii), or” can refer to itself. The reader continues to (iii).
It still treats “clause (i), (ii), or” at the end of (ii) as a possible list
of references split across lines.

## Addresses with an edition

A paragraph of the U.S. Code or the CFR can be stored a second time under an address
with an edition at its end, such as `us/regulation/7/273/7/b/1--edition-2026-04`. The
checks read its title, section and paragraph as in `us/regulation/7/273/7/b/1`: for
the items below it, for the labels in `source:` and in a deferral, and for
references to the unit's own section. Module:
[`src/axiom_encode/edition_address.py`](../src/axiom_encode/edition_address.py).

- Only `--edition-YYYY-MM` is read so, only once and only at the end of the address
  of a federal statute or regulation, or of its rule file. An address that goes on
  behind it (`…/b/1--edition-2026-04/i`) is read as it is written. The path of a rule
  file has to name the jurisdiction, `us/statutes/…` or `us/regulations/…`. The path of
  a draft doesn't, and there the draft's source row names it.
- Whatever compares, stores or counts addresses takes the whole address. An import, a
  [reviewed entry](reviewed-readings.md) or a carried signature for one of the two
  addresses never counts for the other.
- The encoder and the reviewers also get the text around a unit: the words above it and
  the paragraphs that can limit it. It has at most one row for a place. At the
  unit's own place that is the unit's row. At another place it is the row without an
  edition; where that one isn't stored, a single row with an edition stands there under
  its whole address, beside the unit and where a text names its paragraph. It is no part
  of the text above a unit.
- Where another place is stored in two or more editions and not without one, none of
  them counts. The corpus gives the plain address to one version of a text and has no
  rule on which of the others counts (axiom-corpus, `schema/citation-path.v1.md`,
  section 4.0). The prompts of the encoder and the reviewer name each such place that
  contains the unit or stands beside it in its section, and say that nothing says which
  one counts. Where such a place contains the unit, the check on start days takes the
  text above as unread.
- The rule files below `…/b/1/` are also the files below `…/b/1--edition-2026-04`, for
  the prompt, for the checks that compare a file with the files below it, and for the
  split of a section.

## Paragraphs after a finished sentence on the same line

In U.S. units the outline can leave out a paragraph that begins inside a line, when
words of a reference stand shortly before it: in `(a) Rent under this section. (b) Fees.`
it has (a) alone. `complete-source-unit:structure/paragraph-after-reference` lists such
places if it can't tell whether a rule covers them. It is advisory and for people only:
the log and the records hold the list, a person looks, and nothing is refused. No model
reviewer gets it. It is a step of its own beside the outline. The
outline and every other finding stay as they are, also if the step fails.

The list proves nothing. A rule can cover a place by a citation that this step doesn't
read, such as `7 CFR § 273.4(b)`, or by an excerpt that is longer than the paragraph. A
quoted sample can have the form of a paragraph.

**What is listed.** Only this form: a full stop that ends a sentence, one space, a
label in brackets, one space and a capital letter. The label is the next one after
exactly one open paragraph, which the outline or this list has. The outline has no
paragraph there and none with the same address. A listed paragraph goes from its
label to the next paragraph of the outline or of the list.

**What takes a place off the list.** One of these is enough:

- a rule's `source:` that names this address in this unit. The part around it or a part
  below it doesn't count;
- a proof excerpt of a rule that the unit prints once, inside the paragraph, with a
  word beside the label;
- an entry of `module.deferred_outputs` for a part that holds the paragraph, with a
  `reason` that cites this address in the form that the deferral check reads;
- the paragraph says only "Omitted" or "Reserved". A repealed one is listed.

For every other place the finding names the nearest citation: a `source:` that prints
the label, or else the deferral around the place. There is one finding for the unit. It
prints at most 20 places and counts the rest.

Above its last label an address can differ from the law's, since the outline can have
a level too many or too few there: 42 U.S.C. 1437f(o)(15) stands as (o)(O)(15). A rule
that cites the law's own address leaves such a place on the list.

**Not listed**, since it isn't clear:

- a paragraph after a shortened word: `col. (2)`, `Pt. (b)`, `5 p.m. (c)`. A word in
  capitals counts as shortened too, except for a short list of agencies and programs;
- a paragraph after a semicolon, a colon, a page header such as "(Cont.)", or a
  sentence with a closing quotation mark;
- a paragraph that begins with a small letter, a quotation mark or two labels, as in
  `(b)(1)`;
- a paragraph inside double quotation marks, and every paragraph of a unit in which a
  quotation never ends;
- a first label, such as (1) or (i), and everything after a gap in its series;
- (i) after (h) if (ii) comes before (j), and a label that fits two open series.

## Numbered subsections from the publisher's marks in New Zealand

New Zealand rows print a subsection's number alone on its line. The text alone
doesn't prove that such a number is a label, but the publisher's marks do. With
them, `complete-source-unit:structure/branch-unencoded` asks for each part as for
one in brackets: `(2)`, `(3)(a)`, `(3)(a)(i)`. `marked_outline` in
`harness/publisher_spans.py` reads the parts. This check uses them, and
`complete-source-unit:deferral/reason-imprecise` for a deferral of a part.

For a New Zealand branch without a rule or a deferral, and for one whose
computation or control has no principal output, the finding shows the unit path
with the paragraph marks for `reason` or `source:`, such as
`nz/regulation/regulation/public/2018/0202/regulation/18(1)(a)`, when both
fields accept that citation.

**What counts as an outline.** A marked number, with capitals after it for an
inserted one, is a subsection. Marked small letters below it are its paragraphs,
and marked small roman numerals below a paragraph are its subparagraphs. Text
above the first label is no part. The first number is 1. An inserted label adds a
letter to the one before it, A or B first (2, 2A, 2AA, 2B or 2, 2B, 2BA, 2C).

The whole row gives no parts if one label

- is repeated, leaves a gap or goes back (so 1AA before 1 gives none either),
- shares its line with other text while another label stands alone,
- lies outside the row's text,
- fits two levels, such as i after paragraph h,
- is anything else, such as a capital letter, or
- has an inserted label below it that stands alone on its line without a mark: any
  one of its number below a subsection (2A or 2D below 2), the next one below a
  paragraph or subparagraph.

A row with fewer than two numbered labels has no parts either: one number can be
the row's own. If a row has two or more and gives no parts, the advisory check
`complete-source-unit:structure/marked-labels-unread` says which label is the
reason, and the row keeps the reading of its text.

**What covers a part.** A rule's citation, a verbatim excerpt from inside the part,
or a precise deferral. A label by itself is no excerpt. An excerpt that runs over
two subsections counts for both, if its share of each has a whole word; in a row with
brackets it counts for neither. Lines without a stop at the end of a subsection are
no share of it, since they can be the headings of the next one. A part that only
says "[Repealed]" or "[Revoked]" isn't asked for, with or without the heading of the
next part or a note of the publisher ("Compare: ...", "Section 8(2): repealed, on ...")
below it, also one that runs over several lines. The paragraphs of a repealed subsection
are read by themselves. That heading is one line that
doesn't read like law, or whatever the publisher marks as a heading. A parent
that prints only its label and a marked heading isn't asked for either.

An excerpt has to hold a whole word of the part. A citation counts whole or not at
all, and it has to name this unit: "8(2)xyz", "8(2)/a", "x/.../8(2)", the range
"8(2)–(3)", "§ 8(2)" and "§ 9 Absatz 2" of another law cover nothing.

**How the check reads a designation and a quote.** In a numbered New Zealand
row, `8(1) [Absatz 1, Buchstabe a]` covers only (1)(a). The two paths must
agree at every shared level. An unfinished designation, `8(2) [Absatz 3]`
and the spaced range `8(2) – (3)` cover nothing. A qualifier cannot extend
a citation past a fragment such as `#receipt`.
Each explicit part in `8(1) [Absatz 1], 8(2) [Absatz 2]` counts, including
when “and” joins the citations. Without an explicit part, a qualifier must
end the citation at a full stop, semicolon, line break or the end of the text.
A dash before a date or duration, as in `8(2) – 1 April 2026` or
`8(2) – 52 weeks`, leaves (2) covered.

A quote found only in a publisher's note gives no credit. The same words in
the law still count. A history note ends at its full stop, even when law
follows on the same line. The stops in “No. 5”, “St. John” and “2.3” do not
end it. Two consecutive history notes on one line are both left out.
An unfinished note stops at the next label. Combining marks belong to the
word, so a quote ending just before a mark can cut a word short.

A marked label without any text below it is still asked for, since the row may have
lost that text. Only a citation covers it.

**What still goes unseen.** As with brackets, a short quote that the row prints in
two parts counts for the shorter one (if the quote holds a label, for none), and a
quote of a heading alone counts for the part above it. If the publisher leaves out the mark of a plain number, letter or
numeral that ends its list, the text of that label belongs to the part before it.

**A deferral of a part.** `complete-source-unit:deferral/reason-imprecise` accepts it
if the reason cites the part in full, such as `nz/statute/.../8(2)`, and is precise for
the part's own words: "`nz/statute/.../8(2)` cannot be encoded until section 9 is
encoded" needs section 9 in subsection (2). A marked heading at the end of a part is
none of its words, nor are lines there without a stop, such as an unmarked heading or
the last lines of a table. Where the text alone shows the part, its deferral is read as
before, and the reason needs no citation. The formula and condition checks read the
text alone, so they keep their demands on a deferred part. A reviewed duty row doesn't
count for a part that only the marks show.

**German sentences.** The reader of the text takes "section 80KW" for a German
sentence 80. With an outline, the check doesn't ask for such a sentence if two things
hold. Its number is shown to be a section's: the publisher marks it, as a label or in
a reference, or two or more capitals end it and "section" or "s" stands before it. And
the sentence starts at or after the first label, where the parts cover the same words,
or in a heading right above the first label that names another section, as in
"Relationship with section 80KW of the Tax Administration Act 1994", with no stop,
colon, semicolon or dash and no such word as "must", "is" or "applies". In a repealed
part that isn't asked for, only such a heading counts too. Any other sentence keeps its
demand, such as "2Carry a receipt" in "1Pay.2Carry a receipt."

## Publisher marks in New Zealand formula and condition clauses

A New Zealand corpus row can carry the publisher's marks for its labels and
its references to other provisions. Number recall leaves marked numbers out.
Both recall and the check of a calculation also set aside the unqualified 1 in
"1 of the following" when the sentence runs without a full stop or semicolon
to a line ending in a colon or dash and a marked label comes next.
Each result that a test case asserts counts for one clause only.

The six readings below share one condition (`marked_nz_row`). The path starts
with `nz/` and the same row has at least one publisher mark. An empty list
supplies no mark. Rows without marks and all other jurisdictions are read as
before. The two Income Tax Act readings also require the path to start with
`nz/statute/act/public/2007/0097/`.

**Reviewed numbers.** A reviewed `no_amount` entry also counts where the
encoder counts numbers itself, once the marks have been read. Its span has to
cover the complete number, as in the complete-source check. If the value is
printed twice, the other place stays demanded.

**Blanked labels.** A reviewed entry can still apply in a branch where the
outline reader blanked a proven label. Every other character must match the
stored text at its original position. The entry still needs evidence from
the covering rule and its cases. See [Reviewed readings](reviewed-readings.md).

**Numbers read with “an”.** Numeric recall can read “380 an” in “under section
380 an order” as a duration. It sets that reading aside when a single reference
mark contains the whole number and ends at its last digit. Only spaces or a
single line break with optional spaces may separate the number from “an” or
“An”, which must end the occurrence. A heading supplies no such evidence.
The separate label check requires a line break. “Pay 20 an hour” keeps its
demand when the number has no mark.

**Cited section titles.** In the Income Tax Act 2007, a parenthesised title
immediately after a marked section reference supplies no number, boundary or
formula operand. The title must start with a capital letter. The check keeps
parentheses starting with “if”, “unless”, “other than”, “except”, “including”,
“but”, “as”, “to the extent”, “when”, “where”, “only”, “up to”, “less”, “more”,
“for” or “after”, regardless of case. It reads any limit after the closing
parenthesis in its own place.

**Printed division.** A whole printed formula uses the comparison of names,
values and operations. When that reader cannot parse the formula, the
arithmetic check can read “÷” as division if the largest expression fills
the text or follows a line ending in “formula:” or “formula—”. It can end
with a stop or semicolon, or before “where” introducing definitions of its
own letters. In Schedule 3, Part 2, clause 8(2)(b) of the Social Security Act
2018 the first semicolon falls inside the definition of `b`. Each definition
present must start with a different letter from the formula and “is” or
“means”. In a definition ending “is,— i if …, zero” the zero is a possible
value of that letter. The formula need not repeat it as a literal. Other
numbers and the condition keep their checks. This fallback accepts any order
of multiplication and division that preserves the printed value, without
requiring rule names to match the printed letters. Moving `÷ e` outside the
subtraction in `a × (1 − ((b + c + d) ÷ e))` changes the value.
It does not ask for the shape of `weeks × rate ÷ weeks` inside
`weeks × rate ÷ weeks in the year`.

**Family scheme.** For a rule about a person, the Income Tax Act name
“family scheme” alone gives no evidence that the rule applies to a family.
An independent reference to a unit still counts. See [Names that hold
“family”](#names-that-hold-family).

### Other formula and condition checks

**Numbers in conditions.** The check follows an asserted yes-or-no rule that
decides a formula branch and quotes the clause, even if it quotes only words.
It counts the numbers from that rule’s own tests when the rule or a parameter
it reads quotes a number in the clause. A rule it calls can supply its own
evidence. Quoting “long period” here and “70 days” elsewhere cannot account
for a missing 70 dollars.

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
- Two exact sentences are read although they state operations on that list
  (`harness/nz_formula_shapes.py`): "Income Test N means that the applicable
  rate of benefit must be reduced by N cents for every $1 of the total income of
  the beneficiary and the beneficiary's spouse or partner that is more than $X a
  week", and "The amount of the tax credit is an amount equal to quarter of a
  person's total member credit contributions ... up to a maximum amount of $Y".
  The reduction must be the whole row and the quarter a whole subsection, with
  the publisher's mark on the next one, so any other word closes the reading.
  The rule's whole formula must be written in one of a few forms. The check
  compares how it is written and computes nothing, so it promises nothing about
  other formulas, right or wrong. For the reduction, the forms are the rate
  times `max(0, income - X)`, the same with the rate inside the `max`, and one
  comparison of the income with X, with 0 in the other arm. The rate is 0.35, or
  35 divided by 100, and a division by the printed $1 may stand beside it.
  For a period the check also reads `rate * floor(max(0, income - X * weeks)) / weeks`,
  with the same fact for both week counts. The floor counts whole dollars once
  over the period, as in "for every $1".
  For the quarter, the forms are `min` of the quarter and Y, also inside `max(0, ...)`,
  and one comparison of the quarter with Y. The quarter is a product with 0.25
  or a division by 4. A constant or another rule of the module may stand for any
  part but the weeks, which are an input with "week" or "weeks" in its name. A
  constant counts with every digit of the formula that applies to the
  case, so 0.34999999999999999 isn't 0.35. Where that text gives no exact
  number, the formula is refused: an import, two versions that could both
  apply, an expression such as `35 / 100` in a parameter, or a number without
  quotes that YAML reads as a float. Any other number or
  operation refuses the formula, also in an arm that no case reaches. The
  unknown amount has "income" or "contributions" in its name, and only an
  income may be the sum of two, one of them the spouse's or partner's. A rule
  that takes the reduction off a rate isn't read, and neither is a sentence
  with a limit for each kind of benefit. A later rule isn't compared with the
  sentence, so one that adds the reduction to a rate passes, as it does for
  other clauses. The check doesn't know whether the input is the right income,
  it sees a dated parameter only at the dates of the test cases, and it
  doesn't read another subsection that changes the quarter.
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

**Limits of the check**

- Where neither reader finds a shape, the numbers and kinds of operation
  alone do not establish their order. For example, `b - a` meets "a minus b".
- Any formula that no stray number touches, where the clause without its marks
  prints no number and states no operation in any words that the check knows,
  such as "the amount calculated under sections KF 9 to KF 12". The same goes for
  an operation in words that neither the check nor its list knows: `levy - 40`
  passes for "the levy topped up by 40", and `levy` for "the levy, with a ceiling
  at the fee".
- A stray number in a second rule beside the right one that writes the formula
  out again. Where `levy` holds the right formula, a rule `levy_due` that holds
  the same formula `* 9` and doesn't read `levy` is not refused, as on a clause
  without a mark.
- A label's number, where the first reading counts it as an operand: under a
  subsection (2), `ceil(x * 2)` can meet "rounded up".

**Which names state a condition.** The pair check compares the switched fact's name
with the condition's words. For ordinary cases, `harness/pair_input_names.py` can
also match a yes-or-no fact through a helper, drop a defining place such as
"under regulation 57" when the condition names no place, or read the condition
of a cited sibling paragraph. These matches cannot take a table row pair or
override a conflict between the main clause and the direction of an exception.

For "to which paragraph (1) does not apply", a closing "if" or "when" must
follow the only comma in the cited sentence. In "90, or 120 a week, if …",
the condition may govern only the second rate. Nor may "or" or "and" stand before
it, and "otherwise", "else", "instead" or "rather" anywhere in the cited paragraph
ends the match, since it then also gives something to everyone else. An opening
"if" also gives no match when the sentence ends with "and for any person, 90" or
"and are 90 for all persons": each gives everyone an allowance. "The 90 days are
doubled" still matches, since the days may be granted elsewhere. No list of
words is complete: "the days rise from 90 to 120" and "30 days are added to the 90
days that everyone gets" still count as if the paragraph gave nothing to others.

A single "not" can cover a list in a "neither … nor" name. An alternative with its
own verb, such as "can work", "lived abroad" or "had lived abroad", breaks that
reading. Other verbs in the past, as in "not registered or worked abroad" or "or
moved abroad", are still read as part of the list. An amount given in place of
another has no direction.

A clause with "but not if", "but not when" or "but not where" gets none of these
matches. After "but not if" and "but not when" a right rule with such a name
therefore stays refused; "but not where" asks for no pair at all. After "is not
disqualified if …, unless …" a reversed rule with such a name still passes, and
the right one is refused.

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

**A better named fact beside the switched one.** A fact with a one- or two-word name
counts for a condition when one of its words occurs there. For
`complete-source-unit:tests/exception-pair-missing` that isn't enough when the same
rule, or a helper that it reads, has another yes-or-no fact (`harness/pair_named_fact.py`)
whose every word stands in the condition, the switched fact's words there among them and
more, which by itself gives the same exception, and which no pair of the module switches.
What follows "other than", "except" or "excluding" in the condition names no such fact.
For "sold or let to a tenant" beside `dwelling_let_to_tenant`, a pair on the sale alone
is refused until a pair on the letting is added. A wrong fact that shares a word still
passes where the rule reads no better named one.

**A pair of cases in an ended version** counts only while the last version of its rule
that quotes the clause gives the two cases the same kind of effect
(`harness/pair_version.py`), with helpers and parameters. If both later results are zero
or false, the check tries the later formulas once more with the pair's original
parameters. The pair counts if its effect returns. This lets a penalty fall to zero
or a programme close while still checking that the formula keeps the exception.
The pair doesn't count if the new value of one parameter alone, other than a limit,
removes the effect. Two parameters that remove it only together aren't seen.

No later pair can show a difference between two equal amounts. So a correct rule is
refused when its amount falls to zero as a number in the formula; as a parameter it
passes. A correct rule whose two amounts become equal at another value is refused
too, and there is no way out yet. When one amount crosses the other, the exception
raises the result where it lowered it before, and the rule needs a later pair.

The check uses the old limit because the cases straddle it. This includes parameters
behind a helper and both arguments of `min` and `max`. A correct rule can still need
a new pair when numbers change inside a calculated limit, such as
`1000 + 300 * extra_members` becoming `1100 + 400 * extra_members`, or when the
factor in `base * 1.3` changes to 1.35. Conversely, the check treats a compared
switch such as `bar_in_force == 1` as a limit. Holding it at its old value can hide
that the switch now disables the exception.

The check can also accept an intermediate version that drops the exception, a new
limit out of reach, or a last version that quotes another sentence. A year in the
clause after the pair and up to the change, or the year before the change, can
excuse a drop even in a citation such as "Public Law 117-169, 2022". Numbers
immediately after "section", "Act" or "Act," do not count. A correct last version
that quotes both the old sentence and the one that repeals it is refused.

**One sentence on a duty and its breach.** For
`complete-source-unit:tests/exception-pair-missing` the check usually takes the first
"when" or "if" of a clause for its condition. One sentence has its first "when" beside an
amount and opens with a duty and its breach: "In the case of a ... who is required by the ... to
provide information ..., and who does not comply with such requirement". For this
sentence the check also takes pairs on the opening. The form is narrow on purpose:

- [`harness/case_opening.py`](../src/axiom_encode/harness/case_opening.py) has the whole
  sentence, from its heading to its last word. Only the person, the authority, the thing
  that the amount is due on and the number of years vary.
- The sentence is the whole clause. Its marker stands right before the heading, the
  source ends with its full stop, and it starts on a line of its own, after another
  marked clause if there is one. Any other clause is read as before.
- `applicable_monthly_payment` is one `if` on two facts and no third. One says that the
  authority requires the information, or that the person is required to provide it
  (`board_requires_information`). The other says that the person has provided it
  (`member_has_provided_information`). Other names don't count.
- The formula gives the stated result only for a duty that isn't done. The name of that
  result has "standard" and otherwise only words of a short list. It has no further
  condition behind it, and nothing that it rests on can be reached from the other result.
  No rule behind the formula leads back to itself.
- Three cases assert the payment: one with the breach, and one more for each fact, in
  which only that fact differs and the payment changes.

The check refuses nothing that it accepted before. A rule with a pair on the "when" still
passes, whether it is right or wrong. A rule without one passes only in the form above, so
the check can still refuse a right rule with other names.

**A pair beside an imported value.** A rule such as `imported and not exception` has
no value that the check can compute. For `complete-source-unit:tests/exception-pair-missing`
its pair counts (`harness/pair_imported_value.py`) when the other module provably
doesn't read the input that differs, so the import is the same in both cases, and only
one yes or no for the import gives both asserted results. This covers formulas of
`and`, `or` and `not` with a `Judgment` result. An import that may differ, or that
either value would fit, stays refused.

**An amount that is one sum over rows or one table cell.** The check on test cases
reads neither the rows of a case nor a table, so such an amount has no value there. Where
a case asserts it, the check takes the asserted value, as for an imported amount. This
holds only for an amount whose whole formula is one `sum_where(rows, amount, condition)`,
one `count_where(rows, condition)` or one `table[key]`, with a name for each argument and a
key that has a value of its own. With a branch, a second term, a number or a `rounding`
field beside it, the amount has no value, as before. So give the sum or the cell a rule of
its own and assert that rule in each case. The engine works out the amount of every case,
so a wrong asserted amount fails there. A reviewer looks at which rows a sum adds up,
which amount a share is taken of, whether each sum counts each person once, and what
decides which branch applies. The reviewer also looks at which table and which key a cell
reads, which amount and which relation a sum takes, and which words of the source name
each of them. A printed limit on such an amount ("more than $35") is refused as before,
and so is a rounding on a sum.

The condition of such a sum or count may be a `Judgment` with `entity: Person` in the
same file. It has one value for each person and none for the household. The check
doesn't ask for its value in the household's own case if all of this holds:

- This file's cases assert the rule with `holds` and with `not_holds`. An undetermined
  answer shows neither.
- Neither the rule nor anything of the file that it reads, however far down, has a
  second version. The file declares each of them once, by a name of letters, digits and
  underscores, and no `sets` record of the file gives one its versions. The rule reads a relation by the relation's own name, not under its member's
  name, through another relation of the file or along a path, and each rule holds its
  formula in its versions.
- In the branch that the case takes, of the formula that uses the amount, each name
  stands once. Words such as `max` and `and` count as names here.

Otherwise the case has to give the condition's value, as before. An added-up amount that
is a rule of its own needs its asserted value in the same case either way. A reviewer
also looks at whether one household in the cases has both kinds of person, how often a
share is applied, also in a rule that the formula reads, and whether an imported rule
that the condition reads changes between the dates of the cases.

**A printed limit beside the stated amount of an import.** For
`complete-source-unit:tests/boundary-unexercised`, a case at a printed limit has to turn
on one of its facts: the check changes the fact and works the case out again. An imported
amount has no value of its own there. In "If the computation results in an allotment of
less than $10, then no issuance shall be made for the initial month" (7 CFR
273.10(a)(1)(iii)(C)) the allotment for the full month comes from another file. Its stated
amount stays while the check changes the fact (`harness/stated_amounts.py`) if all of this
holds:

- One rule of the file is exactly the import: a number, whose whole formula is the
  imported name in every version, without a field such as `rounding`. Its proof names this
  one import and the hash of the file as it is. No other rule is exactly the same import.
- Every case of the file states that rule's value as one number. The engine works the
  value out from the other file in each case, so a wrong one fails there.
- The changed fact has no part in the import. The check looks up every file behind it,
  through all `imports`, and finds the fact's name in none of them, at any place, a
  description included (a comment doesn't count). The same goes for every name that this
  file, or a file that isn't behind the import, gives: the name of a rule, the target of a
  `source_relation` record such as `sets`, and the `member_relation` of a derived relation,
  since the engine reads all files with one list of names. The imported file itself has the
  rule that the import names, and no record names a rule of this file.
- The comparison decides. The changed fact turns the comparison round. In the case and in
  the changed case the result is known, and it would be another one if the comparison alone
  came out the other way. A rule that reads an imported yes or no beside the comparison
  doesn't show that, in either order. It can if a rule of its own hands the yes or no on,
  the case states it, and the file that it comes from has no imports, lists the facts that
  the yes or no reads, the changed one not among them, and uses no function in it. Its names
  are checked as in the point before: this file and every other one give none that stands in
  it. No record in it names one of its own rules.

So the finding also stays for:

- a cap such as `min(amount, limit)`: at the limit both sides give the same amount;
- $10 for the last day of the month, if the comparison stands in the rule of the amount: a
  day later the amount is $0 with the limit and without it. A case with $10 for several days
  shows the limit, or a yes-or-no rule of its own;
- a limit on an amount that is made of imports alone, because no fact of the file changes it;
- the same comparison twice in one formula.

If a file behind any import of this file is missing, is a composition, or has a name twice
or a merged key at its top, in `module`, in a rule, in a `source_relation` or in a
`derived_relation`, nothing changes. The same goes if one of the files happens to use the
fact's name, or the name of a rule that another file gives, for something else. Pairs of
cases, rounding and formulas are checked as before. Whoever reviews the file checks that the
import is the amount that the sentence means, and that the law doesn't tie it to the changed
fact in another way. Names don't show that: for a destitute household only income received up
to the date of application counts (7 CFR 273.10(e)(3)(iv)), so there the day moves the full
month's allotment too.

**The phaseout definitions of Rev. Proc. 2025-32, section 4.06, and Rev. Proc. 2026-35,
section 3.06.** Both sections, for 2026 and for 2027, say twice that an amount is met by
"adjusted gross income (or, if greater, earned income)". For
`complete-source-unit:tests/exception-pair-missing` such a definition counts as shown
(`harness/printed_phaseout_definitions.py`) only in one form, for joint returns and for all
other filing statuses:

- `eitc_printed_phaseout_begun_joint` and `..._other`, `eitc_printed_phaseout_complete_joint`
  and `..._other` are exactly `max(adjusted_gross_income, earned_income)` compared with
  their own amount, `>` for "above" and `>=` for "at or above";
- the amount is the table's cell for `min(qualifying_child_count, 3)`. The table has this one
  index and the four amounts of its printed row, written as whole numbers;
- no income and no number of children is a rule of the module, and only earned income may
  be imported, from section 32(c)(2) of the Code. Then the two cases below give it no value;
- each rule has one version with the dates of the section's own year;
- two cases for that whole tax year differ in one input, and the adjusted gross income
  never meets the amount. In one case the earned income is the greater one and meets the
  amount. In the other it doesn't, and a local input for it is below the adjusted gross
  income. Every other input is written alike in both: `"holds"` isn't `"true"`, `false` isn't
  `0`, and a date isn't its text in quotes;
- the period of both cases is a mapping with `period_kind: tax_year`, `start` and `end`, the
  dates written as YYYY-MM-DD. It may have a `name` and no other field, and it is written
  alike in both: `name: null` isn't a missing name.

Any other form is refused, also a right one. With an imported earned income the changed
input belongs to another module, named by its plain address without `.yaml`, and neither of
its two values is a date without quotes. The form of the formula is as strict as with a local
input. A reviewer should check whether the changed input is part of the earned income, and
whether the earned income is below the adjusted gross income in the case that doesn't meet
the amount.
No other section can use this route, and neither can these two after a change of their
text: the module names each by its address and by the SHA-256 of the whole stored text,
blanks at its ends included. Page 14 of Rev. Proc. 2025-32 keeps a route of its own.

**A derived relation that a rule counts.** No companion test can assert a
`derived_relation`. It needs no assertion of its own when a case asserts a rule that
counts or sums over it (`len`, `count_where`, `sum`, `sum_where`), directly or through
other rules of the module. Only the formulas in force on the day of that case count,
and the case must put at least one row into the relation that is filtered. A count that
never runs, as in `if false: len(members) else: size`, still passes. So does a filter
that is always true or always false when the tests hold only one kind of row. A relation
that filters another derived relation, and one that is used only as the entity of a rule, are still
reported.

## The page counter in a state plan footer

In the footer of a CMS state plan page, `Effective Date: March 1, 2020 6 Approval Date: June 30, 2020`,
numeric recall takes the number before `Approval Date:` for the page counter when at least four
other pages print the same line at the same edge and the number rises by one with each page, and it
does so even where the text of that page or of the other pages says that the number means something
else, such as "The number immediately before Approval Date is the maximum household size eligible
for benefits."

Without an effective date, the only accepted form is the first line of an Oklahoma CMS CHIP
plan page, for example `Effective Date: 2 Approval Date: Oklahoma Title XXI Revised`.
The same four-page minimum and constant offset apply. On each page used, the line must occur
only once. A year, month, day or digit cue on the next nonblank line, or a reference to the
“Effective Date above” anywhere below, rules that page out. An existing top-edge proof takes
precedence. Other explanations in prose can still escape these checks.

## Numbers that only name something

An exact [reviewed reading](reviewed-readings.md#numbers-that-only-name-something)
can exempt a printed number from the two counts of numbers. Formula and threshold
checks and every other occurrence stay as they are.

On US paths, both numeric recall checks ignore the later references in
`106 CMR 364.950 and 364.970;` by position. The recall text stays intact.
A three-digit title and CMR must precede a three-digit section with three
decimal places on one line. Each later section repeats the same three digits
before the point. A comma, `and`, `or`, `through`, `, and` or `, or` can
join sections across at most one line break.

The whole list must end at a sentence stop, a semicolon or the end of the text,
optionally after a closing parenthesis. If another quantity follows the
semicolon directly or after “and”, “or” or “plus”, all numbers stay asked for.
A parenthetical such as
`(TAFDC, EAEDC and SSI only)` may stand between the last section and that end
when it contains at least two uppercase names of two to six letters, including
one of at least four. Any other words behind it keep the numbers asked for.
The usual quantity guard applies to each later section and the entire citation.
CFR, hyphens, paragraph brackets after the first section, a trailing comma,
a colon and a following word keep their previous treatment.

Two ambiguities remain. After `106 CMR 364.950 and`, both
`364.970 (NET and GROSS only);` and `364.970; in dollars` count as references.

Section numbers, act and form numbers, the year of a date, footnote marks and the count of
a printed list mostly name something. Numeric recall doesn't ask a module for them in these
printed forms
([`numeric_recall_identifier_forms.py`](../src/axiom_encode/harness/numeric_recall_identifier_forms.py)):

| Text | Not asked for | What has to be there |
|---|---|---|
| `OMB Control Number: 0938-1148` | both halves | the label, and four digits on each side; without a word for "number" one half needs a leading zero |
| `Public Act 24-81`, `P.A. 24-81` in a Connecticut or Illinois unit | both halves | the label |
| `rule 5101:4-3-11.1 of the Administrative Code`, a chapter or a division so too, in an Ohio unit | the whole number, and each number of a list | the word before the list, and `of the Administrative Code` behind it, as the State's own pages print it |
| `Title 7 of the Code of Federal Regulations (7 § C.F.R. 273.4)` in an Oklahoma unit | the second 7 | the same title, named in these words before the bracket |
| `Effective October 1, 2026 $616` | the 2026 | the word `Effective`, then month, day, comma and year directly before the dollar sign, and none of the three signs below that the date decides who gets the amount |
| `CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM ...` in a manual | the 360.01 | the citation path names section 360, the page's change notice stands directly before, a title follows that names no rate, factor or size and opens with no amount, and no other section's number stands before a title |
| `referenced in 220.04 Loss of ...` in a manual or regulation of section 220 | the 220.04 | the citation path names section 220, the words before the number point to a section, and a word with a capital, a subdivision or the end of the sentence follows |
| `provided at 364.400 (G)` in a regulation of section 364 | the 364.400 | the subdivision in brackets |
| `Page 1 1.1 Standards ... 1.2 Formula ...` in a manual | each number of the run | the page's own header directly before, no gap, eight words or more between two numbers, titles that open differently, and no other `1.<n>` on the page |
| `1 For SNAP purposes, ...` at the start of a line | the 1 | marks from 1 up to this number stand earlier, each glued to a word in small letters (`an elderly1 member`); no second line below starts with this number, no line beside it with the next one, and no numbered note is without its mark; the note opens with a function word and has eight words or more |
| `four (4) criteria ... all of the following criteria: 1. ... 4. ...` | the four | the noun is requirements, criteria, conditions or tests, `all of the following` names the same noun, exactly four numbered items follow, and the sentences hold no word for a visit, service, treatment, item, unit, period of time, pregnancy, admission, person or amount |
| `Digitally signed by ... Date: 2026.08.21 ... 10:39:52 -04'00'` | the 04 | the signature and its date stand before the clock time |
| `(42 U.S.C. Sec. 8621`, `under 42 U.S.C. Sec. 8621` | the 42 | a bracket, a comma or a word like `under` stands before the title, and neither of the two lines above names an age, a limit or a rate |

The number is left out only in that place. When a part is missing, the check goes on asking:
`October 1, 2026 $616`, `360.01 Basic Grant`, `provided at 360.01 a month`, `four (4) visits
per year`.

**A date that decides.** The year before an amount stays when

- the text has a second, different date behind `Effective` or directly before a dollar sign,
  in a row, in a column or alone on its line. A date doesn't count when its sentence goes on
  in small letters and holds no amount or percentage. So Colorado's 4.407.31, which opens
  with `Effective October 1, 2008, a four-tiered ... allowance deduction was implemented`,
  isn't asked for the 2025 of `Effective October 1, 2025 $594`, and the 2008 is read as
  before;
- the date's sentence, the sentence it follows or the heading above it has a word of a claim
  or a comparison: claim, filed, date of service, contract, coverage, balance, born, prior
  to, before, after, through, until, since, as of, between;
- the words behind the amount go on with `for`, `if`, `when`, `and`, `or` or `to`.

**Two readings of a page.** In a text without line breaks, a footnote opens behind a full
stop, a space and a capital letter or a digit. `FNS unit` and `FNS units`, North Carolina's
name for the household, don't count as the word "unit".

An amending text prints the old amount in brackets: `amended to read as follows: ... is
[$1,062] $1,100`. Behind these words the number reader drops a bracket that holds one
dollar amount of 1,000 or more when a new dollar amount follows directly. The words hold up
to the next heading, appendix, schedule or section. Elsewhere both amounts stay, and so does
`[1,062]` without the sign, which can be a list of two numbers.

**What these forms can still misread.** They read the text around a number, not its
meaning, so a module isn't asked for the value in made-up texts like these:

- one single date behind a condition in other words: `Households certified`, then
  `Effective January 1, 2026 $625`;
- an amount that equals a number of the page's own section: `360.01 GRANT PER MONTH` behind
  the change notice of section 360, or `the amount found in 360.01 Basic Grant`;
- a table of one row under a glued mark: `Number of cars excluded1`, then `1 If the car is
  used to get to work on every day.`;
- a number of tests to carry out: `must run four (4) tests`, with the four listed;
- a value before a citation in a column of another name: `Term in months Authority`, then
  `Under 18 U.S.C. Sec. 921`;
- two rates in force inside the amended provision itself, one of them in brackets.

## Numbers on a heading line

A line that begins with "Part", "Chapter", "Schedule" or "Regulation" is a heading only as
far as it has one of these printed forms. The number readers leave out what the second
column names. Every other number on the line counts, also in a title: numeric recall asks
for it, and a rule may use it.

| Text | Left out | What has to be there |
|---|---|---|
| `PART 273`, `Chapter 182-513 Institutional care`, `Schedule 5 or 5A`, `PART He-W 702`, `Schedule K-1`, `Regulation .07N`, `CHAPTER SEVEN: INCOME` | the word and its label | a number, a list of numbers, a letter, a Roman numeral or a rule code. A number before a unit or an age word is no label: `Part 6 hours`, `Part 2, 18 and over` |
| `Chapter: 3300 Sample Groups Program: QX 6` | everything up to the page number, and section numbers such as `3310.0105` on the same line | the chapter's four digits, a title, `Program:` or `Definitions:`, and codes in capitals |
| `Chapter: 3600 Samples`, `Chapter \| 704` | the word and its number | four digits and a title, or three digits alone in the next cell |
| `Chapter 660-2-4 Human Resources Supp. 3/31/95 4-56` | the line | the date of the supplement, and the page at the end |
| `Part 1 (Chapters 100 through 900)`, `(CATEGORIES 006, 017)` | the numbers in the brackets | nothing else in the brackets |
| `Part IV Special rules for 2027`, `Schedule 3 Scheme 2026/27` | the year | a title without a sentence end and without another number; "for", "in" or "your" before one year, or two years in a row |
| `SCHEDULE C (Form 1040) 2025 ...` | the year, and a page number behind it | the form's name in brackets |
| `Chapter 7 Eligibility Factors 7 . 1 RESIDENCY` | the 7 and the 1 | the section number starts with the chapter's own number and stands right behind the title, whose last word has a capital |
| `CHAPTER 7 Capital 63.— Calculation of capital` | the 63 | the full stop and the dash, right behind the title |

On such a line, also behind a heading, a number that only names something stays out: grouped
digits behind `Form`, `Schedule`, `No.`, `Stat.` or `page` (`Part B pays the fee in Form
1,040`), and a code such as `abcUSD 45`. A number with a unit counts, and so does an amount
that goes on a page or a form ("enter on this page 3,500").

A page number at the end of a contents line (`Chapter 5. Overpayments 18`) counts, since
nothing on the line tells it from an amount.

## Numbers that a formula clause asks for

The formula check (`complete-source-unit:tests/formula-branch-unwitnessed`) asks a formula
for the numbers that its clause prints. In two phrases the ordinal isn't a number:

- "third" or "a third" before "party" or "parties", with a space or a hyphen between them,
  also at the end of a line, unless the unit also speaks of a first or a second party;
- "second" before "opinion" or "opinions".

Other ordinals and fractions are read as before, so the check asks for the number in "a third
of the limit", "the third month", "the third child" and "the third person", and also in "second
party", "3rd party", "second-opinion" and "a second medical opinion".

A text can count its parties: "First party: 100 percent ...; second party: 75 percent ...;
third party: 50 percent ...". So "first party", "second parties", "1st party", "2nd party" or
"the first and third parties" anywhere in the unit, before or after the clause, keeps the 3 of
"third party", also with one word between, as in "the first contracting party". That also holds
where the word means something else, as in "second-party review". Parties counted in other
words, such as "party A", don't keep it.

If no formula has one of the numbers, the finding names the first such number and quotes the
words around it. It names no number if

- a formula that was tried was refused before its numbers were compared,
- no test case of one of the clause's rules got that far,
- a formula or a table of values anywhere in the module prints the number, or
- a formula fits, but the evidence is assigned to other clauses
  ("Evidence that another clause needs").

## Printed last days in poverty tables

`complete-source-unit:tests/formula-branch-unwitnessed` takes a rate in a
caption, such as "130% of the Federal Poverty Level", as a label if the rules
hold exactly the rows of the table under it. The rules may state the last day
that a row prints. For a row marked `1/1/25 - 12/31/25`:

- the size table and the additional amount both state
  `effective_to: 2025-12-31`, or neither does;
- the lookup rule and its aliases may run over rows that follow each other
  without a gap, and then end with the last of them;
- a test case on the last day counts. A case after it doesn't, if the rules
  state an end.

Refused: any other end, an end on the largest size or the rate, and an end for a
row that prints none. If the rules state an end, the check also refuses a table
with overlapping or repeated rows, or with a printed end that isn't one
readable date, such as `12/31/26*` or `9/31/26`.

## A dated share of the poverty level

The formula check (`complete-source-unit:tests/formula-branch-unwitnessed`) reads the
operations that a clause names. It takes the slashes of a date such as `03/01/2026` for
a division, so it asks a formula to divide. One kind of clause is read more closely: it
prints a slash date and one percentage, and the percentage is taken of the poverty level,
as in "200% of the current Federal Poverty Level (FPL) is used for all of the following:
Effective 03/01/2026, the maximum gross monthly income of ...". There, one form of
formula is read for certain: plain numbers and rates times one amount whose name says
that it is the monthly poverty level.

- If the numbers come to the printed percentage, the date asks for no division. The rest
  of the check goes on as if the date weren't printed. The formula version the case
  ran must quote a passage that occurs only once on the cited page. The entire passage
  must occur in the clause after the last colon followed by text, or anywhere in the
  clause if there is no such colon. Whitespace is normalized. If the version is unclear,
  each formula version needs a qualifying quotation.
- If the numbers come to a twelfth of the percentage, the formula is refused.

The ordinary check applies if a slash, division sign or recognized fraction remains
after dates are removed. Forms of “divide”, “division”, “over”, “fraction”, “twelfth”
and “twelfths” also trigger it, even in “members over 60” and “the Division”.
Neither “12” nor “twelve” alone signals division. The check can therefore refuse a
correct division in “paid in 12 equal installments”. It also misses other wording
such as “prorated”.
The ordinary check also decides if there is a second percent sign, “percent” or “per
cent”, even with a repeated or unrecognized number. The words “year”, “years”, “annual”,
“annually”, “annum” and “yearly” also keep the ordinary check. The standalone “Previous
Years” heading is outside the sentence.

| Formula of the reached rule, for 200% | Result |
|---|---|
| `rate * monthly_poverty_level`, in any order or brackets | passes, was refused |
| `rate * monthly_poverty_level / 12` | refused, passed before |
| `rate * yearly_poverty_level / 12`, also as `* (1 / 12)` | passes as before |
| a sum, a difference, `min`, `max`, rounding or a comparison without a division | refused as before |
| a second amount, a wrong rate, a yearly level without `/ 12`, a level that doesn't say `monthly` | refused as before |

The name says so if it holds `monthly` directly before or after `poverty_level`,
`poverty_guideline`, `poverty_line`, `fpl`, `fpg`, `fpil` or `fpig`. Between them can stand
`current`, `federal` or `income`; after them `amount` and a tail with `for` or `by`. It can
also be the name of a table that the formula looks up. Only `current`, `federal`,
`the` and US jurisdiction names or codes may prefix the name. For example,
`az_current_monthly_federal_poverty_level` qualifies and `half_monthly_fpl` does not.

The check trusts names and quotations. A line break, dash or bullet alone does not
separate a list opening from the first entry in the same clause. A reviewer looks at
whether each rule that quotes that opening has the right formula.
A correct rule can still be refused if it compares, limits or rounds the product in place, or
builds the level from a first amount and an addition for each person; put the product,
or the level, in a rule of its own. A clause with another percentage or a yearly amount,
a clause on any other amount, and the caption of a table of incomes are read as before,
so their date still asks for a division. There a reviewer looks at which amount the rate
is applied to, and whether the division by 12 belongs to that amount.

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
- For pairs, such a form is checked as if it had no marking. A reviewer looks at the
  sentences below the clause, such as "Only residents of Ontario can claim it." or
  "whichever amount is less": is each one in the module, and does it apply to every
  output that it belongs to?
- The heading takes up no pair of cases. A reviewer looks at whether every condition has
  a pair that meets all of it. On form T2036, "If you must pay minimum tax and you were a
  resident of Manitoba" needs a person who lives in Manitoba.
- The advisory check `complete-source-unit:source-explicit-conditions/gates-collapsed`
  still reads the marking's "when" as a condition if an output quotes this clause of
  form T2036 as proof of its formula. Its finding also withholds the evidence for the
  form's worksheet, which can bring back blocking findings.

## "Falls" and a lifted bar in New Zealand conditions

`complete-source-unit:tests/exception-pair-missing` asks for a pair of cases for each
condition. It reads two phrases of New Zealand law in their own sense. Every other
country is read as before.

- **"The levy is the rate for the tax year in which the relationship period falls."** The
  check took "falls" for the German word for "if" and asked for a pair, though the
  sentence only says which year's rate it takes. Now it asks for none there. The sentence
  must say that something is, means or equals the rate, amount, income, value, average or
  total of a time, and hold no word that can limit it. In ME 3(3)(a)(i), "is" belongs
  to the parent item. A line beginning "the amount of ..." right after such a parent
  can also date the amount
  with "for the tax year in which the relationship period falls" when "that is
  attributable to" follows. The 2007 wording "falls to the extent to which" still
  needs a pair, as do conditions such as "income falls below $160".
- **"The formula should not be used to calculate an amount, except for X."** The exception
  lets the formula be used for X, so it enables. The same holds for "must", "may" and
  "shall not be used", and for "unless". This reading counts only for a yes-or-no output
  whose name says that the barred thing is used, such as `formula_may_be_used`, and only
  for a fact in plain words, such as `determining_amount_for_single_day`. An output such
  as `formula_must_not_be_used` can stand for the bar, and a fact such as
  `pilot_is_non_resident` for the opposite, so any other pair is judged as before. The
  check deliberately leaves `subsection_2_formula_is_available` unchanged because
  availability alone does not say the formula may be used. In MD 12 and MD 13(4B)(b),
  the purpose ends with "described in paragraph (a)". The check allows one such
  reference to a paragraph, subsection or section at the end of the purpose. A bar
  limited to a day or place and an exception in two parts keep their earlier reading.

An amount passes in both directions, as it does for every other exception. One right output
answers the clause, so a second output that ignores the exception isn't refused by it.

## A condition that compares an amount with zero

`complete-source-unit:tests/exception-pair-missing` reads from each clause what its pair
of cases has to show. For "If the worker is blind, the award is zero" that is an award of
zero, and the finding says `[zero]`. "If the claim is more than zero, the credit is $10"
compares an amount with zero and makes nothing zero. The check reads such a comparison as
if it said "more than five". If nothing else in the clause asks for a zero, the finding
then says `[change]` or `[enable]`.

It knows two forms, "greater than zero" and "more than zero", with small or capital
letters. They count only if one of these follows, with or without "(0)" in between:

- the end of the clause;
- one of `, . ; : ? )`;
- a blank and then the word "and" or "but".

A form directly behind "or" doesn't count: "equal to or greater than zero" can be a floor.

If the word "zero", or a number that the check reads as 0, also stands in the clause in
another way, the clause is read as before. Examples:

- "above zero" and "exceeds zero". The zero can belong to what follows: "charge the buyer
  named above zero per cent", "charge on each limit that the price exceeds zero per cent";
- "not zero", also in "if the rent is not zero, the award is $20". It can belong to other
  words: "must not zero out the balance", "they are not zero income cases", "$20 for a
  parent who is blind, and for one who is not zero";
- "less than zero" and "greater than 0";
- "greater than zero" before a dash, "per cent", "in June" or "rather";
- "zero-rated", with a hyphen or a blank.

The check looks for the forms only in a clause that it takes for an effect of zero as it is
printed. It does that, for example, if "is", "equal", "become" or "set to" has a zero
behind it.

In such a clause the check takes the comparisons out and reads what is left. The pair still
has to show a zero if one of these holds:

- There is another zero, as the word or as a number: "If the rent is more than zero, the
  award shall be zero", "... is reduced to $0."
- The check's reader for negative effects finds one, such as "not", "no", "unless",
  "denied" or "forfeited". "... more than zero but less than $10, ... will not receive a
  payment" gives nothing in other words.
- One of these words stands there: "nil", "none", "nothing", "cease", "cessation", "end",
  "termination", "loss", "disallowance" or "forfeiture", also as "ceases", "ended" or
  "losses". They are an extra on the safe side and count whatever they mean there. The list
  isn't meant to be complete.
- The clause would take something away with "five" in place of "zero".

A relation between two amounts is read as before. For "If the credit exceeds the tax
liability, the refund is greater than zero" the pair on that relation still has to show a
refund of zero.

## A companion period that begins before the start

The engine runs the version in force on the first day of a case's period. A
rule that starts on 2026-04-02 has no version on 2026-04-01, so a case with
`period: 2026-04` cannot run. The check `tests:period/before-start`
([`companion_period_start.py`](../src/axiom_encode/harness/companion_period_start.py),
issue #2940) recognizes this. The case runs and fails with the engine's words, as
before. Beside them, the feedback for the next try gets the start date and, when
possible, the first full period of the same kind and length whose first day falls
within a version of every asserted output, here `2026-05`. Nothing rewrites the case.

The start-date text of the prompt (in the first try and in a retry) states the same rule
when it offers a heading, metadata or `unchanged_since` date that is not the first day
of a month: it names the first test period of a monthly rule for each such date. Other
starts get no line: a printed date, which that text does not name, `source_as_of`, beside
which it prefers the evidence floor, and a start in the middle of the year of a yearly
rule.

- It speaks only about a case in which an asserted output has no version yet. Such
  a case can't pass: the engine refuses a late derived output, and the runner a
  late parameter. A gap between two versions, a day after the last version, and a
  rule that the asserted output only reads get no advice.
- **A finding's text stays as it is.** It is part of the fingerprint of every waiver
  that holds the finding, so new words change all of those waivers, and the verifier
  of a rules repository can then not move on. A better hint for the encoder goes
  into the `fix`, `expected` and `found` of the typed finding, which only the
  feedback shows. Tests pin the texts of this finding and of
  `temporal-dependency-coverage`.
- A case that asserts a parameter itself never reaches the engine: the runner
  reads the amount from the compiled program. It takes the version that the
  engine would take
  ([`parameter_version.py`](../src/axiom_encode/harness/parameter_version.py),
  issue #3138). In a gap, and after an `effective_to` that no version follows,
  the case fails with "has no version at" the day. `axiom-encode test` and
  `validate` use the same function.
- The search follows days, weeks, whole months and years. It preserves custom
  names as YAML text. If the interval is irregular, a version is unreadable or
  no common period fits, the advice gives only the earliest known date.
  Check each output's versions before choosing a period.

## An earlier version that comes back

The engine runs the version that began last, of those whose dates hold the first day of
the period. `effective_to` (`to`) is the last day. A version without one keeps holding.
A later version replaces it, and once that one has ended, it's in force again:

```yaml
versions:
  - effective_from: '2024-10-01'
    formula: 455
  - effective_from: '2025-10-01'
    effective_to: '2026-09-30'
    formula: 469
```

From October 1, 2026 this rule gives 455, not "no amount". The check
`rulespec:version/older-returns`
([`returning_versions.py`](../src/axiom_encode/harness/returning_versions.py)) refuses
it. It names the rule, both versions and the first day on which the earlier one is back.

- If the source says that the earlier amount applies again, give it a version from the
  day that the source states. If that leaves days before it, the earlier version needs
  its last day too. If the source states no day, stop and say so. If the amount doesn't
  apply again, the earlier version needs its last day, as the law gives it. If the law
  gives none and a newer version replaces the amount, that's the day before the newer one
  begins. If nothing replaces it, stop and say so.
- The day after a last day is no stated day: "through December 31, 2025" says nothing
  about January 1, 2026, and alone it gives that day no basis (`start_basis`). "Before
  January 1, 2026" prints the day itself. In a statute or a regulation it counts as
  stated. In a manual it doesn't, if the page prints the day only like that (see above).
- An earlier version without a last day is no fault as long as a later one is in force
  on every day after. Nor is a time in which no version is in force.
- **Which versions a rule has, the engine says.** The check reads them, with their
  days, from the program that the validator compiles anyway. So an empty table is no
  version, and two entries that the engine joins are one rule. If the file doesn't
  compile, the check says nothing.
- It judges the versions that the file itself writes. A version that an imported file has
  for a rule of the same name isn't one of them. A rule that takes the amounts of another
  one (`sets`) is left out whole, also a second declaration of its name, which the
  engine keeps.
- Two versions with one first day give no finding.
- Tables by interval (`interval_table`), which a newer engine has, aren't covered.
- `static_ci_findings` runs no engine, so it doesn't have this check.

`rulespec:version/other-day` refuses a first or last day that the engine reads and the
checks here can't, such as `+2023-01-01`, `2023 - 01 - 01` and `23-1-1` (the year 23).
Some checks would leave such a version out. They read the years 0001 to 9999. Of the year
0, only the first day `0000-01-01` is allowed, written like that. If the source needs
another day, stop and say so.

## The engine's record of a test case

Some checks can read what the engine worked out inside a test case, such as the
amount that an imported rule gave: the engine's explain trace of that case, its
*engine record*
([`harness/same_case_execution.py`](../src/axiom_encode/harness/same_case_execution.py)).
For example, line 2 holds an amount that another module works out from an input,
and line 3 is printed as "Line 2 plus line 1". A test case shows the printed sum
only if the check knows what line 2 held.

A record exists only when the engine commit is named with
`--axiom-rules-engine-ref`. What the option does depends on the command:

| Command | The engine | Its record |
| --- | --- | --- |
| `encode` and `validate`, with `--require-complete-source-unit` | bound to the commit; may be built | the checks read it |
| `admission-score`, `promote-reviewed-candidate` | bound to the commit; never built | no check reads it |

The last two do not accept the record, because the formula check asks whether the
printed operation occurs, not whether something was added. With a record, a formula
such as `line_2 + line_1 + 1` would pass for "Line 2 plus line 1", where without
one it is refused. So with the option these commands give the same verdict on a
module as without it, if both use the same engine binary; without the option, that
is the first binary found, whatever its commit. A right module that needs a record
stays refused (#2974).

`admission-score` and `promote-reviewed-candidate` accept the option once, and only
the engine that it names:

- the option is a full commit id: 40 lowercase hex digits;
- the engine checkout is at that commit;
- the binary has a receipt that names that commit and matches its bytes.

Otherwise no check of the module runs. `admission-score` ends with status 2 and
the category `unresolvable-ref`, or with status 1 if the candidate is not even a
regular file; a promotion stops with an error. Neither passes a candidate when the
engine is another one after the validation than before it.

When such a validation has judged the module, the command prints one line on
standard error: that no record was used, and why. The reason is either that a check
could read one for this module, so a finding can stay for want of it, or why no
check could. `admission-score` has it as `engine_record` in the JSON too. A result
with status 2 has no such line.

### The commit that the law checkout pins

Naming a commit does not approve it. The option says which engine runs; it does
not say that anybody reviewed that engine. The engine that a law repository
decided on is `workflow_toolchain.axiom_rules_engine_ref` in its
`.axiom/workflow-toolchain.toml`. Where the law checkout has that pin and the
named commit is another one:

| Command | What happens |
| --- | --- |
| `admission-score`, `promote-reviewed-candidate` | refuses and names both commits |
| `validate`, `encode` with and without `--apply` | prints a note with both commits on standard error and goes on |
| `refresh-applied-manifest`, `compile` | the two are not compared |

`admission-score` refuses with status 2 and the category `unresolvable-ref`; a
promotion stops with an error. Without the file, or without the pin in it, nothing
is compared. A file that cannot show whether it has a pin (a link, not TOML, a
value that is not a full commit id) is refused like another commit, and `validate`
and `encode` say so in their note. The file is read as it is in the working tree.

Why the others go on:

- A draft may be made (`encode` without `--apply`) and checked (`validate`) with a
  newer engine than the pin. Neither command signs, and the pull request of a draft
  is tested on the pinned engine.
- `encode --apply` and `refresh-applied-manifest` get the commit from the input
  `rules_engine_ref` of the signing workflow, and nothing in that workflow
  compares the input with the pin. Signed manifests of 2026 in rulespec-us,
  rulespec-nz and rulespec-uk record another engine than the one that their
  checkout pinned. A refusal would stop such a run, so it has to wait until the
  pins have moved.
- `compile` also serves composed programs, for which a checkout can pin a second
  engine (`axiom_artifact_rules_engine_ref`).

`identity.engine.declared_ref` in the JSON of `admission-score` holds:

- with the option: the commit of the command line, also in a refusal of that
  commit. It says what was named, not what is pinned;
- without the option: `axiom_rules_engine_ref` of the table `[toolchain]` in the
  law checkout's `.axiom/toolchain.toml`. It is never the pin of
  `.axiom/workflow-toolchain.toml`. A checkout without that field, which is every
  one with the strict three-field table, gives no `declared_ref`.

A result that ends before the engine is looked at has no `declared_ref` either.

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

## Named parameters in restatements

`rulespec:source-relation/named-parameter-differs` checks a `restates` record
with `source_relation.value`. The local and parent references must each name
one parameter defined in that file. Each may occur in only one pairing.
Metadata, table rows and exact decimal amounts must agree throughout a
contiguous run of upstream intervals. A local end may bound an open final
interval. Every version must be effective. Duplicate and merge keys in either
file header, the record or either parameter make the comparison ambiguous.
Any `verification.values` must name only the target and is checked separately.
Amounts must be plain decimals on both sides, so a federal fraction such as
`1 / 2` can't be named in `value`: keep the amount and leave the record out.
An open end is a version without `effective_to`; `effective_to: null` is
refused.

The record gives no credit for source coverage, proof or tests. Neither the
record nor the field is required. Values on `sets`, `cites`, `defines` and
`implements` remain outside this comparison. A reviewer must check which
rule belongs to each amount. A computation can read another local parameter
while the record names a correct copy. Swapped limits can pass if their
records also swap targets. A later upstream change triggers no recheck.

## Requirement marks

A page can state a requirement: "A household must live in the State in which it
files an application." The rule says who passes. The mark says that nobody gets
the benefit without passing, so that a tool that joins rules into a program can
tell a requirement from a definition:

```yaml
rules:
  - name: household_lives_in_state
    kind: derived
    entity: Household
    dtype: Judgment
    metadata:
      requirement:
        benefit: snap
        puts_out: household
        quote: "A household must live in the State in which it files an application."
```

- `benefit` is one of a closed list, today only `snap`.
- `puts_out` is `household` or `person`: whom a failed test puts out.
- `quote` is the page's sentence.

The encoder's prompt asks for the mark if the page's corpus path is one of these
or lies below it (`_SNAP_PAGE` in
[`encoder.py`](../src/axiom_encode/prompts/encoder.py)):

- `us/statute/7/` with a section from `2011` to `2036`; `2016a` counts, `2036a` doesn't;
- `us/regulation/7/273`;
- `us-<state>/manual/<agency>/<manual>`, if the manual's name there is `snap` or
  begins with `snap-`;
- `us-nc/manual/dhhs/fns`, `us-nh/manual/dhhs/fsm`, `us-vt/manual/dcf/3squaresvt`
  and `us-wi/manual/dhs/foodshare`.

Only the path decides, not the program that the corpus names for the page. So the
list is not the same as the pages on SNAP:

- **Missing:** manuals on several programs with another name, such as Texas's and
  Michigan's, and every State regulation. The prompt for such a page has no
  instruction, and nothing says so.
- **On it without being on SNAP:** 7 U.S.C. 2028 and 2034, and what Indiana's and
  Wyoming's manuals say about their other program. The instruction itself says that a
  page on anything else gets no mark.

`rulespec:requirement-mark/invalid`
([`requirement_marks.py`](../src/axiom_encode/harness/requirement_marks.py)) refuses a
finished file in the CI step if a mark

- isn't one mapping with exactly the three keys, each a text, or has a `puts_out`
  other than the two;
- names a benefit that isn't on the list;
- stands on anything but a `derived` rule of dtype `Judgment` about the entity that it
  puts out (`Household` or `Person`);
- quotes words that don't stand word for word on the page that
  `corpus_citation_path` names in the bound law release, white space aside. A text
  that a caller hands in doesn't count.

What the check can't tell, and a reader has to look at on the page:

- Does the quoted sentence state a requirement for SNAP, or only a definition or an
  option of the State?
- Is it the whole sentence that this rule encodes? Any words of the page pass, even
  one.
- Does the quote leave out a "No", an "Only" or an exception beside it on the page?
- Does the rule hold for whoever passes, and not for whoever is barred?
- Does the sentence put out the one that the mark names, and does no other mark say
  the opposite?
- Does the page state a requirement that has no mark? No check asks for one.

`requirement: null` is no mark. A repair that sends a rule again without its mark
loses the mark, as it loses anything else that it leaves out of a rule. The rules
engine reads over a rule's `metadata`. The review digest and `replacement-check` see a
mark as they see other `metadata` of a rule.

## Descriptions of facts

Somebody who enters a fact doesn't see the page. The `description` of the fact's entry
in the document-root `inputs` list tells them what counts, whose fact it is, and for
which day or month where that matters:

```yaml
inputs:
  - name: child_counts_for_heating_grant
    entity: Person
    dtype: Judgment
    period: Month
    description: >-
      Whether this child counts for the household's heating grant in the month: under 16
      on the first day of the month and living with the household.
```

A fact that a formula compares with a word can also have `choices`, so that nobody has
to guess the words or what belongs under them. The encoder's instruction asks for them,
and no check demands them:

```yaml
  - name: heating_cost_kind
    entity: Household
    dtype: String
    period: Month
    description: What the household pays for heating in the month.
    choices:
      - value: metered
        label: A bill for the amount used, such as gas or power from the network.
      - value: delivered
        label: Fuel that is bought in advance, such as oil, wood or coal.
```

The rules engine reads neither key: they are for people and tools that read the file.

Both prompts of the encoder ask for descriptions. `rulespec:input-description/missing`
([`input_descriptions.py`](../src/axiom_encode/harness/input_descriptions.py)) refuses a
draft with a fact that has no description or a blank one. That goes for the entries of
the list and for each input that a rule of the file reads and the list leaves out. A
fact that only an imported file reads is that file's fact and isn't asked for. A fact
that a formula of this file reads is listed here too, also if an imported file lists it,
so that a caller of this file sees it.

What a formula reads stands in the compiled file, and the check takes it from there. So
the label of a table (`indexed_by`) is asked for where a formula of the file reads it, as
in `amount_table[household_size]`. Where every lookup uses another name, it is only a
label, and `inputs` can leave it out. If the list has an entry for it all the same, that
entry needs its words too. Without quotes, YAML reads the names `on`, `off`, `yes` and
`no` as true or false. The check asks nothing about a listed fact with such a name.

**When it counts:** where `encode` judges what it is about to hand over for a path at
which the RuleSpec checkout has no file, from the first version of the encoder that holds
the check. It looks at the draft, and with `--apply` once more at the final files: the
plan that it reads is the one that is signed and written, and a plan that can't be read
stops the run. A run that repairs an earlier candidate is held to the same, and its
instruction says so. `validate`, a promotion and an evaluation suite don't run it.

**A new encode of an existing file** gets the same findings as a report.

The report is the advisory check `rulespec:input-description/look-again`. For new and existing files it also names

- a description that only repeats the words of the name;
- a listed fact that no rule of the file reads and that isn't the label of one of its
  tables (`indexed_by`). If `inputs` is a list, `encode --apply` refuses such a fact as
  `rulespec:unread-input`, unless another file of the checkout imports this one, directly
  or through others, and reads the fact, and a case in its test file gives the fact a
  value under that file's own name. If `inputs` is a mapping, the report is all.

Reports stand in the log (a `WARNING` of `axiom_encode.harness.input_descriptions`) and
in the result's `advisory_issues`. No model reviewer gets them.

Whether a description fits the page and the formula is for a reader to say.

## Declared inputs and compiled inputs

[`harness/declared_inputs.py`](../src/axiom_encode/harness/declared_inputs.py) compares
the `inputs` list of a new module with the input catalog of the compiled module, where
the complete source unit is required:

- `rulespec:unread-input`: a declared input has no slot, so no rule reads it. Unlike
  `encode --apply`, this comparison doesn't look at the files that import the module.
- `rulespec:undeclared-input`: a formula of the module reads an input that the list
  doesn't have. If the list has the same letters in another spelling, the issue names
  both spellings and stands for both findings.

The label of a table (`indexed_by`) may be declared, but it only has to be if a formula
reads it as an input. An input of an imported module belongs to that module. A module
without `inputs` gets no finding, and in `inputs` that are no list nothing counts as
declared. The validation of landed modules doesn't run the comparison, but
`apply-reviewed-repair` does.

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
