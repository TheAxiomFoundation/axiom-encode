# End dates for rules

`migrate-rule-end-date` adds an `effective_to` line to the last version of named
rules in one RuleSpec file of the base commit. It changes nothing else, calls no
model and signs nothing.

The file doesn't need a verified signature of its own. As with
[plan v3](retired-source-metadata-migrations.md#owner-states-plan-v3), it can belong
to the encoder or to an earlier migration, have only an old v1 record, whose
signature nobody checks, or have no record at all. The receipt names which. Every
file that the plan changes gets a new signed record from the signing run.

A yearly or dated table often doesn't print its last day, so the rule made from it
has no end. When another document later changes the amount, the old rule goes on
answering. An end stops that until the new rule exists.

```bash
uv run axiom-encode migrate-rule-end-date \
  --plan ../plan.json \
  --policy-repo-path ../rulespec-us \
  --corpus-path ../axiom-corpus \
  --axiom-rules-engine-path ../axiom-rules-engine
```

## The plan

```json
{
  "schema_version": "axiom-encode/rule-end-date-migration-plan/v1",
  "base_commit": "<the commit of the checkout>",
  "modules": ["us-xx/policies/agency/income-limits.yaml"],
  "end_date": {
    "rules": ["pregnant_limit", "pregnant_effective_limit"],
    "last_day": "2023-12-31",
    "day": {
      "corpus_citation_path": "us-xx/policy/agency/notice/page-2",
      "printed_day_is": "first-new-day"
    },
    "new_state": {
      "kind": "amounts",
      "amounts": [
        {
          "rule": "pregnant_limit",
          "amount": "1.85",
          "corpus_citation_path": "us-xx/policy/agency/notice/page-11"
        }
      ]
    },
    "stored_text": []
  }
}
```

`day` names the row of the law release whose text prints the day, and claims one of two
cases in `printed_day_is`:

- `first-new-day`: the printed day is the first day of the new rule, so `last_day` is
  the day before it.
- `last-day`: the printed day is the last day, so `last_day` is that day.

**The tool reads no words.** "Until March 31" can mean that March 31 is the last day or
the first new one, and only the writer of the plan and the person who approves it can
say which. When the row prints more than one date, `"printed_day": "2024-01-01"` says
which one counts. One plan ends rules with one last day; a group with another day takes
another plan.

`new_state` keeps the end from hiding what changed. It has one of two kinds.

- `amounts`, as above: the new amount of each rule, in the unit of the rule, and the row
  that prints it. For a rule with a table, it is one amount of the new table that the
  present one lacks. The run writes none of these amounts.
- `program-changed`: the program itself changed, so no new amount takes the place of
  the old one. `readers` lists every rule of another file that has no answer from the
  first new day on. The command finds these rules itself, refuses a list that differs
  in either direction, and prints the difference. An empty list is right only when
  there is none.

  ```json
  "new_state": {"kind": "program-changed", "corpus_citation_path": "...",
    "readers": [{"path": "us-xx/policies/agency/eligibility.yaml", "rule": "is_eligible"}]}
  ```

A rule whose formula reads another named rule needs no entry of its own. A plan has one
kind.

## The stored text

A plan quotes nothing. `stored_text` holds whole rows of the law release instead, and
nobody writes it by hand:

```bash
uv run axiom-encode migrate-rule-end-date --add-stored-text \
  --plan ../plan.json --policy-repo-path ../rulespec-us --corpus-path ../axiom-corpus
```

This writes the rows into the plan and ends. They are, each with its heading and its
whole text:

- the row that gives the day
- its parent, and the rows before and after it. Where the order of the stored file and
  the numbers of the rows differ, the neighbours in both orders are there.
- the rows that `new_state` names

The person who approves the signature reads these texts, and the signing run compares
them with the release, letter by letter. The plan is refused when one letter differs, or
when a row is missing, is one too many or stands in another place. The rows around the
day are always there, because no text says reliably whether it is complete.

A row with more than 6,000 characters is refused: name a smaller row that prints the day
or the amount. When the parent or a neighbour is too long, no smaller row helps, and such
a day needs a new encoding. A row whose own parts are stored below it with text that it
lacks is refused too.

## What it writes

- the file, with one line after the `effective_from` of each named rule
- the hash pins of the file in other modules, as
  `migrate-retired-source-metadata` does; a file outside the usual folders is searched
  for readers, but its pins stay as they are
- a receipt in `.axiom/retired-source-metadata-migrations/`, which holds the plan,
  each inserted line, the readers in other files, the files that name the module, the
  programs that include it, and the corpus rows that the plan names

## What it refuses

- **The day.** The row prints no date with day, month and year, prints several and
  the plan names none of them, or the date doesn't fit `last_day` and the claim.
  "October 2024" is no date, and neither is "Section 12.1 October 2024". Outside the
  United States 1/4/2024 counts as two dates. Dates in words count only in English. The
  tool can take other text for a date, as in "Table 1 October 2024"; the page marks what
  it took.
- **The source.** A named path has no row of its own in the pinned release, or
  `stored_text` isn't what the release holds.
- **What changed.** A named rule whose formula reads no other named rule has no new
  amount, the row doesn't print the amount (185 percent counts for 1.85), or the rule or
  its table has that amount already.
- **Readers in the same file.** A rule reads an ended rule after the last day and
  isn't named. The message lists all of them.
- **Readers in other files.** With a new amount or table, any reader after the last
  day. Such a file would refuse people whom the old amount still answers right, so
  the new rule has to land in the same change. That is a new encoding. With
  `program-changed`, a list of readers that isn't exact.
- **Programs.** A program that includes the file shows an ended rule or a reader of
  one, in its outputs or in any transformation, whatever period the program has. The
  receipt lists the other programs that include the file.
- **Earlier versions.** An earlier version that has no end, or ends later, would be
  in force again.
- **Tests.** A companion case of any file asks an ended rule, or a reader of one, for
  a period that begins after the last day.
- **Validator findings.** A changed file gains or loses a finding of the checks
  that need no engine.
- **Waivers.** A waived file that is changed, or imports a changed file, no longer
  fails with the fingerprint in the ledger. This needs the engine that the base
  pins; without `--axiom-rules-engine-path` such a plan is refused.
- **Imports.** The `imports` of a rule file are no list of texts. The message names
  the file.
- **Shapes.** The last version already ends, or starts after the last day; the
  dates or versions aren't in plain block form; the file holds an anchor; the
  module is a member of a series in `.axiom/dated-rule-series.json`, which states
  the last day itself.

Up to the last day every answer stays the same: the engine chooses a version by the
first day of the period, and the edit takes away none before that day. **The engine's
dense mode is the exception.** It takes no derived rule with an end, whatever the day, so
a program that runs in that mode and uses such a rule stops working. Use the generic
execution there. The command doesn't look for such programs, nor for any other user of
the rules outside the rules repository.

**A person has to confirm that the stored law says what `printed_day_is` claims, that the
day and the new amount belong to these rules, and that a row for `program-changed` really
says that the program changed.** The tool can't see any of that. A notice often names
several groups, and an approval, a first payment and a legal start can be three
different days.

## What can follow an end

- From the day after the last one, the rules give no answer: the engine reports a missing
  value for them until a new encoding lands. The run writes no new amount.
- No plan takes an end back or moves it, and `guard-generated` refuses a Git revert,
  because a landed receipt can't be edited or removed. A wrong end is repaired only by a
  new encoding of the file.
- The new rule comes from a new encoding too. A file whose record came from the encoder,
  or that had none, takes a plain signed one.
- **A file that had an old v1 record can't take one today.** It stays
  [locked](retired-source-metadata-migrations.md#what-may-change-a-migrated-module-owner-decision-of-2026-12-16), the
  legacy replacement lane plans no replacement for a file whose record is a
  migration's, and reviewed replacements are switched off. Such a file keeps the end and
  gets no new amount until one of these changes. So begin with files of the other kinds.

## Who counts as a reader

The search would rather find a reader too many. A refused plan costs a new encoding; a
missed reader costs an answer. It reads every `.yaml` file of the checkout that holds
the mark `rulespec/v1`, in whatever folder it lies, except companions. A rule reads an
ended one when

- its kind is any, also a computed parameter;
- the name stands in a version that is in force on some day after the last one, or in
  a formula beside the name of the rule. A name in a comment or in a string counts;
- something puts the two files together: an import, a third file that names both, or
  the scope of a program. A file with an import that isn't in the tree always counts.

The same name in two files that something puts together counts as well: the other rule
with the name is a reader, and so is every rule that reads the name, whichever of the
two it means.

A relation with a `target` hands its value to a rule of another file. That rule and
its readers count too, in the files that some file or program puts together with the
ended one. A reader of a reader counts like a reader.

A file that can't be read, or repeats a key, refuses the plan when it is a program, holds
the name, or is a rule file with the word `imports`, wherever it lies, because it could
put two other files together. So do two rules with one name in a file that holds it.

## The guard and the signature

The plan is one more plan of the
[retired source metadata migration](retired-source-metadata-migrations.md). It uses
that migration's receipt, owner states and replay. `guard-generated` builds the edit
again from the base file and refuses any other byte, also in a file with a valid
signature: another amount, formula, start day, source, version, companion or file.
The change must land alone and whole. Afterwards the file is owned and locked as
after any plan of that migration.

The replay repeats every refusal that follows from the plan and the base files: the
date in the text and the claim, what changed, readers, programs, earlier versions, tests
and shapes. It doesn't repeat four others, which only the command checks: that
`stored_text` is what the release holds, the dated series, the validator findings and the
waivers. For the texts it checks that the receipt binds the named rows of the release
that the base pins.

A landed receipt can't be edited, and every full guard run replays it. So
`rule_end_date.py` and `stated_day.py` read rules, formulas, dates and imports with
their own code and take nothing from the validator. `tests/fixtures/rule_end_date/receipts-v1.json`
holds a receipt of each kind. A change that gives one of them another verdict needs a
new plan version.

The command prepares the change for a reader. The signature comes only from the
signing run, which does the same work again from the plan.

## The signing run

`targeted-signed-reencode.yml` takes an end date plan as it takes the other
migrations: the plan is the `source_bundle_json` input, one plan for each run.
There is no other input, secret, permission or switch for it, and the run waits for
the same approval.

```bash
gh workflow run targeted-signed-reencode.yml --ref main \
  -f country=us -f open_pr=true \
  -f rulespec_ref=<base_commit of the plan, the head of main> \
  -f corpus_ref=<axiom-corpus commit that holds the pinned release> \
  -f rules_engine_ref=<engine commit that the RuleSpec base pins> \
  -f citation=<day.corpus_citation_path of the plan> \
  -f source_bundle_json="$(cat plan.json)"
```

Before the approval, the first job of the run prints on the page of the run:

- the last day with an answer, and that the rules give none from the next day on, until a
  new encoding lands
- the file, the base commit and the rules
- the date that counts, and the claim in words
- the whole row that gives the day, with that date marked, and every date of the row when
  it prints more than one
- the rows around it, and which of them the plan doesn't name
- that rows further up aren't there, and above which row the line that opens a list can
  stand
- the rows that say what changed
- the new amounts that the plan names, or the rules of other files that lose their answer

GitHub shows this under "Summary" when the job has ended. The name of the run shows the
`citation` input, which has to be the row that gives the day.

That job stops a plan that can't pass, and then no approval is used: a plan for another
base, with an unknown or missing key, or beside any other transaction input; a module
that is no rule file of the country; a day that the row doesn't print or that doesn't fit
the claim; an amount that its row doesn't print; a row that is too long.

What a person still doesn't see there:

- GitHub's window for the approval shows only the name of the run. The text stands on
  the page behind it.
- Whether the texts are those of the law release. The job before the approval can't read
  it. The run compares them after the approval, and signs nothing if they differ.
- The law beyond these rows. Open the source for it.
- The present amount and every other change. The pull request shows them.
- Who uses the rules outside the rules repository.

After the approval, and before the key is used, the run checks the request again. A
plan of an unknown kind goes to the ordinary source inputs, which refuse it before any
model call. The key-bearing step runs `migrate-retired-source-metadata` with the plan.
That is the signing form of `migrate-rule-end-date`: the same function makes the same
checks, the stored text and the waivers included, and then signs. The guard runs next
and checks the signed records. The package holds exactly the files that the receipt
names. One file more or less, another byte in the rule file, or an executable file stops
the run.

The draft pull request begins with the same text. The rules repository checks it with the
encoder that its `.axiom/workflow-toolchain.toml` names, the held verifier included. That
commit must know this plan first.

A plan with long rows can be longer than GitHub's limit for an input. Then send its
compressed form, which `scripts/expand_source_bundle_input.py compact plan.json`
prints.
