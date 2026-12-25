# End dates for signed rules

`migrate-rule-end-date` adds an `effective_to` line to the last version of named
rules in one signed RuleSpec file. It changes nothing else, calls no model and
signs nothing.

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
    "first_new_day": {
      "corpus_citation_path": "us-xx/policy/agency/notice",
      "quote": "This amendment takes effect on January 1, 2024."
    },
    "new_state": {
      "kind": "amounts",
      "amounts": [
        {
          "rule": "pregnant_limit",
          "amount": "1.85",
          "corpus_citation_path": "us-xx/policy/agency/notice",
          "quote": "The limit for pregnant people is 185 percent of the poverty line."
        }
      ]
    }
  }
}
```

`first_new_day` quotes the source that states the first day of the new law.
`new_state` keeps the end from hiding what changed. It gives the new amount, in the
unit of the rule, or says how the program changed:

```json
"new_state": {"kind": "program-changed", "statement": "<what happened>"}
```

## What it writes

- the file, with one line after the `effective_from` of each named rule
- the hash pins of the file in other modules, as
  `migrate-retired-source-metadata` does
- a receipt in `.axiom/retired-source-metadata-migrations/`, which holds the plan,
  each inserted line, the files that name the module, and the corpus rows that hold
  the quotes

## What it refuses

- **The day.** The quote doesn't state the day after `last_day`, states another
  day too, or holds nothing but the date. A date such as 1/4/2024 counts only in a
  United States file, where the month comes first. A date in words counts only in
  English.
- **The source.** The cited path has no row of its own in the pinned release, or
  the quote doesn't stand there exactly once. White space may differ.
- **What changed.** A named rule that reads no other named rule has no new amount,
  the quote doesn't print the amount (185 percent counts for 1.85), or the amount
  is the present one. A table has no single amount, so it takes only
  `program-changed`.
- **Readers in the same file.** A rule reads an ended rule after the last day and
  isn't named. The message lists all of them.
- **Readers in other files.** With a new amount, any reader after the last day.
  Such a file would refuse people whom the old amount still answers right, so the
  new rule has to land in the same change. That is a new encoding. With
  `program-changed`, the receipt lists the readers.
- **Programs.** A file in `programs/` that names the module puts out an ended rule
  or a reader of one. The report lists the other programs that name it.
- **Earlier versions.** An earlier version that has no end, or ends later, would be
  in force again.
- **Tests.** A companion case asks an ended rule, or a reader of one, for a period
  that begins after the last day.
- **Validator findings.** A changed file gains or loses a finding of the checks
  that need no engine.
- **Waivers.** A waived file that is changed, or imports a changed file, no longer
  fails with the fingerprint in the ledger. This needs the engine that the base
  pins; without `--axiom-rules-engine-path` such a plan is refused.
- **Shapes.** The last version already ends, or starts after the last day; the
  dates or versions aren't in plain block form; the file holds an anchor; the
  module is a member of a series in `.axiom/dated-rule-series.json`, which states
  the last day itself.

Up to the last day every answer stays the same: the engine chooses a version by the
first day of the period, and the edit takes away none before that day.

**A person or a second agent has to confirm that the quoted day and amount belong to
these rules.** No check can see that. A notice often names several groups, and an
approval, a first payment and a legal start can be three different days.

## The guard and the signature

The plan is one more plan of the
[retired source metadata migration](retired-source-metadata-migrations.md). It uses
that migration's receipt, owner states and replay. `guard-generated` builds the edit
again from the base file and refuses any other byte, also in a file with a valid
signature: another amount, formula, start day, source, version, companion or file.
The change must land alone and whole. Afterwards the file is owned and locked as
after any plan of that migration.

The replay repeats the refusals that follow from the plan and the base files: the
day in the quote, the new amount, readers, earlier versions, tests and shapes. It
doesn't repeat five others, which only the command checks: that the quotes stand in
the stored text, the dated series, the programs, the validator findings and the
waivers. For the quotes it checks that the receipt binds the cited rows of the
release that the base pins.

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
  -f citation=<first_new_day.corpus_citation_path of the plan> \
  -f source_bundle_json="$(cat plan.json)"
```

Before the key is used, the run refuses a plan for another base, with an unknown or
missing key, with a quote that doesn't state the day, or beside any other
transaction input. A plan of an unknown kind goes to the ordinary source inputs,
which refuse it before any model call. The key-bearing step runs `migrate-retired-source-metadata`
with the plan. That is the signing form of `migrate-rule-end-date`: the same function
makes the same checks, stored quotes and waivers included, and then signs. The guard
runs next. The package holds exactly the files that the receipt names; one file more
or less, or one other byte, stops the run.

The draft pull request lists the rules, the day, the quotes and the new amounts,
because a person has to confirm them before it is marked ready. The rules repository
checks the pull request with the encoder that its `.axiom/workflow-toolchain.toml`
names, the held verifier included. That commit must know this plan first.

The compressed form of `source_bundle_json` isn't open to an end date plan. It is for
plans over GitHub's input limit, and the end dates of one file are short.
