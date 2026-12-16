# Restating waiver fingerprints after a verifier text change

`axiom-encode validation-waivers restate` prepares the ledger change of a
verifier switch when the new verifier only added text to finding messages.

## Why

A waiver fingerprint (`rulespec-validation-failure/v1`) hashes the full text of
each finding. When a verifier version appends a sentence to a message, every
waived module that shows that finding gets a new fingerprint, although its
failure is the same failure. A verifier switch may restate active fingerprints
(`verifier_restate_transition_issues`), and its audit
(`validation-waivers audit --verifier-restate`) checks each restated value
against what the running verifier observes. That check proves that the new
value is the current failure. It does not prove that the current failure is
the failure that was approved. This command adds that proof for each record.

## Inputs

| Option | Content |
|---|---|
| `--audit-json` | A `--scope full` report of `validation-waivers audit --json` from the new verifier, or a directory of them (one for each partition). Repeatable. |
| `--ledger` | The waiver ledger the reports were measured against. |
| `--transforms` | Declared text transforms (below). |
| `--out-ledger`, `--summary` | Where to write the restated ledger and the proof summary. |

```json
{
  "schema": "axiom-encode/waiver-restate-transforms/v1",
  "transforms": [
    {
      "name": "excerpt-hint",
      "reference": "the pull request that appended the text",
      "applies_to": "^Proof source evidence not found: ",
      "delete": " The excerpt must be an exact span of `[^`]*` that states what it proves; it is not re-anchored for you\\.$"
    }
  ]
}
```

`applies_to` is matched at the start of a finding message and names the one
message family the transform is for. `delete` is the text the new verifier
appends. A transform can only delete one piece of text at the end of a message
of its family; there is no replacement field. Each transform is judged on the
message as the verifier wrote it, and at most one transform may touch a message.

A declaration can still be wrong: a `delete` that eats identifying text at the
end of a message makes two different failures equal. The command cannot know
what the verifier change added. So each declaration, with its `reference`, is
printed verbatim in the proof summary, and a reviewer approves it against the
verifier change it names.

## The proof for one record

The measured failure, with the declared text deleted, must hash to the active
fingerprint in the ledger. The hash covers every validator, every finding and
the companion-test result. A record with an added finding, a removed finding
or a finding changed in any undeclared text does not pass, is not restated and
is listed under "Left for single approval".

## What refuses the whole run

Nothing is written when:

- a report record does not hash to its own fingerprint, is not in canonical
  order, carries a `passed` flag that contradicts its outcome, or is marked
  unverified by the audit;
- the reports are not of one audit run: another root, ledger name or partition
  plan, a missing or repeated partition, one module in two reports, or
  `run-identity.json` files (written beside each report by the shared
  validator) that name different runs;
- the reports were not measured against this ledger, or do not cover every
  active record of it;
- a transform matches a message outside its `applies_to` family, or anywhere
  but once at the end of a message, or companion-test text, or a whole
  message; two transforms match one message; a `delete` can match the empty
  string;
- an output path is an input, or every entry of the ledger would be retired;
- the rewritten ledger does not parse to exactly the proven changes, or is not
  a legal verifier restate of the input ledger.

## Output

- The restated ledger: only proven fingerprints change; an active-only record
  whose module now passes is removed (its own lines only; a comment or blank
  line after it stays); every other byte stays.
- The proof summary: counts, the transforms with their use counts, each
  restated record with its old and new fingerprint, and the records left.
- On standard output, JSON with the counts and
  `validation_waiver_set_sha256` (the sha256 of the restated ledger).

Exit status: `0` every drift is proven; `1` the outputs are written and some
records are left for single approval; `2` the run is refused.

## Limits

- The proof has the resolution of the approved fingerprint and no more. Two
  failures that the old verifier reported with the same text, and so with the
  same fingerprint, stay equal here, also when the appended text of the new
  verifier tells them apart. The approval already covered both.

- A message with changed or inserted text has no end deletion that restores its
  old text. Its records are left for single approval. The durable fix is a
  fingerprint that does not hash message text.
- A report names no CI run. Without `run-identity.json` files the reports are
  bound only by their structure, so a stale report of the same shape is not
  detected by this command. The gate is the audit of the restate change
  itself: `validation-waivers audit --verifier-restate` measures every restated
  fingerprint and every removed module again.
