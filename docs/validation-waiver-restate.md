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
      "delete": " The excerpt must be an exact span of `[^`]*`\\.$"
    }
  ]
}
```

`applies_to` is matched at the start of a finding message and names the one
message family the transform is for. `delete` is the text the new verifier
adds. A transform can only delete text; there is no replacement field.

## The proof for one record

The measured failure, with the declared text deleted, must hash to the active
fingerprint in the ledger. The hash covers every validator, every finding and
the companion-test result. A record with an added finding, a removed finding
or a finding changed in any undeclared text does not pass, is not restated and
is listed under "Left for single approval".

## What refuses the whole run

Nothing is written when:

- a report record does not hash to its own fingerprint, two reports disagree
  about one module, or the audit marked a result as unverified;
- the reports were not measured against this ledger, or do not cover every
  active record of it;
- a transform deletes text in a message outside its `applies_to` family, or in
  companion-test text, or deletes a whole message, or can match the empty
  string;
- the rewritten ledger does not parse to exactly the proven changes, or is not
  a legal verifier restate of the input ledger.

## Output

- The restated ledger: only proven fingerprints change; an active-only record
  whose module now passes is removed; every other byte stays.
- The proof summary: counts, the transforms with their use counts, each
  restated record with its old and new fingerprint, and the records left.
- On standard output, JSON with the counts and
  `validation_waiver_set_sha256` (the sha256 of the restated ledger).

Exit status: `0` every drift is proven; `1` the outputs are written and some
records are left for single approval; `2` the run is refused.

## Limit

A reworded message has no deletion that restores its old text. Its records are
left for single approval. The durable fix for that is a fingerprint that does
not hash message text.
