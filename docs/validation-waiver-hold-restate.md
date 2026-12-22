# Restating waivers when the held main verifier moves

A rules repository with `encoder_verifier = "main"` runs one held encoder
commit (`encoder_verifier_hold` in `.axiom/workflow-toolchain.toml`). A later
commit can hold a new check. When that check also refuses a module that a waiver
covers, the failure of the module has one more finding, and its fingerprint
changes although no byte of the module changed.

The ledger cannot follow before the hold moves (the held verifier still observes
the old fingerprint) or after it (the audit refuses the ledger). The change that
moves the hold may therefore restate those fingerprints, and only those.

## What the change holds

| File | Allowed change |
|---|---|
| `.axiom/workflow-toolchain.toml` | `encoder_verifier_hold`, and `shared_workflow_ref` when the change also adopts a workflow. Both sides stay on `encoder_verifier = "main"`, and the file holds no other table. |
| `known-validation-gaps.yaml` | The active fingerprints that the record names. Every other byte stays. |
| `.axiom/toolchain.toml` | `validation_waiver_set_sha256`, the digest of that ledger. |
| `.axiom/verifier-hold-restate.json` | The record. It stays in the repository, and the next restate replaces it. |
| `.github/workflows/repository-checks.yml` (or `.yaml`) | Meant for the workflow pin. The guard does not judge the content of this file. |

No other file may change beside the record. A retirement, a repaired module, a corpus
re-pin or a migration goes in its own change.

## The record

For each restated module the record names the path, the digest of the module and
of its companion test, the held verifier commit on each side, the fingerprint and
the full canonical outcome on each side, and the added findings.

The guard (`guard-generated`, with and without `--all`) refuses a change of the record
unless all of this is true:

- The verifier commits are the holds of the protected base and of the change.
- The module and its companion test have the recorded bytes on both sides.
- Each outcome hashes to its fingerprint. The base fingerprint is the active
  fingerprint of the protected-base ledger, so the base outcome is the failure
  that was approved.
- The new outcome is the approved outcome with at least one added finding. A
  finding that is gone, a changed text or a changed companion result is refused.
- The ledger is the protected-base ledger with exactly these fingerprints
  replaced.

The audit (`validation-waivers audit --verifier-hold-restate --scope full
--verifier-commit <commit>`) requires that the given verifier commit is the new
hold, checks the record against the checkout again, and then runs the new verifier on
every waived module. A module that the record omits fails there, because the new
verifier observes another fingerprint. A record that the new verifier does not
observe fails for the same reason. So the restated set equals the measured
difference.

The approval of the added findings stays with the owner of the waivers. The record
shows the exact text of each one.

A waived module that fails at the present hold and passes at the new one is not
part of this change, and the command refuses it. Repair the module first, so that it
passes at the present hold, and retire its waiver in that ordinary change. If the
finding of the present hold is wrong and the module needs no repair, neither this
change nor a plain hold move can carry it.

A change that does not touch the record keeps the rules that it had before: for
example a plain move of the hold. The guard also accepts a retirement beside one in a
pushed range, but the hosted dependency check of a pull request refuses the ledger
there.

## Before you move the hold: there is no direct way back

A restated hold move is forward only. Look at each added finding before the first
restate, because a wrong finding cannot simply be taken back:

- The reverse move loses the added findings, so its record is refused. A plain
  revert deletes the record, or restores an older one that names other holds, and is
  refused too.
- A later commit that repairs the wrong check also loses the finding. That hold
  move cannot restate the module, and without a restate the audit refuses the
  ledger.
- A switch to `encoder_verifier = "pinned"` may restate the ledger under the rule
  of a mode switch. It works only when the producer floor (`axiom_encode_ref`),
  which stays unchanged and becomes the verifier, is at or after axiom-encode#2101.

## Write the change

1. Measure every waived module with the encoder at the new hold:
   `validation-waivers fingerprint <modules> --json`.
2. Measure each module with another fingerprint again, with the encoder at the
   present hold.
3. Run the command in the rules checkout, with the encoder at the new hold:

   ```
   axiom-encode validation-waivers hold-restate --root <checkout> \
     --head-hold <commit> \
     --base-measurement <json> --head-measurement <json>
   ```

   Both measurement options are repeatable. The command writes the four `.axiom`
   and ledger files, or none, and prints each added finding.
