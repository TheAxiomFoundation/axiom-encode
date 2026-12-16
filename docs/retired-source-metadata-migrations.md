# Retired source metadata migrations

`migrate-retired-source-metadata` performs a deterministic, base-bound metadata
migration through the existing protected apply signer. It does not generate
rules or establish source fidelity. Normal repository validation, independent
review, and publication checks still apply.

The exact plan contains `schema_version`, an immutable `base_commit`, and an
explicit `modules` array. The hosted workflow accepts this plan through
`source_bundle_json`; generation and dependent-repair inputs cannot be mixed
with it. The dispatched RuleSpec reference must equal the plan's base commit.

## Versioned transformations

- Plan/receipt v1 retain their original replay behavior: remove retired
  `module.source_verification.values` and collapse plural citation paths only
  when a unique equal or ancestor citation is provable.
- Plan/receipt v2 additionally remove
  `module.source_verification.source_urls`. This requires an existing valid
  singular corpus citation and a nonempty canonical block list of nonempty
  strings. Ordered list values, duplicates, and the exact removed YAML block
  are preserved in the receipt. No URL is fetched, normalized, or deduplicated.

The v2 schema is `axiom-encode/retired-source-metadata-migration-plan/v2`;
its receipt uses `axiom-encode/retired-source-metadata-migration-receipt/v2`.
V1 receipts are replayed under v1 semantics and remain byte-identical.

- Plan/receipt v3 additionally migrate a plural citation list that has no
  unique ancestor (owner decision of 2026-12-02 and 2026-12-16). The first
  listed path becomes the one `corpus_citation_path`. No listed path is lost:
  each one is kept in `upstream_source_check.checked_paths`. An existing
  three-field record keeps its status and rationale and gets the missing paths
  appended in listed order. A module without a record gets one with the fixed
  status `plural_citation_history` and a fixed rationale. A singular citation
  beside the plural list is admitted only when it equals the first listed
  path. A list with one unique ancestor keeps the v1 rule. The indentless
  block list (`    - path`) is admitted as well as the indented one.
- V3 refuses to remove a `values` history that the module does not restate:
  each removed entry must name exactly one `kind: parameter` rule of the same
  module, and one version of that rule must state the same value. A table
  compares as a whole. V1 and v2 keep their behaviour and only record the
  removed history.
- V3 states the neutrality proof twice: the whole document must equal the
  expected structure, and everything outside `module.source_verification`
  must equal the base.
- On the signed path, the new primary path of each migrated plural list must
  resolve in the bound corpus release, or the command refuses.

The v3 schema is `axiom-encode/retired-source-metadata-migration-plan/v3`; its
receipt uses `axiom-encode/retired-source-metadata-migration-receipt/v3` and
records `added_checked_paths` and `created_upstream_source_check` for each
primary. V1 and v2 receipts replay unchanged.

Still refused under v3: a plural list with a `source_sha256` (the aggregate
identity is ambiguous), repeated or non-canonical listed paths, a flow-style
or commented `checked_paths` list, and a record that is not exactly `status`,
`checked_paths` and `rationale`.

Other metadata, executable rules, source proofs, dates, and companion files
remain unchanged. The existing complete proof-pin cascade updates affected
import hashes and records each change. Replay reconstructs the entire change
set from authenticated base files; changed history, schema, or postimages fail
verification. Unknown sibling fields are preserved, not silently repaired.

`--dry-run` writes postimages and an unsigned receipt into a scratch checkout;
it is not a read-only operation and its output is not publication evidence.
Protected publication still requires the established signing environment and
matching producer/verifier identities. A successful neutral migration does not
clear unrelated source, ownership, runtime, waiver, or admission failures.

Repository CI must pass `guard-generated --all --base-ref "$PROTECTED_BASE_REF"`
with the base selected by its trusted review or dispatch context. When any
retired source metadata migration receipt is present in the tree, `--all`
requires protected-base admission before accepting its replacement manifests
as generated. Without an explicit protected base, the guard refuses the
receipt and names its path. A receipt's self-declared `base_commit` is replay
evidence; it does not select the trusted review base.

Admission verifies the complete replayed transaction against that base:
receipt, rewritten primary and cascade importers, their replacement manifests,
and every live postimage must agree. The authoritative Git change set must
match the transaction exactly. Diff mode and the `changed_files` API enforce
the same admission even when the caller supplies a selected path list; omitting
a receipt or cascade path cannot make a partial transaction acceptable.

To admit a new receipt, the selected base must be its protected pre-migration
commit. A base that already contains the receipt cannot admit it as a new
transaction.

Once a migration lands, its receipt is settled history. With a protected base
that already contains the receipt, `--all` checks that the receipt is byte for
byte unchanged in Git and on disk, replays it against its own `base_commit`,
and then judges the rest of the tree under the ordinary guard rules: every live
manifest, including the migration's replacement manifests, must still verify.
A later tree can therefore pass `--all` with any protected base at or after the
landing commit. Editing or removing a historical receipt is still refused, and
so is a changed replacement manifest that does not introduce a new receipt. A
second migration planned on a landed one is admitted as its own exact
transaction against its own pre-migration base.

This rests on the `--base-ref` contract above. The guard settles every receipt
already in the base the caller names, so the base must be the protected
commit CI takes from its trusted review or dispatch context, never a ref the
change under review can choose. With `--base-ref HEAD`, every receipt in the
tree is settled and no exact-transaction check runs. The guard still replays
each settled receipt and verifies every live manifest, including migration
manifests by deterministic replay, so that base admits nothing inconsistent.
But it no longer proves that the tree's changes landed as whole transactions.
