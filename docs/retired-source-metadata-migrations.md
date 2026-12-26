# Retired source metadata migrations

`migrate-retired-source-metadata` performs a deterministic, base-bound metadata
migration through the existing protected apply signer. It does not generate
rules or establish source fidelity. Normal repository validation, independent
review, and publication checks still apply.

The exact plan contains `schema_version`, an immutable `base_commit`, and an
explicit `modules` array. The hosted workflow accepts this plan through
`source_bundle_json`; generation and dependent-repair inputs cannot be mixed
with it. The dispatched RuleSpec reference must equal the plan's base commit.

The command `migrate-rule-end-date` uses the same receipt, owner states and replay
for another edit: [an end date for signed rules](rule-end-date-migrations.md).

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
  path. The indentless block list (`    - path`) is admitted as well as the
  indented one.
- A list with one path that is the ancestor of every other listed path takes
  that ancestor as its `corpus_citation_path`, as under v1. Under v3 the child
  paths are kept in `checked_paths` by the same rules. V1 and v2 drop them
  when the module has no record.
- A list without such an ancestor spans units. V3 then requires that the
  first listed path is a unit that the module's own rules cite: the source of
  at least one proof atom (`proof.atoms[].source.corpus_citation_path`) must
  equal it. A `corpus_citation_path` key elsewhere under `rules`, for example
  in a note, is no proof binding and does not count. A module whose
  rules cite no unit, or cite only other listed units, is refused. Its primary
  citation needs a reviewed decision; the tool does not choose one. The
  receipt records the units that the rules cite (`rule_cited_paths`).
- V3 refuses to remove a `values` history that the module does not restate:
  each removed entry must name exactly one `kind: parameter` rule of the same
  module. A removed entry carries no date, so it is compared with the latest
  version of that rule only (the one greatest `effective_from`). An earlier
  version never satisfies the proof. A table compares as a whole. A number
  matches only a number or a formula that is one ASCII numeric literal; a
  null never matches. The receipt records the matched date for each entry
  (`removed_values_versions`). A `values` block that contains a comment or a
  `#` character is refused.
- V1 and v2 remove a `values` history with no proof: they record the removed
  mapping and its text in the receipt and compare nothing with the module's
  rules. Use v3 for every new plan. V1 and v2 stay accepted so that landed
  receipts replay.
- V3 states the neutrality proof twice, by two methods that share no parsed
  object. First, the constructed document must equal the expected structure.
  Second, both byte strings are composed again as YAML nodes, and every node
  outside `module.source_verification` must have the same tags, order and
  scalar text as the base.
- On the signed path, each primary path that v3 promotes from a plural list
  must be its own exact row in the bound corpus release. The resolver's
  parent-row lookup is off: a path that only a parent row contains is
  refused. The receipt records the release (name, content digest, selector
  digest) and, for each promoted primary, the resolved path, the row id and
  the stored body digest (`corpus_binding`). A replay has no corpus, so the
  guard checks the shape and coverage of this record and that it is present;
  the receipt identity and the signed manifests bind its bytes. A dry run has
  no corpus and writes `corpus_binding: null`; the guard refuses a signed
  manifest that binds such a receipt.

- A number of a migrated plural module is checked against the unit that its
  own rule cites (owner decision, Pavel, 2026-12-17). The validator's numeric
  grounding check reads, for each number, the module source (the primary) and
  the evidence of the proof atom at the number's own path. An atom with table
  cells or an excerpt counts as explicit evidence, and the validator does not
  then read the cited unit. For a module that this command wrote, one more
  rule applies: when the module has the record
  `upstream_source_check.status: plural_citation_history` beside one
  `corpus_citation_path`, an atom that cites a unit of that record's
  `checked_paths` also gets the text of that unit as evidence for its own
  path. So a table on the second listed page stays grounded when its own rule
  cites that page. The rule is positive and has no fallback: a number that
  only another listed unit states, a rule with no atom at the number's path,
  an atom that cites a unit outside the list, and a listed unit with no text
  in the corpus input all ground nothing. Every module without that exact
  record gets the same issues as before, from `validate`, the encoder CI gate
  and the waiver audit; on rulespec-us main no module has the record. Known
  limit: the module stays one module for two pages; per-page modules come
  later through the replacement lane. Only this command writes the record:
  the encode path refuses every candidate whose module carries it ("is
  written by the retired source metadata migration only"): a model result of
  any backend value, a promoted candidate and a tests-only repair (the digest
  that those two carry is the digest of the candidate itself) and a manifest
  refresh (a module that this command wrote is covered by a migration
  manifest, and a refresh takes only a model apply manifest, so no real
  refresh meets it). One result is not refused: a reviewed repair, which is
  held to its registered postimage. A registered patch may declare a
  `module` change, so a reviewed repair can add the record; only the code
  review of the patch registry stops that (known residual). The validator
  reads the record from the module alone and does not look for a migration
  receipt.
- On the signed path, one primary citation must not make a number
  ungrounded. A plural list let every listed unit ground the module's
  numbers. The command runs the validator's scoped grounding check twice for each
  promoted module: on the base bytes with the text of all listed units as the
  module source, and on the migrated bytes with the text of the primary. A
  finding that only the second run has refuses the module: it needs a
  reviewed decision (one module for each unit, or a waiver). The check reads
  the bound release and calls no model. A dry run has no corpus and does not
  run it. A replay does not repeat it.
- On the signed path, no changed module may gain a validator finding of any
  check. The numeric check above reads one check. The validator reads no
  module source text from a plural list, so every check that reads that text
  is silent on the base bytes and can report on the migrated bytes. The
  command therefore runs the whole CI stage of the validator that needs no
  rules engine (`static_ci_findings`) on two scratch copies of the checkout:
  the base tree, and the base tree with every planned file. It does that for
  every file that the migration changes, the importers with rewritten pins
  included. A finding is identified by its typed check id, subject and
  expected value, or by its message when it has no type; the name of the
  module's own unit is left out, so "no text of `<no unit>`" and "no text of
  `<primary>`" are one finding. A gained finding refuses the whole plan.
- A finding that the migrated module no longer has refuses the plan too,
  unless the retired layout explains it. Four explanations are accepted, each
  only on a migrated module. The fourth (`own-unit-grounding`, owner decision
  of 2026-12-17): an "Ungrounded generated numeric literal" finding on a
  module whose plural list is removed, when the unit that the number's own
  rule cites states the number. The validator reads no text for a plural
  list, so on the base bytes it reports each number whose atom has table
  cells; on the migrated bytes it reads the units. The command proves each
  such number with the validator's grounding function and no module source
  text: only the proof atom at the number's own path can ground it, only the
  listed units are read, and a number that the module writes in several
  places is explained only when every place is grounded. A module with an
  atom that has an excerpt, a quote or a table and cites no unit gets no such
  explanation: the validator accepts that evidence as written, and no listed
  unit is known to state it. A "Numeric source
  required" finding (a module with no numeric evidence at all on the base) is
  not explained. The first three: the two findings that the layout causes ("Plural
  corpus source paths are not supported" and "Rule source locator required");
  a finding of the check `proof:source-evidence/excerpt-required` that names
  the missing unit of a module whose plural list is removed (a finding of
  another check with the same words is not explained); a "Source verification
  value missing" finding on a module whose
  `values` are removed. Any other finding that goes is a validator result that
  the one primary changed (a check that its text now satisfies or exempts)
  and needs the same reviewed decision as a gained one. One case on an
  importer that is not a migrated module (`cascade-rekeyed-stale-pin`, owner
  decision of 2026-12-18): a pin that is already stale on the base keeps its
  bytes, because the cascade rewrites only current pins, so its "Proof import
  hash mismatch" finding names the target module's new hash as the expected
  value. The gained and the gone findings are accepted as one finding only
  when the declared hash is unchanged, the expected hash moves exactly along
  the one cascade pair (base hash to replacement hash) that the receipt
  records for the same target module, and, with the expected hash masked,
  the module's base and migrated finding sets are the same multiset (by
  finding identity, as the gate compares findings everywhere). A
  typed finding, another message, a finding more or less, a pair of another
  target or a target with two pairs still refuses the plan. The rule adds no
  receipt field and no waiver operation: the module's waiver outcome still
  changes, so its ledger entry needs a `consume` of an approved pending
  record. The command prints
  each accepted one with its explanation in `validator_finding_changes`. The
  field is `null` for a dry run and for a plan before v3, which are not
  compared. The static checks of the companion cases (exception coverage,
  zero branches, derived and judgment outputs, input assignments) are part of
  the comparison: `validate` runs them only when the module compiles, and the
  comparison runs them on the cases as written, because some read the module
  source text. The compile result and the executed companion tests are not
  part of the comparison: it runs no engine, no oracle and no model. A replay
  does not repeat it.
- The guard compares the release in `corpus_binding` (name and content
  digest) with the corpus release that the receipt's own base commit pins in
  `.axiom/toolchain.toml`.

The v3 schema is `axiom-encode/retired-source-metadata-migration-plan/v3`; its
receipt uses `axiom-encode/retired-source-metadata-migration-receipt/v3`. The
receipt has the top-level field `corpus_binding` and records
`added_checked_paths`, `created_upstream_source_check`,
`removed_values_versions` and `rule_cited_paths` for each primary. V1 and v2
receipts replay unchanged.

Still refused under v3: a plural list with a `source_sha256` (the aggregate
identity is ambiguous), repeated or non-canonical listed paths, a flow-style
`checked_paths` list, a `checked_paths` list with a comment after any item or
a comment or blank line between two items, and a record that is not exactly
`status`, `checked_paths` and `rationale` with string status and rationale.

## Owner states (plan v3)

Plans v1 and v2 require that every changed file has exactly one verified v5
generator owner at the canonical position. A v3 plan also admits four other
owner states. Each one is bound in the receipt (`files[].prior_manifest.kind`)
and in the signed manifest (`prior_manifest.kind`):

- `legacy`: the only owner records of the module are historical v1 manifests.
  A v1 manifest carries an HMAC that the guard does not verify, so no field of
  it is read as authority. The rule is structural: strict JSON, the v1 schema
  label with the v1 signature shape, no lineage field of the signed lane, and
  at the canonical position `applied_files` equal to the exact base bytes of
  the module and its companion.
- `old-layout`: no owner record at the canonical position, and one or more
  v1 records at old-layout positions (see below). These records are stale by
  their position. Each must have the v1 shape and name only files of this
  module, but none is required to bind the current bytes. The migration
  deletes them.
- `absent`: no manifest at any owner position names the module.
- `migrated`: the owner is the verified manifest of an earlier migration that
  itself has one of these kinds (an importer that two plans rewrite, for
  example), or the verified manifest of a pin refresh (the owner of a module
  whose `hash:` pins a reviewed replacement refreshed). The lineage continues
  and stays outside generator ownership.

Old-layout owner records (`<jurisdiction>/.axiom/encoding-manifests/...` and
the historical-root position `.axiom/encoding-manifests/<path without
jurisdiction>`) that cover the module are deleted in the same transaction,
because the guard refuses a canonical owner beside such a record. The receipt
binds the layout, path, content digest and size of each deleted record
(`prior_manifest.superseded`). A record that also names a file of another
module is refused.

The publication slice (`prepare_retired_source_metadata.py`) admits exactly
these deletions and no other. A deleted path must be a record that the
receipt binds, its base blob must be a regular file with the bound digest and
size, and its Git status must be `D`. A deletion that the receipt does not
bind, a bound record that is still present, and a rename (one deletion and
one addition) are refused. The inventory lists each deletion with status `D`
and the digest of the deleted base bytes; the committed tree must not hold
the path.

A migration manifest with a `kind` never counts as a generator owner, whatever
its embedded v1 manifest names. The guard admits its files through the
protected-content gate only in the change that introduces the receipt, after
the exact-transaction replay has proved that each file is the deterministic
metadata-only rewrite of its base bytes. Once the receipt is in the protected
base the files are refused again as files that no generator owns. A later edit
of such a file needs a generator owner like any other file.

Still refused: two canonical-directory manifests that name one file, a v1
owner whose hashes differ from the base, a verified v5 owner that is neither a
generator owner nor an earlier migration with a kind nor a pin refresh (a
manual v5 manifest, for example), a pin refresh whose own proof fails at the
base, a verified v5 owner beside an old-layout record, and every non-generator
state under plans v1 and v2.

### What may change a migrated module (owner decision of 2026-12-16)

A migration changes no rule, so a module with a v1 owner keeps the lock of a
v1-owned module after it. The guard verifies the migration
manifest at the protected base (it is an ordering authority and its claims
are obligations for the head). A migration manifest whose first owner state
is `legacy` may be displaced only by:

- another metadata migration whose signed manifest names the exact base bytes
  of that manifest (`prior_manifest.path` and `prior_manifest.sha256`, kind
  `migrated`), or
- a lane that replaces a v1 owner by its exact base bytes (the legacy
  replacement lane and its dependents, a reviewed replacement receipt, a pin
  refresh).

A plain re-encode with a generator manifest and a swap of only the manifest
are refused. An unchanged migration manifest needs nothing.

Only a module that was locked before its migration is locked after it (owner
decision of 2026-12-16). The lock holds for a module whose first owner state
is `legacy`: it had a canonical v1 owner, and a plain re-encode of it is
refused before the migration too. A module whose first owner state is `absent`
or `old-layout` is not locked: a plain signed re-encode of it is admitted
before the migration (for `old-layout`, with the deletion of the stale
record) and stays admitted after it. A chain of migrations (kind `migrated`)
takes the answer of its first owner state. The choice is one constant,
`RETIRED_SOURCE_METADATA_LOCKED_FIRST_OWNER_KINDS` in `cli.py`; tests cover
this value and the value that locks all three states.

A pin refresh changes no rule either, so the same holds for it
(`_base_owner_lock_issue`): the canonical owner that it superseded is read at
its recorded base, and a module that was locked there stays locked, also after
a migration of the refreshed module.

The legacy replacement lane finds the owner of a migrated module: after the
migration exactly one owner record exists, at the canonical position. That
lane's planner accepts only the two historical v1 owner classes today, so it
does not yet plan a replacement whose base owner is a migration manifest.
Until that lane has an owner class for it, a migrated module changes only
through another metadata migration or the reviewed replacement and pin
refresh lanes.

A migration manifest without a `kind` (the owner was a verified generator
owner) is an ordinary predecessor: the module stays generator-owned and a
later generator manifest may displace it.

## Waiver ledger transition (plan v3)

A migrated module that has an active record in `known-validation-gaps.yaml`
fails in another way after the migration, or passes. The waiver audit then
refuses the unchanged ledger. A v3 plan may therefore carry one
`waiver_transition` section. The transaction then also writes the ledger and
the `validation_waiver_set_sha256` line of `.axiom/toolchain.toml`. Both
postimages are computed from the base blobs; no ledger bytes are supplied.

```json
"waiver_transition": {
  "schema": "axiom-encode/migration-waiver-transition/v1",
  "base_ledger_sha256": "<sha256 of the base ledger>",
  "operations": [
    {"path": "...", "operation": "retire", "base_fingerprint": "sha256:...",
     "post_fingerprint": null, "base_outcome": null, "post_outcome": null,
     "removed_findings": []}
  ]
}
```

One operation per changed file that has a waiver, sorted by path:

- `retire`: the file passes after the migration. The entry is removed. Only an
  entry with an active record and no pending record can be retired.
- `reduce`: the file still fails and no finding is new. The plan carries the
  canonical base outcome and post outcome. The base outcome must hash to the
  base active fingerprint, the post outcome to the new fingerprint, and each
  post finding must be a base finding of the same validator, counted with
  multiplicity (companion failures the same). Only the fingerprint line of the
  active record changes; owner, issue, expiry and a pending record stay.
  `removed_findings` must equal the difference of the two outcomes. Both
  outcomes must have a shape that `validation-waivers fingerprint` can emit: a
  failing validator has an error or an issue, the validation result agrees
  with its validators, a companion that does not pass lists each failure, and
  an absent companion has no result. The companion must be the same file,
  must still pass if it passed, and must not run fewer cases. A validator
  error counts as a finding on both sides. The measured outcome of a failing
  validator names one of its own listed findings as the error; a post error
  that is not one of the post validator's listed findings is refused (an
  errored validator is not a measured subset), and a base error that is no
  listed finding and is gone is a removed finding. This shape rule catches
  the compile crash (its error is the exception, its issue a wrapped
  message) and an oracle or reviewer crash (no issue). It cannot catch a CI
  crash: the pipeline gives the crash text as the error and as the one issue,
  the shape of one measured CI finding, and the bound outcome keeps no more.
  So the lane measurement reads two structural marks, which are no part of
  the outcome or its fingerprint. The pipeline sets
  `ValidationResult.details["validator_crashed"]` when the CI step raises,
  and on the compile or CI step when a code site of the step finds that the
  engine or the composer did not judge the module: a test case that timed
  out or could not be started, a composer that is missing, not executable,
  timed out, could not be started or gave no output file, and a compile
  that returned no artifact payload. A nonzero exit of the engine or the
  composer is a measured finding and is not marked. And an issue of the typed check
  `compile:rules-engine/crashed` means that the engine could not be run
  (the CI step reports a crash of its own engine compile that way, with the
  shape of one measured finding). The
  lane refuses a `reduce` whose measured post side has a validator with
  either mark, or whose measurement does not report crashed validators. The
  guard and the audit read only the receipt and the fingerprints; for this
  they trust the lane measurement. Known residual: the companion run has
  no crash mark. A companion case that raises is recorded as a companion
  failure with the exception text, the same channel that the case runner
  uses for a deliberate case refusal, and a companion compile that the
  engine could not run is recorded as a failure with its error output. So
  either, with the same text on both sides, reads as an unchanged companion
  failure and does not refuse a `reduce` (follow-up: axiom-encode#2652). A
  validator that joins several issues into one error (`amendment_timing`)
  reads as errored with two or more issues and is refused; no waiver
  outcome holds it today, because `validation-waivers fingerprint` gives the
  pipeline no amendment documents.

  `reduce` rewrites `active.fingerprint` of a record that the owner approved.
  It needs no pending record and no owner step in the ledger. The proof is
  only this: the post findings are a strict subset of the base findings. A
  person still approves two things: the rulespec pull request that carries
  the migration and its ledger, and the bump of the verifier pin.
  The owner approved this rule on 2026-12-17, on the condition that the
  subset proof refuses the outcome shapes above and compares the companion
  cases. Known limit: nobody checks that a removed finding was removed for a
  correct reason.
- `consume`: the post fingerprint equals the pending record that the owner
  staged on the protected base in a waiver-only pull request. The entry
  becomes that record. An expired pending record is refused.

Anything else refuses the whole plan: a finding that the base outcome does not
hold (a changed value in a finding is a new finding), a validator that did not
fail on the base, a base fingerprint that is not the ledger's active record, an
operation for a path that the migration does not change, a section on a v1 or
v2 plan, or a section whose `base_ledger_sha256` is not the base ledger.

The plan is part of the receipt, so the receipt binds every operation, both
fingerprints, both outcomes and the removed findings. The signed manifests bind
the digest of the computed ledger.

Before the lane keeps the transaction it validates every migrated file on the
installed tree. The measurement takes the inputs of `validation-waivers
audit`: `--axiom-rules-engine-path` (required), `--axiom-compose-path` and
`--rulespec-dependency-root`. The engine checkout must be a clean Git
checkout at the commit that the base pins in
`workflow_toolchain.axiom_rules_engine_ref` (`.axiom/workflow-toolchain.toml`);
another engine, a changed one, or a base with no pin refuses before a module
is measured. The command cannot prove that the composer and the dependency
roots are the ones of CI, so the audit in CI stays the proof: a ledger change
puts the audit in full scope. On the measured tree a file with an active
record in the computed ledger must fail with exactly that fingerprint, and
every other migrated file must pass. A `retire` of a file that still fails, a
fingerprint that is not the observed failure, and a waived file that the plan
does not name all roll the transaction back.

`guard-generated` and `validation-waivers audit` admit the ledger change only
in the change that introduces the receipt, and only when the ledger equals,
byte for byte, the base ledger with the receipt's operations applied. A ledger
line for any other path, a changed owner, issue or expiry, a ledger without
the toolchain digest, and a second ledger change that points at a landed
receipt are refused. The audit then compares every changed record with the
failure that it observes itself.

To build the section: run the plan with `--dry-run` in a scratch checkout, run
`validation-waivers fingerprint --json` on the changed files of the base and
of the scratch tree, and pass both results to
`validation_waiver_migration.build_waiver_transition`. Measure with the
verifier that repository CI runs; a fingerprint from another verifier is
refused by the audit.

Waived importers. A waived module that imports a changed file keeps its
bytes, but its observed outcome can change: the load failure of an import goes
away. The section may list such modules under `importers` (sorted paths, each
with an operation). The rules for an importer:

- The plan only names it. The tool reads its import closure from the base
  tree, as the engines read top-level `imports`, and refuses an importer that
  does not reach a changed file. Every replay of the receipt repeats the proof.
- Only `retire` and `reduce` are admitted, never `consume`. A `reduce` must
  leave a sub-multiset of the waived findings, as for a changed file.
- The lane measures every waived importer of the changed files, named or not.
  One that still fails must show exactly the fingerprint of its record in the
  computed ledger; one that passes must be retired by the plan. An importer
  whose failure text changes, or that gains a finding, cannot have an
  operation, so the whole plan is refused. Take the cause out of the plan, or
  land the change that removes it first.
- A change that also modifies a named importer is refused.
- A waived module that cannot be read (it does not parse, or it reaches a
  module that does not parse) has imports that cannot be followed. It counts
  as a reader of every changed file and is measured for every plan.

Not covered. The lane measures the waived modules whose import closure, read
from top-level `imports` of the base tree, holds a changed file. Other readers
of a changed file are outside that set:

- a waived module that reads a changed file in another way than a top-level
  import (a proof pin with no import, a composition input);
- an importer with no waiver (it passes on the base; the lane does not
  measure it after the migration);
- an importer whose ledger entry has only a pending record;
- a module whose companion test, and not the module, imports a changed file.

A plan that names one of these as an importer is refused ("does not reach a
file that the migration changes", or no active record). For all four the
proof is the waiver audit of the pull request, which measures in full scope
when the ledger changes.

An entry block of the ledger ends at its last record line. A blank line or a
comment after an entry (also an indented one) stays where it is when the
entry is retired, reduced or consumed.

The refusals carry declared checks: `guard:waiver/migration-transition`
(guard), `validation-waivers:migration-transition/ledger` (audit) and
`migrate:waiver-transition/measurement` (lane measurement of a changed file)
and `migrate:waiver-transition/importer-outcome` (lane measurement of a waived
importer).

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
transaction against its own pre-migration base. It cannot rewrite a module that
the first one owns once the pin or the waiver ledger has moved: the lane then
cannot verify that owner.

A receipt binds the toolchain and the waiver ledger of its own transaction, and
a later change may move either file: a corpus re-pin, or a waiver landing. The
guard then verifies the settled receipt in the tree in which it landed, instead
of against the live files. It finds that tree itself, and refuses the receipt
unless all of these hold:

- The first-parent history of the protected base changes the receipt path in
  exactly one commit, and that commit holds the receipt's present bytes. The
  receipt and the change under review do not name the commit.
- The first parent of that commit is the receipt's `base_commit`, and its diff
  is exactly the transaction's change set.
- The migrated files, `.axiom/toolchain.toml` and `known-validation-gaps.yaml`
  in that commit are the replayed bytes: the plan's postimage, or the base bytes
  when the plan has no waiver transition.
- The change under review touches no file, companion, manifest or deleted owner
  record of the migration.

A new receipt, a receipt in a change that touches the migration's own files, and
every use outside `guard-generated` keep the comparison with the live files. The
checkout needs the history back to the landing commit; a shallow clone is
refused. The migration must land as one first-parent commit (a merge commit or a
squash): a landing spread over several commits never settles after a later pin or
ledger change.

The landing tree says nothing about a corpus release that the pin names later. So
after a re-pin the guard also asks the new release, for each migration manifest:

- A receipt binds the corpus row of each primary that it promoted from a plural
  list. The new release must hold that exact row with the same body. This also
  holds for a module that a later migration rewrote. If the text changed, the
  module needs a new encoding before the re-pin. A module whose first owner state
  is `legacy` is locked (see "What may change a migrated module"), so it blocks
  the re-pin until a lane that replaces a v1 owner can take it.
- A prior generator owner attests the text that it was encoded from. The
  attestation carry does not decide on a nested manifest, so the guard refuses the
  re-pin. Encode the module again on the present release and land that before the
  re-pin: the module then has an ordinary attestation, which the carry can decide
  on. A re-pin that also changes the module is refused.

An owner without an attestation (a legacy, old-layout or absent one) made no such
statement.

This rests on the `--base-ref` contract above. The guard settles every receipt
already in the base the caller names, so the base must be the protected
commit CI takes from its trusted review or dispatch context, never a ref the
change under review can choose. With `--base-ref HEAD`, every receipt in the
tree is settled and no exact-transaction check runs. The guard still replays
each settled receipt and verifies every live manifest, including migration
manifests by deterministic replay, so that base admits nothing inconsistent.
But it no longer proves that the tree's changes landed as whole transactions.
