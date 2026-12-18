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
  and needs the same reviewed decision as a gained one. The command prints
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
  example). The lineage continues and stays outside generator ownership.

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
generator owner nor an earlier migration with a kind (a pin refresh or a
manual v5 manifest, for example), a verified v5 owner beside an old-layout
record, and every non-generator state under plans v1 and v2.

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
