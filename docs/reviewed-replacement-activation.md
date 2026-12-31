# Reviewed replacement lane: activation

Status: **the readers are on, the writer is off.** Switches 1 to 4 are `True`,
switches 5 and 6 are `False`. The table is checked by
`tests/test_reviewed_replacement_activation.py`.

| Switch | Shipped |
| --- | --- |
| `REVIEWED_REPLACEMENT_RECEIPT_ENABLED` | `True` |
| `PIN_CASCADE_ENABLED` | `True` |
| `UNIVERSE_VALIDATION_ENABLED` | `True` |
| `PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER` | `True` |
| `REVIEWED_REPLACEMENT_ENABLED` | `False` |
| `REPLACEMENT_SPLIT_ENABLED` | `False` |

This document lists the switches of the reviewed replacement lane, in the
order they are turned on, with what each one enables, what must be true first,
and the exact question for the owner.

## Two pull requests

The switches go on in two groups (decided 2026-12-23), with one move of the
rulespec-us pins between them:

1. **Readers:** switches 1 to 4 in one pull request. From then on the guard and
   the manifest readers accept a signed receipt and a signed pin refresh. No
   writer can make either: the admission, the writer, the derivation of a
   cascade and its publication all need switch 5. The group is safe before the
   pins move, because an older verifier still refuses both fields. In the same
   pull request the receipt readers, the admission and the run binding became
   signing-lane files (`version_provenance.SIGNING_LANE_FILES`).
2. **Pin move:** rulespec-us pins that version, for its guard and for its
   verifier. Without it the guard refuses a signed replacement.
3. **Writer:** switch 5 in a second pull request, after the pin move, after a
   whole-tree run of a real case finished on the hosted runner, and with a
   review publisher enrolled.

## How one switch is turned on

Each switch is a `Final[bool]` constant in one module, declared once, read at
call time, and never set by an environment variable, flag, dispatch input or
repository setting. The steps of a turn-on pull request:

1. Change the one line `NAME: Final[bool] = False` to `True`. Change the
   lines that state or pin the shipped value: the `SHIPPED` entry in
   `tests/test_reviewed_replacement_activation.py`, the table above, and the
   tests and status lines listed for that switch below ("Test lines to
   change"). No other behavior changes.
   The lists come from a scan for tests that pin a shipped value
   (2026-12-19). In the readiness file, a flip of any one switch fails exactly
   the tests that read `SHIPPED`, and they pass after the `SHIPPED`
   change (measured for each switch). The full test run of the turn-on PR is
   the final check: a test it shows that depends on the shipped value is a
   finding of that PR.
2. Run the full review cycle (PR discipline in `CLAUDE.md`).
3. Merge, then the automatic version bump.
4. Where the switch changes what the rulespec-us guard reads (switches 1, 2
   and 4), move both encoder pins of rulespec-us
   (`.axiom/workflow-toolchain.toml`: `axiom_encode_ref` for the guard, and the
   held verifier, `encoder_verifier_hold`) to that version. A pin that stays
   behind keeps a reader on the old encoder, which refuses the new fields. A pin move invalidates signed manifests that are not yet
   landed, so it goes in its own window.

`tests/test_reviewed_replacement_activation.py` is the readiness proof. Each
of its tests starts with every switch off and names the switches it turns on,
so it does not depend on the shipped values. It fails when a switch in a
`reviewed_replacement*.py` module is added without an entry here, or is
declared twice or written anywhere else in `src/` (assignment, `setattr`,
a `globals()` key, a loop or tuple target, a `global` statement; and no
string literal in `src/` equals a switch name; a name built at run time is
outside any static scan). It shows for each switch that:

- (a) off, every public function whose first statement is its module's switch
  gate (`GATE_FIRST_COUNT` in the test pins how many) refuses before it uses any
  argument, and the entry points that read GitHub make no read; a public
  function that calls a gate must call it as its first statement;
- (b) turned on alone, the switch opens no other gate;
- (c) on, each admission rule refuses its known-bad case.

The CLI side (the writer, the hidden `--replace` flag, the guard readers) is
behind the same switches. `tests/test_reviewed_replacement_receipt.py`
(`test_every_cli_reader_change_is_behind_the_switch`,
`test_every_cli_pin_cascade_use_is_behind_its_switch`) proves that.

## Switches, in order

### 1. `REVIEWED_REPLACEMENT_RECEIPT_ENABLED`

- Module: `src/axiom_encode/reviewed_replacement_receipt.py`.
- Enables: the guard and manifest readers accept the `reviewed_replacement`
  field of a v5 manifest and check it (shape, base digests and owner census,
  installation read set, persistent digests). No writer can produce one yet.
- Preconditions:
  - **Reviewer trust is live and required.** The code requires it: a
    replacement signing run refuses unless exactly one commit status
    `axiom/candidate-review` by an enrolled publisher
    (`auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS`) is on the exact
    candidate head, with state `success`, and its description is
    `replacement-sha256:` followed by the digest of the review record and of
    the replacement binding (the attestation member
    `replacement_review_binding`;
    `candidate_review_status.replacement_review_digest`). A status by any
    other account has no weight; two trusted statuses, another state, another
    digest and a status list that was not read to its end refuse. Where:
    `reviewed_replacement_run._trusted_review_status` in the run binding
    (preflight and root provisioner, which attests the status as
    `review_status` of `reviewed_replacement_run`) and in
    `revalidate_replacement_run` (the writer's recheck right before it signs,
    and the publication recheck), and the digest comparison in
    `cli._reviewed_replacement_bound_review`. The writer has no other review
    form: it requires `--require-review-record`, refuses `--require-review`,
    and refuses an attestation without the binding, so no replacement is
    signed without the digest comparison. A head with more than 300 statuses
    reads as incomplete and refuses (fails closed; anyone with write access
    can block a head that way). Tests:
    `tests/test_reviewed_replacement_hosted.py` ("The trusted review status")
    and `tests/test_reviewed_replacement_promotion.py`.
    The status reader, the publisher (#2543) and the gate (#2539) are on main.
    Owner-only steps that stay open: enrol
    the review publisher (a reviewed change of `TRUSTED_REVIEW_PUBLISHERS`,
    empty as shipped, so every replacement run refuses until then); run the
    publisher with its ledger on the review machine
    (`scripts/publish_candidate_review.py --replacement-binding`), or, for an
    enrolled GitHub App, the same command with `--through-app`
    (docs/automatic-promotion-signing.md, "The review status App").
    Reason: until then no reviewer attests anything. A person who can edit
    the PR body and dispatch the signing run can forge the review record and
    the binding without a model call (the same gap as in the new-module
    lane).
- After merge (step 4): rulespec-us pins the version that has the switch on;
  before that its guard does not run the readers.
- Known-bad proof: a receipt whose old primary or companion digest is not the
  bytes on main; a receipt whose applied files are fewer, more or other than
  the reviewed primary and companion.
- Owner ask: "Turn on the replacement receipt readers
  (`REVIEWED_REPLACEMENT_RECEIPT_ENABLED`) in one encoder PR, then move the
  rulespec-us encoder pin to that version? The `axiom/candidate-review`
  reviewer-trust status is live and required. No replacement can be written
  yet."
- Test lines to change: `tests/test_reviewed_replacement_receipt.py`
  `test_the_switch_is_on_and_pinned`; the status line in
  `docs/local-reviewed-replacements.md`, "Slices 3-4".

### 2. `PIN_CASCADE_ENABLED`

- Module: `src/axiom_encode/reviewed_replacement_pin_cascade.py`.
- Enables: with switch 1, the readers of a signed pin-refresh manifest. With
  switches 1, 3 and 5 as well, a replacement may also change the modules that
  pin the replaced module, but only by the derived `hash:` refresh.
- Preconditions: switch 1.
- Publication: the signing workflow stages every replacement, and packages a
  cascade, only through `verify_publication`, which needs switches 1, 2, 3 and 5
  (`docs/reviewed-pr-promotion.md`, "Pin cascade publication"). Known-bad
  proof: `tests/test_reviewed_replacement_pin_cascade_publication.py`.
- Known-bad proof: a cascade that edits an unrelated module, adds a module,
  changes a pinner beyond its `hash:` values, or misses a pinner; a pinned name
  whose rule name, entity, period or dtype changes; a pinned value that changes.
- Owner ask: "Turn on the pin cascade (`PIN_CASCADE_ENABLED`) in one encoder PR,
  in the same rulespec-us pin move as the receipt readers?"
- Test lines to change: `tests/test_reviewed_replacement_pin_cascade.py`
  `test_the_switch_is_on_and_pinned`; the status lines in
  `docs/local-reviewed-replacements.md` and
  `docs/reviewed-replacement-cross-jurisdiction.md` (section 10).

### 3. `UNIVERSE_VALIDATION_ENABLED`

- Module: `src/axiom_encode/reviewed_replacement_universe.py`.
- Enables: whole-tree validation: every module and program compiled on the
  base and the candidate tree, artifacts compared, every companion test run on
  both trees.
- Preconditions: the signing runtime has the program engine and the composer
  (on since 0.2.2424). The whole-tree run of a real case on the hosted runner
  (a loaded workstation did not finish one in 101 minutes) is a precondition of
  switch 5: until then nothing calls this validation.
- Known-bad proof: in `tests/test_reviewed_replacement_universe.py` (real
  engines); an importer that reads a changed rule name, entity, period or dtype
  is also refused by `replacement_check`, which the writer runs first.
- Owner ask: "Turn on whole-tree validation (`UNIVERSE_VALIDATION_ENABLED`) in
  one encoder PR? It runs only inside a replacement signing run."
- Test lines to change: none found (its tests set the value they need).

### 4. `PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER`

- Module: `src/axiom_encode/reviewed_replacement_pin_cascade.py`.
- Enables: owner decision F5 (2026-12-17). A pin refresh may supersede a
  pinner owner that does not count as generated (a v1 manual or
  deterministic-repair manifest), and may become the first owner of a pinner
  that has no owner manifest. The guard's protected-content gate then accepts
  such a pin-refresh owner.
- Preconditions: switches 1 and 2 (the gate reads nothing without them); the
  engine gate of the pin cascade.
- Known-bad proof (F5): with the decision on, a refresh whose new primary
  changes a value the pinner imports still refuses, over a manual, a
  deterministic or no owner; an owner whose coverage cannot be read or that
  also covers another file still refuses; an owner record that is neither
  generated nor a pin refresh still fails the guard's gate; a pin-refresh
  binding cannot relabel its prior owner class.
- Owner ask: "Turn on `PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER` (your decision
  F5) in one encoder PR? A hash-only pin refresh then replaces a manual or
  deterministic owner record of a pinner without a re-encode, and also becomes
  the owner of a pinner that has no owner manifest. Values the pinner reads
  must still be unchanged."
- Test lines to change: `tests/test_reviewed_replacement_pin_cascade_promotion.py`
  `test_the_owner_decision_is_on_and_pinned`; the status lines in
  `docs/local-reviewed-replacements.md` and
  `docs/reviewed-replacement-cross-jurisdiction.md` (section 10.1).

### 5. `REVIEWED_REPLACEMENT_ENABLED`

- Module: `src/axiom_encode/reviewed_replacement_admission.py`.
- Enables: the writer. A candidate PR that modifies one module on main at the
  same path is admitted and can be signed with a receipt.
- Preconditions: switches 1, 2 and 3; publication refuses every replacement
  while one of them is off. Switch 4 is an owner
  decision and is not needed for a canary whose pinners all have generated
  owners. Also needed: the generalist review in replacement mode
  with a review record that binds the old digests (slice 4, measured on
  EncodeBench by rule kind before its merge); the hosted workflow slice that
  carries the admission record into the runtime attestation (slice 5) and one
  dry hosted run; rulespec-us pins a version with switch 1 on (and switch 2
  when a cascade is to land, and switch 4 when a pinner of it has an owner that
  is not generated, because its guard reads the same constants).
  - **Signing-lane files.** Decide in the same pull request whether the other
    modules that decide a replacement run also become
    `version_provenance.SIGNING_LANE_FILES`: `auto_promotion_gate.py` (it holds
    the enrolled review publishers), `candidate_review_status.py`,
    `reviewed_replacement_review.py`, `reviewed_replacement_universe.py` and
    `runtime_attestation.py`. Without that, the older versioned commit can sign
    a replacement for up to 5 merges or 4 hours after a publisher was removed.
  - **Reviewer trust is still live and required** (checked again at turn-on):
    the writer enforces the `axiom/candidate-review` status of switch 1 (it
    rechecks the status list right before it signs and compares the digest
    with the review record and the binding), and a publisher is enrolled.
    This switch turns on the writer, which signs what a forged review record
    would carry.
- Known-bad proof: a candidate whose base is not the current main; old bytes
  that do not hash to the main blob; a change set that edits the old module
  and adds child modules (a thin parent in shape (i)).
- Owner ask: "Turn on reviewed replacement admission
  (`REVIEWED_REPLACEMENT_ENABLED`) in one encoder PR, with the first canary
  7 USC 2017(a) replaced in place? The `axiom/candidate-review`
  reviewer-trust status is still live and required."
- Test lines to change: `tests/test_reviewed_replacement_admission.py`
  `test_the_switch_is_off_and_pinned` and `test_the_document_states_the_switch`
  (with its "= False" line in `docs/local-reviewed-replacements.md`,
  "Slice 1-2"); `tests/test_reviewed_replacement_split_content.py`
  `test_shipped_switches_refuse_a_valid_split`;
  `tests/test_reviewed_replacement_split_value.py`
  `test_shipped_switches_refuse_a_valid_plan` (these two stay true while the
  split switch is off; change only their admission line);
  `tests/test_reviewed_replacement_hosted.py` `test_the_shipped_lane_is_off`;
  `tests/test_reviewed_replacement_pin_cascade.py`
  `test_the_switch_is_on_and_pinned` (its admission line).

### 6. `REPLACEMENT_SPLIT_ENABLED`

- Module: `src/axiom_encode/reviewed_replacement_split.py`.
- Enables: a replacement that removes one module and adds its paragraph
  modules (shape (ii)). Decision F2 (2026-12-17): a split deletes the old
  module; no thin parent.
- Preconditions: switch 5; the split receipt with one binding for N manifests,
  the split guard readers and the waiver retire for a deleted file (slice 6,
  a guard change that needs the owner's yes). Not needed for a shape (i)
  replacement.
- Known-bad proof: a split that keeps the old module, edited (a thin parent)
  or unchanged.
- Owner ask: "Turn on the split shape (`REPLACEMENT_SPLIT_ENABLED`) in one
  encoder PR, after slice 6 is merged?"
- Test lines to change: `tests/test_reviewed_replacement_split.py`
  `test_the_switch_is_off_and_pinned` and `test_the_document_states_the_switch`
  (with its "= False" line in `docs/local-reviewed-replacements.md`,
  "Split scope"); the two "shipped switches" tests named under switch 5.
