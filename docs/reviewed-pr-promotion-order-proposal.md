# Proposal: approve a promoted RuleSpec PR after validation, not before

Status: **Max accepted Option A's sign-first order on 2026-11-15 and left its
proposed policy, implementation and rollout details open**
([maintainer acceptance](#maintainer-acceptance-2026-11-15)). Tracking issue:
#2172.
This document changes no behavior, and the new order is not active.
`docs/reviewed-pr-promotion.md` remains the description of the live lane.

## The problem in one paragraph

Before #2301 the promotion lane admitted a candidate on one fact: a signing
owner approved its exact head. At that moment the candidate PR had no signed
manifest, so its required check failed and it showed no validation result.
`Reject unmanifested RuleSpec content` fails in the `shards` job of
`validate-rulespec.yml`; the matrix `validate` job needs `shards`, so GitHub
skips it, and RuleSpec validation, companion tests, proof checks and the
waiver ratchet do not run. The owner approved from a reading of the YAML
alone.

Observed on rulespec-us#2045 (head `cf1e5124`, two added files):
`validate / shards` fails at the guard, the matrix job is skipped, and the
required `validate / validate` context is red. The side checks that do run
(`engine-root-load`, rollback proof, toolchain, build) are green; none of them
executes the companion tests or the proofs.

<a name="current-order"></a>

## Order before #2301

| # | Step | Who | What a reviewer can see |
|---|------|-----|-------------------------|
| 1 | Local encode; open candidate PR against RuleSpec main | contributor | — |
| 2 | Approve the exact candidate head | enrolled signing owner, not the author | required check red, no validation result |
| 3 | Dispatch `targeted-signed-reencode.yml` | anyone but the approver | — |
| 4 | `production-signing` gate, then admission preflight, validate, sign | workflow | — |
| 5 | Draft signed PR opened **into the candidate branch**; merge it | workflow, then a person | no RuleSpec validation runs: Repository Checks trigger only for PRs into `main` |
| 6 | Candidate PR, now with the manifest, runs full CI | CI | green candidate PR |
| 7 | Merge the candidate PR | a person | — |

Facts about this order, as they were when this proposal was written. Since
#2301 step 2 is no longer required: admission rests on an enrolled owner's
dispatch (`docs/reviewed-pr-promotion.md`, "Admission basis"), and the lane has
no enforced control that needs a second account.

- The lane **enforced** no human review of the content other than step 2.
  The lane document asked for an independent review of the final head, but
  RuleSpec main requires 0 approving reviews and no code-owner review.
- Step 2 also rested on the least evidence.
- Admission bound the approval to the candidate head and to the head of
  RuleSpec main, and `revalidate_admission` rechecked both before validation,
  before signing and before publication. Each push to the candidate voided
  the approval. A merge to RuleSpec main invalidated an admission bound to the
  previous base, so a pending promotion could require a fresh approval.
- Admission ran inside the job that held the `production-signing`
  environment. A dispatch with no valid approval consumed a signing-gate
  approval first and failed after.
- The author could not approve and the approver could not dispatch. For a
  candidate that one enrolled owner authored, only the other enrolled owner
  could approve.

<a name="option-a-chosen-sign-first-approve-the-green-candidate-pr"></a>

## Option A: sign first, then approve the signed PR

| # | Step | Who | What a reviewer can see |
|---|------|-----|-------------------------|
| 1 | Local encode; open candidate PR | contributor | — |
| 2 | Dispatch promotion | enrolled identity at first; may be the candidate author (proposed answer 3) | — |
| 3 | Scope preflight, `production-signing` gate, validate, sign | workflow | — |
| 4 | Signed commit reaches the candidate branch; full CI on the candidate PR | workflow, CI | — |
| 5 | Approve the candidate PR; merge | enrolled signing owner, neither the author nor the dispatcher | green required check, validation and CI results, the manifest |

What changes:

1. **Admission no longer needs an approval.** This is more than one
   precondition in `reviewed_pr_admission.py`:
   - `revalidate_admission` compares live approvals with the provisioned ones
     at three points (`cli.py` before validation and before signing; the
     workflow before publication);
   - the root provisioner writes `approvals` (reviewer and review IDs) into
     the runtime attestation, which is the audit artifact;
   - the record's `purpose` string states an owner approval.
   All three must describe an unreviewed promotion truthfully.
2. **Every scope check stays, including the base binding.** Same repository,
   PR open and unmerged, base `main` at its current head, candidate strictly
   ahead, new primary plus companion only (optional reverse index), target
   paths absent from main, complete tree delta, regular blobs, branch tip
   equals head, no outstanding changes-requested review, central workflow run
   on encoder main. Scope is judged against the base tree, so the base must
   stay current. The cost of a moved main falls from "a new owner review" to
   "update the branch and dispatch again".
3. **Manifest**: a new field in a versioned signed manifest records what the
   signature attests, for example `review: none`, `origin: local-candidate`.
   The signature means "encoder main validated these exact bytes", not "an
   owner reviewed them". Verifiers must distinguish the two (proposed answer 1).
4. **A new merge gate** in the RuleSpec repository: a manifest with
   `review: none` lands only with an approval from an enrolled signing owner
   who is neither the candidate author nor the authenticated dispatcher. This
   gate does not exist today. Proposed answer 2 suggests details that
   maintainers have not settled: a trusted guard that branch protection
   requires. It binds to the
   approved content hashes over the complete final PR delta (primary,
   companion, manifest and any permitted reverse index), not to the head
   SHA, because "update branch" under strict protection creates a new
   head with the same content. An approval survives a base-only update only
   when the approved content and the permitted scope are unchanged.
5. **Preflight before the gate**: the scope preflight moves to a job that
   runs before the `production-signing` environment, so a refused dispatch
   consumes no gate approval.

What does not change: key custody, the `production-signing` gate, the
complete-source validation in the promotion run, attempt accounting, final
CI on the candidate PR, no automatic merge.

Risk that this option accepts: the signing key signs bytes that no owner
reviewed, and the single enforced human review of the content happens at the
merge gate of change 4. Option A must not ship without that gate, and
maintainers activate the sign-first order only once the gate enforces the rule
they settle for change 4.
Proposed answer 2 has branch protection require the gate; maintainers have
not settled that mechanism. In return, the approving owner sees validation
and CI results. Under proposed answer 2, a base-only update does not void the
approval while the approved content and the permitted scope stay unchanged.

## Option B (fallback): keep the order, make validation visible

Keep the approval before signing, but let the candidate PR show evidence:

1. Two guards must let an unmanifested **new** module pair through to
   validation on a pull request: the `shards` pre-check and the supervised
   `Reject manual RuleSpec changes` step (`axiom-encode guard-generated`),
   which sits in the `validate` job before YAML validation, companion tests
   and proofs, and is the authoritative one.
2. A separate required job reports provenance (`awaiting signed manifest`),
   so the PR still cannot merge.
3. Admission additionally requires the validation job green at the approved
   head.

The owner then approves a PR whose only failing check is provenance. This
keeps the present meaning of the signature. It also keeps the approval that
each main merge voids, runs the full CI twice per rule (before and after
signing), and weakens two guards whose purpose is that unmanifested content
goes no further.

## Questions for a maintainer decision

On 2026-11-15 Max accepted Option A's sign-first order over Option B
([maintainer acceptance](#maintainer-acceptance-2026-11-15)). He left the
proposed policy, implementation and rollout details open, including the points
that section lists. The agent-proposed answers below describe one approach.

1. Is a signature over validated but unreviewed bytes acceptable when the
   manifest says so? Max accepted signing validated bytes before an
   independent, content-bound approval of the signed PR. Maintainers have yet
   to settle what the manifest records and which reviewer qualifications the
   guard enforces.
2. Where does the merge gate live: branch protection on RuleSpec main
   (required code-owner review; today `required_approving_review_count` is 0),
   or a guard step that reads the reviews the way admission does today? Only
   the second can bind to content digests and to the enrolled-identity list.
3. Who may dispatch a promotion in Option A: any collaborator or only
   enrolled identities? This sets the load on signing compute and on the
   `production-signing` gate.

<a name="maintainer-decisions-2026-11-12"></a>

## Agent-proposed answers (2026-11-12)

An agent posted [these answers](https://github.com/TheAxiomFoundation/axiom-encode/pull/2173#pullrequestreview-5877972088)
under @MaxGhenis's account on #2173. They propose Option A for promotions after
the first production canary. On 2026-11-15 Max accepted Option A's sign-first
order. He left open the answers themselves and the proposed policy,
implementation and rollout details (next section).

1. **Signature scope (question 1): yes.** The signing service may sign
   validated, unreviewed candidate bytes when a versioned signed manifest
   explicitly records that scope. Verifiers must distinguish validation from
   owner approval. Protected signing, authoritative-source validation, attempt
   accounting and final CI stay.
2. **Merge gate (question 2): a trusted content-bound guard, required through
   branch protection.**
   - Its code and the enrolled identities load from protected policy.
   - The required check is bound to its trusted publisher.
   - It checks the complete final PR delta, canonical paths, approved content
     hashes, live effective reviews and current-head CI.
   - It is deployed and enforced before the pre-sign approval is removed.
   - An approval is retained across base-only updates only when the approved
     content and the permitted scope stay unchanged.
   - The final approver is independent of both the candidate author and the
     authenticated dispatcher.
3. **Dispatch (question 3): enrolled identities at first.** An author may
   dispatch their own candidate. A different enrolled owner gives the final
   approval. Broader dispatch is revisited after the pilot, with explicit
   limits on compute and on approval load.

These proposed constraints guide implementation. Beyond the direction in the
next section, they await maintainer acceptance, and they do not authorize
activation.

<a name="maintainer-acceptance-2026-11-15"></a>

## Maintainer acceptance (2026-11-15)

On 2026-11-15 Max accepted the sign-first order: the signing service signs
validated candidate bytes first, one independent, content-bound approval of the
signed PR follows, and activation waits for the enforcing guard and key
protections.

His acceptance covers the direction. These points stay open:

- question 3, who may dispatch a promotion;
- the key mechanism and its complement;
- the detailed guard constraints in proposed answer 2;
- activation of any switch or key, and approval of any specific pull request;
- any signing run and any approval in the `production-signing` environment,
  each of which needs its own authorization.

## Sequence

1. The first production canary (rulespec-us#2045) ran to completion on the
   order before #2301; it merged on 2026-11-13.
2. Build the merge gate that maintainers agree on, pass its adversarial tests,
   and enforce it before activation.
3. Activate the sign-first order only when all three of these hold:
   - maintainers have made the merge gate's check required on RuleSpec main,
     and the gate enforces the independent, content-bound approval requirement
     and the guard details that maintainers agree on;
   - Max has chosen the key mechanism and its complement, maintainers have
     implemented them, and a fresh independent review has verified the whole
     key-exposure set (`docs/merge-guard-key-protection.md`);
   - a maintainer has approved activation as a separate step.

   Until then, follow `docs/reviewed-pr-promotion.md`.
