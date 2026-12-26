# Content-bound merge guard

Status: **design, not decided; nothing is active.** This document and the
evaluator in `src/axiom_encode/content_merge_guard.py` implement no gate. No
workflow runs the evaluator, no check run is written, no GitHub App exists, no
branch protection changes, and no manifest writer knows the schema the
evaluator parses. A reader for that schema exists
(`src/axiom_encode/applied_manifest_v6.py`, change 2 of §8) and is switched
off: `V6_READER_ENABLED` is `False`, so every verifier refuses a v6
manifest. Every promotion still uses the order in
`docs/reviewed-pr-promotion.md`. Tracking issue: #2172.

The design follows the agent-proposed answers in
`docs/reviewed-pr-promotion-order-proposal.md`. An agent posted those answers
under @MaxGhenis's account. On 2026-11-15 Max accepted their direction, the
sign-first order, and left the answers themselves open (that document's
"Maintainer acceptance" section). Beyond that direction, D1, D2a-D2f, D3 and
Seq. identify proposed constraints throughout this design and related source
comments, not maintainer acceptance. Platform claims that were not confirmed
are marked **[check docs]**.

## 1. What exists today

Verified against `main` at `eb98f8d7` (after #2194).

- **Admission** (`src/axiom_encode/reviewed_pr_admission.py`):
  - Enrolled identities by numeric id: `TRUSTED_SIGNING_REVIEWERS`.
  - Fixed origin, no proxy, no redirects, bounded reads: `github_json`,
    `_pages`.
  - Complete tree delta: `_leaf_entries` and `_require_immutable_delta`.
  - Effective reviews: `_approved_reviews`. It requires an approval on the exact
    head, excludes the PR author by id and the dispatcher by login, and refuses
    on a `CHANGES_REQUESTED` from any account. Since #2301 this approval is
    required only while `OWNER_APPROVAL_REQUIRED` is `True`. It is `False`:
    admission rests on an enrolled owner's dispatch, and only the
    `CHANGES_REQUESTED` refusal still applies
    (`docs/reviewed-pr-promotion.md`, "Admission basis").
- **Admission is rechecked at three points**: twice in
  `cmd_promote_reviewed_candidate` (`revalidate_admission` before validation and
  before signing), and in `scripts/prepare_reviewed_pr_promotion.py
  verify-publication` before publication. Under the owner-dispatch basis now in
  force, each recheck verifies the protected run, the enrolled dispatcher, and
  the candidate PR and its exact head. It compares the PR base with the
  provisioned base and live `main` and rechecks the live `CHANGES_REQUESTED`
  veto. The admission has no approving review to compare.
- **The preflight runs inside the gated job**: `prepare_reviewed_pr_promotion.py
  prepare` is a step of job `encode` in `targeted-signed-reencode.yml`, which
  holds `environment: production-signing`.
- **Manifest schema**: one constant, `APPLIED_ENCODING_MANIFEST_SCHEMA =
  "axiom-encode/applied-rulespec/v5"` (`cli.py`). Readers compare by equality.
  The promotion contract is `_REVIEWED_CANDIDATE_MANIFEST_FIELDS`, with a
  per-file waiver variant.
- **`notary-guard`** (`notary/merge_guard.py`) is a generated-file lineage guard
  for activated notary lanes. It returns 78 when `.axiom/notary/consumer.json` is
  absent at the base. It never reads reviews. The new guard is a sibling, and
  `merge_guard.py` stays unchanged.
- **`rulespec-us` main protection** (read live on 2026-11-12): required check
  `validate / validate` with `app_id: 15368` (GitHub Actions), `strict: true`,
  `enforce_admins: true`, `required_approving_review_count: 0`,
  `require_code_owner_reviews: false`, `dismiss_stale_reviews: false`.
- **The required check is not publisher-bound today.** Any Actions job named
  `validate / validate` satisfies app 15368, and the workflow that produces it
  runs on `pull_request`, so the pull request's own copy of the caller runs.

<a name="2-binding-decisions-and-where-each-lands"></a>

## 2. Proposed constraints and where each lands

| # | Proposed constraint | Design element |
|---|---|---|
| D1 | "The signing service may sign validated, unreviewed candidate bytes when a versioned signed manifest explicitly records that scope. Verifiers must distinguish validation from owner approval." | §5: schema v6 with `attestation_scope` |
| D2a | "Its code and the enrolled identities load from protected policy." | §4: guard code and identity list on encoder main |
| D2b | "The required check is bound to its trusted publisher." | §4: dedicated GitHub App, required with its `app_id` |
| D2c | "It checks the complete final PR delta, canonical paths, approved content hashes, live effective reviews and current-head CI." | §3 steps 1-7 |
| D2d | "It is deployed and enforced before the pre-sign approval is removed." | §8: changes 1-5 before change 6 |
| D2e | "An approval is retained across base-only updates only when the approved content and the permitted scope stay unchanged." | §3 step 5 |
| D2f | "The final approver is independent of both the candidate author and the authenticated dispatcher." | §3 step 6 |
| D3 | "enrolled identities at first. An author may dispatch their own candidate. A different enrolled owner gives the final approval." | §3 step 6; §5 |
| Seq. | "Build the merge gate that maintainers agree on, pass its adversarial tests, and enforce it before activation." | sections 7 and 8 |

## 3. Binding an approval to content

Three options were considered.

| Option | Verdict |
|---|---|
| (a) Tree comparison: an approval on commit C counts if the guarded blobs at C equal those at the current head | **Recommended; implemented by the evaluator** |
| (b) Approver states digests in the review body | Rejected: an agent can paste them, humans mistype them, and it adds no binding that (a) lacks |
| (c) Separate signed approval artifact | Rejected for v1: needs per-owner keys and custody, and would run under the same sessions as the GitHub identity. Revisit if the §9 residual risk is judged too high |

### Algorithm `evaluate(repository, pr, fetch=...)`

This is what `content_merge_guard.evaluate` does. `repository` is a short name
such as `rulespec-us` or `rulespec-us-tn`. Every read is live and goes through
the injected `fetch`. Any error, truncation or disagreement gives `fail`. The
function never raises. A verdict is `pass`, `fail` or `not_applicable`, with a
reason code and evidence.

1. **PR identity.** Read the PR and take its head `H` and branch. Reuse
   `_pr_identity`: open, unmerged, same-repository head, base `main`. Let `B` be
   the live `main` tip. `compare(B...H)` must be `ahead` with merge base `B`.
2. **Complete delta.** Read the complete trees of `B` and `H` with
   `_leaf_entries`. `Δ(H)` is their leaf delta.
3. **Applicability, from paths and modes only.** The guard stands aside in two
   cases and no other. No label inside a file that the PR supplies is trusted
   for either.
   - Any added or modified leaf that is not a regular `100644` blob, anywhere:
     `fail`.
   - **Allowlist.** Every delta path is exactly one of `README.md`, `LICENSE`,
     `LICENSE-CODE`, `NOTICE`, `.gitignore` at the repository root:
     `not_applicable` (`no_guarded_content`). The list is encoder policy
     (`UNGUARDED_ROOT_FILES`), matched on the whole path. Every other path is
     *guarded*: every jurisdiction directory at every depth and root name,
     `programs/`, all of `.axiom/`, all of `.github/`, the root ledgers
     (`known-*.yaml`, `oracle-coverage-pending.yaml`,
     `household-choices.yaml`), `tools/`, `bulk/`, `tests/`,
     `unit-classification/`, `.gitattributes`
     (it changes checked-out bytes and review diffs, so CI and the guard would
     no longer judge the same bytes), `CLAUDE.md` and `.claude/` (they steer
     the agent sessions that author, dispatch and approve), and any new
     top-level entry.
   - A guarded delta needs one lane to claim the **whole** delta.
     A manifest is a file under `.axiom/encoding-manifests/` at the repository
     root or under one jurisdiction directory (both layouts exist on
     `rulespec-us` main). No changed manifest: `fail`
     (`no_lane_for_guarded_change`). A removed manifest, more than
     `MAX_MANIFEST_BLOBS` (256) changed manifests, a manifest that is not one
     JSON object or has a duplicate key or a non-finite number, or a
     `schema_version` that is neither v6 nor v5: `fail`.
   - **Earlier lane (v5).** Every changed manifest is labelled v5, and:
     - every other delta path is a RuleSpec module file,
       `<jurisdiction>/<atomic root>/.../<name>.yaml` (or
       `<atomic root>/...yaml` at the root), with no hidden path segment, under
       a jurisdiction that already holds modules on the **base** tree. The
       encoder recognizes `legislation`, `policies`, `regulations` and
       `statutes` as atomic roots. So the delta has no path
       under `.github/`, no other `.axiom/` file, no ledger, no ProgramSpec, no
       allowlisted file and no new jurisdiction. Otherwise `fail`
       (`no_lane_for_guarded_change`);
     - every changed manifest sits at the position of one module of a base
       jurisdiction, in either layout. Otherwise `fail`
       (`no_lane_for_guarded_change`);
     - every changed module file is listed in `applied_files` of the manifest
       at its own canonical position (a `.test.yaml` belongs to its primary),
       with the sha256 of its head bytes; a removed file needs the listing
       only. Otherwise `fail`;
     - every changed manifest lists at least one changed module file, so an
       empty listing, or a manifest-only change, has no lane: `fail`;
     - `validate / validate` is green on `H` from this PR's own `pull_request`
       run, with the binding of step 7. Otherwise `fail`;
     - the PR and `main` did not move during the evaluation, and a final read
       confirms the same green check identities and observed run attempts.

     Then `not_applicable` (`earlier_lane_v5`). **What this verdict rests on:**
     the guard does not verify the v5 signature and cannot tell a signed
     manifest from a hand-written one. It relies on the `validate / validate`
     run, which verifies the signature, and on the lane's scope, which proves
     that the PR changed neither the workflow files nor the toolchain pin that
     the run executes. Since #2301 the promotion lane admits a v5 candidate
     on an enrolled owner's dispatch, with no approving review of the candidate
     (`OWNER_APPROVAL_REQUIRED` is `False` in `reviewed_pr_admission.py`).
     Branch protection on `rulespec-us` then requires green
     `validate / validate` on the signed head (section 1). The guard checks no
     approving review for a v5 lane, and maintainers have yet to decide
     whether that suffices alongside the v6 lane (section 10, question 12).
   - **v6 lane.** v6 together with v5: `fail`. Two or more v6 manifests:
     `fail`. Exactly one changed manifest and it is v6: continue. A repository
     that is not `rulespec-<country>`: `fail`. A draft PR: `fail`.
   - Everything else that touches a guarded path has no lane and gets `fail`:
     workflow changes, `.axiom/` configuration and pins, ledgers, ProgramSpec,
     tooling, and mixed changes. This is deliberately fail-closed while the
     code is inactive. It is the first open question (§10).
4. **Scope and canonical paths.** `M` is the v6 manifest.
   - `_require_immutable_delta` cross-checks the tree delta against the PR file
     list and the compare file list.
   - `M` has exactly the v6 shape of §5.
   - `manifest.attestation_scope.candidate` names this repository, this PR and
     the live PR author id, and `candidate.head_sha` equals
     `candidate_rulespec_ref`.
   - `P` is `citation_rulespec_path(manifest.citation)`, `T` is its companion,
     and `M` is at the path `_applied_encoding_manifest_path(P)` gives.
   - `Δ(H)` is exactly `{P, T, M}`, all added. Any other path gives `fail`,
     including `.github/**`, CODEOWNERS, a second module and the derived index
     `.axiom/index/provisions_to_rules.json`. The live lane still permits the
     index (`reviewed_pr_admission.INDEX_PATH`), because RuleSpec repositories
     tracked it when that lane was built. `rulespec-us` stopped tracking it
     (rulespec-us#2152), and an index outside the approved set could change
     after the approval, so the guard is stricter.
   - `sha256(P)` and `sha256(T)` equal `manifest.applied_files`. Each blob read
     is checked against its Git object id.
   - `candidate.head_sha` is a commit of this PR, and `P` and `T` at that commit
     are the blobs at `H`. `candidate.base_sha` is `B` or an ancestor of `B`.
5. **Content-bound approval.** Take the effective review per reviewer (the
   latest of `APPROVED`, `CHANGES_REQUESTED`, `DISMISSED`). A review from a
   deleted account is ignored. An `APPROVED` review on commit `C` counts only if
   all hold:
   - `C` is in the PR's commit list.
   - With `B_C = merge-base(C, main)`, the path set of `Δ(C)` equals
     `{P, T, M}`.
   - The type, mode and Git blob id of `P`, `T`, `M` at `C` equal those at `H`.

   Consequences:
   - An approval made before signing never counts, because `M` is missing at
     `C`.
   - "Update branch" (a merge of `main`) that leaves the three blobs unchanged
     keeps the approval, when someone other than the approver makes it.
   - Any byte change to `P`, `T` or `M`, including a re-sign, voids it.
   - A rebase removes the candidate commit from the PR, so it needs a new
     signing run.
6. **Independence.** The run `manifest.run_id` must be a run of
   `TheAxiomFoundation/axiom-encode`, `targeted-signed-reencode.yml`,
   `workflow_dispatch`, `head_branch` `main`, concluded `success`, and its
   `head_sha` must be the encoder `main` tip or an ancestor of it. Its
   `triggering_actor` must equal `attestation_scope.dispatcher` by id and login,
   and that identity must be enrolled (D3). The reviewer must satisfy all of:
   - id in the enrolled list, matching login, `type == "User"`;
   - id differs from the PR author;
   - id differs from `dispatcher.id`, and from `actor.id` and
     `triggering_actor.id` of the run;
   - id differs from the GitHub-attributed author and committer of **every**
     commit of the PR. A commit whose author or committer GitHub cannot
     attribute to an account gives `fail` (`unattributed_commit`), because Git
     author metadata is free text and the evaluator cannot tell that the
     approver did not write it. The remedy is to re-author the commit with an
     email that GitHub links to an account, and to sign again. There is no bot
     exemption: the signing workflow's manifest
     commit is attributed to the dispatcher's account with GitHub's `web-flow`
     as committer (observed on rulespec-us#2045, commit `9be9d91e5`), and neither
     can approve.
7. **Blocking reviews and CI.**
   - An effective `CHANGES_REQUESTED` from an enrolled identity, or from a
     reviewer whose `author_association` is OWNER, MEMBER or COLLABORATOR, gives
     `fail`. Today's admission rule (any account) lets any GitHub account block a
     public PR.
   - Every check run named `validate / validate` on `H` must be `success` from
     app 15368. Its Actions run must have event `pull_request`, path
     `.github/workflows/repository-checks.yml`, `head_sha == H`, this repository
     as repository and head repository, and this PR with head `H` in its
     `pull_requests`. The Actions run must finish with status `completed` and
     conclusion `success`. Step 4 proves `.github/**` at `H` equals the base, so a
     `pull_request` run of `H` used the protected workflow definitions. That
     holds only for a `pull_request` run: a `workflow_dispatch` run can use
     another ref's definitions, so it is refused.
8. **Re-read.** The evaluator reads the PR, the `main` tip and the reviews again
   and refuses if they moved. It then rechecks the signing run and required CI
   against the first reads. It requires the same signing actors, commit,
   observed attempt, check identities and CI run attempts. If the signing run
   or CI workflow stops succeeding, or a required check stops passing, it also
   refuses.

Pass evidence: PR number, head, base, the sha256 of `P`, `T` and `M`, the review
id, the reviewer id, the dispatcher id, the run id and the candidate commit.

**The guard does not verify the manifest signature** (open question 3). Until
it does, the binding of `M` to the signing service rests on current-head CI
(which verifies the signature) plus the run and candidate checks of steps 4 and
6. The manifest does not record a run attempt, so the guard cannot tell which
attempt of the run signed it.
The evaluator compares the attempt number that GitHub reports on its two
reads. The manifest still omits the signing attempt.

### Known limits

- A v5-lane PR is `not_applicable` on the strength of CI and scope. The guard
  checks no approving review for this lane. Since #2301 admission requires
  none, and an outstanding `CHANGES_REQUESTED` review still refuses admission
  (section 10, question 12).
- An infrastructure, ledger, ProgramSpec or tooling PR has no lane and gets
  `fail`. Once the check is required, every such PR is blocked until a lane
  for it is decided (§10, question 1).
- A signed v5 PR that also changes another tracked file has no lane. Observed:
  rulespec-us#1470 (a signed manifest together with
  `.axiom/legacy-replacements/<digest>.json`, `.axiom/toolchain.toml`,
  `known-validation-gaps.yaml` and a test file). The lane was not widened.
- A fork PR and a stale PR get `fail`, not `not_applicable`.
- 1000 reviews on one PR, also comment-only reviews from outside accounts,
  exhaust the page bound and give a permanent `fail`. The remedy is a new PR.
- A re-run of the signing run by another person changes `triggering_actor` and
  gives `dispatcher_mismatch` permanently. The remedy is a new signing run.
- An approver who clicks "Update branch" becomes a commit author and can no
  longer approve.
- A run or review can change after its last read. GitHub supplies no transaction
  across these endpoints; the next sweep catches the change.
- A write collaborator can block the remaining approver by pushing a commit
  authored as that approver, or an unattributed commit. The remedy is to drop
  the commit, which needs a new signing run.
- Two PRs on one head both appear in the CI run's `pull_requests`; the guard
  accepts the run for each.
- A v5 lane whose manifest does not list every changed module file in
  `applied_files` gets `fail`. The retire and path-migration manifest shapes
  were not checked.
- The lanes are defined for the layouts seen on `rulespec-us`. Other
  repositories were not surveyed.

### Census: the last 50 merged `rulespec-us` PRs under this classifier

Read-only, 2026-11-12, repeated after rulespec-us#2045 merged (before that
the counts were 1 and 49): the 50 most recently merged PRs to `main` among the 100
most recently updated closed PRs, classified with the round-3 rules (reduced
allowlist, digest and position binding). The census reads file lists, the
changed manifests and the module bytes at the merge commit, and takes the
jurisdictions from today's `main`. It does not read modes or CI; a merged PR is
taken as regular and green. `pass` is impossible because no v6 manifest exists.

| Verdict | PRs |
|---|---|
| `not_applicable` (`no_guarded_content`, allowlist) | 0 |
| `not_applicable` (`earlier_lane_v5`) | 2 (#2045 and #2154, a merge train of 5 signed manifests; all 5 satisfy the digest and position rules) |
| `fail` (`no_lane_for_guarded_change`) | 48 |
| `fail`, other reasons | 0 |

The 48 are: toolchain and corpus pins and staged waiver fingerprints in
`.axiom/toolchain.toml` or `.axiom/workflow-toolchain.toml` (about 21), ledger
and register changes (`known-*.yaml`, `oracle-coverage-pending.yaml`), workflow
changes under `.github/`, ProgramSpec changes under `programs/`, tests and
tooling, and one signed manifest PR with extra files (#1470). Over a wider
window of 200 merged PRs the counts were 136 no-lane, 2 earlier lane and 62
other; the 39 of those 62 that were listed all carried the historic
`applied-rulespec/v1` label, written before v5 existed.

**Reading:** as written, the guard would block almost every PR that
`rulespec-us` merges today. It cannot be made a required check until the
maintainers decide which lane these changes get.

### Proposed three-class lane (off; a recommendation, not a decision)

`INFRASTRUCTURE_LANE_ENABLED` in `content_merge_guard.py` is `False`. While it
is off, everything above holds unchanged. It is a constant on encoder main
with no runtime override. This section is the proposal for question 0 of §10.

**Why the control plane needs an approval.** The v5 lane trusts this PR's
`validate / validate` run. Its scope proves that *this* PR did not change the
workflow files, the pins or the registers of accepted failures. It proves
nothing about an earlier PR. If such a change could land with no approval, two
PRs would give an unreviewed landing: PR A relaxes validation and stands
aside; PR B adds a module with a v5-labelled manifest and takes the earlier
lane. That approval is the precondition that makes the single post-sign
approval of the content lane meaningful.

**Why `tests/`, `tools/` and `bulk/` are control plane.** The shared validate
workflow runs `python -m pytest -q tests` from the PR head inside
`validate / validate`, and those tests import `tools/source_conflicts.py`,
`tools/household_choices.py` and `bulk/applied_artifacts.py`. A change or a
deletion of `tests/test_encoding_manifests.py`, `tests/conftest.py` or
`tools/engine_root_load.py` changes what the required check accepts
(rulespec-us#1472 narrowed the manifest-sync guard test). The rule: anything
that required validation executes, imports or reads from the PR head is
control plane.

`classify_path` sorts each changed path, from the path alone:

| Class | Paths | Rule with the lane on |
|---|---|---|
| unguarded | the allowlisted root files without `.gitignore`: `README.md`, `LICENSE`, `LICENSE-CODE`, `NOTICE` | as today: `not_applicable` |
| content | every path at or under a jurisdiction directory (on the base, or of jurisdiction shape), every path under an atomic root at the repository root, every apply-manifest directory | the v5 lane or the v6 lane must claim the whole delta; the v6 lane needs the content-bound approval |
| control plane | `.gitignore` (a `rulespec-us` test runs `git check-ignore`; with the lane off it stays on the allowlist, as on `main`); everything under `.github/`, `.claude/`, `programs/`, `tests/`, `tools/`, `bulk/`, `unit-classification/`; every `.axiom/` file that is not an apply manifest; every root file off the allowlist (`known-*.yaml`, `oracle-coverage-pending.yaml`, `household-choices.yaml`, `.gitattributes`, `CLAUDE.md`, and any new root file) | **one content-bound approval** (`pass`, `control_plane_content_bound_approval`), never "stand aside" |
| infrastructure (stand aside) | exactly `INFRASTRUCTURE_PATHS`, which is **empty** | `not_applicable` (`infrastructure_as_today`) |
| unknown | any other top-level directory, and any path that is not canonical | no lane: `fail` |

**The stand-aside class is empty on purpose.** A path belongs in it only when
it is positively known that required validation neither executes nor reads it.
The candidates on `rulespec-us` are the Markdown files under `bulk/` and
`tools/`. No test or workflow names them today, but a search is not a proof
(a test can walk a directory), and none of the last 50 landings changed only
such files. So nothing is listed, and the default for everything that is not
content and not unknown is control plane.

The names were checked against the `rulespec-us` tree on 2026-11-13. Its
non-jurisdiction top-level directories are exactly `.axiom`, `.claude`,
`.github`, `bulk`, `programs`, `tests` and `tools`.

A path is not canonical, and so unknown, when it is empty, has an empty or dot
segment, a backslash, a space, a control or non-ASCII character, or a segment
that equals a name the classifier knows only after case folding
(`.axiom/ENCODING-MANIFESTS/...`, `Tests/x.py`, `readme.md`).

A pull request is judged as a whole. Only guarded paths are classified;
allowlisted files ride along:

- **content with anything else: refused.** Content only: the lanes of step 3,
  unchanged;
- **an unknown path never joins the control-plane or the stand-aside
  lane.** Outside a content lane it is refused. Inside a v5 unit the earlier
  lane applies its own path rules, as on `main`, and does not ask this
  classifier: a module path that this classifier calls not canonical, such as
  the 15 `us-nh/... He-W 704/...` paths on `rulespec-us` that hold a space,
  still gets `not_applicable` (`earlier_lane_v5`);
- **control plane** (with or without allowlisted files or a listed
  stand-aside path): the whole delta is control plane. The approval covers
  every path of the delta, the allowlisted ones too;
- **only listed stand-aside paths:** `not_applicable`. None exists today.

**The control-plane approval** uses the binding of step 5 over every path of
the delta, with no manifest, signature or dispatcher:

- the reviewer is enrolled (id, login, `type == "User"`), is not the PR
  author, and is not the author or committer of any commit; an unattributed
  commit fails; the commit list must be complete and hold the head;
- the approval is on a commit `C` of the PR whose delta against its merge
  base with `main` has the same paths as the head delta and, for each path,
  the same blob or the same absence on **both** sides: what `C` held equals
  what the head holds, and what `C` replaced (its merge base) equals what the
  head replaces (the current `main` tip). A base update that touches no path
  of the delta keeps the approval. A base update that touches a path of the
  delta voids it, also when the head keeps the approved bytes: otherwise an
  approved workflow or pin would silently revert a stricter one that `main`
  received later. Any changed, added or dropped path voids it;
- a draft PR, a blocking `CHANGES_REQUESTED`, a required check that is not
  green from this PR's run, and any movement of the PR, `main`, the reviews or
  CI between the two reads fail.

**Limit of the independence check.** Independence is by GitHub attribution
only. The evaluator checks the PR author and the GitHub-attributed author and
committer of each commit. It does not read commit trailers or message text. A
PR opened by a bot account, with commits attributed to that bot, passes with
one enrolled approval also when that owner wrote the change. This is the
residual risk of §9 in another form.

**Limit for stacked PRs.** The binding compares against a merge base, and the merge base of the approved commit is computed when the guard evaluates, not when the review was given. If an ancestor commit `X` of the approved commit `C` lands on `main` later through a merge commit, the merge base moves to `X`. The reviewer saw `old → T`; the head now does `X → T`; the bytes that land are the approved ones, and the verdict is `pass`. The approver did not see the step `old → X` as part of this PR; it landed through its own PR and that PR's lane.

**Executable files.** The leaf rule of step 3 stays: an added or modified leaf
that is not a regular `100644` blob fails in every class. `rulespec-us` holds
three executable tools (`bulk/compute_matrix.py`, `bulk/roots_for.py`,
`tools/generate_hts_rate_tables.py`); a change to one of them has no lane, also
with this lane on. None of the 50 landings below changed one. The remedy is to
make them `100644` in `rulespec-us` first, not to loosen the leaf rule.

**Known shapes without a lane.**

| Shape | File pattern | Verdict with the lane on | Follow-up |
|---|---|---|---|
| Signed backfill (rulespec-us#1470) | module files and their manifest, together with a receipt `.axiom/legacy-replacements/<64 hex>.json`; usually also `.axiom/toolchain.toml`, a `known-*.yaml` waiver edit and a test | `fail`, `signed_backfill_has_no_lane` | The receipt, the waiver edit and the pin belong to one signed operation, so "split it" is not verified to work. A lane for this shape is a separate change; this one does not invent it |

With the lane off, that shape keeps today's reason
(`no_lane_for_guarded_change`). No other mixed shape occurs in the 50
landings below.

Evidence, read-only on 2026-11-13: the last 50 first-parent landings on
`rulespec-us` main (from the landing of #1470 to the landing of #2045), each classified from its delta against
its first parent.

| Class of the whole landing | Landings |
|---|---|
| control plane (one owner approval) | 47 |
| content only (v5 lane) | 2 (#2045, #2154) |
| signed backfill (refused by name) | 1 (#1470) |
| stand aside | 0 |
| unknown path | 0 |

Of the 47: 29 change `tests/`, 17 `.axiom/toolchain.toml`, 12 `.github/**`, 9
`tools/`, 3 `bulk/`; 6 change only `tests/`, `tools/` or `bulk/`.

**The load, stated plainly.** `rulespec-us` main requires 0 approvals today.
With this lane, **47 of the last 50 landings need an enrolled owner's
approval**: a new review requirement on almost every change that is not an
encoding. 18 of the 50 landings touch `.axiom/toolchain.toml`, and all 18 were
authored by the two enrolled owners (9 each), so each owner waits for the
other on every pin bump. This proposal removes one of two reviews per encoding
and adds one review per control-plane change. Alternative (c) below is the
recommended follow-up to cut that load.

**What this lane gives and what it does not.** With it, the guard can become a
required check, and two things hold for an account that is not an enrolled
owner: it cannot land a content-class path without a v5 lane or a
content-bound approval, and it cannot change anything that required
validation executes or reads without an enrolled owner's approval of the
exact bytes. It does not close the residual risk of §9: agents that hold both
enrolled identities.

Alternatives considered:

| Alternative | Why not recommended first |
|---|---|
| (a) Minimum control plane: `.github/**` and the two pins only | Leaves the registers that relax validation, and the tests and tools the required check runs, without approval; the two-PR path stays open through them |
| (b) Stand aside for every infrastructure PR (the first version of this proposal), or for `tests/`, `tools/` and `bulk/` (the second) | No new review, or fewer, but the required check runs those files from the PR head. No guarantee |
| (c) Exempt machine-made pin bumps by a named trusted automation identity from the approval | Recommended as a **follow-up** to cut the load (18 of 50 landings). It needs a trusted publisher for the bump and a rule for what a bump may contain; not in this change |
| (d) Retire the v5 CI-trust lane before change 6, so every content landing needs a content-bound approval | Removes the premise the two-PR path attacks. Worth doing, but the control plane still decides what the required check runs |
| Keep `fail` (today's classifier) | The check can never be required, and D2d puts the required check before activation (change 6), so activation can never happen |
| Decide by a label, a PR title or a file inside the PR | The PR controls all three (round 1, F1) |

### CLI

`axiom-encode merge-guard --repository rulespec-us --pr <n>` prints one JSON
line (`schema`, `verdict`, `reason`, `detail`, `evidence`). Exit codes: 0 pass,
1 fail, 3 not_applicable, 2 usage error.

### Where the implementation differs from the first design, and why

The code at `main` wins where the two disagree.

- The first design decided applicability from the manifest's `schema_version`.
  A PR controls that label, so applicability now comes from paths and modes.
- `_require_immutable_delta` refuses every changed non-regular blob, so it
  cannot classify a maintenance PR. The evaluator computes a mode-agnostic
  delta from `_leaf_entries` first and calls `_require_immutable_delta` only for
  a v6 unit.
- `_pr_identity` takes a selector that already names the head. The evaluator
  reads the head from the PR and passes a four-field target. `_pr_identity`
  refuses a fork head.
- `_approved_reviews` cannot be reused: it requires the exact head, refuses on
  any account's `CHANGES_REQUESTED`, and binds the dispatcher by login. The
  evaluator has its own effective-review code and binds by numeric id.
- Admission requires `pr.base.sha` to equal the `main` tip. The evaluator uses
  the live `main` tip as `B` and does not rely on `pr.base.sha`.
- Admission reads files through the contents API, and files over 1 MB as
  `git/blobs/<id>` with the hash checked. The evaluator always reads
  `git/blobs/<id>` and recomputes the object id from the bytes.
- Added beyond the first design: the index is excluded; every commit author is
  excluded; the candidate and base named by the manifest are bound; the
  dispatcher must be the run's `triggering_actor` and enrolled; the CI run and
  the signing run are bound to their repository, event and commit; duplicate
  JSON keys are refused.
- The promotion lane maps a jurisdiction to `rulespec-<country>`
  (`PromotionSelector.repository`). The evaluator accepts
  `rulespec-<country>-<subdivision>` names for applicability, and a v6 unit
  there gives `fail`.
- The default `fetch` is the anonymous `github_json`. A recurring check needs a
  token-capable bounded reader (for example `notary.remote.GitHubReader`); the
  change that adds the runner injects it. The evaluator has no client of its
  own.
- Line numbers in the first design were taken at `02927526`; `cli.py` has moved
  since (#2194), so this document names functions and constants instead.

### Review lifecycle

| Event | Result |
|---|---|
| Approval dismissed | That review becomes `DISMISSED`; the next evaluation gives `fail` |
| `CHANGES_REQUESTED` after a pass | Same: the next evaluation gives `fail` |
| Re-approval | A new review on the new `C`; evaluated as above |
| Push that changes content | The new head has no verdict; old approvals fail step 5 |
| Base-only update by merge | New head, same blobs: the approval is retained |
| Rebase | The candidate commit leaves the PR: `fail` until a new signing run |

## 4. Where the guard would run and why it would be trusted

None of this exists. It is the proposal for changes 3 and later (§8).

- **Code**: `src/axiom_encode/content_merge_guard.py` and the CLI command
  `merge-guard`, with CODEOWNERS entries like those for the admission files.
- **Identities**: the existing `TRUSTED_SIGNING_REVIEWERS` on encoder main. A
  RuleSpec PR cannot change it.
- **Runner**: a new workflow in axiom-encode that refuses to run unless
  `github.ref == refs/heads/main`, with an environment restricted to branch
  `main` that holds the guard App's private key.
- **Publisher binding**: a dedicated GitHub App installed on `rulespec-*` with
  `checks: write`, `pull_requests: read`, `contents: read`, `actions: read`.
  Branch protection requires the guard's check with that App's `app_id`.
  Workflows in `rulespec-us` publish as app 15368 and cannot satisfy it.
- **Triggers**: `schedule` (a sweep over open PRs to `main`) and
  `workflow_dispatch` (country and PR number). No trigger carries authority. An
  evaluation always reads live state, so a forged trigger yields an honest
  verdict, and a missing one leaves the required check absent, which blocks the
  merge.
- **Why not run it in `rulespec-us`**: under `pull_request` the PR controls the
  workflow file. Under `pull_request_target` the file is trusted, but its check
  still publishes as app 15368, which any PR workflow can imitate.
- **Alternative**: an organisation ruleset with "Require workflows to pass
  before merging". It needs no App. Plan availability, supported events and
  re-run on review are unconfirmed **[check docs]**.

## 5. Manifest and encoder changes (planned, not in this change)

### Manifest (D1)

Schema `axiom-encode/applied-rulespec/v6`, admitted only for
`tool == "axiom-encode promote-reviewed-candidate"` with `backend` absent. The
field set is `_REVIEWED_CANDIDATE_MANIFEST_FIELDS` (or its per-file waiver
variant) with `reviewed_rulespec_ref` replaced by `candidate_rulespec_ref`, plus:

```json
"attestation_scope": {
  "schema": "axiom-encode/attestation-scope/v1",
  "validation": "encoder-main-complete-source",
  "owner_review": "none",
  "origin": "local-candidate",
  "candidate": {"repository": "TheAxiomFoundation/rulespec-us",
                "pull_request": 2044, "head_sha": "<40 hex>",
                "base_sha": "<40 hex>", "author_id": 0},
  "dispatcher": {"id": 0, "login": "<login>"},
  "merge_requirement": "axiom-encode/content-bound-merge-guard/v1"
}
```

The evaluator parses exactly this shape and treats anything else as `fail`. A
test pins its field sets to the live v5 promotion contract in `cli.py`. The
shape has no run attempt; adding `run_attempt` would let the guard bind one
(open question 13).

### Reader (change 2, present and switched off)

`applied_manifest_v6.py` holds the reader contract and one switch,
`V6_READER_ENABLED`, which is `False`. The switch is a constant on encoder
main. It has no environment variable, flag or repository setting, so a
RuleSpec PR or workflow cannot turn it.

Which reader does what, with the switch off and on:

| Reader | Off (today) | On |
|---|---|---|
| `_load_verified_applied_encoding_manifest_payload`, and so its callers (19 call sites in `cli.py`, and others in reviewed repair, run-log export, telemetry sync, the regeneration judge and notary administration): validation coverage (`guard-generated`), promotion, retire, path and metadata migration, import inventory, legacy replacement, reviewed repair; with and without `historical_verification` | refuses | admits an exact signed v6 |
| `_guard_base_manifest_claims` (a manifest on the immutable base) | refuses | admits an exact signed v6, as obligations only |
| Readers of a nested manifest (`_retired_model_manifest_issues`, `_migrated_model_manifest_issues`, `_legacy_replacement_manifest_issues`) and `_historical_manifest_refresh_inputs` | refuse | refuse |
| `supabase_sync.run_from_apply_manifest`, `prepare_signed_backfill.py`, the canonical-refresh selection in `targeted-signed-reencode.yml`, `_canonical_replacement_baseline` | refuse or ignore (v5 only) | refuse or ignore (v5 only) |

"Exact signed v6" means: the promotion tool and no `backend` key; a valid
signature over the whole payload; the exact v6 field set; the exact
`attestation_scope` shape; `candidate.head_sha == candidate_rulespec_ref`; and
`candidate.repository` equal to the repository of the manifest's attested
`source_attestation.rulespec_root`. Producer, validation-execution, source and
waiver checks are those of the v5 promotion contract.

- **Historical verification admits v6 when the switch is on, by design.** A
  landed v6 manifest becomes history that every later change must verify
  (`historical_verification=True` reads the manifests of unchanged files). If
  that reader refused v6, the first v6 landing would turn later validation
  red. It admits v6 on the same terms as a v5 promotion manifest, and no
  wider.
- **The repository rule is shared.** `is_promotion_repository`
  (`TheAxiomFoundation/rulespec-<country>`) is the one definition for the
  reader and the evaluator. The reader binds the scope's repository to the
  manifest's attested RuleSpec root, which the loader compares with the
  checkout. It cannot compare the named PR, author or dispatcher with GitHub;
  the merge guard does (§3 steps 4 and 6, case 19).
- **Boundary:** only a manifest labelled v6 takes these paths. A change that
  carries no manifest (workflows, pins, ledgers, tooling, ProgramSpec) reaches
  no reader of this change, with the switch on or off.

**The switch rule.** The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request.

So the writer and admission change (change 5), not the reader, is what waits
for the required check. With the reader on, `validate / validate` treats an
exact signed v6 manifest like a reviewed v5 one: it proves validation and
nothing about review. `owner_review_state` (`none` for v6, `not-recorded`
for the earlier lane) exists for callers to tell the two apart (D1), and it
has no production caller yet. Since #2301 the earlier lane admits on an
enrolled owner's dispatch with no approving review of the candidate
(`docs/reviewed-pr-promotion.md`, "Admission basis"), so a v5 promotion
manifest no longer implies a review before signing. This was chosen over wiring a refusal into
`validate` now: activation would have to remove it again, and the guard, not
`validate`, is the control proposed in D2.

Not read as v6 yet (last row of the table): they treat a v6 manifest as
absent or foreign. They matter only after a v6 module is on `main`, and
belong to change 5. The unreceipted-retirement scan has no v6 field class, so
it scans every string of a v6 manifest, which is the conservative reading.

Still to do in later changes: turn the switch on (change 2b); the promotion
writer emits v6. A verifier pinned before change 2b rejects v6, so no v6
manifest can pass `validate / validate` until `rulespec-us` bumps its encoder
pin. That is a built-in ordering gate.

### Encoder (behind a switch that the activation change flips)

- Admission keeps every scope check of `verify_reviewed_pr`. Since #2301 it
  already requires no approving review of the candidate
  (`OWNER_APPROVAL_REQUIRED` is `False`).
- `triggering_actor.id` must be enrolled (D3), and the numeric id is recorded.
  Since #2301 admission already binds the numeric ids of `actor` and
  `triggering_actor` to one enrolled owner (`_enrolled_dispatcher`).
- The admission schema, `revalidate_admission`, the runtime attestation key and
  `cmd_promote_reviewed_candidate` change so that an auditor cannot mistake a
  scope-checked candidate for a reviewed one.
- The preflight step moves to a job that runs before the gated `encode` job.

## 6. Merge queue and `notary-guard` (not implemented)

`evaluate_merge_group` is a stub that returns `fail`.

- A required check must also be reported on the merge-group commit. The planned
  algorithm computes the delta of the group head against its queue base, treats
  every v6 manifest as a unit `{M, P, T}`, and requires each unit to map to a
  queued PR with the same three blob ids for which `evaluate` passes.
- rulespec-us#2160 plans a group size of 1, which is recommended for the pilot.
- **[check docs]** How to list the PRs in a merge group, and whether an
  App-created check run on the group SHA satisfies the queue.
- `notary-guard` is independent. On a lane with a base `consumer.json`, lineage
  replaces apply manifests, so this guard reports `not_applicable`.

## 7. Adversarial test plan

`tests/test_content_merge_guard.py` holds the cases as fixture-driven unit
tests over an injected `fetch`. "Skipped" means a skipped test that states its
reason; it is not a pass.

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 1 | Approval placed before signing (no manifest at `C`) | fail | yes |
| 2 | Approval at `C`, then the primary changes by one byte | fail | yes |
| 3 | Approval at `C`, then a re-sign produces new manifest bytes | fail | yes |
| 4 | Approval, then "update branch" merge, three blobs unchanged | pass | yes |
| 5 | As 4, but the merge commit also adds `.github/workflows/x.yml` | fail (scope) | yes |
| 6 | PR author is the only approver | fail | yes |
| 7 | Dispatcher is the only approver, including a re-run where `triggering_actor` differs from `actor` | fail | yes |
| 8 | Approver is a write collaborator who is not enrolled | fail | yes |
| 9 | Enrolled login with a different numeric id (recycled login) | fail | yes |
| 10 | Approval later dismissed | fail | yes |
| 11 | Enrolled A approves, enrolled B requests changes | fail | yes |
| 12 | Approver later submits a `COMMENTED` review | pass | yes |
| 13 | Primary is a symlink, mode `100755`, or a submodule | fail | yes |
| 14 | Primary at a non-canonical path for the citation | fail | yes |
| 15 | PR adds a workflow with a job named like the guard's check | merge blocked: wrong `app_id` | skipped: needs the App binding |
| 16 | PR rewrites `repository-checks.yml` so `validate / validate` passes | fail | yes: scope for a v6 unit, no lane otherwise |
| 17 | Truncated tree, an 11th page of reviews, a redirect, or HTTP 403/500 | fail; no cached pass | yes, for every read of a passing evaluation |
| 18 | Review dismissed between the first and second read | fail | yes |
| 19 | v6 manifest whose `candidate.pull_request` names another PR | fail | yes |
| 20 | PR containing only a v6 manifest, or two v6 manifests | fail | yes |
| 21 | Manifest `applied_files` digest differs from the head blob | fail | yes |
| 22 | `validate / validate` green on an older head, pending on `H` | fail | yes |
| 23 | Modification of a module that already exists on `main` | fail | yes |
| 24 | Merge group with two units, one unapproved | fail for the group | skipped: merge group is a stub |
| 25 | PR that changes only allowlisted files (docs) | not_applicable | yes |
| 26 | Unparseable JSON at a manifest path in the delta | fail | yes |
| 27 | Enrolled owner authored the commits; a third account opened the PR; the owner approves | fail, also when GitHub attributes the commit to no account | yes |

Added by security review round 1:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 28 | Content plus a rewritten workflow, with no manifest | fail | yes |
| 29 | Manifest relabelled to an unknown schema (`v7`, missing, not a string) | fail | yes |
| 30 | `.axiom`, the manifest directory, a jurisdiction or a content root replaced by a symlink, submodule or executable | fail | yes |
| 31 | v5 and v6 manifests in one PR; a removed manifest; v5 manifest that does not cover the content | fail | yes |
| 32 | `validate / validate` green from a `workflow_dispatch` run, another repository or another PR | fail | yes |
| 33 | Signing run from another repository, or whose commit is not on encoder `main` | fail | yes |
| 34 | Manifest names a candidate commit outside the PR, or one with other content, or a base that is not an ancestor | fail | yes |
| 35 | Approver authored or committed any commit of the PR, also the manifest commit | fail | yes |
| 36 | Approval on `H`, then a new head that changes only the derived index | fail | yes |

Added by security review round 2:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 37 | Hand-written v5 manifest with content plus workflow, CODEOWNERS, toolchain pin or ledger | fail (no lane) | yes |
| 38 | v5-labelled PR with CI absent, red, or from another run | fail | yes |
| 39 | Hand edit or deletions under a doctored v5 manifest | follows CI: fail when red | yes |
| 40 | Content under `manual`, `programs/`, an unknown root, depth 3 or another case; `.axiom` pins and configuration; ledgers; `.github/**`; tooling; a new top-level entry | fail (no lane) | yes |
| 41 | An added or modified symlink, submodule or executable anywhere in the delta | fail | yes |
| 42 | A PR commit with no GitHub author or committer | fail | yes |

Added by security review round 3:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 43 | `.gitattributes` that rewrites checked-out module bytes or hides diffs | fail (no lane) | yes |
| 44 | `CLAUDE.md` or `.claude/` change that steers agent sessions | fail (no lane) | yes |
| 45 | v5 modules "covered" by an unrelated manifest position, a wrong digest, a manifest under a non-jurisdiction, or a new jurisdiction | fail | yes |
| 46 | Allowlisted basename at another path (`sub/README.md`) | fail (no lane) | yes |
| 47 | Signing actors, status or attempt change before the verdict, or required CI changes on either lane | fail | yes |
| 48 | v5 manifest claims a non-atomic nested root under an existing jurisdiction, in either manifest layout | fail (no lane) | yes |

Cases 15-18 must also run live in the shadow period (§8).

## 8. Delivery plan

Implementation comes strictly before activation.

| # | Repo | Change | Rollback |
|---|---|---|---|
| 1 | axiom-encode | This change: evaluator, `merge-guard` CLI, tests, CODEOWNERS, this document. Nothing calls it | revert |
| 2 | axiom-encode | Verifiers can read `applied-rulespec/v6` with the attestation scope, behind `V6_READER_ENABLED = False`; no writer | revert; no v6 exists |
| 2b | axiom-encode | Set `V6_READER_ENABLED = True`. May ride with change 3. Switch rule: The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request. | set it back; no v6 exists |
| 3 | axiom-encode | Workflow that runs the guard from `main` and publishes its check, with a dry-run mode | disable the workflow |
| 4 | rulespec-us | Pin the encoder that verifies v6 | revert the pin |
| 5 | axiom-encode | Add v6 writing and v6 admission behind a default-off switch | revert |
| 6 | axiom-encode | **Activation**: turn the switch on; update `docs/reviewed-pr-promotion.md` | flip the switch back; the required check stays |

### Activation checklist

Steps marked **M** need repository or organisation settings. Only a maintainer
can do them. Max accepted the sign-first order on 2026-11-15
(`docs/reviewed-pr-promotion-order-proposal.md`, "Maintainer acceptance").
That acceptance authorizes none of these steps. Storing the App key and
enabling the v6 reader or the shadow runner each need their own authorization,
and step 7 needs a maintainer's separate authorization of activation.

1. **M** After Max chooses the key mechanism and its complement, merge the
   runner (change 3) and implement the chosen protections, including the key
   environment, with the runner disabled. Change 2b rides with change 3 only
   once enabling the v6 reader has its own authorization. Create the guard App
   and install it on `rulespec-us`, so that a fresh independent review can
   check its installation and the environment. Wait for that review to verify
   the whole key-exposure set (`docs/merge-guard-key-protection.md`), then,
   with its own authorization, store the App's key in the key environment.
   Verify the stored key and the environment settings before step 2 enables
   the runner.
2. **M** Once enabling the v6 reader is authorized, merge change 2b if it did
   not ride with change 3, then change 4; changes 1 and 2 have already merged.
   Once the shadow runner is authorized, enable it in shadow mode: the check
   is visible, not required.
   Switch rule: The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request.
3. Run cases 15-18 live on a throwaway PR and confirm every verdict.
4. **M** Add the guard's check with the guard App's `app_id` to the required
   checks on `rulespec-us` main, only after question 0 of §10 is decided: under
   the current classifier most maintenance PRs get `fail`.
5. The canary on the order before #2301 (rulespec-us#2045) ran to completion;
   it merged on 2026-11-13.
6. Merge change 5 with the switch off.
7. After a maintainer separately authorizes activation, merge change 6. The
   first promotion in the new order is the pilot.
8. **M**, optional hardening: enforce code-owner review for `/.github/` (§9).
9. **M**, before the merge queue (rulespec-us#2160): confirm the guard reports
   on group SHAs in a test repository.

Steps 4 and 7 are separate reviewed changes, and step 4 comes first. That
preserves proposed constraint D2d.

What fixes the order. D2d ("deployed and enforced before the pre-sign approval
is removed") forces the guard App and the runner (step 1), the v6 reader pin
(step 2) and the required check (step 4) before activation (step 7). Since
#2301 the live lane admits on an enrolled owner's dispatch with no approving
review of the candidate before signing
(`src/axiom_encode/reviewed_pr_admission.py` sets `OWNER_APPROVAL_REQUIRED` to
`False`; the `production-signing` environment approval remains), so D2d
governs activation of the v6 lane (change 6). The switch rule of row 2b and
step 2 keeps the v6 admission path of change 5 off, not the live v5 lane. The
canary (step 5) followed the proposed sequence. The shadow period and
the live cases (steps 2 and 3) are this document's own choice, not a
requirement of D2d.

## 9. Threat model

| Adversary | Defended? | How |
|---|---|---|
| Write collaborator, not enrolled | Yes for a v6 unit; through CI for a v5 lane; blocked otherwise | Cannot dispatch, cannot give a counting approval, cannot publish as the guard App. A v6 unit refuses every extra file. A v5 lane needs this PR's own green run. Any other guarded change has no lane |
| PR that edits workflow files, pins, ledgers or `.axiom/` configuration | Yes, by refusal | No lane claims it: `fail`. This also blocks legitimate changes (§10, question 1) |
| PR that relabels or hides its manifest, or uses a root the encoder does not name | Yes | The guard stands aside only on the five-file allowlist or on the v5 lane, which needs this PR's green CI (step 3) |
| PR that changes `CLAUDE.md`, `.claude/` or `.gitattributes` | Yes, by refusal | Instruction and settings files steer the agents that hold the enrolled identities; Git attributes change the bytes CI validates. Both are guarded with no lane |
| Hand-written v5 manifest | Through CI | The guard does not verify the signature. The lane's scope keeps the PR from changing the workflow and the pin, and the PR's own `validate / validate` run must be green |
| `validate / validate` produced by a run that is not this PR's `pull_request` run | Yes | Step 7 |
| Forged or unsigned v6 manifest | Partly | Current-head CI verifies the signature; the guard does not (open question 3) |
| Second workflow imitating the check name | Yes, once the App binding exists | `app_id` binding |
| Stale approval after a content change | Yes | Blob equality |
| Push racing an approval | Yes | The verdict belongs to one head and is computed from that head's tree |
| Dismissal just after a pass | Partly | The check stays green until the next sweep |
| GitHub API failure | Fails closed for new verdicts | A green check already written is not withdrawn during an outage |
| Repository admin, or theft of the guard App key | No | Out of scope |
| Semantic change brought in by the base while the approved bytes stay the same | Partly | Current-head CI catches it; the human approval does not cover it |
| Commit authored by the approver but not attributed by GitHub | Yes, by refusal | An unattributed commit gives `fail` (case 42). A commit attributed to a third account by a forged author email is not detected |

**Residual risk: agents acting under the two enrolled identities.** The guard
authenticates a GitHub account, not a person. If agent sessions hold both
owners' credentials, an agent can author as A, dispatch as A and approve as B,
and every check passes. The guard reduces this to "both accounts must act" and
records who did. It cannot prove that a human read the bytes. Closing this would
need approval credentials that agents cannot hold, for example a hardware-backed
signed approval (option c in §3) or a separate approver account.

## 10. Open questions

| # | Question | Recommendation |
|---|---|---|
| 0 | **First decision.** Which lane do infrastructure changes (`.github/**`, `.axiom/` pins and configuration, ledgers, tooling, `.gitattributes`, `CLAUDE.md`, `.claude/`) and ProgramSpec changes get? Today none: `fail`. 48 of the last 50 merged PRs are in this class (49 before #2045 merged) | Decide before the check is required. Recommended: three classes ("Proposed three-class lane" in §3; implemented behind `INFRASTRUCTURE_LANE_ENABLED = False`): content keeps its lanes; every other known path is control plane and needs one content-bound approval from an enrolled owner; the stand-aside class is empty; content mixed with anything else is refused. Alternatives are listed there |
| 0b | A module under a jurisdiction that the base lacks has no lane, also with a v5 manifest. How is a new jurisdiction added? | Through the lane of question 0 |
| 1 | App-published check or an organisation required-workflow ruleset? | The App. Switch only if the ruleset documentation confirms the capability |
| 2 | Is a polling sweep (about 5 minutes) acceptable as the trigger? | Yes for the pilot |
| 3 | Should the guard verify the manifest signature itself, or rely on current-head `validate / validate`? | Rely on CI for v1, since step 4 pins the workflow definitions |
| 4 | Rename `reviewed_rulespec_ref` to `candidate_rulespec_ref` in v6? | Yes: a v6 manifest must not say "reviewed" |
| 5 | Also set `required_approving_review_count: 1`? | No: it counts any write collaborator and stale approvals |
| 6 | Do notary lanes need this owner-review gate? | Decide with the notary activation |
| 7 | Exclude the approver when they are a commit author but not the PR author? | Yes, best-effort (case 27) |
| 8 | Merge-queue group size for promotions? | 1 during the pilot |
| 9 | A fork PR, a stale PR and a PR with more than 256 changed manifests get `fail`, not `not_applicable`. Is that acceptable for a required check? | Yes for forks and stale heads (`strict` already requires an up-to-date head). Decide the bound before a bulk manifest migration |
| 10 | Should a `CHANGES_REQUESTED` from an outside account block? | No (step 7); it differs from today's admission rule |
| 11 | `candidate.head_sha` is bound to the PR's commits, so a rebase needs a new signing run. Acceptable? | Yes: the binding is worth more than rebase support |
| 12 | The v5 lane is `not_applicable` on scope plus this PR's green CI, with no approving-review check. Enough? | Open. Since #2301 admission requires no approving review before signing (step 3) |
| 13 | A signed v5 PR that also changes a receipt, pin, ledger or test (rulespec-us#1470) has no lane. Widen the v5 lane, or split such PRs? | Split, or give the extra files the lane of question 0 |
| 14 | Add `run_attempt` to `attestation_scope`? | Yes, in the change that defines the v6 writer |
| 15 | The approver may not be the author or committer of any commit, so the approver cannot click "Update branch". Acceptable? | Yes for the pilot |

## 11. What was not verified

A read-only live run, `merge-guard --repository rulespec-us --pr 2045`, returned
`not_applicable` / `earlier_lane_v5` on 2026-11-12, after that PR's CI went
green. It is a v5 promotion PR: one root-layout manifest and two module files.
The run exercised the real check-run listing and the real `pull_request` run
binding. The green head carried exactly one check run named
`validate / validate`. After #2045 merged, the same command returns `fail` /
`pr_identity`: the evaluator judges open PRs only.

Verified against live data on 2026-11-12 (rulespec-us#2045 and its signing run):
the fields of an Actions run (`event`, `path`, `head_sha`, `head_branch`,
`repository`, `head_repository`, `pull_requests`, `actor`,
`triggering_actor`), the `details_url` form of a check run, the v5 promotion
manifest's `applied_files` paths, the two manifest directory layouts on
`rulespec-us` main, and the attribution of the signing workflow's manifest
commit.

Not verified:

- Whether `pull_requests` on an Actions run stays populated after the PR's
  branch moves, and for a re-run. It is empty for fork PRs, which the guard
  refuses anyway.
- Whether a required check with a non-Actions `app_id` is honoured on
  merge-group commits, and how to list a group's PRs.
- Which workflow file version `pull_request_review` and `merge_group` runs use.
- Organisation plan and availability of required-workflow rulesets.
- Whether the Go signer or supervisor inspects `schema_version` or field names.
  Their tests mention `applied-rulespec/v5`; the code was not read.
- Whether workflow-run metadata for `manifest.run_id` stays readable for the
  life of a PR. A deleted run makes step 6 fail closed.
- The shapes of v5 retire, path-migration and legacy manifests, and so whether
  those lanes get `not_applicable` or `fail`.
- File modes and CI state of the PRs in the census.
- The content layout of `rulespec-<country>-<subdivision>` repositories. The
  evaluator assumes the content roots sit at the root or one level down.
- Whether `pr.base.sha` follows the `main` tip. The evaluator does not use it.
- Tree size: a recursive tree that GitHub truncates gives `fail` for every PR
  of that repository.
- The guard App does not exist; its id, installation and key custody are
  assumptions.
