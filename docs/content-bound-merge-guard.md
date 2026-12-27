# Content-bound merge guard

Status: **design; maintainer acceptance and activation remain pending.** At
this branch's source, which merges `main` at
`fad29b3ed4019fe7042552a7958542dfcb41e4e0`, the evaluator
(`src/axiom_encode/content_merge_guard.py`) supplies verdicts, the production
manifest writer emits v5, and the runner offers dry-run and shadow modes only.
`INFRASTRUCTURE_LANE_ENABLED` remains `False`, so the proposed control-plane
lane in §3 supplies no current verdicts. The enforcing runner of change 3b
exists and is required nowhere: no organization ruleset names its workflow
(§4, "Enforcing runner as built"). The shadow workflow
(`.github/workflows/merge-guard-runner.yml`, change 3 of §8) has only a manual
dispatch trigger. Its gate job checks `main` and
`vars.MERGE_GUARD_RUNNER_ENABLED == 'true'`; its `run` job repeats
those two checks in its first step and then checks for App credentials. The
Python runner and CLI accept a token-shaped `MERGE_GUARD_TOKEN`
wherever someone starts them; they do not enforce the workflow's startup gate.

Nobody may store the guard App key or enable the runner, shadow mode included,
until Max chooses a mechanism and any complement, maintainers implement it,
and fresh independent evidence covers the whole key-exposure set (§4 and
checklist step 1 of §8). That set includes every job in any existing, new,
replaced or modified workflow that can select `merge-guard`, dynamic selectors,
the ability to land those workflows, and all code and persistence before or
after token creation. A valid copied key can mint tokens for any App
installation within that installation's granted repositories and permissions;
one token's scope or lifetime does not confine the key. Recording these
conditions does not satisfy them.

The v6 reader (`src/axiom_encode/applied_manifest_v6.py`, change 2 of §8)
keeps `V6_READER_ENABLED = False`. Every verifier therefore refuses v6 at
this source head. Every promotion still follows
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

The following admission baseline describes `main` at `eb98f8d7` (after
#2194); later sections describe the source at `ca39ebb2`. The merge from
`main` added the infrastructure proposal with its switch off. It did not
activate a lane, accept the promotion order or choose a key-protection mechanism.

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
- **`notary-guard`** (`notary/merge_guard.py`) guards generated-file lineage
  for activated notary lanes. It returns 78 when `.axiom/notary/consumer.json` is
  absent at the base. It never reads reviews. The new guard is a sibling, and
  `merge_guard.py` stays unchanged.
- **`rulespec-us` main protection** (read live on 2026-11-12): required check
  `validate / validate` with `app_id: 15368` (GitHub Actions), `strict: true`,
  `enforce_admins: true`, `required_approving_review_count: 0`,
  `require_code_owner_reviews: false`, `dismiss_stale_reviews: false`.
- **The 2026-11-12 protection read found no binding to one workflow publisher.** Any Actions job named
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

The designers considered three options.

| Option | Verdict |
|---|---|
| (a) Tree comparison: an approval on commit C counts if the guarded blobs at C equal those at the current head | **Recommended; the evaluator implements it** |
| (b) Approver states digests in the review body | Rejected: an agent can paste them, humans mistype them, and it adds no binding that (a) lacks |
| (c) Separate signed approval artifact | Rejected for v1: needs per-owner keys and custody, and would run under the same sessions as the GitHub identity. Revisit if the maintainers judge the §9 residual risk too high |

### Algorithm `evaluate(repository, pr, fetch=...)`

`content_merge_guard.evaluate` runs these steps. `repository` is a short name
such as `rulespec-us` or `rulespec-us-tn`. The evaluator reads live state through the injected `fetch`. Any error, truncation or disagreement gives `fail`. The
function never raises. A verdict is `pass`, `fail` or `not_applicable`, with a
reason code and evidence.

1. **PR identity.** Read the PR and take its head `H` and branch. Reuse
   `_pr_identity`: open, unmerged, same-repository head, base `main`. Let `B` be
   the live `main` tip. `compare(B...H)` must be `ahead` with merge base `B`.
2. **Complete delta.** Read the complete trees of `B` and `H` with
   `_leaf_entries`. The evaluator computes their leaf delta, `Δ(H)`.
3. **Applicability, from paths and modes only.** The guard stands aside in two
   cases and no other. For neither does it trust a label inside a file that
   the PR supplies.
   - Any leaf that the PR adds or modifies without regular `100644` blob mode, anywhere:
     `fail`.
   - **Allowlist.** Every delta path is exactly one of `README.md`, `LICENSE`,
     `LICENSE-CODE`, `NOTICE`, `.gitignore` at the repository root:
     `not_applicable` (`no_guarded_content`). The list is encoder policy
     (`UNGUARDED_ROOT_FILES`), and the guard matches the whole path. Every other path is
     *guarded*: every jurisdiction directory at every depth and root name,
     `programs/`, all of `.axiom/`, all of `.github/`, the root ledgers
     (`known-*.yaml`, `oracle-coverage-pending.yaml`,
     `household-choices.yaml`), `tools/`, `bulk/`, `tests/`,
     `unit-classification/`, `.gitattributes`
     (it changes checked-out bytes and review diffs, so CI and the guard would
     no longer judge the same bytes), `CLAUDE.md` and `.claude/` (they steer
     the agent sessions that author, dispatch and approve), and any new
     top-level entry.
   - A guarded delta needs one lane to claim the whole delta.
     A manifest is a file under `.axiom/encoding-manifests/` at the repository
     root or under one jurisdiction directory (both layouts exist on
     `rulespec-us` main). No changed manifest: `fail`
     (`no_lane_for_guarded_change`). The guard returns `fail` if the PR removes a manifest, changes more than
     `MAX_MANIFEST_BLOBS` (256) manifests, supplies anything other than one
     JSON object per manifest, includes a duplicate key or non-finite number,
     or supplies a `schema_version` other than v6 or v5.
   - **Earlier lane (v5).** Every changed manifest carries the v5 label, and:
     - every other delta path is a RuleSpec module file,
       `<jurisdiction>/<atomic root>/.../<name>.yaml` (or
       `<atomic root>/...yaml` at the root), with no hidden path segment, under
       a jurisdiction that already holds modules on the base tree. The
       encoder recognizes `legislation`, `policies`, `regulations` and
       `statutes` as atomic roots. So the delta has no path
       under `.github/`, no other `.axiom/` file, no ledger, no ProgramSpec, no
       allowlisted file and no new jurisdiction. Otherwise `fail`
       (`no_lane_for_guarded_change`);
     - every changed manifest sits at the position of one module of a base
       jurisdiction, in either layout. Otherwise `fail`
       (`no_lane_for_guarded_change`);
     - every changed module file appears in `applied_files` of the manifest
       at its own canonical position (a `.test.yaml` belongs to its primary),
       with the sha256 of its head bytes; a removed file needs the listing
       only. Otherwise `fail`;
     - every changed manifest lists at least one changed module file, so an
       empty listing, or a manifest-only change, has no lane: `fail`;
     - `validate / validate` passes on `H` in this PR's own `pull_request`
       run, with the binding of step 7. Otherwise `fail`;
     - the PR and `main` did not move during the evaluation, and a final read
       confirms the same green check identities and observed run attempts.

     Then `not_applicable` (`earlier_lane_v5`). The guard does not verify the v5 signature and cannot tell a signed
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
     outside `rulespec-<country>`: `fail`. A draft PR: `fail`.
   - Everything else that touches a guarded path has no lane and gets `fail`:
     workflow changes, `.axiom/` configuration and pins, ledgers, ProgramSpec,
     tooling, and mixed changes. The evaluator refuses them; no enforcing check exists yet. The first
     open question (§10) asks which lane they get.
4. **Scope and canonical paths.** Let `M` name the v6 manifest.
   - `_require_immutable_delta` cross-checks the tree delta against the PR file
     list and the compare file list.
   - `M` has exactly the v6 shape of §5.
   - `manifest.attestation_scope.candidate` names this repository, this PR and
     the live PR author id, and `candidate.head_sha` equals
     `candidate_rulespec_ref`.
   - Take `P` from `citation_rulespec_path(manifest.citation)`, call its companion
     `T`, and require `M` at the path `_applied_encoding_manifest_path(P)` gives.
   - `Δ(H)` is exactly `{P, T, M}`, all added. Any other path gives `fail`,
     including `.github/**`, CODEOWNERS, a second module and the derived index
     `.axiom/index/provisions_to_rules.json`. The live lane still permits the
     index (`reviewed_pr_admission.INDEX_PATH`), because RuleSpec repositories
     tracked it when that lane started. `rulespec-us` stopped tracking it
     (rulespec-us#2152), and an index outside the approved set could change
     after the approval, so the guard is stricter.
   - `sha256(P)` and `sha256(T)` equal `manifest.applied_files`. The guard
     checks each blob it reads against its Git object id.
   - The PR commit list contains `candidate.head_sha`, and `P` and `T` at that
     commit have the same blobs as at `H`. `candidate.base_sha` is `B` or an ancestor of `B`.
5. **Content-bound approval.** Take the effective review per reviewer (the
   latest of `APPROVED`, `CHANGES_REQUESTED`, `DISMISSED`) and ignore any review
   from a deleted account. An `APPROVED` review on commit `C` counts only if
   all hold:
   - The PR's commit list contains `C`.
   - With `B_C = merge-base(C, main)`, the path set of `Δ(C)` equals
     `{P, T, M}`.
   - The type, mode and Git blob id of `P`, `T`, `M` at `C` equal those at `H`.

   Consequences:
   - An approval that an owner gives before signing never counts, because the
     tree at `C` lacks `M`.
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
   and the enrolled list must hold that identity (D3). The reviewer must satisfy all of:
   - id in the enrolled list, matching login, `type == "User"`;
   - id differs from the PR author;
   - id differs from `dispatcher.id`, and from `actor.id` and
     `triggering_actor.id` of the run;
   - id differs from the GitHub-attributed author and committer of every
     commit of the PR. A commit whose author or committer GitHub cannot
     attribute to an account gives `fail` (`unattributed_commit`), because Git
     author metadata is free text and the evaluator cannot tell that the
     approver did not write it. To fix it, re-author the commit with an email
     that GitHub links to an account, and sign again. The guard exempts no bot:
     GitHub attributes the signing workflow's manifest commit to the
     dispatcher's account, with `web-flow` as committer (observed on
     rulespec-us#2045, commit `9be9d91e5`), and neither can approve.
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
     another ref's definitions, so the guard refuses it.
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
  `fail`. Once branch protection requires the check, the guard blocks every
  such PR until the maintainers decide its lane (§10, question 0).
- A signed v5 PR that also changes another tracked file has no lane. Observed:
  rulespec-us#1470 (a signed manifest together with
  `.axiom/legacy-replacements/<digest>.json`, `.axiom/toolchain.toml`,
  `known-validation-gaps.yaml` and a test file). The design did not widen the lane.
- A fork PR and a stale PR get `fail`, not `not_applicable`.
- 1000 reviews on one PR, also comment-only reviews from outside accounts,
  exhaust the page bound and give a permanent `fail`. A new PR fixes it.
- A re-run of the signing run by another person changes `triggering_actor` and
  gives `dispatcher_mismatch` permanently. A new signing run fixes it.
- An approver who clicks "Update branch" becomes a commit author and can no
  longer approve.
- A run or review can change after its last read. GitHub supplies no transaction
  across these endpoints; the next sweep catches the change.
- A write collaborator can block the remaining approver by pushing a commit
  that GitHub attributes to that approver, or cannot attribute to an account. Dropping the commit
  fixes it and needs a new signing run.
- Two PRs on one head both appear in the CI run's `pull_requests`; the guard
  accepts the run for each.
- A v5 lane whose manifest does not list every changed module file in
  `applied_files` gets `fail`. The retained source checks do not establish the retire or
  path-migration manifest shapes.
- The pilot covers `rulespec-us`. Before extending it, maintainers must review
  the other repositories' layouts and classify `data/` and `data/corpus` as
  guarded control plane; those paths must never enter a stand-aside allowlist.
  The retained cross-repository observations do not establish a supported lane
  for those repositories.

### Census: the last 50 merged `rulespec-us` PRs under this classifier

The original author reported a 2026-11-12 census, repeated after
rulespec-us#2045 merged (before that the counts were 1 and 49). The report
sampled the 50 most recently merged PRs to `main` among the 100 most recently
updated closed PRs and applied the rules of that date: reduced allowlist,
digest and position binding. It read file lists, changed manifests and module
bytes at each merge commit, and took jurisdictions from `main` at the read.
It assumed regular modes and passing CI without reading either. The author
reported no v6 manifest in that sample, so none could get `pass`. These
historical results lack a reproducer and pinned inputs here; they do not
establish current inventory or fresh runtime verdicts.

| Author-reported verdict | PRs |
|---|---|
| `not_applicable` (`no_guarded_content`, allowlist) | 0 |
| `not_applicable` (`earlier_lane_v5`) | 2 (#2045 and #2154, a merge train of 5 signed manifests; the report says all 5 satisfy the digest and position rules) |
| `fail` (`no_lane_for_guarded_change`) | 48 |
| `fail`, other reasons | 0 |

The report groups the 48 under toolchain and corpus pins and staged waiver fingerprints in
`.axiom/toolchain.toml` or `.axiom/workflow-toolchain.toml` (about 21), ledger
and register changes (`known-*.yaml`, `oracle-coverage-pending.yaml`), workflow
changes under `.github/`, ProgramSpec changes under `programs/`, tests and
tooling, and one signed manifest PR with extra files (#1470). Over a wider
window of 200 merged PRs the author counted 136 no-lane, 2 earlier lane and 62
other; the 39 of those 62 that the census listed all carried the historic
`applied-rulespec/v1` label, which predates v5.

For that reported 50-PR window, the classifier would refuse 48 PRs under the
stated assumptions. Maintainers should not make branch protection require it
until they decide which lane these changes get.

### Proposed three-class lane (off; awaiting a maintainer decision)

`INFRASTRUCTURE_LANE_ENABLED` in `content_merge_guard.py` is `False`. The
constant has no runtime override. The evaluator takes the proposal's branch
only when it is exactly `True`; with it off, the earlier algorithm still
applies. Question 0 of §10 remains open.

The v5 lane trusts this PR's `validate / validate` run. Its scope checks that
this PR did not change the workflow, pins or registers of accepted failures;
it does not check who approved an earlier change to them. That leaves a
possible two-PR attack if the guard stands aside for such changes: PR A
weakens validation without approval; PR B supplies a v5-labelled manifest and
uses the weakened CI to enter the earlier lane. This is the rationale for
requiring an approval of control-plane changes, rather than allowing them to
stand aside.

The #2231 author reported that the shared validation workflow runs
`python -m pytest -q tests` from the PR head in `validate / validate`, and that
those tests import `tools/source_conflicts.py`, `tools/household_choices.py`
and `bulk/applied_artifacts.py`. The report also names
`tests/test_encoding_manifests.py`, `tests/conftest.py` and
`tools/engine_root_load.py` as inputs that can change the check's result, and
cites rulespec-us#1472 as a narrowing of a manifest-sync guard test. The retained report supplies those external-source observations without
pinned inputs or a reproducer here.
The proposed policy treats anything required validation executes, imports or
reads from the PR head as control plane. Its named paths cannot establish
that they cover that whole set.

`classify_path` sorts each changed path from the path alone:

| Class | Paths | Rule with the lane on |
|---|---|---|
| unguarded | Allowlisted root files other than `.gitignore`: `README.md`, `LICENSE`, `LICENSE-CODE`, `NOTICE` | A delta containing only these files gets `not_applicable` |
| content | Every path at or under a jurisdiction directory that exists on the base or has jurisdiction shape; every path under an atomic root at the repository root; every apply-manifest directory | The v5 or v6 lane must claim the whole delta; the v6 lane requires a content-bound approval |
| control plane | `.gitignore`; `.github/`, `.claude/`, `programs/`, `tests/`, `tools/`, `bulk/`, `unit-classification/`; `.axiom/` files outside the apply-manifest directories; every root file off the allowlist (`known-*.yaml`, `oracle-coverage-pending.yaml`, `household-choices.yaml`, `.gitattributes`, `CLAUDE.md`), including new root files | One content-bound approval covers the whole delta: `pass`, `control_plane_content_bound_approval` |
| infrastructure (stand aside) | Exactly `INFRASTRUCTURE_PATHS`, an empty set | An infrastructure-only delta would get `not_applicable`, `infrastructure_as_today`; no path currently belongs to this class |
| unknown | Other top-level directories and paths that fail the canonical-path check | No control-plane or stand-aside lane; content lanes still apply their own rules below |

With the switch off, `.gitignore` stays on the old allowlist. With it on,
`LANE_GUARDED_ROOT_FILES` moves `.gitignore` to control plane. The #2231 author
reported that a rulespec-us test runs `git check-ignore`; the implementation
makes the classification explicit without depending on a new inventory read.

`INFRASTRUCTURE_PATHS` stays empty. Adding a path would require evidence that
required validation neither executes nor reads it. The #2231 author considered
Markdown files under `bulk/` and `tools/`, but reported only a search for named
references. A test can walk a directory, so that search does not establish
that those files qualify. The author's 2026-11-13 tree report lists `.axiom`,
`.claude`, `.github`, `bulk`, `programs`, `tests` and `tools` as the
non-jurisdiction top-level directories. Neither report establishes a current
external tree or the full validation-input set.

The classifier calls a path unknown if it is empty, has an empty or dot
segment, a backslash, space, control or non-ASCII character, or a segment
that matches a guarded name only after case folding
(`.axiom/ENCODING-MANIFESTS/...`, `Tests/x.py`, `readme.md`). It classifies
only guarded paths; allowlisted files can accompany them:

- The control-plane and stand-aside lanes cannot admit content. A content
  lane must claim the whole delta, under its own path rules.
- An unknown path cannot enter the control-plane or stand-aside lane. The
  v5 lane retains its own path rules and can admit paths that this classifier
  calls noncanonical. The retained census reported 15 such paths: 12 New
  Hampshire paths with spaces and 3 `us/statutes/42/1437c–1*` paths with an
  en dash. That historical observation does not establish a current count.
- One control-plane path puts the whole delta under the approval, including
  allowlisted files and any future stand-aside paths that accompany it.
- A delta containing only stand-aside paths would get `not_applicable`;
  the empty set admits no such delta today.

The control-plane lane requires one enrolled owner's approval over every
path of the delta. It requires no manifest, signature or dispatcher:

- The reviewer must match the enrolled id and login and have `type == "User"`.
  The reviewer cannot be the PR author or the GitHub-attributed author or
  committer of any PR commit. An unattributed commit fails; the complete
  commit list must contain the head.
- The approval must name a PR commit `C`. The evaluator computes `C`'s merge
  base with current `main` and compares that delta with the head delta. They
  must have the same paths and the same leaf identity (type, mode and object
  id), or absence, on both sides. What `C` held must equal what the head holds;
  what `C` replaced must equal what the current head replaces. A base update
  outside those paths preserves this binding. A base update that changes one
  of those old-side identities breaks it even if the head keeps the approved
  bytes. Changing, adding or dropping a delta path also breaks it.
- The lane refuses a draft PR, a blocking `CHANGES_REQUESTED` or required CI
  that is not green from this PR's own run. It rereads the PR, `main`, reviews
  and CI and refuses changes between those reads.

GitHub attribution limits the independence check. The evaluator does not
inspect commit trailers or message text. If GitHub attributes the PR and all
commits to a bot, an enrolled owner can supply the counting approval even if
that owner wrote the change. The check cannot establish who used the account
(§9).

The binding also uses the merge base at evaluation time, rather than
retaining the one from review time. Suppose a reviewer approved `old → T`
at commit `C`, then ancestor `X` lands on `main` through another PR. The merge
base can move to `X`, leaving the head delta `X → T`. The binding can still
count the approval if both sides of that smaller delta match. The earlier
`old → X` landing relies on its own PR's lane.

The leaf rule still refuses every added or modified leaf that remains at the
head without regular blob mode `100644`, in every class. It does not make
that same claim about a deleted leaf. The #2231 author reported three
executable tools (`bulk/compute_matrix.py`, `bulk/roots_for.py`,
`tools/generate_hts_rate_tables.py`) and no changes to them in the 50 landings
below. Modifying one while retaining executable mode would fail. Changing
its mode to `100644` would still need the applicable lane and review; this
proposal grants no mode-change exception.

Signed backfills remain outside the proposal's lanes:

| Shape | File pattern | Verdict with the lane on | Follow-up |
|---|---|---|---|
| Signed backfill (rulespec-us#1470) | Content plus `.axiom/legacy-replacements/<64 hex>.json`; the reported example also includes its manifest, pin, waiver and test | `fail`, `signed_backfill_has_no_lane` | Keep the combined operation refused. Design and review a separate lane; splitting the signed operation remains unverified |

With the lane off, that shape retains `no_lane_for_guarded_change`. The
proposal does not supply a lane for a new jurisdiction either: classification
as content does not satisfy the v5 lane's base-jurisdiction rule.

The #2231 author reported the following classification of 50 first-parent
landings on rulespec-us main, from #1470 to #2045, on 2026-11-13. The counts
lack a reproducer and pinned inputs here. They describe that historical
sample, not a fresh execution or a verified current workload:

| Class of the whole landing | Author-reported landings |
|---|---|
| control plane (would need one owner approval) | 47 |
| content only (v5 lane) | 2 (#2045, #2154) |
| signed backfill (would refuse by name) | 1 (#1470) |
| stand aside | 0 |
| unknown path | 0 |

Of the reported 47, 29 changed `tests/`, 17 `.axiom/toolchain.toml`, 12
`.github/**`, 9 `tools/` and 3 `bulk/`; 6 changed only `tests/`, `tools/` or
`bulk/`. The author reported no other mixed shape in that sample. Across all
50, the author counted 18 changes to `.axiom/toolchain.toml`, 9 from
each enrolled owner. These categories overlap; they are not extra landings.

If maintainers adopt this lane, its rule would add an enrolled approval for
control-plane changes. In the reported sample, that would cover 47 of 50
landings and require the other owner to review each of the 18 pin changes.
Those historical counts do not establish the future review load. The broader
promotion proposal would remove a pre-sign review from content promotions
only after all activation conditions hold; this off-by-default lane alone
changes no review requirement.

With the lane on, named control-plane paths require an enrolled owner's
approval whose binding covers both sides of the delta. That is narrower than proving coverage of
every input required validation executes or reads. Requiring the guard check
also needs the enforcing runner, trusted publisher binding, lane decisions
and every key-protection precondition in §8. Neither this classifier nor its
merge supplies those conditions or closes the account-sharing risk in §9.

The alternatives remain proposals:

| Alternative | Trade-off or missing work |
|---|---|
| (a) Limit control plane to `.github/**` and the two pins | Leaves other registers, tests and tools outside this approval rule; the reported external-input findings identify a possible two-PR path through them |
| (b) Stand aside for all infrastructure, or for `tests/`, `tools/` and `bulk/` | Avoids some new reviews but would leave the reported PR-head validation inputs without this approval rule |
| (c) Exempt pin bumps from a named trusted automation identity | Needs a trusted publisher and a rule limiting each bump's contents; the proposal implements neither and grants no exemption |
| (d) Retire the v5 CI-trust lane before change 6 | Would remove the content-lane premise of the two-PR attack; the control plane would still decide what required validation runs |
| Keep today's refusal | Continues to block maintenance shapes without a lane; maintainers must resolve those shapes before requiring the check for ordinary maintenance. D2d puts the required check before activation (change 6), so activation cannot happen while the check cannot be required |
| Decide by label, PR title or a file in the PR | Lets the PR author control the classification input |

### CLI

`axiom-encode merge-guard --repository rulespec-us --pr <n>` prints one JSON
line (`schema`, `verdict`, `reason`, `detail`, `evidence`). Exit codes: 0 pass,
1 fail, 3 not_applicable, 2 usage error.

### Implementation notes

The source at `ca39ebb2` defines the behavior described here. The algorithm
and adversarial table describe `INFRASTRUCTURE_LANE_ENABLED = False`; the
proposal above describes the separate branch that requires the constant to be
exactly `True`.

- Applicability comes from paths and modes. The manifest's `schema_version`
  cannot decide it, because a PR controls that label.
- `_require_immutable_delta` refuses every changed non-regular blob, so it
  cannot classify a maintenance PR. The evaluator computes a mode-agnostic
  delta from `_leaf_entries` first and calls `_require_immutable_delta` only for
  a v6 unit.
- `_pr_identity` takes a selector that already names the head. The evaluator
  reads the head from the PR and passes a four-field target. `_pr_identity`
  refuses a fork head.
- The evaluator cannot reuse `_approved_reviews`: it requires the exact head, refuses on
  any account's `CHANGES_REQUESTED`, and binds the dispatcher by login. The
  evaluator has its own effective-review code and binds by numeric id.
- Admission requires `pr.base.sha` to equal the `main` tip. The evaluator uses
  the live `main` tip as `B` and does not rely on `pr.base.sha`.
- Admission reads files through the contents API, and files over 1 MB as
  `git/blobs/<id>` with the hash checked. The evaluator always reads
  `git/blobs/<id>` and recomputes the object id from the bytes.
- The evaluator also excludes the index and every commit author, binds the
  candidate and base that the manifest names, requires an enrolled dispatcher
  who is the run's `triggering_actor`, binds the CI run and the signing run to
  their repository, event and commit, and refuses duplicate JSON keys.
- The promotion lane maps a jurisdiction to `rulespec-<country>`
  (`PromotionSelector.repository`). The evaluator accepts
  `rulespec-<country>-<subdivision>` names for applicability, and a v6 unit
  there gives `fail`.
- The default `fetch` is the anonymous `github_json`. The runner
  (`merge_guard_runner.token_reader`) injects a bounded reader that sends the
  guard App's installation token to the fixed API origin, with no proxy and no
  redirect. The evaluator has no client of its own.
- Line numbers in `cli.py` shift as it changes (#2194 moved them), so this
  document names functions and constants.

### Review lifecycle

| Event | Result |
|---|---|
| Someone dismisses an approval | That review becomes `DISMISSED`; the next evaluation gives `fail` |
| `CHANGES_REQUESTED` after a pass | Same: the next evaluation gives `fail` |
| Re-approval | A new review on the new `C`; the guard evaluates it as above |
| Push that changes content | The new head has no verdict; old approvals fail step 5 |
| Base-only update by merge | New head, same blobs: the guard keeps the approval |
| Rebase | The candidate commit leaves the PR: `fail` until a new signing run |

## 4. Where the guard would run and why maintainers could trust it

The runner of change 3 exists and is inert ("Runner as built" below).
Before trusting the check, maintainers must prevent unreviewed code from
obtaining the guard App's private key or any token it mints. Checklist step 1 of
§8 requires Max's choice, implementation and fresh independent evidence over
the whole set before anyone stores the key or enables shadow execution.

- **Code**: `src/axiom_encode/content_merge_guard.py` and the CLI command
  `merge-guard`, with CODEOWNERS entries like those for the admission files.
  Those entries cover the evaluator, the runner module, its workflow, `cli.py`
  and `signing_broker.py`, and leave most of what the runner job executes
  without a code owner. The job installs the whole encoder package with
  `uv sync --locked` and starts it through the `axiom-encode` console script,
  `axiom_encode.entrypoint:main`, which imports `encode_timing` and runs the
  `signing_broker` start-up before it imports `cli.py`. The job therefore
  executes `src/axiom_encode/__init__.py`, `entrypoint.py`, the modules that
  these and `cli.py` import, the builds and dependencies that `pyproject.toml`
  and `uv.lock` select, and their build and start-up hooks, on the runner that
  later holds the App's key and token. The reviewed CODEOWNERS file covers few modules in that import closure.
  Since #2277 it lists `/.github/`, so every workflow file, new ones included,
  has a code owner in the file; that entry is file ownership only, and
  `docs/merge-guard-key-protection.md` proposes, without a decision, the
  settings that would enforce it. At the 2026-11-15 protection read, which
  predates #2277, a write collaborator could land those changes without
  code-owner review; no later protection read is retained here. Proposed constraint D2a holds for the
  runner only once one reviewed mechanism covers the key-exposure set of
  checklist step 1 of §8.
- **Identities**: the existing `TRUSTED_SIGNING_REVIEWERS` on encoder main. A
  RuleSpec PR cannot change it.
- **Runner boundary**: the workflow's gate job requires
  `github.ref == refs/heads/main`. The intended `merge-guard` environment
  would hold the App's private key and allow only `main`; those settings still
  require implementation after checklist step 1. The
  branch rule limits which ref can use the environment. It does not limit
  which workflow file or job on that ref selects the environment, or which code
  those jobs execute. Any job whose protections allow it to select `merge-guard` can obtain its
  secrets. This includes jobs in existing, new, replaced or modified workflows
  and jobs that select the environment through dispatch inputs or expressions.
  The boundary includes who can land those workflows, all earlier steps and
  persistence, actions, builds, installation, dependencies, interpreter and
  startup hooks, the console entry point, `__init__.py`, `signing_broker` and
  the direct and transitive import closure.
  [GitHub environment documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments).
- **Planned publisher binding**: a dedicated GitHub App on the pilot
  `rulespec-us` repository, with
  `checks: write`, `pull_requests: read`, `contents: read`, `actions: read`.
  Maintainers would require the guard's check with that App's `app_id`
  through branch protection.
  Workflows in `rulespec-us` publish as app 15368 and cannot satisfy it.
  The binding keeps other publishers out. Code that obtains the App's key can request tokens for any of its
  installations, within each installation's granted repositories and
  permissions, while the key remains valid. One request's narrower token scope,
  one-hour lifetime or revocation does not constrain independently minted
  tokens. A holder of a token can use its granted permissions directly. The
  App binding therefore also needs checklist step 1 of §8.
  [GitHub installation authentication](https://docs.github.com/en/apps/creating-github-apps/authenticating-with-a-github-app/authenticating-as-a-github-app-installation).
- **Planned triggers**: `schedule` (a sweep over open PRs to `main`) and
  `workflow_dispatch` (country and PR number). No trigger carries authority. An
  evaluation always reads live state, so a forged trigger yields an honest
  verdict, and a missing one leaves the required check absent, which blocks the
  merge. The verdict stays honest only after the mechanism and any complement
  prevent unreviewed code throughout the key-exposure set from obtaining the
  key or a token (checklist step 1 of §8). Unreviewed code that obtains either
  needs no forged trigger: it can publish any verdict.
- **Why not run it in `rulespec-us`**: under `pull_request` the PR controls the
  workflow file. Under `pull_request_target` the base branch supplies the file, but its check
  still publishes as app 15368, which any PR workflow can imitate.
- **Alternative**: an organisation ruleset with "Require workflows to pass
  before merging". It needs no App. The retained evidence does not confirm plan availability,
  supported events or re-run on review **[check docs]**.

### Runner as built (change 3, shadow only, inert)

`.github/workflows/merge-guard-runner.yml` calls `axiom-encode merge-guard-run`
(`src/axiom_encode/merge_guard_runner.py`). The workflow evaluates `vars`,
which supports repository, organization and environment variables; it checks
no repository-only origin. The `run` job selects the `merge-guard`
environment, so the `vars` context of that job can also carry an environment
variable of the same name; GitHub documents that "the variable at the lowest
level takes precedence"
([variables reference](https://docs.github.com/en/actions/reference/workflows-and-actions/variables),
read 2026-11-17). The same page adds a note under "Configuration variable
precedence" (read 2026-11-22): "Environment-level variables are only
available on the runner after the job starts executing. This means that
environment-level variables won't overwrite variables in the `env` and `vars`
contexts." So an environment variable named like the switch does not replace
a `vars` value that the organization or the repository already supplies, and
a job-level `if` is evaluated before the job starts. This design does not
rest on either reading: the gate job has no environment, and the `run` job
repeats the switch test in a step. The
retained evidence does not establish actual same-name organization or
environment variables, or how a rerun resolves a changed variable
**[check live]**.
[GitHub variables context](https://docs.github.com/en/actions/reference/workflows-and-actions/contexts#vars-context).

The Python CLI accepts `MERGE_GUARD_TOKEN` from its process environment and
treats it as opaque: it does not test a prefix, a dot count or a fixed
length. GitHub changes the format (40 characters for an earlier installation
token, about 520 for a stateless one,
[changelog of 2026-10-02](https://github.blog/changelog/2026-10-02-stateless-github-app-installation-tokens-rolled-out/),
cited by the review of head `36bab7533`; not read by the author). The CLI
tests two things only: every character is one of an HTTP `Bearer` credential
(RFC 6750 `b64token`: ASCII letters, digits and `-._~+/`, then `=` only as
padding at the end), so the value
cannot split the `Authorization` header, and the length is 20 to 16,384
characters, a transport bound and not a format rule. An earlier revision
capped the length at 512 and refused a current token before any request.
It does not check the workflow ref, switch, App identity or
credential provenance. The intended workflow supplies an App installation
token; calling the CLI elsewhere does not inherit the workflow gate.

| Item | Value |
|---|---|
| Trigger | `workflow_dispatch` only (inputs `country`, `pr`, `mode`). No `schedule`: the sweep on a timer is a later reviewed change to the workflow file |
| Switch | The gate job requires `vars.MERGE_GUARD_RUNNER_ENABLED` to equal `true`, and `github.ref == refs/heads/main`. A rerun of `run` alone can reuse an earlier successful gate, so the `run` job repeats both checks in its first step, before any step names a credential (#2257 R2-P3-1). The same step repeats the gate's checks of the `country` and `pr` inputs, because the token step builds the repository name from `inputs.country`; tests pin that neither job nor any step carries `continue-on-error`. The repeat evaluates `vars.MERGE_GUARD_RUNNER_ENABLED` in the `run` job; no retained evidence shows that a rerun resolves the variable's current value **[check live]**, so the repeat alone is not the rollback. GitHub documents that a disabled workflow cannot rerun; change 3's rollback still unsets the switch and disables the workflow. Neither check governs another workflow that selects `merge-guard` (checklist step 1 of §8). [Rerun documentation](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs) |
| Environment | The workflow names `merge-guard`; its planned deployment branch rule allows `main` only. The gate job has no environment, so a refused dispatch does not create one |
| App client ID | Intended environment variable `MERGE_GUARD_APP_CLIENT_ID`; the workflow reads the `vars` context |
| App private key | Intended environment secret `MERGE_GUARD_APP_KEY`; the workflow reads the `secrets` context |
| Token | The `run` job mints one per run, for `rulespec-<country>` only: `checks: read` in `dry-run`, `checks: write` in `shadow`; `pull_requests`, `contents`, `actions`: `read`. The CLI reads it from `MERGE_GUARD_TOKEN` and has no token argument |
| `dry-run` (default) | Prints one JSON report. Writes nothing |
| `shadow` | Also creates one check run per evaluated pull request on its head commit, named `content-bound-merge-guard (shadow)`, conclusion always `neutral`, with the pull request number, the verdict and the reason in the title (`shadow verdict for #<number>: <verdict> (<reason>)`) and the verdict in the summary. It skips the write only when the guard App's own newest shadow check for that pull request on that head (the runner matches the App by its client ID, `MERGE_GUARD_APP_CLIENT_ID`, and the pull request by the check's `external_id`) already carries the same verdict. A check with the shadow name from another publisher never counts, so a pull request workflow cannot suppress its verdict |
| Enforcing mode | None in this workflow and in `merge-guard-run`. Change 3 reserves the name `content-bound-merge-guard` and its writer never publishes it. Change 3b's enforcing runner is a separate workflow with no writer ("Enforcing runner as built" below) |

- **Never make the shadow check a required check.** `neutral` satisfies a
  required check, so requiring the shadow name would require nothing. The
  check to require later is `content-bound-merge-guard`, from change 3b of
  §8, which adds the enforcing mode. Until 3b lands on `main` no code reports
  that name, so requiring it blocks every pull request. The writer in this
  change refuses any check that is not the neutral shadow check.
- **Startup refusals.** The workflow refuses a missing switch or credential;
  the CLI refuses a missing or malformed token. Each names the missing input. A pull request list that fails, arrives malformed or
  reaches its page bound (10 pages of 100) counts as a run error, never as an
  empty sweep. A verdict whose evaluation could not read everything it needed
  is `fail` and also a run error: the report says `complete: false` and the
  command exits 1. That covers a failed request, a tree GitHub truncates, a
  review, commit or file listing at the evaluator's page bound, a blob that
  cannot be read whole, a required-check listing that does not add up, and a
  response that is not the object or list its read asked for, and a
  response that lacks a field the evaluator needs (an empty object for a
  comparison, a workflow run or the pull request is never a decision: an
  absent field is an incomplete read, a field with another value than the
  guard requires is a decision). The evaluator
  marks such a verdict with `incomplete_read: true` in its evidence
  (`INCOMPLETE_READ_REASONS` for the reasons that always mean it, the mark
  alone for a mixed reason such as `ci_not_green`). The runner counts an
  evaluation as completed only when its verdict and reason are on a closed
  list of decisions and the mark is absent, so a reason the evaluator gains
  later is a run error until a reviewed change classifies it. An earlier
  revision treated only `github_read_failed` and `evaluation_error` as
  unread, and a truncated tree gave exit 0 with `complete: true`. Two choices
  to know: `changed_during_evaluation` stays a decision (the state moved; the
  next run judges the new state), and a pull request whose fork was deleted
  (`head.repo` is null) stays a decision.
  The run's exit code reports execution errors; the report carries verdicts.
  Response JSON nested deeper than the interpreter's recursion limit raises
  `RecursionError`, not `ValueError`; `_request` converts both to the same
  failed read, so the command prints its JSON report and exits 1
  (#2257 R2-P3-6). Fake-opener tests cover this; no live response exercised it.
  The "Evaluate and report" step pipes the command into `tee` under
  `set -euo pipefail`, so the step fails when the command fails; a test runs
  the step's script with a failing command (#2257 R2-P3-7).
- **No authority in the list.** The runner uses the open pull request list as a
  work list only. Each verdict comes from the evaluator's own live reads.
- **The write filter does not isolate the key or the token.** The runner's
  writer refuses every request except a completed neutral shadow check, and
  the token's permissions rule out merges, statuses and dispatches. The
  writer's filter binds only code that calls it. The `run` job checks out the
  dispatched `main` commit, installs it with
  `uv sync --no-config --locked --python 3.13 --extra api --no-dev`, passes
  the private key to `actions/create-github-app-token` as a step input, and
  passes the token it gets back in `MERGE_GUARD_TOKEN` to
  `.venv/bin/axiom-encode merge-guard-run`, which imports the encoder package
  before it reaches the runner. Code anywhere in that chain, including a
  dependency or a file an earlier step leaves on the runner, can read the
  token and use its permissions directly; in `shadow` mode those include
  writing any check run on `rulespec-<country>`. Code that runs or persists
  before the token step can also obtain the private key when the token action
  receives it; the key-exposure set includes that earlier code and persistence. Whoever holds the key can
  mint tokens for any of the App's installations, up to the repositories and
  permissions each installation grants, for as long as the key stays valid. Narrowing, expiring or revoking the
  workflow's requested token does not limit other tokens that key holder can
  mint. Change 3 adds no mechanism that closes the chain, and checklist step 1 of §8
  makes one a precondition.
- **Open checks.** Whether an installation token for `rulespec-<country>`
  alone can read the public signing run in `axiom-encode` (the evaluator
  reaches step 6 only for a v6 unit, and the production writer emits only v5).
  A retained 2026-11-13 observation counted about 49 open pull requests;
  each evaluation makes multiple reads, and no timed-sweep load test
  establishes a safe cadence. Size the cadence before
  anyone adds the `schedule` trigger. On 2026-11-15, check runs on
  `rulespec-us` carried `app.client_id`; a guard App check without it would
  make the runner write the verdict again on every run rather than suppress it.
  `_already_reported` rejects a listing it did not read whole. GitHub's
  [List check runs for a Git reference](https://docs.github.com/en/rest/checks/runs#list-check-runs-for-a-git-reference)
  (read 2026-11-17) documents `check_name`, `app_id`, `filter` with the
  values `latest` (the default, "returns the most recent check runs") and
  `all`, `per_page` with a maximum of 100, `page`, and a response of
  `total_count` and `check_runs`. It also limits the listing to the 1,000
  most recent check suites of a reference. It does not say how `latest`
  groups runs. The runner asks for `filter=all`: every shadow-named run of
  the head is listed, `total_count` is the number of listed runs, and the
  App's newest check is its listed run with the highest id. With `latest`
  the page arithmetic would depend on whether `total_count` counts the runs
  before or after the filter. Observed on 2026-11-17 for the check
  `validate / validate` on two commits of `rulespec-us` whose run was rerun
  (`9be9d91e5`, three attempts; `f3ac29bfe`, two): `latest` returned one run
  with `total_count` 1, `all` returned three and two runs with `total_count`
  3 and 2. Those are attempts of one Actions job. No observation covers
  several check runs that an App creates with one name on one head
  **[check live]**, so the runner does not rely on `latest` for them.
  The runner reads up to 10 pages of 100 (#2257 R2-P3-8). Past 1,000 listed
  checks, or when the pages do not add up to one stable `total_count`, it
  writes no check for that head and the run exits 1; it never treats a
  partial listing as "already reported". **Limit that `filter=all` brings:**
  every shadow-named check on a head counts toward the 1,000, the App's own
  earlier ones included (one per changed verdict, reason or detail on that
  head). Any workflow of the RuleSpec repository with `checks: write` can
  create checks with the shadow name, so more than 1,000 on one head
  withhold that head's shadow check until someone changes the bound; the
  run reports the error and exits 1. The runner holds the App's client ID,
  not its numeric `app_id`; whether the `app_id` filter would bound the
  listing to the guard App's own checks needs a live App **[check live]**.
  The identity of a shadow check (`external_id`) is
  `pr-<number>:<digest>`, where the digest covers the pull request number,
  the verdict, the reason and the detail. A verdict is for a pull request,
  not for a commit: the evaluator reads the reviews and the CI run of one
  pull request. Two pull requests can have the same head commit and
  different verdicts, and a check run attaches to the commit; an earlier
  revision left the number out, and two such pull requests replaced each
  other's check on every sweep. A check of the App for another pull request
  on the same commit is set aside when the runner looks for "its newest
  check"; a check of the App whose `external_id` has any other form stays in
  the comparison, so it can cause a new write and can never suppress one.
  The evidence is not hashed: it names the `main` tip, so hashing it
  would write a new check on every open pull request each time `main` moves.
  When only the evidence changes on one head (another approving owner, a
  rerun of CI), the runner skips the write and the newest shadow check's
  summary still shows the earlier evidence; the printed report carries the
  current evidence.
- **Known limit of the sweep, acceptable for shadow only.** The runner reads
  the list by page number. A pull request that opens or closes during the read shifts
  the pages, so one sweep can miss a pull request or see one twice (twice is
  a run error). A missed pull request has no shadow check until the next
  sweep. `complete: true` in the report therefore means "every pull request
  of the work list this run obtained was evaluated from complete reads and
  every intended check was written". It does not mean that the list held
  every open pull request; a sweep is not a census. An enforcing check would leave that pull request without its
  required check, so change 3b must read from a stable snapshot or trigger per
  head.

### Enforcing runner as built (change 3b, required nowhere)

Change 3b adds the enforcing mode as a workflow that an organization ruleset
can require. It follows option (g') of the key-mechanism research: no GitHub
App and no private key. This change chooses no mechanism and creates no
setting. The checklist of §8 still describes the App binding; a follow-up
change rewrites it if the maintainers choose the ruleset.

**What is off, and the one thing that switches it on.** Nothing requires the
workflow. It becomes a merge requirement of a RuleSpec repository only when
an organization owner creates an organization ruleset "Require workflows to
pass before merging" that names
`.github/workflows/content-bound-merge-guard.yml` of axiom-encode at a commit
SHA and targets that repository. No variable, key, environment or repository
setting switches it on. The research report reads GitHub's documentation as
letting only organization owners edit an organization ruleset; this change
did not test that. In axiom-encode itself the workflow's triggers fire on
the encoder's own pull requests and merge groups; there the command prints
`"inert": "source_repository"`, makes no network read and exits 0 (see "The
inert path" below for its conditions).

| Item | Value |
|---|---|
| Workflow | `.github/workflows/content-bound-merge-guard.yml`, `name: content-bound-merge-guard`, one job `guard` named `content-bound-merge-guard` (the check name) |
| Triggers | `pull_request` and `merge_group`, no filter and no activity types. No `workflow_dispatch`, `workflow_call`, `schedule` or `pull_request_target` |
| Permissions | `contents: read`, `pull-requests: read`, `checks: read`, `actions: read`. The job token is read-only; the job has no secret, variable, environment or `id-token` |
| Skip paths | None: no `if`, no `continue-on-error`, no `concurrency`. A skipped job would count as passed |
| Code it runs | The stdlib guard bundle: `scripts/merge_guard_launch.py` and `merge_guard_runner.py`, `content_merge_guard.py`, `reviewed_pr_admission.py`, `applied_manifest_v6.py`, `rulespec_citation_paths.py`, `statute.py`. A sparse checkout of exactly these files at `github.workflow_sha`, copied next to an empty `axiom_encode/__init__.py`. No `uv`, `pip`, cache, console script or encoder package |
| Bundle digest | The workflow carries `BUNDLE_SHA256` as a literal and refuses a bundle with another digest. The digest is the sha256 of the lines `<sha256 of the file>  <path>` for `launch.py`, `axiom_encode/__init__.py` and the six modules in list order: the output of `sha256sum <those paths> \| sha256sum` in the bundle directory. A test recomputes it from the working tree, so a change to any bundle file fails CI until the same change updates the literal in `.github/` |
| Launcher | `python3 -I -S launch.py`. It refuses to run without `-I` and `-S`, in a directory that holds anything but the bundle files and the one directory `axiom_encode`, when a bundle file is not a regular file (a link, a FIFO), when an import asks for an `axiom_encode` module off the list, or when such a module was loaded from another directory. It appends the bundle directory to `sys.path`, after the standard library. It takes no argument. It exits 0 only when the command returns the integer 0; every other return value and everything the command raises, `SystemExit` included, is exit 1 |
| Command | `merge_guard_runner.enforce_command` (also `axiom-encode merge-guard-enforce`). Inputs come from the runner environment only: `GITHUB_REPOSITORY`, `GITHUB_EVENT_NAME`, `GITHUB_EVENT_PATH`, and the job token in `MERGE_GUARD_TOKEN`. No argument selects a pull request, a repository or a mode |
| Result | The exit code, which is the job's conclusion. 0 only when the verdict and its reason are in `SUCCESS_VERDICTS` (`pass`: `content_bound_approval`; `not_applicable`: `no_guarded_content`, `earlier_lane_v5`), the verdict is bound to the event's head, and the run has no error. The two success reasons of the proposed infrastructure lane (`control_plane_content_bound_approval`, `infrastructure_as_today`) are not in the set while that lane is off: a verdict with one of them fails the job, and the reviewed change that decides the lane adds them. 1 for every `fail`, every read error, a malformed event, another event, another repository and an absent token. The runner creates no check run, so no `neutral` result exists; it sends `GET` requests only |

**The inert path, and the one assumption that would fail open.** The inert
path is the only way the job ends with success without an evaluation. The
command takes it only when `GITHUB_REPOSITORY` is
`TheAxiomFoundation/axiom-encode` and the event payload, read with the same
bound and strict parser as every event, agrees: the event is `pull_request`
or `merge_group`; `repository.full_name` is the encoder repository; and for a
`pull_request` event the pull request's own base repository
(`pull_request.base.repo.full_name`) is the encoder repository too. The
payload must also be a whole event of its kind: for `pull_request` a
`pull_request` object with a number that the payload's `number` repeats and
an exact head commit; for `merge_group` a `merge_group` object with an exact
`head_sha` and `base_sha`, a `head_ref` of the form
`refs/heads/gh-readonly-queue/<branch>/pr-<N>-<40 hex>` and a `base_ref`
`refs/heads/<branch>` for the same branch. Any
disagreement, an incomplete event, an absent or unreadable event file and a
payload that is not strict JSON are exit 1. A `merge_group` payload has no
second field that names a repository, so for that event the shape is all the
command can test. (The review of head `979124f10` found that a `merge_group`
event holding only `{"repository": {"full_name": "TheAxiomFoundation/axiom-encode"}}`
ended with exit 0 and `inert`; it is exit 1 now.)

Every other unverified item of this section fails closed. This one would
fail **open**: no live ruleset run has shown what `GITHUB_REPOSITORY` and the
event payload are when a ruleset runs the workflow for a RuleSpec repository.
GitHub's troubleshooting page for rulesets, under "Supported directory",
suggests the condition `github.repository != 'my-org/source-repo'` for a
workflow that should run only outside its source repository (read
2026-11-17 in the documentation source, `github/docs`). That is indirect
support that the value is the target repository; no page states it. If a
ruleset run carried the encoder repository both in `GITHUB_REPOSITORY` and in
those payload fields, every pull request of the RuleSpec repository would
pass with no evaluation. The event check narrows the assumption; it does not
remove it. **Activation hold, one canary for each trigger:** before the
ruleset goes Active, on the target repository and under the throwaway or
Evaluate-mode ruleset, (1) a pull request with no lane (for example one that
changes only a workflow file) must show a **failed**
`content-bound-merge-guard` job of the `pull_request` event, and (2) the
merge group of such a pull request must show a **failed** job of the
`merge_group` event. Each job's log must show a report with a `verdict` (or,
for the merge group, an `error` of the wait), with `"repository"` equal to
the target repository, and not `"inert"`. A passed job, or a report with
`"inert"`, for either trigger stops the activation. The hold in the workflow
file's header describes the pull request case; the queue case is a second,
separate observation, because the `merge_group` payload carries no second
repository field and nothing but a live run shows what it holds.

A further signal was considered and not added: a read of
`/repos/TheAxiomFoundation/axiom-encode/actions/runs/<GITHUB_RUN_ID>` with
the job token, which would succeed only if the run belongs to the encoder
repository. It would make every pull request of axiom-encode depend on a
network read for a job that judges nothing there, and whether a ruleset run's
id resolves in the target or the source repository is itself not documented.
The experiment (step for `GITHUB_REPOSITORY`) settles the question directly.

**`pull_request` event.** The number is `pull_request.number` and must equal
the payload's `number`; the event head is `pull_request.head.sha`. The runner
calls `evaluate`. A verdict whose evidence names another head than the event
head becomes `fail` (`event_head_is_stale`): the run's check attaches to the
event head, so a verdict for a head that moved, or a re-run of the run of an
older head, never satisfies it.

**Waiting for `validate / validate`.** The guard run starts together with
the required check, and nothing starts it again when that check finishes. On
`fail` with reason `ci_not_green` the runner polls the check runs named
`validate / validate` on the event head every 180 seconds
(`CI_POLL_SECONDS`, the cadence of the merge-group wait), until at least one
exists and all are completed, for at most 18,000 seconds, five hours
(`CI_WAIT_SECONDS`), and 101 polls (`MAX_CI_POLLS`). It then evaluates once
more, and that verdict is final. The wait only delays: a settled check is not
a verdict, and a poll that cannot be read whole leaves `fail` and makes the
run an error. The wait starts only for a `ci_not_green` that is a decision
(the check is absent, pending or red). A `ci_not_green` that carries the
evaluator's incomplete-read mark (a check listing that does not add up, a
response of the wrong shape) is an error of the run with no wait and no
second evaluation, like every other read that could not be made whole: the
report says `an evaluation could not read GitHub` and the job fails. Every
other verdict is final at once. In the evaluator's step
order an unapproved v6 unit fails at step 5 (`no_approval`) before step 7
reads CI, so it does not wait; a test pins that it makes no check-run read.

**Measured duration of the required check [live read].** Read on 2026-11-17,
about 6:57pm EST, with one read-only call:
`gh api "repos/TheAxiomFoundation/rulespec-us/actions/workflows/repository-checks.yml/runs?event=pull_request&status=success&per_page=40"`
(the 40 newest successful `pull_request` runs, created 2026-11-07 to
2026-11-17; duration = `updated_at` minus `run_started_at`, so for a re-run
it is the last attempt; 2 of the 40 were re-runs). 38 runs took 172 to 227
minutes; the other two took 42 and 55. The median of the 40 is 207.5
minutes. The independent review of this change measured the same sample
about ten minutes earlier with the same result. No `merge_group` run of that
workflow exists yet (`event=merge_group` lists 0), so the group's duration
is not measured; rulespec-us#2160 reports 2.5 to 4 hours [author-reported].
The sample is ten days of one repository; a larger matrix makes the check
slower.

**Why the wait is five hours.** The wait was 60 minutes with a poll every 30
seconds until review round 2 (P2-1). With the measured duration that wait
ended before the check in 38 of 40 runs, so every head that reaches the CI
rule (every v5 lane, every approved v6 head, every control-plane head once
that lane exists) ended `fail`, `ci_not_green`, and needed a manual re-run
about two hours later. Five hours leave 73 minutes over the slowest measured
run. A check that takes longer than five hours ends the job with `fail`,
`ci_not_green`, as before; then someone re-runs the failed job after the
check is green.

**What the wait costs.**

- *Runner time.* One GitHub-hosted job stays busy for each head that reaches
  the CI rule, for as long as that head's required check runs: about 3 to 4
  hours today. `repository-checks.yml` has no `concurrency` key (read in a
  checkout of `rulespec-us`, 2026-11-17), so a push to a pull request does
  not cancel the check of the older head, and the guard job of the older
  head also waits until that check ends. GitHub documents 500 concurrent
  jobs on standard hosted runners for the Enterprise plan and 60 for Team
  ([Actions limits](https://docs.github.com/en/actions/reference/limits),
  read 2026-11-17) [docs]; the organization's plan reads `enterprise`
  (`gh api orgs/TheAxiomFoundation --jq .plan.name`, 2026-11-17) [live read].
  Each waiting guard job takes one of those slots, next to the jobs of the
  check it waits for. `rulespec-us` is public; whether the job is billed was
  not checked.
- *Requests.* A waiting pull-request job makes 20 polls an hour, one read
  each: 20 requests an hour. One hour can hold both of its evaluations (a
  wait shorter than an hour; the review of head `979124f10` measured 16 + 20
  + 25 = 61 reads in 3,420 simulated seconds on the fixture), so its
  costliest hour is at most 20 + 2 x 30 = 80. The job token's limit is "1,000
  requests per hour per repository" [docs, link below], shared by every
  workflow of the repository that uses the job token. With **N** jobs
  waiting at the same time the polls alone use 20 x N requests an hour: the
  whole limit at N = 50. Counting every job at its costliest hour (80), the
  limit is reached at N = 12. Over a whole run of 3.5 hours a job makes
  about 70 polls and two evaluations, about 130 requests, 37 an hour, so
  about 27 jobs that start evenly spread use the limit. These numbers leave
  no room for the other workflows; what they use is not measured. In the
  last 100 `pull_request` runs of the required workflow (the same read, 100
  runs) the busiest hour started 8 runs and, with 3.5 hours each, about 28
  heads can be in CI at once at that rate. So the 1,000 limit can be reached
  on a busy day.
- *At the limit the job fails closed.* A rate-limited read is a failed read.
  In an evaluation it gives `fail` (`github_read_failed`) and a run error.
  In a poll it ends the wait: the verdict stays `fail`, `ci_not_green`, the
  report names the error, and no second evaluation is made. For a merge
  group it is an error with no verdict. No path gives a pass. Someone
  re-runs the failed job in a later hour.
- *The higher limit.* GitHub documents "15,000 requests per hour per
  repository" for "requests to resources that belong to a GitHub Enterprise
  Cloud account" [docs, same page]. Whether a job token of `rulespec-us`
  gets that limit is not verified: it needs the `x-ratelimit-limit` header
  of a request made with a job token of that repository **[check live]**.
  At 15,000 the same arithmetic gives N = 300 at the costliest hour.
The poll matches check runs by name only (`_ci_settled`): any completed check
named `validate / validate` on the head ends the wait early. For a pull
request that only brings the second evaluation forward, and that evaluation
verifies the check itself (GitHub Actions app, the `pull_request` run of
`repository-checks.yml` for this pull request and head, success), so the
result of an early end is `fail`, never a pass.

**`merge_group` event: evaluated as late as possible.** The run of a merge
group starts when the group is created. It first waits until the group's own
`validate / validate` run has completed with success, and evaluates once
after that. See §6 for the wait, its bounds and the window that remains.

**Job timeout.** `timeout-minutes` is 345. Counted at the socket timeout of
30 seconds for each request (`REQUEST_TIMEOUT_SECONDS`) and 30 requests for
an evaluation (900 seconds), the longest run of each event is:

| Event | Evaluation | Wait | Last poll interval | Last poll | Evaluation | Total |
|---|---|---|---|---|---|---|
| `pull_request` | 900 | 18,000 | 180 | 30 (1 read) | 900 | 20,010 s, 333.5 minutes |
| `merge_group` | none before the wait | 18,000 | 180 | 90 (3 reads) | 900, then 90 for the second read of the group's check (3 reads) | 19,260 s, 321 minutes |

A wait checks its clock after a poll and then sleeps one poll interval, so
its last poll can start up to one interval after the wait's bound; review
round 2 (P3-2) found that the earlier formula left that interval out. The
tripwire test computes both totals from the runner's constants and requires
the timeout to cover them and to stay below 360 minutes, the limit of a
GitHub-hosted job ("Each job in a workflow can run for up to 6 hours of
execution time", [Actions limits](https://docs.github.com/en/actions/reference/limits),
read 2026-11-17). The timeout leaves 11.5 minutes over the longest run for
the checkout, the Python set-up and the bundle build, which the formula does
not count. The socket timeout bounds each blocking operation, not a whole
request; a response that arrives very slowly can exceed these numbers, and
then the job timeout cancels the job, which fails closed.

**Request volume (measured on fixtures; one page per list).**
`tests/test_merge_guard_runner.py` pins these numbers of GitHub requests per
evaluation:

| Evaluation | Requests |
|---|---|
| Allowlist only (`not_applicable`) | 5 |
| No lane (`fail`) | 5 |
| v5 lane, one unit (`not_applicable`) | 14 |
| v5 lane, five units | 26 (three more per unit: its manifest and two module files) |
| v6 unit, unapproved (`fail` before CI) | 15 |
| v6 unit, `pass` | 25 |
| Control-plane lane, `pass` (lane switched on in the test only) | 17 |
| Merge group of a v6 unit, `pass` | 29, after the wait. The whole run with one poll is 33: the check-run listing, the group's workflow run, the evaluation, then the listing and the workflow run once more |

An evaluation is counted as 30 requests below (the largest measured is 29).

| Event | Polls | Reads of one poll | Evaluations | Worst case | Driven by a test |
|---|---|---|---|---|---|
| `pull_request` | at most 101 (`MAX_CI_POLLS`) | 1: the listing (`CI_POLL_READS`) | 2 | 2 x 30 + 101 x 1 = 161 | a full wait, the check completed at the last poll, then a whole second evaluation: 16 + 101 + 25 = 142 with the v6 fixture, whose first evaluation stops at the CI rule after 16 reads and whose second makes 25 (the test counts each evaluation by itself; an earlier revision of this row said 12 and 29, which has the same sum and was wrong) |
| `merge_group` | at most 101 (`MAX_MERGE_GROUP_POLLS`) | at most 3 (`MERGE_GROUP_POLL_READS`) | 1, then one more read of the group's check (at most 3 reads, `GROUP_CI_RECHECK_READS`) | 3 x 101 + 30 + 3 = 336 | every poll at 3 reads, then the evaluation and the second read: 3 x 101 + 29 + 3 = 335 |

A poll of the merge-group wait is one listing read; it reads the workflow
run of each listed check only when all listed checks say `completed`. In an
honest run with one listed check that is the last poll, so an honest
merge-group run of the full five hours makes about 101 + 1 + 29 + 2 = 133
requests. Review round 2 (P3-3) found that the earlier arithmetic assumed
two reads for the costliest poll, while two listed checks (the first with a
completed run, the second with a run in progress) cost three. The run now
refuses a listing of more than two checks with the required name on the
group head (`MAX_GROUP_CHECK_RUNS`; an error of the run, no evaluation), so
three reads are the most one poll can cost, and a test drives that case for
every poll of a full wait. `MAX_ENFORCE_REQUESTS` is 350 (it was 250, which
the three-read case exceeded, failing closed): past it every read fails and
the result is a failed job. The second read of the group's check (review of
head `979124f10`) adds at most 3 requests to a merge-group run; 336 stays
under the cap, so the cap is unchanged. In any one hour a waiting run of
either event makes 20 polls: at most 80 requests for a pull request in an
hour that holds both of its evaluations (above), and at most
60 + 30 + 3 = 93 for a merge group in the hour that holds its evaluation. GitHub documents the job
token's limit as "1,000 requests per hour per repository", and 15,000 for
resources of a GitHub Enterprise Cloud account
([Rate limits for the REST API](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api),
read 2026-11-17). Consequences that no load test has measured:

- Waiting pull-request jobs share the 1,000 limit: see "What the wait
  costs" above for the number of concurrent jobs that reaches it. A
  merge-group run adds 20 to 60 requests in each hour of its wait (93 in its
  last hour); with a group size of 1 and one group at a time that is one
  such run.
- A real pull request with more than 100 files, commits or reviews needs
  further page reads; the fixtures have one page of each.
- A v5 lane of `u` units costs about `11 + 3u` requests per evaluation. With
  two whole evaluations and a full wait of 101 polls the cap of 350 admits
  about 37 units (2 x (11 + 3u) + 101 <= 350; the second read of the group's
  check does not enter this bound, it belongs to the merge-group run). A
  merge-group run of such a train costs the polls, one evaluation of about
  `15 + 3u` (the pull request's `11 + 3u` and four reads for the group) and
  the second read: with one listed check, 100 + 2 + (15 + 3u) + 2 <= 350
  admits about 77 units; when every poll costs three reads (a second check
  with the required name on the group head),
  3 x 101 + (15 + 3u) + 3 <= 350 admits about 9 (it was about 10 before the
  second read). A larger train fails closed.
  Raise the cap in a reviewed change (which changes the bundle digest)
  before a bulk landing.

**Limits of the trigger set.**

- No trigger follows a review. A v6 unit is unapproved when its signed head
  is pushed, so its first run fails at once (`no_approval`, no wait); after
  the approval someone must re-run the failed job. That re-run then waits
  for the required check if it has not completed. A head that is approved
  before its run starts, and every v5 lane, needs no re-run: its one run
  waits for the check. A re-run is also needed after a wait that timed out
  or met a read error. Whether a re-run updates the ruleset's result is
  unverified **[check live]**.
- A dismissal after a pass leaves the pull-request run green: this runner
  has no sweep, and no event follows a review (§9, "Dismissal just after a
  pass"). The merge-group run evaluates after the group's own check has
  completed (§6), so with a merge queue the dismissal is seen unless it
  comes in the last seconds before the merge. Without a merge queue nothing
  withdraws the green job.
- No trigger follows the change of a draft to ready for review: a ruleset
  runs the workflow on the `opened`, `synchronize` and `reopened` activity of
  `pull_request` (coordinator-reported from GitHub documentation; the
  independent review of this change confirmed it), and `ready_for_review` is
  not among them. The v6 lane refuses a draft (`pr_is_draft`), so the run of a draft's
  head fails and stays failed after the pull request is marked ready, until
  someone re-runs the job or pushes a new head.
- The evaluator reads the whole tree of `main` and of the head with
  `git/trees/<sha>?recursive=1` and refuses a truncated response. GitHub
  documents a limit of 100,000 entries and 7 MB for that response. Measured
  2026-11-17 on `rulespec-us` `main` (read-only `gh api`): 18,398 entries,
  5,050,452 bytes as `gh api` receives it, `truncated: false` (an
  earlier review agent of this workstream reported 6,092,589 bytes for the
  same 18,398 entries with another client; that figure is author-reported,
  with no record of the read in this repository). The entry count is far from its limit; the byte size
  is at 72 to 87 percent of 7 MB. This is behaviour of the evaluator from
  change 1; the new consequence is that under enforcement, once the tree
  passes the limit, **every** evaluation fails and no pull request of that
  repository can merge until the evaluator reads trees another way. Watch
  the size before activation and before each bulk landing.
- GitHub does not start workflows for events that the job token causes. The
  signed commit must reach the pull request by another identity, as today.
- Each run judges its own head, so the page-number sweep of the shadow
  runner is not used and no work list or snapshot is needed.

**Reader fix that this change needed.** The token reader of change 3 refused
every path that contains `..`. The evaluator's second read is
`compare/<base>...<head>`, so with the real reader every evaluation failed
with `github_read_failed`; the shadow tests had replaced the reader with a
fake. The reader still refuses every `..`, a `.` segment and a
percent-encoded dot, with one exception: a path segment that is exactly
`<40 hex>...<40 hex>`. A test sends every path of every lane through it.

**Verified live, in axiom-encode only.** The pull request of this change
started the workflow on `pull_request` in axiom-encode
([run 44150203163](https://github.com/TheAxiomFoundation/axiom-encode/actions/runs/44150203163),
2026-11-17). The checkout fetched `github.workflow_sha`, which was the pull
request's merge commit; the hosted runner's `sha256sum` gave the digest of
the literal; and the launcher under Python 3.13 printed
`"inert":"source_repository"` and ended the job with success. That run
exercised no RuleSpec repository, no ruleset and no evaluation.

**Unverified live.** These need a maintainer's experiment with a throwaway
ruleset; nothing here was run against a ruleset:

- that a ruleset can run this workflow on `pull_request` and `merge_group`
  of another repository, ignore nothing it needs, and pin the file by SHA
  (coordinator-reported from GitHub documentation, 2026-11-17; not run);
- that another workflow or App cannot satisfy the rule with a check of the
  same name. A tripwire test keeps every other axiom-encode workflow from
  using the name; it cannot see workflows of a RuleSpec repository;
- that a re-run of the job refreshes the rule's result;
- that the job token of a RuleSpec repository can read the signing run of
  `axiom-encode` (step 6 of a v6 unit) and that `actions/checkout` can fetch
  public axiom-encode with it;
- the `merge_group` payload (`head_sha`, `base_sha`, `head_ref`, `base_ref`,
  and `repository.full_name`, which GitHub's webhook reference does not mark
  as required) and the form
  `refs/heads/gh-readonly-queue/main/pr-<N>-<40 hex>`. A payload without
  one of them fails the job;
- what `merge_group.base_sha` is. GitHub's API description calls it "The SHA
  of the merge group's parent commit" (schema `merge-group`, read
  2026-11-17). For a queue that rebases several commits, or for an entry
  behind another entry, the parent of the group head may not be the `main`
  tip; step 2 of §6 then always fails (closed) **[check live]**;
- that the group's required check appears on the group head with the name
  `validate / validate`, from the GitHub Actions app, with a `details_url` of
  a workflow run whose `event` is `merge_group`, whose `path` is
  `.github/workflows/repository-checks.yml` and whose `head_sha` is the group
  head. If one of these differs, every merge-group run fails (closed)
  **[check live]**;
- that the merge queue merges a group only after this job has ended, and how
  long after;
- what `github.workflow_sha` is for a ruleset workflow. The digest literal
  makes a wrong value fail closed: a checkout of other bytes cannot match it;
- that `GITHUB_REPOSITORY` and the event file describe the target repository
  in a ruleset run. This is the one item that would fail open; see "The
  inert path" above for the narrowing and the activation hold;
- the behaviour on rate limiting and the limit a job token of a RuleSpec
  repository really has (1,000 or 15,000 an hour);
- the duration of `validate / validate` on a merge group against the 5-hour
  wait. The duration on a pull request is measured (above): 172 to 227
  minutes for 38 of 40 runs, under the 5-hour wait.

## 5. Manifest and encoder changes (planned, not in this change)

### Manifest (D1)

With the reader switch on, verifiers admit schema
`axiom-encode/applied-rulespec/v6` only for
`tool == "axiom-encode promote-reviewed-candidate"` with `backend` absent. The
field set takes `_REVIEWED_CANDIDATE_MANIFEST_FIELDS` (or its per-file waiver
variant), swaps `reviewed_rulespec_ref` for `candidate_rulespec_ref`, and adds:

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
(open question 14).

### Reader (change 2, present and switched off)

`applied_manifest_v6.py` holds the reader contract and one switch,
`V6_READER_ENABLED`, which is `False`. The reviewed encoder source defines the switch as a constant. It has no environment variable, flag or repository setting, so a
RuleSpec PR or workflow cannot turn it.

Which reader does what, with the switch off and on:

| Reader | Off (today) | On |
|---|---|---|
| `_load_verified_applied_encoding_manifest_payload`, and so its callers (19 call sites in `cli.py`, and others in reviewed repair, run-log export, telemetry sync, the regeneration judge and notary administration): validation coverage (`guard-generated`), promotion, retire, path and metadata migration, import inventory, legacy replacement, reviewed repair; with and without `historical_verification` | refuses | admits an exact signed v6 |
| `_guard_base_manifest_claims` (a manifest on the immutable base) | refuses | admits an exact signed v6, as obligations only |
| Readers of a nested manifest (`_retired_model_manifest_issues`, `_migrated_model_manifest_issues`, `_legacy_replacement_manifest_issues`) and `_historical_manifest_refresh_inputs` | refuse | refuse |
| `supabase_sync.run_from_apply_manifest`, `prepare_signed_backfill.py`, the canonical-refresh selection in `targeted-signed-reencode.yml`, `_canonical_replacement_baseline` | refuse or ignore (v5 only) | refuse or ignore (v5 only) |

With the switch on, a reader counts a v6 manifest as an exact signed v6 only
with the promotion tool and no `backend` key; a valid signature over the whole
payload; the exact v6 field set; the exact
`attestation_scope` shape; `candidate.head_sha == candidate_rulespec_ref`; and
`candidate.repository` equal to the repository of the manifest's attested
`source_attestation.rulespec_root`. It applies the producer,
validation-execution, source and waiver checks of the v5 promotion contract.

- **Historical verification admits v6 when the switch is on.** A
  landed v6 manifest becomes history that every later change must verify
  (`historical_verification=True` reads the manifests of unchanged files). If
  that reader refused v6, the first v6 landing would turn later validation
  red. It admits v6 on the same terms as a v5 promotion manifest, and no
  wider.
- **The reader and the evaluator share one repository rule.**
  `is_promotion_repository` (`TheAxiomFoundation/rulespec-<country>`) defines
  it for both. The reader binds the scope's repository to the
  manifest's attested RuleSpec root, which the loader compares with the
  checkout. It cannot compare the named PR, author or dispatcher with GitHub;
  the merge guard does (§3 steps 4 and 6, case 19).
- Only a manifest with the v6 label takes these paths. A change that
  carries no manifest (workflows, pins, ledgers, tooling, ProgramSpec) reaches
  no reader of this change, with the switch on or off.

**The switch rule.** The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request.

Change 5 must wait for the required check before it enables the writer
and admission without approval. With the reader on, `validate / validate` treats an
exact signed v6 manifest like a reviewed v5 one: it proves validation and
nothing about review. `owner_review_state` (`none` for v6, `not-recorded`
for the earlier lane) exists for callers to tell the two apart (D1), and it
has no production caller yet. Since #2301 the earlier lane admits on an
enrolled owner's dispatch with no approving review of the candidate
(`docs/reviewed-pr-promotion.md`, "Admission basis"), so a v5 promotion
manifest no longer implies a review before signing, and with
`OWNER_APPROVAL_REQUIRED` at `False` admission checks no approval before
signing. The proposed D2 control uses the guard for owner approval; the v6 reader
checks validation. The current source keeps the reader off. This was chosen over wiring a refusal into
`validate` now: activation would have to remove it again, and the guard, not
`validate`, is the control proposed in D2.

The readers in the last row of the table do not read v6 yet: they treat a v6
manifest as absent or foreign. They matter only after a v6 module lands on
`main`, and belong to change 5. The unreceipted-retirement scan has no v6 field class, so
it scans every string of a v6 manifest.

Later changes turn the switch on (change 2b) and make the promotion writer
emit v6. A verifier from before change 2b rejects v6, so no v6 manifest can
pass `validate / validate` until `rulespec-us` bumps its encoder pin.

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

## 6. Merge queue and `notary-guard`

`content_merge_guard.evaluate_merge_group(repository, group_head, group_base,
pr)` judges a merge group that holds exactly one pull request. No merge
queue or ruleset uses it; only the enforcing runner calls it, for a
`merge_group` event.

- **Inputs.** The event's `merge_group.head_sha` (`G`), `base_sha` (`Bq`) and
  `head_ref`. The runner requires `head_ref` to match
  `refs/heads/gh-readonly-queue/main/pr-<N>-<40 hex>` whole and `base_ref` to
  be `refs/heads/main`, and takes the pull request number `N` from it.
- **First the wait, then one evaluation.** The run starts when the queue
  creates the group, and the group's own `validate / validate` run then takes
  hours (rulespec-us#2160 reports 2.5 to 4 hours for each group and asks for
  a queue status-check timeout above 4 hours; these are that pull request's
  author's figures, not measured here). A verdict from the start of that time
  would not see an approval that is dismissed, or a `CHANGES_REQUESTED`
  review, while the group validates. So the runner polls the check runs named
  `validate / validate` on the **group** head `G` each 180 seconds
  (`MERGE_GROUP_POLL_SECONDS`), for at most 18,000 seconds
  (`MERGE_GROUP_WAIT_SECONDS`, five hours) and 101 polls, and calls
  `evaluate_merge_group` once, after the wait ends well. The wait ends well
  only when at least one such check is listed, all listed are `completed`,
  and each is the group's own run: its app is GitHub Actions, its `head_sha`
  is `G`, its `details_url` names a workflow run of this repository, and that
  run has `event` `merge_group`, `path`
  `.github/workflows/repository-checks.yml`, `head_sha` `G` and `status`
  `completed`. The identity matters here, unlike for a pull request: any
  workflow of the repository with `checks: write` can create a completed
  check with that name, and a wait that such a check could end would put the
  evaluation hours before the merge again. A check that says `completed`
  while its workflow run does not is waited for.
- **The same successful attempt, read again after the evaluation.** The
  success of the group's check is read before the evaluation, and the
  evaluation takes time (29 reads on the fixture). The review of head
  `979124f10` showed the gap: a group whose validation was replaced by a
  failed second attempt during the evaluation ended with exit 0. The wait
  now returns the identity of what succeeded: for each listed check its
  check run id, the id of its workflow run and that run's `run_attempt`.
  After an evaluation whose verdict is not `fail`, the runner reads the
  listing and the workflow runs once more (`_require_same_group_ci`, at most
  3 reads) and ends with success only when the check is completed and
  successful and the identity is the same set as before. A check that is
  now absent, in progress, red, on another run, at another attempt (a green
  one too), under another check run id, or joined by one more check is an
  error of the run: exit 1, with the verdict kept in the report. The second
  read does not wait; the queue entry needs a new group. A check or a run
  without a numeric id, and a run without a numeric `run_attempt`, are
  refused at the first read, because they could not be compared later.
  What remains open after this read is the time from it to the merge:
  the end of the job and the queue's own delay. No read follows the second
  read of the check.
- **What fails with no evaluation.** The wait ends without such a check
  (timeout, also when no check ever appears); a poll cannot be read whole or
  raises; a listed check is not the group's own run; or the check or its run
  concluded anything other than `success`. For the last case the other option
  was to evaluate anyway and leave the red group to the repository's own
  requirement of that check. Failing at once was chosen: it is simpler to
  state and to test (a red group never has a green guard job), and it does
  not depend on another setting. The report then has no verdict; the error
  names the cause.
- **The window that remains.** After the wait, the evaluation makes its reads
  (29 on the fixture) and ends with re-reads: for a v6 unit `evaluate` reads
  the pull request, the `main` tip, the reviews, the signing run and the
  required check a second time and compares (its step 8), and
  `evaluate_merge_group` then reads the group's commits and the `main` tip. The runner then reads the
  group's own check once more (above). The job then ends, and
  the queue can merge. A dismissal or a `CHANGES_REQUESTED` review that
  arrives after the last re-read of the reviews and before GitHub merges the
  group is not seen. That window is the rest of the evaluation after that
  read, the end of the job and the queue's own delay: seconds, if the queue
  merges promptly. It was hours before this change. Nothing here measured the
  queue's delay **[check live]**.
- **A residual that only the owner's experiment can settle** [inferred,
  untested]: a re-run of the group's validation that someone starts AFTER
  the guard job has ended. The guard job is then already green and nothing
  starts it again; if the queue waits for the new attempt of the group's
  check, the merge is held for that time with the guard's result from
  before it, and a dismissal in that interval is not seen. Whether the
  queue does wait for a re-run of a required check on a group commit,
  whether a re-run is possible there at all, and whether the guard's
  result still counts afterwards, is not on the pages read. Until a live
  run shows it, a re-run of a group's validation after the guard job ended
  is to be treated as a reason to remove the entry from the queue and add
  it again.
- **Algorithm of the evaluation.**
  1. `evaluate(repository, N)` gives the verdict `V` for head `H` over the
     live `main` tip `B`. A `fail` is the group's verdict.
  2. `Bq` must equal `B`: otherwise `fail` (`merge_group_base_not_main`).
  3. The commits `G` and `H` must have the same tree id: otherwise `fail`
     (`merge_group_tree_differs`). `H` is strictly ahead of `B` (step 1 of
     `evaluate`), so a merge, squash or rebase of `H` onto `B` has the tree
     of `H`. Equal trees bind every byte of the group to the judged pull
     request.
  4. `G` must be strictly ahead of `Bq`: otherwise `fail`
     (`merge_group_not_on_base`). The specification of this change did not
     ask for this read; it costs one request.
  5. `main` must still be at `B`: otherwise `fail`
     (`changed_during_evaluation`).
  6. The verdict is `V`'s verdict and reason, with `merge_group` (head, base,
     tree) added to the evidence. The function never raises, and every read
     error gives `fail`.
- **Group size 1 is a required queue setting, not something the evaluator
  proves.** A group of two pull requests fails when the second entry is
  built on the first group's commit, not on `main` (step 2), and when the
  group commit that holds two units has another tree than the judged head
  (step 3, case 24). That binds the group's **content**. It does not
  establish the group's **membership**: the evaluator reads the tree of `G`
  and no parent of `G`. The review of head `979124f10` built a group commit
  with an earlier queued merge as a parent and the same final tree; it
  passed. So a second pull request whose changes are already contained in
  the judged head (it adds nothing to the tree) can ride in the group and
  be marked merged with no verdict of its own; no byte reaches `main` that
  the judged pull request did not carry. To keep one group equal to one
  judged pull request, the queue must have a maximum group size of 1
  (rulespec-us#2160 plans it); activation requires reading that setting
  back, and a larger size is a reason not to activate. The same holds for
  a group whose final tree is the head of its last member (a second pull
  request that already contains the first): the evaluator reads and judges
  that one pull request only, and the first is merged with the group
  whatever its own checks said. With the queue's `HEADGREEN` grouping a
  group can include an earlier entry whose required check failed
  [reported by the review of the writer's lock, #2289; the GitHub page was
  not read by the author of this text]. So the requirement is four
  settings of the `merge_queue` rule, the ones the writer's lock (#2289)
  refuses to work without: `grouping_strategy: "ALLGREEN"`,
  `max_entries_to_merge: 1`, `min_entries_to_merge: 1` and
  `max_entries_to_build: 1`. **The evaluator does not enforce them and
  cannot prove a group to be a single pull request**: the commits between
  the base and the group head depend on the merge method (one squash
  commit, the rebased commits, or the head's commits and a merge commit),
  so a count of them refuses honest groups or admits dishonest ones. The
  queue settings, read back before activation, and the lock carry this
  requirement. A test records the
  limit (`test_a_group_with_an_earlier_queued_merge_as_parent_and_one_tree_passes`).
- **The head must be up to date.** `evaluate` requires `H` to be strictly
  ahead of the live `main` tip. After another pull request merges, a queued
  pull request that was not updated fails with `base_not_current_main`.
- **No wait for the pull request's own check.** The evaluation requires
  `validate / validate` green on `H` from the pull request's own run, as for
  a pull request event; the merge-group run does not wait for that one.
- **Queue settings this needs.** The queue's status-check timeout must be
  longer than the group's validation and this job's wait; the job's own
  limits are the 5-hour wait and the 345-minute job timeout. The guard job
  now ends last of the group's required checks, so each landing takes the
  group's validation time plus up to one poll interval (180 seconds) and the
  evaluation.
- **Unverified [check live].** The payload fields and the `head_ref` form
  above; what `base_sha` is (the API description says "the merge group's
  parent commit"); which workflow file version a `merge_group` run of a
  ruleset uses; whether the result of this job satisfies the queue; that the
  group's required check has the name and the run described above on the
  group head; and that the queue merges only after this job has ended, and
  how soon. The 40 hex digits of `head_ref` are not compared with anything.
- `notary-guard` runs independently. A later integration would let this guard
  report `not_applicable` for a notary lane whose immutable base carries
  `consumer.json` and whose lineage replaces apply manifests. The current
  evaluator has no notary-specific lane; question 6 of §10 remains open.

## 7. Adversarial test plan

`tests/test_content_merge_guard.py` holds the cases as fixture-driven unit
tests over an injected `fetch`. A skipped test states its reason and does not
count as a pass. The table retains the expectations with
`INFRASTRUCTURE_LANE_ENABLED = False`; it supplies no new execution result at
`ca39ebb2`.

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 1 | Owner approves before signing (no manifest at `C`) | fail | yes |
| 2 | Owner approves at `C`, then someone changes the primary by one byte | fail | yes |
| 3 | Owner approves at `C`, then someone signs new manifest bytes | fail | yes |
| 4 | Owner approves, then someone else merges `main` with the three blobs unchanged | pass | yes |
| 5 | As 4, but the merge commit also adds `.github/workflows/x.yml` | fail (scope) | yes |
| 6 | Only the PR author approves | fail | yes |
| 7 | Only the dispatcher approves, including a rerun whose `triggering_actor` differs from `actor` | fail | yes |
| 8 | Write collaborator outside the enrolled list approves | fail | yes |
| 9 | Account reuses an enrolled login with a different numeric id | fail | yes |
| 10 | Someone dismisses the approval later | fail | yes |
| 11 | Enrolled A approves, enrolled B requests changes | fail | yes |
| 12 | Approver later submits a `COMMENTED` review | pass | yes |
| 13 | PR supplies a primary as a symlink, executable mode `100755`, or submodule | fail | yes |
| 14 | PR places the primary outside the citation's canonical path | fail | yes |
| 15 | PR adds a workflow with a job that imitates the guard check name | merge blocked: wrong `app_id` | skipped: needs the App binding |
| 16 | PR rewrites `repository-checks.yml` so `validate / validate` passes | fail | yes: scope for a v6 unit, no lane otherwise |
| 17 | API truncates a tree, supplies an 11th review page, redirects, or returns HTTP 403/500 | fail; no cached pass | yes, for every read of a passing evaluation |
| 18 | Someone dismisses a review between the first and second read | fail | yes |
| 19 | v6 manifest whose `candidate.pull_request` names another PR | fail | yes |
| 20 | PR supplies only a v6 manifest, or supplies two v6 manifests | fail | yes |
| 21 | Manifest `applied_files` digest differs from the head blob | fail | yes |
| 22 | CI passes `validate / validate` on an older head while `H` remains pending | fail | yes |
| 23 | PR modifies a module that already exists on `main` | fail | yes |
| 24 | Merge group includes two units and lacks an approval for one | fail for the group when the second unit changes the tree or the group is built on another base. A second pull request that adds nothing to the judged tree is not detected: membership is not verified, the queue's group size of 1 is a required setting (§6) | yes for the two refused shapes: the tree differs, or the second entry's base is not `main`; the undetected shape is recorded by a test, not guarded |
| 25 | PR that changes only allowlisted files (docs) | not_applicable | yes |
| 26 | PR supplies unparseable JSON at a manifest path in the delta | fail | yes |
| 27 | Enrolled owner authored the commits; a third account opened the PR; the owner approves | fail, also when GitHub attributes the commit to no account | yes |

Cases 28-36:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 28 | PR changes content and rewrites a workflow without supplying a manifest | fail | yes |
| 29 | PR supplies an unknown manifest schema (`v7`, missing, not a string) | fail | yes |
| 30 | A symlink, submodule or executable replaces `.axiom`, the manifest directory, a jurisdiction or a content root | fail | yes |
| 31 | PR mixes v5 and v6 manifests, removes a manifest, or supplies a v5 manifest that omits changed content | fail | yes |
| 32 | CI passes `validate / validate` from `workflow_dispatch`, another repository or another PR | fail | yes |
| 33 | Manifest names a signing run from another repository or a commit outside encoder `main` | fail | yes |
| 34 | Manifest names a candidate commit outside the PR, or one with other content, or a base that is not an ancestor | fail | yes |
| 35 | Approver authored or committed any commit of the PR, also the manifest commit | fail | yes |
| 36 | Approval on `H`, then a new head that changes only the derived index | fail | yes |

Cases 37-42:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 37 | PR supplies a hand-written v5 manifest with content plus workflow, CODEOWNERS, toolchain pin or ledger changes | fail (no lane) | yes |
| 38 | PR supplies a v5 label with CI absent, failing or from another run | fail | yes |
| 39 | PR edits or deletes content under a v5 manifest that someone doctored | follows CI: fail when red | yes |
| 40 | PR changes content under `manual`, `programs/`, an unknown root, depth 3 or another case; `.axiom` pins or configuration; ledgers; `.github/**`; tooling; or a new top-level entry | fail (no lane) | yes |
| 41 | PR adds or modifies a symlink, submodule or executable anywhere in the delta | fail | yes |
| 42 | A PR commit with no GitHub author or committer | fail | yes |

Cases 43-48:

| # | Attack | Expected verdict | Test |
|---|---|---|---|
| 43 | `.gitattributes` that rewrites checked-out module bytes or hides diffs | fail (no lane) | yes |
| 44 | `CLAUDE.md` or `.claude/` change that steers agent sessions | fail (no lane) | yes |
| 45 | PR lists v5 modules under an unrelated manifest position, wrong digest, manifest outside a jurisdiction or new jurisdiction | fail | yes |
| 46 | PR places an allowlisted basename at another path (`sub/README.md`) | fail (no lane) | yes |
| 47 | Signing actors, status or attempt change before the verdict, or required CI changes on either lane | fail | yes |
| 48 | v5 manifest claims a non-atomic nested root under an existing jurisdiction, in either manifest layout | fail (no lane) | yes |

Cases 49-70, the enforcing runner (`tests/test_merge_guard_runner.py`,
`tests/test_content_merge_guard.py`,
`tests/test_merge_guard_enforce_workflow.py`):

| # | Attack or fault | Expected result | Test |
|---|---|---|---|
| 49 | The pull request moves to an approved head while a run of the older head is evaluated, waits, or is re-run | job fails (`event_head_is_stale`) | yes |
| 50 | Required check pending when the run starts; it ends green, red, or never ends | `pass` only after it is green and a second full evaluation passes; `fail` otherwise | yes |
| 51 | The approval is dismissed while the run waits for the required check | job fails: the wait gives no verdict | yes |
| 52 | A read fails at any index of a passing run (pull request, v5 lane, waited run, merge group) | job fails | yes, every index |
| 53 | Event payload malformed, oversized, with a duplicate key, for another repository, or with two pull request numbers | job fails with no read | yes |
| 54 | Another event (`pull_request_target`, `push`, `workflow_dispatch`, a review event) | job fails with no read | yes |
| 55 | Merge group whose `head_ref` is not the queue branch of one pull request to `main`, or whose base is not the judged `main` tip | job fails | yes |
| 56 | A run reads without bound (many polls, many pages) | request cap; job fails | yes |
| 57 | A repository named like the source repository (other case, suffix, other owner) | not inert; job fails | yes |
| 58 | A workflow change adds `if`, `continue-on-error`, a trigger, a filter, a secret, a variable, an environment, `id-token`, a write permission, an unpinned action, another checkout or drops `-I -S` | tripwire test fails | yes, each |
| 59 | A bundle file changes without a new digest literal, or the bundle directory holds one more file, a link or another `axiom_encode` package | tripwire test fails; build step or launcher exits 1 | yes |
| 60 | A verdict with a success reason that the runner does not list (the two reasons of the switched-off infrastructure lane included), or `neutral` | job fails | yes |
| 61 | `GITHUB_REPOSITORY` names the encoder repository and the event names a RuleSpec repository (in `repository.full_name` or in the pull request's base), or the event is absent, unreadable or not strict JSON | not inert; job fails | yes, also through the launcher |
| 62 | The approval is dismissed, or changes are requested, after the merge group is created and while the group's own check runs | job fails: the evaluation runs after that check completes | yes |
| 63 | The group's required check never appears, never completes, or its listing or run cannot be read | job fails with no evaluation | yes |
| 64 | A completed check named `validate / validate` on the group head that is not the group's own `merge_group` run (other name, app, head, URL, run, event, workflow, repository), or whose run is still in progress | never ends the wait: job fails, or the wait goes on | yes, each field |
| 65 | The group's required check or its run concludes `failure`, `cancelled`, `skipped`, `neutral` | job fails with no evaluation | yes |
| 66 | The build step also writes a file, `GITHUB_PATH`, `GITHUB_ENV` or `GITHUB_OUTPUT`, relaxes `set -e`, tolerates an existing bundle directory or compares part of the digest | tripwire test fails: the script is pinned whole | yes, each |
| 67 | The workflow repeats a mapping key (`steps`, `on`, `permissions`, `jobs`, `run`, `env`) | tripwire test fails | yes |
| 68 | The command returns `None`, `False` or `True`, or raises `SystemExit(0)` | launcher exits 1 | yes |
| 69 | A bundle file is a FIFO, or the bundle directory holds one more directory | launcher exits 1 | yes |
| 70 | A later, broader `CODEOWNERS` entry with other owners matches a guard file | tripwire test fails: the last matching entry decides | yes |

Cases 15-18 must also run live in the shadow period (§8).

## 8. Delivery plan

Implementation comes before activation.

| # | Repo | Change | Rollback |
|---|---|---|---|
| 1 | axiom-encode | Evaluator, `merge-guard` CLI, tests, CODEOWNERS and this document. The CLI and runner call the evaluator; this step creates no enforcing check | revert |
| 2 | axiom-encode | Verifiers can read `applied-rulespec/v6` with the attestation scope, behind `V6_READER_ENABLED = False`; no writer | revert; the production writer emits only v5 |
| 2b | axiom-encode | Set `V6_READER_ENABLED = True`. May ride with change 3. Switch rule: The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request. | set it back; the production writer emits only v5 |
| 3 | axiom-encode | Workflow that runs the guard from `main` and publishes its check, with a dry-run mode. Shadow only and inert: manual dispatch, behind `MERGE_GUARD_RUNNER_ENABLED` (§4, "Runner as built"). It does not flip `V6_READER_ENABLED`; change 2b stays a separate one-line commit to `applied_manifest_v6.py` | unset the variable; disable the workflow |
| 3b | axiom-encode | **Enforcing runner (built, required nowhere).** `merge_guard_runner.enforce` judges the pull request or merge group of one Actions event and ends its job, named `content-bound-merge-guard`, with success for `pass` and `not_applicable` and with failure for `fail` and for every error. Its workflow has the `pull_request` and `merge_group` trigger, so a ruleset that requires it runs it on every pull request head and every merge group; each run judges its own head, so no work list or snapshot is read. A merge-group run evaluates after the group's own required check has completed (§6). No trigger follows a review change: after an approval someone re-runs the job **[check live]**. Request volume is measured (§4, "Enforcing runner as built"). It is switched on only by an organization ruleset "Require workflows to pass before merging" that names the workflow at a commit; no variable, key or repository setting does it. Hard precondition of checklist step 4 | an organization owner disables or deletes the ruleset rule |
| 4 | rulespec-us | Pin the encoder that verifies v6 | revert the pin |
| 5 | axiom-encode | Add v6 writing and v6 admission behind a default-off switch | revert |
| 6 | axiom-encode | **Activation**: turn the switch on; update `docs/reviewed-pr-promotion.md` | flip the switch back; the required check stays |

### Activation checklist

> **Superseded at this head. Do not activate from this list.** The steps
> below were written for the first mechanism (a check published by a guard
> GitHub App, required as a status check with that App's `app_id`). Change
> 3b does not work that way: its result is the conclusion of an Actions job
> of the workflow `.github/workflows/content-bound-merge-guard.yml`, which
> only an organization ruleset "Require workflows to pass before merging"
> that names the workflow at a commit SHA can require. The list is kept for
> the record of step 1 (the key-exposure precondition of the shadow runner)
> and is replaced by the checklist of the recommendation change (#2287).
> Whatever list is used, these four rules hold (review of head `979124f10`):
>
> 1. **The gate is the pinned workflow, not a status check by name.** Never
>    require a status check named `content-bound-merge-guard` from an App
>    (old step 4): no App publishes it, and a check with that name from
>    another publisher must not satisfy anything.
> 2. **No removal of the pre-sign approval before the queue is verified.**
>    A passed pull-request job stays green after the approval is dismissed:
>    the workflow has no trigger for a review. Only the merge-group run
>    looks again, after the group's validation. So the change that removes
>    the pre-sign approval (old step 7, change 6) must come AFTER the pinned
>    workflow is required by the ruleset in Active mode AND the merge queue
>    is required on the target branch with a group size of 1 AND a live run
>    has shown the guard's `merge_group` job rejecting a dismissed approval
>    (old step 9 moves before old step 7). Without a verified queue, another
>    gate that withdraws a pass on dismissal is needed; none exists here.
>    On 2026-11-20 the reviewer read `branches/main/protection` of the
>    target and found zero native required approvals [reviewer-reported,
>    not re-read by the author]: nothing else holds an unapproved merge.
> 3. **A live test that a same-named check cannot satisfy the rule.** Before
>    Active: a check run named `content-bound-merge-guard` with conclusion
>    `success`, created on a head by another workflow or App, must NOT make
>    a pull request with no lane mergeable under the ruleset.
> 4. **One failed canary for each trigger** (§4, "The inert path"): a pull
>    request with no lane and its merge group must each show a failed guard
>    job that is not `inert`.

Steps marked **M** need repository or organisation settings. Only a maintainer
can do them. Max accepted the sign-first order on 2026-11-15
(`docs/reviewed-pr-promotion-order-proposal.md`, "Maintainer acceptance").
That acceptance authorizes none of these steps. Storing the App key and
enabling the v6 reader or the shadow runner each need their own authorization,
and step 7 needs a maintainer's separate authorization of activation.

1. **M** Hard precondition, before anyone stores the App key or sets
   `MERGE_GUARD_RUNNER_ENABLED`, shadow mode included: Max chooses one key
   mechanism and its complement for the key-exposure set below. No option or
   complement has approval here. After Max chooses, merge the runner
   (change 3) and implement the chosen protections, including the key
   environment, with the runner disabled. Change 2b rides with change 3 only
   once enabling the v6 reader has its own authorization. Create the guard App
   and install it on `rulespec-us`, so that a fresh independent review can
   check its installation and the environment. Wait until that fresh
   independent review verifies closure over the whole key-exposure set
   (`docs/merge-guard-key-protection.md` evaluates the candidate mechanisms
   against the set and makes a recommendation, without a decision), then,
   with its own authorization, store the App's key in the key environment.
   Verify the stored key and the environment settings before step 2 enables
   the runner. The key-exposure set:
   - The mechanism protects the guard App's private key as well as each token
     the key mints. A minted token lasts one hour and carries only the
     repository and permissions its job asks for, and those limits bind that
     token alone. Code that copies the key can mint tokens for any of the
     App's installations, up to the repositories and permissions each
     installation grants, for as long as the key stays valid. One approved run
     of compromised code can leak the key, and approving each later run does
     not undo the leak.
   - The key-exposure set starts with every job, in any workflow, that can
     select the `merge-guard` environment: the `run` job of
     `merge-guard-runner.yml`, and any job in a new, replaced or modified
     workflow that names the environment, takes it from a dispatch input or
     computes it in an expression. It includes the ability to land such a
     workflow on `main`. The `main`-only deployment branch rule limits which
     ref can use the environment, not which workflow file or job selects it.
   - The set also holds everything each such job executes or leaves on its
     runner: the workflow steps and the actions they call;
     `src/axiom_encode/entrypoint.py`, `src/axiom_encode/__init__.py`, the
     `signing_broker` start-up and every module the console script and the
     CLI import, directly or transitively; `pyproject.toml`, `uv.lock` and the
     build configuration; the dependencies with their build, install and
     interpreter start-up hooks; and every step before the token step, with
     anything it persists on the same runner. It covers the chain such a job
     runs or inherits on its runner, not every file on `main`.

   The candidates, none of them chosen:
   - (a) enforced code-owner review of the whole key-exposure set, including
     review of any change to the set itself;
   - (b) a separately reviewed, pinned and immutable guard build, which the job
     runs without installing or starting unreviewed code;
   - (c) required human reviewers on the `merge-guard` environment, who approve
     each run that releases the key, with no agent session approving for them.

   (a) and (b) each need a separate control that prevents other workflows
   from obtaining the key by selecting `merge-guard`, including existing
   workflows, dynamic selectors and any new, replaced or changed workflow
   someone can land. A
   pinned build cannot stop a second workflow from selecting the same
   environment, and review of existing files does not reach a new workflow
   file. Max chooses the complement along with the mechanism. This design
   chooses neither.

   The `main`-only branch rule alone does not meet this precondition.
   Recording the precondition in this design does not meet it either. The
   runner reads the variable `MERGE_GUARD_APP_CLIENT_ID` and the secret
   `MERGE_GUARD_APP_KEY` from its key environment. A maintainer may set
   `MERGE_GUARD_RUNNER_ENABLED` to `true` only in step 2, after every
   condition of this step holds. The workflow resolves the `vars` context, not
   a repository-only origin, and the `run` job repeats the ref and switch
   checks; the actual same-name configuration and rerun resolution still need
   verification.
2. **M** Once enabling the v6 reader is authorized, merge change 2b if it did
   not ride with change 3, then change 4; changes 1 and 2 have already merged.
   Once the shadow runner is authorized, enable it in shadow mode: the check
   is visible, not required.
   Switch rule: The reader may be switched on while no v6 writer exists: nothing new can land. The v6 writer and the admission without approval must stay off until the guard check is required. With the reader on, the writer on and the guard check not required, an enrolled dispatcher lands their own unreviewed candidate with no approval, and any account with write access re-lands signed v6 bytes from a closed pull request.
3. Run cases 15-18 live on a throwaway PR and confirm every verdict.
4. **M** Add the guard's check with the guard App's `app_id` to the required
   checks on `rulespec-us` main. *(Superseded: see the note above. The gate
   of change 3b is the pinned workflow required by an organization ruleset,
   not a status check of an App.)* Hard preconditions: the step 1 mechanism,
   with any complement it needs, covers the key-exposure set as change 3b's
   enforcing runner extends it, with fresh independent evidence of closure over the whole set for that runner; change 3b
   has landed on `main` and reports `content-bound-merge-guard` on every open
   pull request head; and the maintainers have decided question 0 of §10
   (the earlier author-reported census classified 48 of 50 PRs as refused).
   **WARNING:** require the name `content-bound-merge-guard` only. Never
   require `content-bound-merge-guard (shadow)`: it is always neutral, a
   neutral check satisfies a required check, so it would enforce no verdict. Without change 3b no code reports the real name, and requiring
   it blocks every pull request, administrators included.
5. The canary on the order before #2301 (rulespec-us#2045) ran to completion;
   it merged on 2026-11-13.
6. Merge change 5 with the switch off.
7. *(Superseded order: not before step 9 is done and the queue is required;
   see rule 2 of the note above.)* After a maintainer separately authorizes
   activation, merge change 6. The first promotion in the new order is the
   pilot.
8. **M**, optional hardening: enforce code-owner review for `/.github/` in
   `rulespec-us` (§9). That protects the RuleSpec workflows. It does not cover
   the encoder workflows and code that can obtain the App key or token, which
   step 1 governs.
9. **M**, before the merge queue (rulespec-us#2160) and before step 7:
   confirm the guard reports on group SHAs in a test repository, and that
   its `merge_group` job fails for a dismissed approval.

Steps 4 and 7 land as separate reviewed changes, step 4 first, which keeps
proposed constraint D2d.

What fixes the order. D2d ("deployed and enforced before the pre-sign approval
is removed") forces the guard App and the runner (step 1), the v6 reader pin
(step 2), the enforcing runner (change 3b) and the required check (step 4)
before activation (step 7). Since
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

This table describes the default-off infrastructure lane. The proposal in §3
does not close the encoder key-exposure set or satisfy an activation condition.

| Adversary | Defended? | How |
|---|---|---|
| Write collaborator on a RuleSpec repository, not enrolled | Yes for a v6 unit; through CI for a v5 lane; blocked otherwise | Cannot dispatch, cannot give a counting approval, and cannot publish as the guard App from a RuleSpec workflow. A v6 unit refuses every extra file. A v5 lane needs this PR's own green run. Any other guarded change has no lane |
| Write collaborator on axiom-encode, not enrolled | Not yet; checklist step 1 must close this before anyone stores the key | Can land, without a code-owner review, a change to code the runner job executes (`src/axiom_encode/entrypoint.py`, `src/axiom_encode/__init__.py`, a module the CLI imports, `pyproject.toml`, `uv.lock` or a dependency), or a new workflow whose job selects `merge-guard`. Once someone stores the key, that code can take the private key as well as the token. With the key it can mint tokens for any App installation within that installation's granted repositories and permissions while the key stays valid, independent of one requested token's scope, lifetime or revocation. That permits misleading shadow output and, after step 4, a forged required check. Checklist step 1 covers all selecting jobs in existing, new, replaced or modified workflows, dynamic selectors, the ability to land them, every pre-token step and persistence, builds, installation, dependencies, interpreter/startup hooks and the full console-script/import closure |
| PR that edits workflow files, pins, ledgers or `.axiom/` configuration | Yes, by refusal | No lane claims it: `fail`. This also blocks legitimate changes (§10, question 0) |
| PR that relabels or hides its manifest, or uses a root the encoder does not name | Yes | The guard stands aside only on the five-file allowlist or on the v5 lane, which needs this PR's green CI (step 3) |
| PR that changes `CLAUDE.md`, `.claude/` or `.gitattributes` | Yes, by refusal | Instruction and settings files steer the agents that hold the enrolled identities; Git attributes change the bytes CI validates. The guard treats both as guarded paths with no lane |
| Hand-written v5 manifest | Through CI | The guard does not verify the signature. The lane's scope keeps the PR from changing the workflow and the pin, and the PR's own `validate / validate` run must be green |
| `validate / validate` from a run that is not this PR's `pull_request` run | Yes | Step 7 |
| Forged or unsigned v6 manifest | Partly | Current-head CI verifies the signature; the guard does not (open question 3) |
| Second workflow imitating the check name | App path: yes, once the App binding exists. Ruleset path (the enforcing runner of §4): unverified **[check live]** | App path: `app_id` binding. It keeps other publishers out, and it cannot tell the guard's own code from unreviewed code that holds the App's key or token (row above). Ruleset path: the enforcing job publishes no check through an App, so there is no App binding. The rule names the source repository, the workflow file and a commit (coordinator-reported from GitHub documentation); whether a check of the same name from another workflow, an API check run or a commit status can satisfy it has not been tested. If one can, the ruleset path does not hold. A tripwire test keeps every other axiom-encode workflow from using the name; it cannot see workflows of a RuleSpec repository |
| Stale approval after a content change | Yes | Blob equality |
| Push racing an approval | Yes | The verdict belongs to one head, and the guard computes it from that head's tree |
| Dismissal just after a pass | Partly | App path (shadow runner): the check stays green until the next sweep. Ruleset path (the enforcing runner of §4): there is no sweep, and no event follows a review, so the pull-request job stays green. The merge-group run evaluates again after the group's own `validate / validate` run has completed, and fails; that needs a merge queue. Not caught with a queue: a dismissal that arrives after that evaluation's last read of the reviews and before GitHub merges. Without a merge queue the green job is never withdrawn |
| GitHub API failure | Fails closed for new verdicts | The guard does not withdraw a green check it wrote before the outage |
| Repository administrator, or a compromised administrator account | No | Out of scope. Theft of the guard App key through a workflow or code change that a write collaborator can land stays in scope: the axiom-encode row above and checklist step 1 cover it |
| Semantic change brought in by the base while the approved bytes stay the same | Partly | Current-head CI catches it; the human approval does not cover it |
| Commit the approver authored that GitHub does not attribute | Yes, by refusal | An unattributed commit gives `fail` (case 42). The guard does not detect a commit that a forged author email attributes to a third account |

**Agent sessions can act under both enrolled identities.** The guard
authenticates GitHub accounts; it cannot establish which human or agent used
their credentials. If agent sessions hold both
owners' credentials, an agent can author as A, dispatch as A and approve as B,
and every check passes. The guard reduces this to "both accounts must act" and
records who did. It cannot prove that a human read the bytes. To prevent that, maintainers would need approval credentials that agents
cannot hold, for example a hardware-backed signed approval (option c in §3)
or a separate approver account.

## 10. Open questions

| # | Question | Recommendation |
|---|---|---|
| 0 | **First decision.** Which lane do infrastructure and ProgramSpec changes get? At `ca39ebb2`, `INFRASTRUCTURE_LANE_ENABLED = False` leaves them without a lane. The earlier author-reported census classified 48 of 50 PRs here (49 before #2045 merged) | Decide before branch protection requires the check. The off-by-default proposal in §3 keeps content lanes, requires one content-bound approval for named control-plane paths and leaves the stand-aside set empty. Its control-plane and stand-aside lanes cannot admit content. Maintainers still need to choose and review the lane and its coverage; the merge accepts no option |
| 0b | A module under a jurisdiction that the base lacks has no lane, also with a v5 manifest. How do maintainers add a new jurisdiction? | Design and review a lane separately. The infrastructure proposal classifies the path as content and does not widen the v5 lane |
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
| 11 | The guard binds `candidate.head_sha` to the PR's commits, so a rebase needs a new signing run. Acceptable? | Yes: the binding is worth more than rebase support |
| 12 | The v5 lane is `not_applicable` on scope plus this PR's green CI, with no approving-review check. Enough? | Open. Since #2301 admission requires no approving review before signing (step 3) |
| 13 | A signed v5 PR that also changes a receipt, pin, ledger or test (rulespec-us#1470) has no lane. What lane preserves the signed operation? | Keep the combined shape refused; design and review a separate lane. The infrastructure proposal explicitly refuses content with a legacy-replacement receipt as `signed_backfill_has_no_lane` when on. Splitting the operation remains unverified |
| 14 | Add `run_attempt` to `attestation_scope`? | Yes, in the change that defines the v6 writer |
| 15 | The approver may not be the author or committer of any commit, so the approver cannot click "Update branch". Acceptable? | Yes for the pilot |
| 16 | Which mechanism closes the key-exposure set of checklist step 1: (a), (b) or (c)? With (a) or (b), which complement stops another workflow from selecting `merge-guard`? | None; Max chooses. Key storage and every activation step, shadow mode included, wait on his choice, implementation and fresh independent evidence over the whole set |

## 11. What remains unverified

A read-only live run, `merge-guard --repository rulespec-us --pr 2045`, returned
`not_applicable` / `earlier_lane_v5` on 2026-11-12, after that PR's CI went
green. It is a v5 promotion PR: one root-layout manifest and two module files.
The run exercised the real check-run listing and the real `pull_request` run
binding. The green head carried exactly one check run named
`validate / validate`. After #2045 merged, the same command returns `fail` /
`pr_identity`: the evaluator judges open PRs only.

Live data on 2026-11-12 (rulespec-us#2045 and its signing run) confirmed
the fields of an Actions run (`event`, `path`, `head_sha`, `head_branch`,
`repository`, `head_repository`, `pull_requests`, `actor`,
`triggering_actor`), the `details_url` form of a check run, the v5 promotion
manifest's `applied_files` paths, the two manifest directory layouts on
`rulespec-us` main, and the attribution of the signing workflow's manifest
commit.

The retained evidence does not establish:

- Whether an Actions run keeps entries in `pull_requests` after the PR's
  branch moves or someone reruns the run. The observed fork runs had no
  entries; the guard refuses fork PRs.
- Whether branch protection honours a required check with a non-Actions
  `app_id` on merge-group commits, and how to list a group's PRs.
- Which workflow file version `pull_request_review` and `merge_group` runs use.
- Organisation plan and availability of required-workflow rulesets.
- Whether the Go signer or supervisor inspects `schema_version` or field names.
  Their tests mention `applied-rulespec/v5`; the retained review did not
  inspect that code.
- Whether workflow-run metadata for `manifest.run_id` stays readable for the
  life of a PR. A deleted run makes step 6 fail closed.
- The shapes of v5 retire, path-migration and legacy manifests, and so whether
  those lanes get `not_applicable` or `fail`.
- File modes and CI state of the PRs in the census.
- The content layout of `rulespec-<country>-<subdivision>` repositories. The
  evaluator assumes the content roots sit at the root or one level down.
- Whether `pr.base.sha` follows the `main` tip. The evaluator does not use it.
- Future tree capacity and how GitHub measures the size limit. A recursive
  tree that GitHub truncates gives `fail` for every PR of that repository.
  GitHub's [Get a tree](https://docs.github.com/en/rest/git/trees#get-a-tree)
  (read 2026-11-17) states: "The limit for the tree array is 100,000 entries
  with a maximum size of 7 MB when using the recursive parameter." One
  read-only request on 2026-11-17 at 11:57 EST,
  `GET /repos/TheAxiomFoundation/rulespec-us/git/trees/main?recursive=1` at
  commit `ddad6d63df99a86a2dbeb60dd910f28eba1037d7`, returned
  `truncated: false`, 18,398 entries (15,277 blobs and 3,121 trees) and a
  response body of 5,050,452 bytes, about 275 bytes per entry. The entry
  count uses 18.4% of the documented limit; 81,602 entries remain. If the
  7 MB limit applies to the response body and means 7,000,000 bytes, the body
  uses 72.1% of it and 1,949,548 bytes remain: room for about 7,100 more
  entries of the measured mean size, 39% growth. The documentation does not say which bytes
  the limit counts or whether MB means 10^6 or 2^20 bytes **[check live]**,
  so the size margin is an estimate; the size limit, not the entry limit,
  binds first. A head tree of a pull request is about the same size. This is
  one measurement; it sets no growth rate. Before branch protection requires
  the check, repeat the measurement, and before the body nears 7 MB change
  the evaluator to read sub-trees (GitHub's documented fallback) in a
  reviewed change (#2257 R1-P3-8).
- The guard App. On 2026-11-15, read-only API reads found no guard App among
  the organisation's installations, no `merge-guard` environment and no
  `MERGE_GUARD_*` variable or secret. The installation read ran at 12:13Z. These dated responses do not
  establish a current inventory of Apps, installations, settings or custody. The intended
  guard App's id, installation and key custody remain unverified.
- The full key-exposure set of checklist step 1. On 2026-11-15, a trace of
  `axiom-encode merge-guard-run` through the console script imported 150
  encoder modules, 8 of them under CODEOWNERS. That run stopped for lack of a
  token before any network read, and the trace leaves out build and dependency hooks,
  installation, interpreter start-up, earlier steps and persistence, and
  other existing or future workflows that can select `merge-guard`. Neither
  the 150-module trace nor its 8 owned modules proves closure of that set.
