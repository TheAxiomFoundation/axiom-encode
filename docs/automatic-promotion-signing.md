# Automatic promotion signing ("option B"): plan

Status: **plan, with the first two inert pieces built.** Nothing here is
active. `src/axiom_encode/auto_promotion_gate.py` is switched off and enrols
nobody. Its one caller, the review status publisher, refuses while nobody is
enrolled. Every later piece ships switched off too. Settings, secrets,
environments and enrolments are steps for the repository owner or the
organization owner; they are listed in "Activation checklist" and none of them
is done by a pull request.

Decision of the repository owner (2026-12-11): a candidate RuleSpec pull
request gets its production signature without a person for each unit, when the
harness conditions hold. Premise (2026-11-23): the harness is the gate; no
per-unit approval; no second account as a workaround.

## Where the lane is today

Read at encoder `main` on 2026-12-11.

- A promotion is a `workflow_dispatch` of `targeted-signed-reencode.yml` on
  `main`. The signing job selects the environment `production-signing`, which
  has two required reviewers and lets a reviewer approve their own run.
- Since #2317 no approving review of the candidate is needed. The accountable
  act is the dispatch: the live run's actor and triggering actor must be the
  same enrolled identity of `TRUSTED_SIGNING_REVIEWERS` (numeric id, login,
  type `User`). A run started by `github-actions[bot]` is refused.
- The admission checks the exact head, the same repository for head and base
  (a fork is refused), base equal to the current `main` head, new files only,
  exactly the module and its companion (plus the index file), a complete tree
  delta and no outstanding changes-requested review. It runs twice and is
  revalidated three times.
- The promotion validates with the attested, versioned encoder, with the model
  reviewers skipped and oracles off. It refuses any change of bytes, signs the
  exact head bytes and installs only the manifest.
- The signer checks the repository, the workflow reference and the event. It
  does not check the environment name. There is no OIDC token.
- No step reads the RuleSpec merge queue.

Earlier work that this plan builds on, and does not repeat:

| Work | State | Use here |
|---|---|---|
| #1885, promotions without a per-run approval | draft, held | Its two findings are preconditions below: a re-run of an old run, and the unprotected signing boundary. |
| #2317, admission on owner dispatch | merged | The lane this plan extends with a third admission basis. |
| #2362, hash-bound review record | merged, off unless a dispatch asks | The record format and its reader. |
| #2363, review attestation, verifying half | draft, conflicts | Replaced by the commit-status form below; no key to manage. |
| #2237, #2286, #2287, merge guard runner | open, answered on 2026-11-23, not reviewed again | Condition 2. |
| #2238, #2269, #2289, #2309, v6 writer | parked on 2026-11-24 | Not needed. |
| #2360, candidate on an older `main` base | draft, off | Removes the one-candidate-for-each-`main`-head limit. |
| #2508, #2509, #2520, #2521 | merged on 2026-12-11 | Condition 3 and the zero-rule rule. |
| #2912, candidate validation before the approval | open on 2026-12-23 | A filter in front of the signing job; see the wiring step below. |

## The three conditions

### 1. The review record must come from a trusted source

Evidence (`candidate_review_record.py`, `scripts/read_promotion_review_records.py`):

- Bound to the bytes: yes. The record carries the SHA-256 of the module and of
  the companion; the reader and the supervised command recompute both from the
  bytes that are signed, before validation and again before the signature.
- Bound to the encoder version: weakly. The one rule is "not newer than the
  signing encoder". There is no lowest version. `reviewed.commit`, the run id,
  the attempt and the time are recorded and not compared.
- Source: **not authenticated.** The record is unsigned text in the candidate
  pull request body. The author and every account with write access can edit
  the body, and can write a well-formed `passed` record by hand for any bytes.
  The attempt number is self-declared, so a failed review can be repeated
  until it passes.

So the lane accepts a record that a contributor produced on their own machine,
and nothing stops a forged one. Under an owner dispatch that risk rests on the
dispatcher. With no person it rests on nothing. **Automatic signing is not
safe on the present record.**

The trusted review step (recommended form, "R2"):

1. A trusted review machine runs `review-record create` on the exact head
   commit of the candidate: the same reviewer code, prompt and source text as
   `--require-review`. It runs on a subscription login, not on the model API.
2. It publishes the record in the pull request body (public findings) and
   creates a **commit status** on the head commit: context
   `axiom/candidate-review`, state `success` or `failure`, description
   `records-sha256:<digest of the canonical records>`.
3. The reader accepts the status only when its creator is an enrolled review
   publisher (numeric id, login, type `User`). GitHub records the creator of a
   status, and a status cannot be edited or deleted. A status by any other
   account has no weight, as a pass and as a failure.
4. One attempt: exactly one trusted status for the context on one head. A
   second one, of any state, refuses. The reader uses the list endpoint of
   commit statuses, every page; the combined endpoint shows only the newest
   status of a context and would hide an earlier failure. The publisher keeps
   a ledger by file digests (the encoder version only tells whether a stored
   review is from before the floor) and publishes a stored result
   again for a new head with the same bytes; it does not review them again.
   An author who changes one byte gets a new review, so the ledger also
   counts the different sets of bytes of one module and stops at three
   (`MAX_REVIEWS_PER_MODULE`); a further review needs a person. One module
   is the same path or the same citation, each in any letter case, so a
   renamed file keeps its count. The same bytes may be reviewed again only when the
   stored review is from before the encoder version floor; such a review
   still counts toward the three. These are rules of the publisher
   (`candidate_review_status.plan_publication`), not of the gate. They stop
   a second trusted status, not the review itself. The publisher refuses
   only after the record is in the body, because the status must name what
   the body shows: after a refusal the machine removes that record block
   from the body. So the publisher first enters every review it was given
   in the ledger (`count_reviews`), before any network read: a refusal
   afterwards (a malformed repository or head, an account or candidate that
   cannot be read, a new head, a closed candidate or one from a fork, a list
   that was not read) gets no
   status, and the review still counts. "The same bytes" means the same
   module and companion digests at any path and citation, so the same
   content under another name is not reviewed again. The cap groups the
   reviews of one module as connected by a shared path or citation, also
   through a chain of renames that changes one of them at a time. Limit: a
   new path and a new citation together, with new bytes, start a new count
   (the review then reads the source of another citation). The machine runs
   the publisher for every review it makes; every record file that loads is counted, also when
   another one does not, and a run that stopped before the count (the
   ledger could not be read) is repeated with the same record files.
   The status reader asks for 100 entries a page and takes a shorter page
   as the last one, as the signing admission does for its lists:
   completeness rests on GitHub serving the page size it was asked for.

   The publisher, on the review machine, for one head:

   ```bash
   axiom-encode review-record create ...        # one record file for each unit
   axiom-encode review-record render ...        # the block for the pull request body
   python scripts/publish_candidate_review.py --repository TheAxiomFoundation/rulespec-us \
     --pull-request <number> --head <head sha> --repo <checkout at the head> \
     --ledger <ledger file outside every checkout> --record <record file>
   ```

   It refuses unless the logged-in account is enrolled (nobody is), the records
   are for the bytes committed at the head and from an encoder version at or
   above the floor, the body shows exactly these records and the head has no
   trusted status yet. The first run creates the ledger with `--new-ledger`; a
   later run with a ledger path that does not exist refuses. A failed review is
   published as `failure`, so that it stays on the head and in the ledger. The ledger is
   a plain file of the review machine: whoever can edit it can allow another
   review. It protects against a contributor, not against the machine's owner.
5. A floor, `REVIEW_MIN_ENCODER_VERSION`, refuses reviews older than the last
   change of the reviewer.

What this proves: an enrolled identity states that the review of exactly these
records passed for exactly this commit. What it does not prove: that a model
ran. Whoever holds the enrolled identity's token can publish a status. That is
the same root of trust as the dispatch and the environment approval today.

Options, for the owner's decision:

| | Review runs | Root of trust | Cost | Needs |
|---|---|---|---|---|
| **R2 (recommended now)** | trusted machine, subscription | token of the enrolled publisher | none on the API | enrol one identity (reviewed change) |
| R1 (stronger, later) | inside the signing run, `promote-reviewed-candidate --require-review` (#2318) | encoder `main` and the environment | one API review for each unit | a reviewer CLI and a model credential on the hosted runner; today's rule is no automatic API sends |
| R3 | trusted machine | an Ed25519 key (#2363) | none | a key that the machine's user cannot read; no such account exists |

R2 and R1 use the same gate: R1 replaces the status rule by "the run itself
reviewed the bytes".

### 2. The content-bound merge guard

State: #2204 (evaluator) is merged. #2237 → #2286 → #2287 are open and merge
with `main`; the maintainer's changes-requested reviews of 2026-11-20 were
answered on 2026-11-23 and not reviewed again. The writer stack is parked.

What remains, in order:

1. Retarget. The guard binds an owner approval to content. Since #2317 there
   is no such approval. It must bind harness evidence: the signed manifest and
   the trusted review status of the merged bytes. This is new code on #2286.
2. A fresh review of the three heads, then merge in stack order; recompute
   `BUNDLE_SHA256` after the merge of `main`.
3. Organization owner: the one-hour experiment on two throwaway repositories
   (`docs/merge-guard-ruleset-experiment.md` in #2287).
4. Organization owner: an organization ruleset that requires the guard
   workflow at a pinned commit on RuleSpec `main`; the four merge queue
   values; revoke the unused bulk token; first `evaluate`, then `active`.

**Recommendation: automatic signing does not wait for the guard.** RuleSpec CI
already refuses a module without a valid signed manifest of its exact bytes
(that is the one red check on a new candidate). The guard adds the review
evidence at merge time. It is the second hardening step, after the signing
side.

### 3. No pipeline-written test under the signature

The promotion lane itself writes nothing: it refuses when validation changes a
byte of the module, the companion or any other file, and it signs the exact
head bytes. Automatic signing covers the promotion lane only. The hosted
generation lane (`encode --apply`) keeps its required reviewers.

The risk is indirect: a candidate can already hold bytes that the pipeline
wrote on the machine that encoded it. Writers that change a companion file:

| Phase | Writer | Writes | After #2508, #2509, #2520 |
|---|---|---|---|
| eval repair | `derived_output`, `judgment_positive`, `zero_branch` | new cases with a default expected value | removed from this phase by #2508 |
| eval repair | `mixed_entity` | splits a case by entity | stays; recorded by #2509 |
| staging | `_complete_oracle_hint_test_outputs` | a missing expected output, set to the rule's own constant | stays (runs only with a rule hint); recorded |
| staging | `repair_source_table_interval_tests` | expected outputs from the source table row | stays; recorded |
| staging | single-amount slice, period normalization, removed-rule outputs | removes or normalizes cases | stay; recorded |
| apply | `zero_branch`, `exception`, `derived_output`, `judgment_positive`, non-negative floors | new cases | stay on the hosted lane and with `--require-review` |
| apply | expected value := engine output (three repairs), typed input default | rewrites | removed by #2520 |
| overlay loop | zero-branch append, splits, input fills, removal of assertions in dependents' tests | new and changed cases | stay on apply lanes; refused in promotion |

Merged, and needed before activation: **#2508** (no new cases with default
expected values in a candidate) and **#2509** (the run result names every
repair). Should follow: remove the oracle-hint completion, which sets an
expected value from the rule under test. Not needed for automatic promotion:
the apply and overlay writers, because that lane is not automatic; they are
the subject of #2520 and its follow-up.

Limit: the gate cannot tell from bytes who wrote a test case. The trusted
review reads the companion file, and the encoder version floor refuses a
candidate reviewed before #2508: 0.2.2436 is the first version that contains
it.

## Design

```
candidate PR (ready, not a fork, module + companion only, on the main head)
   │
   ├─ trusted review machine: one review of the exact head
   │     → record in the PR body + commit status by an enrolled publisher
   │
   ├─ dispatcher (scheduled workflow on encoder main, GITHUB_TOKEN)
   │     reads facts → auto_promotion_gate.decide → at most one dispatch
   │
   └─ signing run (targeted-signed-reencode.yml, actor github-actions[bot])
         admission basis "harness": reads the facts again, live, and decides
         with the same gate; full validation on the attested versioned
         encoder; three revalidations; signature; signed lane PR
```

- **Trigger and identity.** A scheduled workflow on encoder `main` with
  `actions: write`. It dispatches with the workflow's `GITHUB_TOKEN`, so the
  run's actor is `github-actions[bot]`: no person, no personal token, no new
  account and no App. The existing queue dispatcher works the same way.
- **The dispatcher is not trusted.** It only saves requests. The signing run
  reads every fact again and decides with the same pure function. A wrong or
  forged dispatch is refused inside the run.
- **Admission.** A third basis, `harness`, beside `owner_approval` and
  `owner_dispatch`: the actor and triggering actor are both the Actions bot on
  attempt 1, and the gate decides `dispatch` from live facts. The bot as
  actor selects the basis and carries no trust (a write account can make the
  bot dispatch): only the facts admit. A run that an account dispatched
  itself stays on the owner basis, and an account that is not enrolled
  stays refused.
- **Environment.** The automatic lane signs in an environment that has no
  required reviewer, allows the branch `main` only and that no revision of
  the workflow on `main` names. `apply-signing` meets this: a draft branch
  revision names it, and the branch rule refuses a run from that branch. A job before the
  signing job, with no secret, selects the environment: the automatic one only
  for a bot-started promotion while the switch is on, `production-signing`
  with its reviewers for every other run. A re-run of an old run cannot reach
  the new environment: the old workflow file does not name it.
- **Preconditions in code** (`auto_promotion_gate.decide`; each has a known-bad
  test): open and not a draft; head and base in the RuleSpec repository of
  one two-letter country; base is the current `main` head and the candidate
  contains it; 1 to 5 units; each module path is
  `<jurisdiction>/<legislation|policies|regulations|statutes>/[…/]name.yaml`
  with no segment that starts with a dot; the changed files are exactly each
  unit's module and companion, all new, with no two paths that differ only by
  letter case (the file mode is not a fact of the gate: the tree check of the
  signing admission refuses a link or an executable file; a candidate that
  also changes the index file is refused, which is stricter than the
  owner-dispatch admission); the citation has the form that the signing
  selector takes, starts with the repository's country and is the citation
  of no other unit, also by letter case; the module path is the one path of
  its citation (`citation_rulespec_path`); every module has an executable rule; a well-formed `passed`
  record, judged and digested as one plain JSON copy, for the unit's citation, path and exact digests, checked by the
  record reader of #2362, from an encoder version between the floor and the
  signing version; exactly one trusted `success` status whose description is
  the digest that the gate itself computes from those records; no
  outstanding changes-requested review; the encoder `main` head is covered
  by a version bump; the RuleSpec merge queue is empty; no earlier automatic
  run for this head (a signing run that decides again counts the other runs,
  not itself); no ready pull request changes the corpus pin, and no other
  signed unit waits to land (next point). A fact that is missing, of another type or not
  completely read refuses.
- **Sign at landing time.** A manifest binds the corpus release, so a new pin
  makes every signature that has not landed stale. The lane signs a unit only
  when that unit can land next (`auto_promotion_facts.read_landing_state`,
  every open pull request of the RuleSpec repository with its files):
  - It refuses while an open pull request that is not a draft changes
    `.axiom/toolchain.toml` or `.axiom/workflow-toolchain.toml`. A queued pull
    request is not a draft, so it counts. Any change of these files counts:
    the first one also holds the digest of the waiver set.
  - It refuses while any open pull request, draft or not and into any branch,
    holds a new or changed file under `.axiom/encoding-manifests/` that can
    land on the pin of `main` (`manifest_can_land`). Drafts count, because the
    signing lane opens its pull requests as drafts. The rule is positive: a
    manifest counts unless the merge guard must refuse it by an exact
    comparison, that is when it attests another corpus release, binds another
    waiver set (a manifest with a binding for each file does not depend on
    it), or has the retired v1 form. A stale manifest needs a new signature
    in any case, so nothing waits for it. What cannot be read counts, and so
    does the manifest of a pull request that changes the pin itself or is
    stacked on one that does, because it binds that pin. The refusal names at
    most five pull requests. A signed pull request that is abandoned stops
    the lane until somebody closes it or its manifest becomes stale: at the
    next corpus release, or at the next waiver set when it has no binding for
    each file. One that counts without a look at its manifest stops the lane
    until it is closed.
  - A branch that moves the pin but has no open pull request is not seen. A
    manifest stacked on it is judged by the pin of `main`. It cannot reach
    `main` without a new pull request, and that one is read.
  - GitHub lists at most 3,000 files of a pull request. One with more counts
    as a signed unit and, when it is not a draft, as a pin change, because its
    list cannot show what it changes.
  - A signing run that has not opened its pull request yet is not in this
    list. The dispatcher starts nothing while such a run is unfinished; a run
    that another account starts at the same time is not seen. The wiring must
    give the automatic runs one concurrency group: the group of the workflow
    falls back to the run id, so two runs can sign at the same time today.
  - Both are read once, at admission. A pin change that becomes ready later
    makes that signature stale: merge `main` into the candidate, publish the
    stored review for the new head (same bytes, no new review), sign again.
- **Validation** stays where it is: in the signing run, on the signing encoder
  version, before the signature.

### Threat model

| Threat | What stops it |
|---|---|
| A contributor with write access forges a `passed` record | The status must be created by an enrolled publisher; the record digest must equal the status. |
| The same record for other bytes | File digests in the record; the status is on one commit and names one records digest. |
| A push between review and signing | The status is on the reviewed commit; a new head has none. The admission binds the exact head and revalidates three times. |
| Repeat the review until it passes | One trusted status for each head; the publisher's ledger refuses a different record for the same bytes (the stored result is published again for a new head) and a fourth set of bytes for one module (same path in any letter case, or same citation). Every review is counted before the publisher reads the candidate, so a refusal does not leave a shown review uncounted. A review is counted only when the machine runs the publisher for it. |
| A write account floods the review context with statuses | Denial only: statuses by accounts that are not enrolled have no weight, and a list that is not completely read refuses. GitHub keeps at most 1,000 statuses for one commit and context, so a flood can also stop the publisher for that head; a new head clears it. |
| A pull request from a fork | Head and base repository must both be the RuleSpec repository. An open fork pull request that touches a manifest, or a ready one that touches a pin file, also stops the lane until it is closed (denial only; the refusal names it). |
| A workflow or manifest change in the candidate | Only the module and the companion may change, and a module path must lie under a RuleSpec root of a jurisdiction: a `.yaml` file under `.github/` or at the repository root is not a module. The signing workflow runs from encoder `main`, never from the candidate. |
| A manual dispatch with chosen inputs | An account's own dispatch needs the `owner_dispatch` basis; the `harness` basis requires the bot as actor. The bot is not an identity: any workflow with `GITHUB_TOKEN` and `actions: write`, also on a branch of a write account, dispatches as the bot. So the run trusts no input: the inputs name a candidate, every fact is read live and the same gate decides. A forged early dispatch counts as an earlier automatic run of the head and blocks it (denial only; a new head clears it). |
| A re-run of a run from before the change | The new environment is named by no earlier workflow revision. A re-run is attempt 2 and is refused. |
| Secrets read by a branch workflow | The environment allows `main` only. RuleSpec repository secrets stay readable by branch workflows of write collaborators: revoke the unused ones (checklist). |
| **A write account changes the signing code on encoder `main`** | **Open. Encoder `main` requires no approving review today.** With an environment that has no reviewer, whoever can merge a change of the workflow or of the code that the signing job runs controls what is signed. Checklist step 2 is a hard precondition. |
| The token of an enrolled publisher or owner is misused | Not stopped by R2, and not stopped today. R1 with step 2 stops a single token. |

### Rate and cost

- A harness admission reads `18 + 4k` times (the owner admission `11 + 2k`,
  and the read of the facts `7 + 2k`: the pull request, `main`, the
  comparison, the files, the reviews, the statuses, the merge queue and two
  files for each unit); a harness revalidation reads 5 times. One run admits
  twice (preflight and root provisioner) and revalidates three times:
  `51 + 8k` reads, 59 for one unit. The count holds when the reviews and the
  statuses of the head each fit one page of 100.
- Since #2675 the preflight and the record reader of a signing run may use the
  job token. Then the provisioner, the revalidations and one read of the
  budget stay anonymous: `34 + 4k` of 60 requests an hour for one address, 38
  for one unit (an owner run: `24 + 2k`, `docs/reviewed-pr-promotion.md`).
  Without the token every read is anonymous, and one unit leaves one read. So
  the automatic lane holds one unit (`HARNESS_MAX_UNITS = 1`; a test pins the
  count). A higher limit is its own reviewed change. The gate's own cap
  (`MAX_AUTO_UNITS`) is 5. Every list reader stops at a fixed number of pages
  and refuses beyond it.
- The dispatcher uses the workflow token (1,000 requests an hour for a
  repository, apart from the 5,000 of a personal token that agents share). One
  pass reads the `main` head and the list of open pull requests (1 to 5
  pages). A pull request that is not on that head costs no more read. When
  one is on it, the pass reads what a new signature waits for: the
  unfinished signing runs (6 reads) and the landing state (13 GraphQL
  requests on 2026-12-23, on a budget of their own). Then, for each pull
  request on that head, it reads the files and the statuses (2 reads; one that
  is not one new unit with exactly one trusted status, a `success`, ends
  there), then the list of earlier bot runs (1 to 5 pages; an earlier run
  ends there), the facts of the gate (`7 + 2k` with one page for each list)
  and the toolchain pins: about 13 reads for a candidate of one unit. It
  asks the gate about at most five candidates, looks at no more than 30
  pull requests on the `main` head and dispatches at most one. That is
  about 126 reads a pass in the normal worst case and 272 at the bounds
  with one page for each list of the gate (`12 + 30 x 7 + 5 x 10`), so under
  1,000 an hour at two passes. Other workflows of the repository use the
  same 1,000. The base commit of a pull request does not move when `main`
  moves (checked on the RuleSpec repository on 16 December: 3 of 91 open
  pull requests were on the `main` head, and the oldest still named a base
  of July), so the first filter costs no read. Before the schedule is
  added, a dry run against the live API must show the run list as read
  (activation checklist, step 8):
  the pass skips every candidate when the count that GitHub states for the
  filtered list differs from the runs it lists.
  The plan is a pass every 30 minutes; the workflow has no schedule
  until the activation change adds one.
- The admission requires the current `main` head, so signing takes one
  candidate for each landing ("Sign at landing time" says what keeps a second
  signature from being made on the same head). A landing moves `main`; every other candidate
  then needs a merge of `main` and its status again (published from the
  ledger, with no new review). Batches of up to five units and #2360 are the
  two ways to raise the rate.
- One review for each unit and each set of bytes. No API cost under R2.

### GitHub read budget at automatic-signing volume

Analysis and a recommendation of 16 December, before #2675. No pull request
of this plan builds it. #2675 then gave the preflight and the record reader
the job token (step 3 below, inside the signing job): the table counts a run
without that token.

**The reads of one run.** The signing job reads GitHub with no token
(`reviewed_pr_admission.github_json`), so it has 60 requests an hour for one
address.

| Run | Reads | Of 60 |
| --- | --- | --- |
| owner basis, one unit | `34 + 4k` = 38 | 22 left |
| owner basis, six units | 58 | 2 left |
| harness basis, one unit | `51 + 8k` = 59 | 1 left |
| harness basis, two units | 67 | over |

**The volume.** The dispatcher starts at most one run in 30 minutes, so at
most two runs an hour and 48 a day. A landing moves `main`, so the real rate
is lower. The number of runs is not the limit. The limit is one run against
one address: a hosted runner shares its address with other jobs, and a
harness run with one read left fails on the first read that another job
spends. Four of 63 owner-basis runs of two recent batches failed on HTTP 403.
Not measured: the number of units of those four runs, and the value of
`x-ratelimit-remaining` on their first read. Log that value in each run; it
tells whether a run spent its own budget or the address started below 60.

**Is a bounded retry with groups of up to six units enough?** For the owner
basis, mostly: a group of six spends 58 reads for six units in place of 228,
and the retry covers an address that starts low. For the automatic lane, no:

- a harness run cannot be grouped (two units need 67 reads);
- a retry that waits for the reset must then fit a whole pass in one window,
  and a 59-read pass does so only on an address that nobody else uses;
- a wait of up to one hour inside the signing job holds the signing
  environment and the `main` head; a landing in that hour makes the run
  stale.

**Recommendation, in order. Each step is its own reviewed change.**

1. **Fewer reads, no new trust.** The facts reader takes the responses that
   the admission already read (the pull request, `main`, the comparison, the
   files, the reviews). It then adds only the statuses and the merge queue.
   Estimate, not built: a harness admission falls from `18 + 4k` to about
   `13 + 2k`, a run from `51 + 8k` to about `41 + 4k` (45 for one unit, 57
   for four).
2. **Immutable facts from git objects, not from the API.** The comparison,
   the two trees and the two files of each unit are facts of commits. The
   signer can fetch the exact commits over the git protocol and check
   ancestry, modes and bytes against hashes that it computes itself. The git
   protocol does not spend the API budget and needs no token. Only facts that
   can change stay API reads: the run, the pull request, `main`, the
   candidate branch, the reviews, the statuses, the merge queue. Estimate: a
   run becomes about 30 reads, with no term in `k`, so the harness basis can
   take groups too. To verify first: the fetch of one commit by hash works
   from the root provisioner with no credential helper and no redirect, and
   the tree comparison gives the refusals of today (a test of the same
   known-bad trees against both readers).
3. **Authenticated reads in the preflight job only.** The preflight job is
   unprivileged: it holds no signing key and no environment. Give its reader
   the job token with read-only permissions. A valid token moves the reads of
   a public repository from the address budget to the budget of the token.
   The preflight then refuses a bad candidate with no cost to the address.
   No new secret, App or setting. To verify in a canary: the rate that a job
   token of this repository gets on reads of the RuleSpec repository.
4. **Only if the log of step 0 shows addresses that start near zero.** Then
   steps 1 to 3 do not save the signer, because its mutable reads still use
   the address. The smallest answer is a token that can do nothing: an
   installation token of a GitHub App that has no repository permission
   beyond metadata, made by an earlier unprivileged job, given only to the
   reader, sent only to the fixed API origin that the reader already pins
   (no proxy, no redirect). It adds identity for the rate and no authority:
   it reads what an anonymous caller reads. This step changes the rule "no
   token in the signing runtime" to "no token with authority", so it needs
   an owner decision and a code-owner review. Creating the App is an owner
   step.

**Not recommended:** a signer that trusts mutable facts (the state of the
pull request, the reviews, the statuses) from an earlier job. The signer
cannot check them against a hash, and the second admission by the root
provisioner exists so that no earlier job is trusted for them.

**Step 0, with the retry change:** log `x-ratelimit-remaining` and
`x-ratelimit-reset` of the first and the last read of each admission. The
data decides whether step 4 is needed.

### What automatic signing changes for the SNAP path

The question: which part of the path from a candidate to a landed module
does this lane shorten, and by how much.

**Reported for the batches of 14 and 15 December (owner-dispatch basis).**
63 signed runs (22 and 41); about 22 minutes for a group of four; 4 of the
63 runs (6%) failed on the anonymous GitHub rate limit. The numbers below
read a run as one unit and a group as four runs dispatched together (the
batch owner confirmed this), so about 5.5 minutes of signing for a unit.

**Not measured.** The wait for a person in those batches (from a candidate
that is ready to its dispatch, and from the start of a run to the approval
of its environment) and the length of the
steps after the signature (the lane pull request, CI of the candidate, the
merge queue).

| Step of the path | Today | Automatic lane as built |
| --- | --- | --- |
| Review of the candidate | a person or an agent | one trusted review, no person |
| Dispatch | an enrolled owner, by hand | a pass every 30 minutes |
| Approval of the signing environment | a person, where the basis asks one | none |
| Signing | about 22 minutes for four runs side by side | one run of one unit at a time |
| Units an hour | about 11, in groups of four with no gap | at most 2 (one dispatch a pass), and one for each landing |
| Units for one `main` head | four in the batches, as one group of runs (the basis allows six in one run) | one |
| After the signature | unchanged | unchanged |

**Result.** The automatic lane removes the wait for a person. It does not
make signing faster, and for a batch it is slower: 63 units took about 5.8
hours of signing in groups of four, and take at least 31.5 hours at one
unit in 30 minutes. Each landing also moves `main`, so every other
candidate then needs a merge of `main` and its status again. For SNAP tier 1
the grouped owner-dispatch lane with a merge train is the faster path while
a person can dispatch. The automatic lane adds the hours when no person is
there, at 2 units an hour at most, and one unit for each landing.

**What would make it shorten the SNAP path, in order of gain.**

1. Groups in the harness basis. Today `HARNESS_MAX_UNITS = 1` because of the
   read budget (`51 + 8k`). Steps 1 and 2 of the read-budget recommendation
   remove the term in `k`; a group of six then signs in one run.
2. The rate-limit failures: 4 of 63 runs, about one in each 16. A
   harness run has one read to spare where an owner run has 22, so the same
   fix (the bounded retry, then fewer reads) is a precondition here and a
   gain for the owner lane now.
3. A dispatch that does not wait for a landing between candidates: sign each
   candidate of a train on the same `main` head, then land the train. The
   gate refuses that today: it signs nothing while a signed unit has not
   landed. The merge-queue fact, the order of landings and a pin change in
   the middle of a train need a design before this is turned on.

**Recommendation for the SNAP priority.** Do not wait for this lane. Land
the retry and the read reduction first: they shorten the owner lane now and
are the precondition of harness groups. Turn the automatic lane on for
single units after the canaries, as cover for unattended hours.

### Rollback

One action, effective at once and sufficient alone: delete the key from the
automatic environment. Disabling the dispatcher workflow in the Actions
settings stops the scheduled dispatches only: any workflow that runs with
`GITHUB_TOKEN`, also one on a branch of a write account, dispatches as the
same Actions bot. Then set `AUTO_PROMOTION_ENABLED` back to `False` in a
reviewed change. Signatures already made stay valid: a manifest binds paths and
digests, not the lane that admitted it.

## Order of pull requests

Every one is a draft with its switch off, and each gets an independent
review-fix cycle.

1. The gate as a pure module, its tests, this document.
2. The trusted review status: the reader of the status list, the
   publication plan, the ledger and the publisher script
   (`candidate_review_status.py`, `scripts/publish_candidate_review.py`).
3. The reader that turns live GitHub responses into `Facts`
   (`auto_promotion_facts.py`), the `harness` admission basis in
   `reviewed_pr_admission.py` behind its own switch
   (`HARNESS_ADMISSION_ENABLED`), and the rule that names the environment of
   a run (`signing_environment_name`, a pure function with no caller). The
   admission is a signing-lane file: the merge closes signing until the next
   version bump, so it is planned with one. With the switch off the
   admission gives the same results, the same refusals and the same reads as
   before, and it still loads alone, as the root provisioner loads it.
   The admission imports no module of the package: the merge guard bundle
   runs it under `python -I -S` with five files, and a gate import would
   put the gate, a YAML parser and the review record reader into that
   bundle. The caller passes the gate side
   (`auto_promotion_admission.py`: `decide` and `status_unchanged`) as
   `harness_gate`. Without it the `harness` basis refuses.
4. The dispatcher: `auto_promotion_dispatch.py` (what one pass decides, with
   no network call of its own), `scripts/auto_promotion_dispatcher.py` (the
   reads and the one dispatch, with the workflow token) and a workflow with
   no schedule. It has its own switch, `DISPATCHER_ENABLED`, and does nothing
   unless that switch, the gate's and the admission's are all on. It changes
   no signing-lane file, so its merge does not close signing. Its count of
   earlier automatic runs is the bot runs of the signing workflow for the
   citation since the first trusted status of the head. A branch workflow
   can raise it (denial only). An account with write access can lower it by
   deleting a run; the pass then starts one more run, which admits nothing
   by itself. The signing side must keep its own count, and that count must
   leave out the run that asks. One run for one head: a run that failed (6%
   failed on the rate limit in the December batches) and a queue re-encode
   of the same citation by the bot count too, and that head then waits for
   a person or for a new head with a new review.
5. The wiring of the signing
   workflow: a job with no secret that calls `signing_environment_name` and gives
   the name to the signing job; the callers of the admission supply the
   `HarnessContext` (encoder head covered by a bump, signing version, earlier
   automatic runs for the head). Three things pin the literal
   `production-signing` today and change with that wiring: the test of the
   signing job's environment (`tests/test_signing_supervisor.py`), the
   identity that the notary design expects, and the key-environment check of
   the merge guard. Wiring notes:
   - The root provisioner loads the admission alone, from the attested
     encoder. The callers of the admission (the preflight script, the
     provisioner, the two revalidations in the command line) must import
     `auto_promotion_admission` and pass it as `harness_gate`. The
     admission refuses a gate module that is not
     `auto_promotion_admission.py` in its own directory, and the gate side
     refuses a gate, reader or status module that is not in its own
     directory. This is a guard against another version, not a boundary:
     it runs after the import, it checks only the modules that it names
     (not the modules that they import), and it follows links. So the
     provisioner must put the attested package first on its import path.
     Loading the five gate modules by path, as it loads the admission, is
     possible only after they stop importing each other by package name;
     the review record reader also imports two generalist review modules,
     so that set is larger than five.
     The import also runs the package's `__init__` as root, which is a
     reason to move the five gate modules out of the package's import chain
     first.
   - The merge guard bundle has no gate. The guard retarget (step 6) must
     decide how the guard judges a `harness` admission: with the gate
     modules in the bundle (the reader of the facts needs a YAML parser,
     which `-S` excludes), or from the signed admission record alone.
   - The gate modules decide an admission once the switch is on:
     `auto_promotion_admission.py`, `auto_promotion_gate.py`,
     `auto_promotion_facts.py`, `candidate_review_status.py` and
     `candidate_review_record.py`. Add them
     to the signing-lane file lists (`version_provenance.SIGNING_LANE_FILES`
     and the provisioner's list) in the wiring change, so that a change of
     them, such as the removal of a publisher, closes signing until its
     version bump.
   - `HarnessContext` must be the class of the loaded admission module, not
     the class of the package: another class is read as no context.
   - `signing_environment_name` takes the run attempt as an integer;
     `github.run_attempt` is text in a workflow expression.
   - The bot as actor carries no trust. Any account with write access can
     push a branch workflow that dispatches the signing workflow on `main`
     with the workflow token: a first-attempt bot run with chosen inputs.
     Only the facts admit. Such a dispatch can spend the one automatic run
     of a head (denial only), so the count of earlier runs must not be a
     count that a branch workflow can raise without a refusal being
     recorded.
   - The merge queue fact is a proxy, read once at admission: GitHub makes a
     queue branch only for an entry that it builds. An entry that lands
     moves `main`, which every revalidation reads. An authenticated read of
     the queue entries replaces the proxy when one exists.
   - `read_landing_state` asks the GraphQL API, which needs a token, so the
     caller supplies a `query` for it, as it supplies `fetch`. On 2026-12-23 it
     took 13 requests for the open pull requests of `rulespec-us`: one for
     each 100 pull requests, one for each further 100 files of one, and one
     for each 50 manifests. The
     root provisioner has no token. It must take the two facts from the step
     that read them, which is weaker than a fact that it reads itself. A wrong
     value there costs a signature that is stale at landing; it admits no
     other bytes.
   - `reads_after_preflight` counts the reads of an owner run. A harness run
     makes more, so the wiring must reserve its own number.
   - #2912 adds the job `candidate_validation` before the signing approval.
     For a harness run the encode job must keep it in `needs` and must keep
     the condition on its result in `if`: that `if` starts with
     `!cancelled()`, so `needs` alone stops nothing. The output
     `reviewed_candidate_promotion` of the budget job must be `true` for such
     a run, because `false` skips the validation and still admits the encode
     job. Then a candidate that the present encoder refuses never reaches the
     signing key. Its result is a filter and not evidence: the job is
     unprotected, and the harness admission must not read it. The signing job
     validates again on its own checkouts.
6. The merge guard, retargeted to harness evidence (on #2286).

## Activation checklist

Steps 1 to 6 are for the repository owner or the organization owner. No pull
request does them.

1. **Now, independent of this plan.** The environment `apply-signing` holds a
   signing key, has no required reviewer and is named by no workflow
   revision on `main`; a workflow on another branch can still name it.
   Delete the secret until step 6 (`docs/merge-guard-key-protection.md`,
   step A).
2. Protect the signing boundary on encoder `main`: a ruleset that requires a
   code-owner review for the paths of `.github/CODEOWNERS` that the signing
   job runs, after the split of the signing code out of `cli.py` (#2451,
   #2462, #2473).
3. Revoke the unused RuleSpec repository secrets (the bulk token first).
4. Decide R2 or R1. For R2, name the review publisher; the enrolment is a
   reviewed change of `TRUSTED_REVIEW_PUBLISHERS`.
5. Merge pull requests 1 to 5, then a version bump. Decide whether reviewer
   changes after 0.2.2436 need a higher `REVIEW_MIN_ENCODER_VERSION`.
6. The automatic environment: branch `main` only, no required reviewer, the
   signing key and a token that can open the lane pull request.
   Run `read_landing_state` once and close what it names and what will not
   land. On 2026-12-23, 75 open pull requests of `rulespec-us` changed a
   manifest. None of the 74 with a complete file list held one that could
   still land. The last one (911) has more files than GitHub lists, so it
   counts until it is closed.
7. Canaries on the hosted runner, switch still off for everything else:
   first a candidate with a forged status (must be refused before the
   supervisor is provisioned), then a candidate with a failed review, then one
   real unit.
8. Turn the switches in one reviewed change: `AUTO_PROMOTION_ENABLED` in the
   gate, `HARNESS_ADMISSION_ENABLED` in the admission (a signing-lane
   file, so with a version bump) and `DISPATCHER_ENABLED` in the dispatcher.
   The workflow has no schedule yet, and a pass by hand is a dry run unless
   it says otherwise (with a switch off a dry run reads nothing). With one
   candidate on the `main` head and no unfinished signing run, that dry run must show the three reads that
   no test can show: the run lists, the earlier runs of the candidate, and
   the landing state. The last one is a GraphQL read of the RuleSpec
   repository with the workflow token of the encoder repository; if GitHub
   refuses it, every pass stops.
9. Add the schedule to the dispatcher workflow. Watch the first ten runs.

## The trigger case: rulespec-us#3556

One new module and its companion, two files, from a branch of the RuleSpec
repository by a contributor with write access. On 2026-12-11 it contains the
current `main` head, it is a draft, and its one failing check is validation,
because no signed manifest exists.

Today it needs:

1. An enrolled owner dispatches the promotion for its exact head while
   RuleSpec `main` stands still and the encoder head is covered by a version
   bump. With `"require_review_record": true` the body must first hold a
   record block (`review-record create`, then `render`); the body has prose
   only today. That record would be the contributor's own, unauthenticated.
2. An enrolled owner approves `production-signing`.
3. The signed lane pull request is merged into the candidate branch; CI runs
   on the signed head; the candidate is merged.

Under option B: the contributor marks it ready. The trusted machine reviews
the exact head once and publishes the record and the status. The dispatcher
finds every precondition true and starts one run. The run reads the facts
again, validates, signs without an approval and opens the signed lane pull
request. Nobody acts for the unit before the signature. The merge of the lane
pull request and of the candidate stays as it is today.
