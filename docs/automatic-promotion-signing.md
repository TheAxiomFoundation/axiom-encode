# Automatic promotion signing ("option B"): plan

Status: **plan, with the first two inert pieces built.** Nothing here is
active. `src/axiom_encode/auto_promotion_gate.py` is switched off and enrols
nobody. Its callers, the review status publisher and the plan job of the
review status App, refuse while nobody is enrolled. Every later piece ships switched off too. Settings, secrets,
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
   publisher: a person's account (numeric id, login, type `User`) or one
   GitHub App (numeric id and login of its bot account, type `Bot`; see "The
   review status App"). GitHub records the creator of a
   status, and a status cannot be edited or deleted. A status by any other
   account has no weight, as a pass and as a failure.
4. One attempt: exactly one trusted status for the context on one head. A
   second one, of any state, refuses. The reader uses the list endpoint of
   commit statuses, every page; the combined endpoint shows only the newest
   status of a context and would hide an earlier failure. The publisher keeps
   a ledger by file digests (the encoder version only tells whether a stored
   review is from before the floor) and publishes a stored result
   again for a new head with the same bytes; it does not review them again.
   When the ledger holds two reviews of the same bytes, a passed one is
   published only when no other one of them has another result.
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
  attempt 1, and the gate decides `dispatch` from live facts. A manual run by
  an account that is not enrolled stays refused.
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
  of no other unit, also by letter case; every module has an executable rule; a well-formed `passed`
  record, judged and digested as one plain JSON copy, for the unit's citation, path and exact digests, checked by the
  record reader of #2362, from an encoder version between the floor and the
  signing version; exactly one trusted `success` status whose description is
  the digest that the gate itself computes from those records; no
  outstanding changes-requested review; the encoder `main` head is covered
  by a version bump; the RuleSpec merge queue is empty; no earlier automatic
  run for this head (a signing run that decides again counts the other runs,
  not itself). A fact that is missing, of another type or not
  completely read refuses.
- **Validation** stays where it is: in the signing run, on the signing encoder
  version, before the signature.

### Threat model

| Threat | What stops it |
|---|---|
| A contributor with write access forges a `passed` record | The status must be created by an enrolled publisher; the record digest must equal the status. |
| A contributor starts the App's publisher workflow for a forged record | The plan job and the key job each accept only a dispatch by an enrolled signing owner, first attempt; the key job does not start without the plan. |
| A contributor changes the pull request body after an owner's dispatch, so that a failed review reads as passed | The dispatch names the state and the description from the record files. The plan job refuses another result, and the key job compares the plan with the dispatch again. |
| A poisoned package cache changes the plan of the App's workflow | The plan job uses no shared cache, and the key job accepts only the head, state and description of the dispatch. |
| The same record for other bytes | File digests in the record; the status is on one commit and names one records digest. |
| A push between review and signing | The status is on the reviewed commit; a new head has none. The admission binds the exact head and revalidates three times. |
| Repeat the review until it passes | One trusted status for each head; the publisher's ledger refuses a different record for the same bytes (the stored result is published again for a new head) and a fourth set of bytes for one module (same path in any letter case, or same citation). Every review is counted before the publisher reads the candidate, so a refusal does not leave a shown review uncounted. A review is counted only when the machine runs the publisher for it. |
| A write account floods the review context with statuses | Denial only: statuses by accounts that are not enrolled have no weight, and a list that is not completely read refuses. GitHub keeps at most 1,000 statuses for one commit and context, so a flood can also stop the publisher for that head; a new head clears it. |
| A pull request from a fork | Head and base repository must both be the RuleSpec repository. |
| A workflow or manifest change in the candidate | Only the module and the companion may change, and a module path must lie under a RuleSpec root of a jurisdiction: a `.yaml` file under `.github/` or at the repository root is not a module. The signing workflow runs from encoder `main`, never from the candidate. |
| A manual dispatch with chosen inputs | The `harness` basis requires the bot as actor; other accounts need the `owner_dispatch` basis. The bot is not an identity: any workflow with `GITHUB_TOKEN` and `actions: write`, also on a branch of a write account, dispatches as the bot. So the run trusts no input: the inputs name a candidate, every fact is read live and the same gate decides. A forged early dispatch counts as an earlier automatic run of the head and blocks it (denial only; a new head clears it). |
| A re-run of a run from before the change | The new environment is named by no earlier workflow revision. A re-run is attempt 2 and is refused. |
| Secrets read by a branch workflow | The environment allows `main` only. RuleSpec repository secrets stay readable by branch workflows of write collaborators: revoke the unused ones (checklist). |
| **A write account changes the signing code on encoder `main`** | **Open. Encoder `main` requires no approving review today.** With an environment that has no reviewer, whoever can merge a change of the workflow or of the code that the signing job runs controls what is signed. Checklist step 2 is a hard precondition. |
| The token of an enrolled publisher or owner is misused | Not stopped by R2, and not stopped today. R1 with step 2 stops a single token. |

### Rate and cost

- Since #2675 the preflight and the record reader of a signing run use the job
  token, and `24 + 2k` anonymous reads remain, of 60 requests an hour for one
  address (`docs/reviewed-pr-promotion.md`). Without the token it is
  `35 + 4k`. The status read adds one page in the normal case; the reader
  stops at a fixed number of pages and refuses beyond it. The automatic lane
  keeps `k` at most 5 (`MAX_AUTO_UNITS`). The facts that the signing run adds for the `harness`
  basis are not in this count: the RuleSpec merge queue is read through the
  GraphQL API, which needs a token, and the earlier automatic runs of the
  head through the Actions API of the encoder repository. Pull request 3
  names the token for each read; a fact it cannot read refuses.
- The dispatcher uses the workflow token (1,000 requests an hour for a
  repository, apart from the 5,000 of a personal token that agents share). One
  pass reads one list of pull requests and about six requests for each
  candidate that it inspects; it inspects at most five and dispatches at most
  one. It runs every 30 minutes.
- Only one candidate can be signed for one `main` head, because the admission
  requires the current head. A landing moves `main`; every other candidate
  then needs a merge of `main` and its status again (published from the
  ledger, with no new review). Batches of up to five units and #2360 are the
  two ways to raise the rate.
- One review for each unit and each set of bytes. No API cost under R2.

### Rollback

One action, effective at once and sufficient alone: delete the key from the
automatic environment. Disabling the dispatcher workflow in the Actions
settings stops the scheduled dispatches only: any workflow that runs with
`GITHUB_TOKEN`, also one on a branch of a write account, dispatches as the
same Actions bot. Then set `AUTO_PROMOTION_ENABLED` back to `False` in a
reviewed change. Signatures already made stay valid: a manifest binds paths and
digests, not the lane that admitted it.

## The review status App

A GitHub App, `axiom-candidate-review`, can write the trusted status in place
of a person's account. A person's token can do all that the person can; the App
can write commit statuses on `rulespec-us` and nothing else. **Inactive:** no
App is enrolled, so the publisher script and the plan job refuse, and the job
with the key does not start. The owner makes the App, the environment and the key; no pull request
does.

**The reader** (`auto_promotion_gate._enrolled_publisher`). An App is enrolled
only as `{<bot id>: AppPublisher("axiom-candidate-review[bot]")}`. The bot id is
the numeric id of the bot account, not the App ID; the proof workflow prints it.
All three must match: the id, the login and the type `Bot`. A person's entry
(plain text) never matches a `Bot`, and an App's entry never matches a `User`.
`github-actions[bot]` is refused also when an entry names it, because every
workflow on every branch writes statuses as that account.

**The publisher**, `.github/workflows/candidate-review-publish.yml`: dispatch
only, `main` only, by an enrolled signing owner only, first attempt only, one run
at a time for one head.

| Job | Holds | Runs |
|---|---|---|
| `settings` | the job's read token (`actions: read`) and whether it can see the App's key (true or false, not the key) | `scripts/candidate_review_app.py settings`: refuses when a job without an environment can read the key, or when the environment does not allow the branch `main` only with administrator bypass off |
| `plan` | the job's read token (`contents: read`), no shared cache | `scripts/plan_app_review_status.py`: the same functions as the review machine's publisher (`plan_candidate`, `plan_publication`), on the records that the pull request body shows; refuses when the result is not the state and the description that the dispatch names |
| `publish` | the App's key, environment `candidate-review-status` | `scripts/candidate_review_app.py publish`, alone: checks the dispatching account, the form of the plan, and its head, state and description against the dispatch; makes a token for `rulespec-us` and `statuses: write`, writes the status, compares the author that GitHub recorded, revokes the token (also after a failure or a cancelled run) |

**The dispatch** comes from the review machine, with the record files:

```bash
.venv/bin/python scripts/publish_candidate_review.py --through-app \
  --repository TheAxiomFoundation/rulespec-us --pull-request <number> \
  --head <head sha> --repo <checkout> --ledger <ledger file> --record <record file>
  # a reviewed replacement also: --replacement-binding <file>
```

The script takes the lock of the ledger, counts the review, makes the plan from
the record files, checks that the logged-in account is an enrolled signing
owner, writes the ledger, and then dispatches the workflow with the planned
state and description. After a fixed wait it reads the statuses of the head
once. When the planned status is not there it refuses and says so. The same
command with the same record files is then safe: it counts no new review, and it
dispatches again or finds the status. Two runs for one head give one status.
While no App is enrolled, the script refuses before it reads the candidate.

The state and the description bind the run to the record files. A pull request
body can change between the dispatch and the plan; a body that then shows
another result gives no status.

**Who may dispatch.** Only an enrolled signing owner
(`reviewed_pr_admission.TRUSTED_SIGNING_REVIEWERS`), the rule of the signing
lane. The check of a record proves its form and its digests, not that a review
ran: every account with write access can write a well-formed `passed` record for
any bytes. If every such account could dispatch, the App would turn that text
into a trusted status, and condition 1 above would be open again.

**The ledger, and its limits.** The one-review ledger is a file of the review
machine; a hosted runner does not have it, so the plan job starts from an empty
one. The rules "one review for the same bytes" and "at most three versions of a
module" hold only for a dispatch by the script above:

- an enrolled signing owner can dispatch the workflow by hand, with any state
  and description that the pull request body supports, and goes past the ledger;
- a second review machine has a second ledger, and the two do not know each
  other. Use one machine;
- a second ledger file on the same machine (`--new-ledger` with another
  `--ledger` path) does not know the first one: bytes that the first ledger
  holds as failed can then get `success`. The script has no fixed path and
  cannot see this. Always give the one ledger file, and use `--new-ledger` only
  for the first run ever.

In all three cases the workflow still refuses a second trusted status on one head.

**The signature of the App's token request** (RS256), three options:

| Option | Must be trusted with the key |
|---|---|
| `/usr/bin/openssl` of the runner image, key through a pipe (chosen) | the runner image, which is trusted in every option |
| `PyJWT` and `cryptography`, both locked already | the runner image, the package installer and four packages in the key job |
| `actions/create-github-app-token`, pinned | the runner image and the action's bundled packages; the proof below also needs the App's own token, which the action does not give |

The key is in the environment of one step, which runs one process. The process
deletes the key from its own variables at the start, so no child process gets
it. That does not clear the first environment of the process, which the
operating system shows to the same user and to root while the process runs; the
protection is that the job runs no other code beside the pinned checkout. The
key is in no argument, file or output. Messages name a request and a status
code, never an answer's text. A cancel signal waits while a token is made and
while it is revoked, so a token that exists is revoked; only a kill that no
program can catch leaves one, for at most one hour.

**The proof**, `.github/workflows/candidate-review-app-check.yml` ("Candidate
review App check", input: the number of an old closed `rulespec-us` candidate).
An enrolled signing owner starts it once after the key is stored, and again after
a change of the App or of the environment. It is green only when:

- the `settings` job passes, as for a publication;
- GitHub lists exactly `statuses: write` and `metadata: read` for the App, for
  its one installation and for a token with no limit of its own (a limited token
  would hide a wider App);
- that token reaches exactly one repository, `rulespec-us`;
- GitHub refuses that token (403, "Resource not accessible by integration") a
  new branch, a file, an issue, a pull request, a check run and a status on
  `axiom-encode`. Each request is also invalid by itself: a required field is
  missing or the commit does not exist. Another answer, also a rate limit,
  fails the proof;
- the App writes `axiom/app-check` on the closed candidate and GitHub names
  `axiom-candidate-review[bot]`, type `Bot`, as its author. GitHub cannot delete
  a status, so this is the last step.

**What is trusted.** The root of trust is encoder `main`: whoever can merge
there can change these workflows and use the key ("Threat model", the row on
the signing code on encoder `main`; checklist step 2). After that: the accounts of the signing owners, the
packages that the plan job installs, the runner image and the pinned checkout
action. The App can write any status name on any `rulespec-us` commit; the
required check there is bound to GitHub Actions, so the App cannot stand for
it.

**To stop it:** delete the environment's key, or suspend the App's installation.
A status that was already written stays; remove the enrolment to take away its
weight.

## Order of pull requests

Every one is a draft with its switch off, and each gets an independent
review-fix cycle.

1. The gate as a pure module, its tests, this document.
2. The trusted review status: the reader of the status list, the
   publication plan, the ledger and the publisher script
   (`candidate_review_status.py`, `scripts/publish_candidate_review.py`).
3. The reader that turns live GitHub responses into `Facts`, the `harness`
   admission basis in `reviewed_pr_admission.py` and the environment
   selection in the workflow. The last two are signing-lane files: the
   merge closes signing until the next version bump, so it is planned with
   one.
4. The dispatcher workflow and script.
5. The merge guard, retargeted to harness evidence (on #2286).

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
   reviewed change of `TRUSTED_REVIEW_PUBLISHERS`. For the App: make it,
   name it `axiom-candidate-review` (repository permissions: commit statuses
   read and write, metadata read only, nothing else; no webhook, no events),
   install it on `rulespec-us` only, make the environment
   `candidate-review-status` in `axiom-encode` (custom branch rule: the branch
   `main` only; administrator bypass off), save the key there as the
   environment secret `AXIOM_CANDIDATE_REVIEW_APP_KEY` and never as a
   repository or organization secret, add the App's client ID (not its App ID)
   as the environment variable `AXIOM_CANDIDATE_REVIEW_APP_CLIENT_ID`, and run
   the proof as an enrolled signing owner. Enrol only after a green proof.
5. Merge pull requests 1 to 4, then a version bump. Decide whether reviewer
   changes after 0.2.2436 need a higher `REVIEW_MIN_ENCODER_VERSION`.
6. The automatic environment: branch `main` only, no required reviewer, the
   signing key and a token that can open the lane pull request.
7. Canaries on the hosted runner, switch still off for everything else:
   first a candidate with a forged status (must be refused before the
   supervisor is provisioned), then a candidate with a failed review, then one
   real unit.
8. Turn the switch in a reviewed change. Watch the first ten runs.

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
