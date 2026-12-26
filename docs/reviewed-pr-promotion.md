# Promote a RuleSpec PR without an encoder admission PR

This lane replaces the *per-candidate encoder record PR*. It keeps protected
signing, source validation, attempt accounting and final CI. Since #2301 it no
longer requires an independent owner approval of each candidate; see
"Admission basis" below. The static record lane remains supported. It is not
coupled to the separate proposal to remove production-signing environment
approval.

## Scope and authority

The central `targeted-signed-reencode.yml` workflow, dispatched on encoder main,
can promote one new primary and companion from a same-repository RuleSpec PR
based on current RuleSpec main. The optional derived reverse index is the only
other permitted changed file. Existing-module replacements, stacked PR bases,
forks, workflow changes, manifests, imports, queues and repair inputs are refused.
Admission compares every changed leaf by path, type, mode and object ID.
Both the PR file list and the immutable comparison file list must agree
exactly with that difference. Later live revalidation checks mutable
authorization against the provisioned receipt.

Admission first requests the complete recursive base tree, then the head
tree. GitHub can cut a listing at 100,000 entries or 7 MB. The size report
warns at 90,000 entries or 6,000,000 bytes. If either listing is cut,
admission discards the partial answer and compares both sides by folder.
A cut base listing skips the request for the full head.

The comparison supplies both root tree IDs. Admission reads each root one
level deep and skips folders whose name and ID match. It reads changed,
added and removed folders recursively. If GitHub cuts one of those answers,
admission discards it and repeats the comparison one level deeper. Each
listing used in this walk must name the requested ID and reproduce it from
the Git entries, including each nested tree in a recursive listing. A cut
one-level listing or an unverifiable result stops admission.

The walk proves the difference only. A path absent from its output can
exist in an unchanged folder. Damage inside such a folder goes unseen
because the candidate left it unchanged. As before, the new-module lane
does not detect the addition or removal of an empty folder.

Admission then reads each candidate module and test once. GitHub's contents
API returns no text for a file over 1 MB, so a file whose tree entry states
more than 1,000,000 bytes is read as `git/blobs/<id>`, with the ID of that
entry. A test file of 1.2 MB is read this way, for example. The answer must
name that ID, be base64, have the size that the tree states, and hash to the
ID. Files over 10 MiB are refused. The number of reads is the same either
way.

## Candidate requirements: the source pin

A promotion signs the candidate bytes as they are; it does not stamp them. So
the candidate primary must already be bound to its source:

```yaml
module:
  source_verification:
    corpus_citation_path: <the promotion citation>
    source_sha256: <SHA-256 of the resolver's stored source body>
```

Signing run 45328443323 failed after its approval because the candidate had
only `corpus_citation_path`. Three checks now refuse such a candidate. Only
the first runs before the `production-signing` environment approval:

1. **Before the environment approval**, in the unprotected `attempt_budget`
   job: `scripts/check_candidate_source_pin.py` reads the candidate primary at
   the exact `rulespec_ref` and refuses a promotion dispatch whose primary does
   not name the citation and carry a 64-character lowercase hex
   `source_sha256`. It fails closed, also when GitHub cannot be read; the
   attempt budget treats the run as neutral. Other dispatches pass untouched.
2. **At admission** (`verify_reviewed_pr`, under both admission bases): the
   same read of the primary bytes that the admission binds. Admission runs in
   the protected `encode` job, so after the environment approval; it is the
   same check a second time, on the bytes the admission record names. The
   refusal names the command below.
3. **In the protected job**, unchanged: the module is parsed and the pin is
   compared with the resolver's attestation for the pinned corpus. Only this
   check proves that the pin is the right one for that corpus.

Checks 1 and 2 are a strict line read without a YAML parser and without the
corpus. The rule is positive: every top-level line is a plain `name:` key or
a list item and `module:` occurs once; every key directly under `module` is a
plain `name:` key and `source_verification:` occurs once; every entry of the
block is one `name: value` line with a one-line plain or quoted value. Through
the end of the `module` block the reader follows block scalars and quoted or
plain scalars that continue over lines, so text inside them is not read as a
key. It refuses every other shape: a quoted, tagged, anchored or complex key,
a merge key, an alias, flow style on these mappings, tab indentation, a
document marker (also a leading `---`), a comment on the `module:` or
`source_verification:` line, an unquoted value that a YAML reader could take
for a number. They cannot admit anything: a candidate that passes them still
has to pass check 3.

The binder and the command use the same reader as their last step. When
only the form of a right value on one line keeps this reader from taking it (a
hash without quotes that starts with `0b` or has digits only, a path with a
colon, a string tag), the value is written again in the plain form. Any other
module that carries the right values for a YAML parser but is not in the plain
block form is refused as `not_plain_form`; it is never reported as bound. So
"the command says bound" implies "admission reads the same pin".

### Where the pin comes from

- `encode` without `--apply` binds the candidate before deterministic
  validation and before the reviewers, so the validated, reviewed and
  promotable bytes are the same bytes. The binder inserts or replaces only the
  two lines (it creates the block when the module has none) and keeps every
  other byte; it never re-dumps the YAML. A candidate that cannot be bound is
  not clean: the try fails with the `source-binding/unbound` issue, and the
  outcome records `source_binding: unbound` (status `source_unbound`).
- `encode --apply` keeps its own stamp, unchanged.
- An existing candidate is bound with the command below.

### Bind an existing candidate

```bash
uv run axiom-encode bind-source-verification \
  --repo ../rulespec-us \
  --citation us-az/manual/des/faa5/dependent-care-expense/block-5 \
  --corpus-path ../axiom-corpus \
  --expect-source-sha256 <source_sha256 of the encode run's source attestation>
```

Run it in a checkout of the candidate branch. It resolves the attestation with
the resolver and the corpus pin of that checkout, as the promotion does, and
edits only the module at the citation's canonical path. It prints the module
path, the corpus release, the attested `source_sha256`, the SHA-256 of the
file before and after, and the changed line (`diff=+    source_sha256: ...`).
`--check` writes nothing and exits 1 when the module is not bound. The command
calls no model, writes nothing to the network and signs nothing; commit and
push the change yourself. Outside the protected runtime, pass the public trust
roots as for a verification-only local encode (`--corpus-release-public-key`,
`--apply-public-key`, `--eval-public-key`).

**The pin attests the corpus the checkout pins now, not the corpus of the
encode.** A candidate that was encoded at one corpus release, on a branch that
later took a `main` with another release whose source body changed, would get
the new body's digest and pass the protected check, although it was encoded
from the old text. `--expect-source-sha256` closes this: give it the
`source_sha256` that the encode run recorded (the `source_attestation` in the
run's `source-metadata.json` or context manifest, or the value in the
candidate PR). The command refuses with `status=refused:source_changed` unless
the checkout's corpus still attests exactly that body. Use it for every repair
of an existing candidate. Without it the command still works, and prints a
`warning=` line that names the corpus release; compare the printed
`attested_source_sha256` with the run record yourself before you push. If they
differ, encode the candidate again; do not re-pin it.

It refuses, and writes nothing, when:

- the source changed since the encode (`status=refused:source_changed`);
- the module names another source: a `corpus_citation_path` that the
  attestation does not bind, or a `source_sha256` that differs from the
  attested one (`status=refused:conflict`). A different pin is never
  overwritten; decide first which source the candidate was encoded from;
- the block is in a shape the minimal edit does not handle: flow style, an
  anchor or alias, a merge key, a duplicate key, a multi-line value, a line
  break other than LF or CRLF (`status=refused:unsupported_shape`; the message
  names the shape);
- the values are right but the file is not in the plain block form that the
  promotion lane reads (`status=refused:not_plain_form`; the message names the
  reason, for example a leading `---`). Rewrite the block by hand in the plain
  block form.

A wrong checkout, corpus path or citation ends with `status=error`, one
`error=` line and exit status 2.

A bound candidate has a new head, so its PR needs a new dispatch on that head.

## Admission basis

`OWNER_APPROVAL_REQUIRED` in `src/axiom_encode/reviewed_pr_admission.py` decides
what authorizes one promotion. It is a constant on encoder main, read at call
time. There is no environment variable, CLI flag or repository setting, and a
change to it needs a code-owner review while `main` requires one (off since
December 2026, see `.github/CODEOWNERS`). Every scope check above is the same
under both values.

**`False` (in force): owner dispatch.** Decision of the repository owner in
#2301: an encoding lands when the harness accepts it; no person approves each
unit.

- No `APPROVED` review is required.
- The accountable act is the dispatch. Two accounts are read from the live run
  and must be the same enrolled identity of the main-owned signing policy
  (currently MaxGhenis, ID 6076111, or PavelMakarchuk, ID 110687043): the
  run's `actor`, who dispatched it and chose its inputs, and its
  `triggering_actor`, who started this attempt. For each, the numeric ID, the
  login and the account type `User` must match. An account that only has write
  access cannot promote, although it can still start the workflow. If either
  identity cannot be read, admission is refused.
- Re-runs, in both directions. Another account's re-run of an owner's dispatch
  is refused: the triggering actor is not the owner. An owner's re-run of
  another account's dispatch is refused: the actor that chose the inputs is
  not the owner. This also holds when the two accounts are the two enrolled
  owners. Only the owner who dispatched a run can re-run it.
- The dispatching owner may be the author of the candidate PR.
- The veto stays in the code. An outstanding changes-requested review refuses
  admission, from any account (it is not limited to enrolled owners), until
  that reviewer approves or the review is dismissed. A review whose ID or
  reviewer ID is not a positive integer refuses.
- The queue path (`github-actions[bot]`) cannot promote: promotion refuses
  queue inputs, and a bot is not an enrolled `User`.

What is lost: no second person sees a candidate before it is signed, and none
is required before it merges (RuleSpec `main` requires no approving review).
A wrong rule that every machine check accepts lands on `main`.

What this lane enforces after the change: the scope checks above, complete-source
validation of the exact bytes (validator checks, the executed companion tests,
policy proofs), the signature by the protected key, the enrolled-owner
dispatch, the `production-signing` environment approval, and CI on the signed
head.

What this lane does not enforce, before or after the change: the model
reviewer and the oracle comparison. Promotion validates with reviewers skipped
and oracles off, and RuleSpec CI validates with `--skip-reviewers`. A reviewer
verdict or an oracle result exists only if the local encode that produced the
candidate ran them, and the lane does not check that it did. A dispatch can
require a published, hash-bound review record for each unit; see "Review
record" for that switch and its limits.

### What the remaining controls do not prove

Stated plainly, because the approval was the only control that needed a second
account:

1. **Type `User` is an account type, not a person.** Any tool or agent session
   that holds an enrolled owner's token is that `User`: it can dispatch, and
   the admission cannot tell it from the owner at a keyboard.
2. **The `production-signing` approval is not a separate human act by
   construction.** The environment's required reviewers are the two enrolled
   owners and `prevent_self_review` is off (read from the environment's
   settings). The approval is an API call that the dispatching login can make
   for its own run. (Not tested by making the call.)
3. **The veto does not bind the dispatching owner.** RuleSpec `main` has no
   review-dismissal restriction (read from the branch protection of
   `rulespec-us`; organization rulesets could not be read). An account with
   write access can dismiss a changes-requested review, and a dismissed review
   no longer refuses. The veto stops a dispatch only while nobody with write
   access dismisses it. (Not tested by dismissing a review.)
4. **Therefore:** between a session that holds an enrolled owner's GitHub
   login and a signed landing on `main` stand only machine controls (the scope
   checks, complete-source validation, CI on the signed head), plus whatever
   discipline the owner applies to the environment approval.

### Known limit: switching back to `True` does not reach older runs

A signing run executes the encoder commit it was started on. A run started
while `main` had `False` can be re-run after `main` is back on `True`, and the
re-run still admits by owner dispatch: admission requires the run's branch to
be `main`, not its commit to be the current head of `main`. The window is
narrow: only the enrolled owner who dispatched that run can re-run it, only
while GitHub still offers the re-run, the environment approval is asked again,
and every scope check runs again against the current candidate head and the
current head of RuleSpec `main`. A switch back to `True` should be followed by
a look at the recent runs of the workflow.

**`True`: owner approval.** The rule in force before #2301, kept as a switch.
One effective `APPROVED` review must be on the exact candidate head, from an
enrolled identity. The PR author and triggering workflow actor cannot supply
that approval, and any account with write access may dispatch. Later dismissal
or a superseding decisive review invalidates it. Outstanding changes-requested
reviews refuse admission. Comments, agent review text, ordinary collaborator
reviews and old-head approvals do not grant authority.

Under both values the enrolled identities are not inferred from the RuleSpec
CODEOWNERS file. Revocation of this policy is an encoder-main policy change;
changing org membership alone does not change this identity allowlist.

The admission names its basis: `"admission_basis": "owner_dispatch"` with a
`dispatcher` (`login`, `actor_id`, `triggering_actor_id`), or `"admission_basis": "owner_approval"` with the
`approvals`. It never carries an empty approvals list. A reader refuses an
unknown basis, a basis that is not the policy in force, and a record whose
evidence field does not match its basis. The signed manifest is unchanged: it
does not record the basis, so `reviewed_rulespec_ref` in a manifest no longer
implies a review by a second person. The basis of one landing is in the
retained runtime attestation of its signing run.

This lane does not claim the candidate bytes were newly generated during
promotion. The existing complete-source validation is rerun.

The workflow sends a selector, never an approval receipt, to the provisioner.
The root provisioner loads verifier code only from the attested encoder snapshot,
fetches live GitHub evidence itself and binds the admission to the central run,
encoder commit, PR, country, exact head and main base, branch, citation, path,
primary/companion hashes, and the admission basis with its dispatcher identity
or approving review IDs. This record is in the
root-owned runtime attestation; candidate files, environment JSON and arbitrary
CLI record paths cannot supply it. The supervised command rechecks mutable
authorization before validation and immediately before signing. It separately
rehashes local bytes and changes only the manifest. Publication checks live
authorization again, and the existing branch-tip check remains.
The root runtime attestation is retained in the checksummed workflow artifact;
it is audit evidence, not a portable authorization token.

GitHub reads use the fixed TLS API endpoint, no redirects or ambient proxy,
bounded pages/responses, and no credentials in the signing runtime (see
"Which reads send a credential" below for the two earlier reads that may). API failures
and rate limits fail closed; they never admit cached evidence. Public GitHub
anonymous limits apply, so repeated dispatch/polling is not a retry strategy.
One read is repeated only for a short rate limit or a transient server answer:
429; 403 with `X-RateLimit-Remaining: 0` together with "rate limit" in the
reason or body; 403 with a numeric `Retry-After` together with
`X-RateLimit-Remaining: 0` or with "secondary rate limit" in the reason or
body; 500/502/503/504. Every other 403 (also a permission 403 that carries a
`Retry-After`), every other status, and a timeout or connection error fail at
once. The
bounds are 4 attempts and 300 seconds of waiting for one read, and 900 seconds
of waiting for all reads of one process. The wait is `Retry-After`, else the
distance from the answer's `Date` to `X-RateLimit-Reset` plus a 3-second
margin, else a backoff; each wait has up to 1 second of jitter. These bounds
do not wait out the hourly anonymous limit.
Each such answer, and every 403 that is raised at once, writes one stderr line
with the status, the decision and the rate-limit headers. A revalidation whose
reads waited more than 5 seconds in total is read once more from the start;
when the later pass waited that long too, the revalidation is refused. An
admission is stricter: when any of its reads waited at all, the whole
admission is read once more from the start, and when the later pass waited
too, it is refused. So the main ref, the pull request and the reviews of an
admission are read with no wait between them.
Each admission and each revalidation also writes one stderr line after its
first read and one after its last read, with `x-ratelimit-remaining` and
`x-ratelimit-reset` of that answer, so the run log shows the budget the run
started with and what its last decision left. No check reads these values.

The hourly anonymous limit (60 requests for one runner address, shared with
every other user of that address) is waited for once in one job, and only by
the preflight admission, before any signing step. The review-record read, the
root provisioner, the revalidations of the promotion command and the
publication recheck never wait for the reset: a used-up budget fails them at
once. So no wait for the reset happens while the apply signer holds the
signing key, and none after a signed commit exists.

- The answer must be the primary limit: 429, or a 403 with "rate limit" in the
  reason or body, in both cases with `X-RateLimit-Remaining: 0`, a numeric
  `X-RateLimit-Reset`, no `Retry-After` header and without the words
  "secondary rate limit" in the reason or in the body of a 403 (the body of
  a 429 is not read).
- An ordinary retry comes first: a wait to the reset (with the 3-second
  margin) that fits the bounds of one read and of the process is the retry of
  that read, while the read has attempts left. A wait that does not fit them
  is the wait for the reset: the distance from the answer's `Date` to the
  reset, plus a 10-second margin and the jitter. It starts only when it is at
  most 3900 seconds (65 minutes); a reset further away fails at once, without
  a wait. The wait for the reset does not need an attempt of the read: a
  primary-limit answer on the fourth attempt (after three 5xx answers) is
  still waited for.
- The answer's clock must be usable. A `Date` more than 300 seconds from the
  runner clock, or a reset more than 300 seconds before the answer's `Date`,
  fails at once: no wait is computed from such an answer. The `Date` rule
  also holds for the short retry to a near reset: that read is not retried.
- One process waits for the reset once. After that wait, every primary-limit
  answer in the process fails at once, also when its reset is near.
- After the wait the read is not repeated in place. All reads of the admission
  are taken again from the first one, so no admission uses a read from before
  a wait together with a read from after it. The reads before the wait are
  spent: such a run reads more than `35 + 4k` times. A change that landed
  during the wait (a moved head or main, a closed pull request, a veto, an
  ended run) is refused by the same rules as without a wait.
- The preflight also waits if its admission passes but the last read leaves
  fewer requests than the rest of the job needs. The usual reserve is
  `23 + 2k` for the provisioner and three revalidations, or `24 + 2k` when
  the job also reads review records, even with the token. For each tree read beyond
  two in this pass, preflight reserves one more because the root provisioner
  repeats the walk. A zero reserve stays zero. With the token, six units,
  review records and 26 tree reads, the reserve is 60 and at most 59 requests
  are left, so preflight waits for the stated reset although the rest of the
  job takes at most 59. After a wait for the stated reset, preflight starts
  again with a fresh count of tree reads. The
  budget numbers decide only whether to wait; the admission is decided by
  reads taken after the wait. The remaining count describes one runner
  address at one moment, and other users of that address spend it too: the
  reserve is advice for when to wait, not a promise that the later reads
  succeed. The same clock rule holds: when the `Date` of that last answer is
  more than 300 seconds from the runner clock, the preflight does not wait.
  When the preflight reads with the job's token ("Which reads send a
  credential"), "that last answer" is its one extra anonymous read of the
  run object, so the reserve still describes the anonymous budget.
- The waits are the same with and without the job's token. The root
  provisioner, the revalidations and the publication recheck send no
  credential, before or after a wait.
- One decision is open at a time in a process. A second one, on another
  thread or in another loaded copy of the file, is refused.

The job has a limit of 360 minutes and five processes read (preflight, review
records, provisioning, promotion, publication recheck). Only the preflight
waits for the reset: at most 3900 seconds. Each process may also sleep at
most 900 seconds in short retries. One job therefore sleeps at most
3900 + 5 x 900 = 8400 seconds (140 minutes), and at most 900 seconds in any
process after the preflight. No step of the job has its own time limit.
No token with a lifetime is held across a wait: the anonymous reads use none,
and the job token is valid for the job.
A wait does not make the limit larger: when other users of the runner address
use up the new budget first, a later read is refused and the run fails, as
before. Runs that wait for the same reset wake at the same time; when their
reads together exceed the budget, at least one of them fails.

The byte-bound immutable content is fully fetched at preflight/provisioning;
later checks reread mutable head/base/reviews rather than downloading it again.

### Which reads send a credential

Two reads of a signing job may send the job's own workflow token
(`${{ github.token }}`; the workflow grants it `actions: read` and
`contents: read` only):

- the preflight admission (step `Preflight live reviewed PR promotion`), and
- the review-record read (step `Read candidate review records`).

Each of these two steps, and no other step, sets `AXIOM_ADMISSION_READ_TOKEN`
to that token. The script of the step reads the variable and passes it to the
admission module explicitly (`read_token`, `token`); the module never reads
the environment. With no value the reads are anonymous, as before. A value
that does not look like a GitHub token is refused, with no anonymous
fallback; the refusal does not repeat it. Two formats pass:

- the opaque format: 20 to 255 letters, digits and underscores;
- the stateless installation token that GitHub also issues as the workflow
  token (`ghs_APPID_JWT`): `ghs_`, then 36 to 2,044 letters, digits,
  underscores, dots and hyphens. The characters and the minimum are
  [GitHub's recommended pattern](https://github.blog/changelog/2026-05-15-github-app-installation-tokens-per-request-override-header).
  GitHub gives a length of about 520 that varies and states no maximum; the
  upper bound is ours.

If GitHub changes the token format again, every preflight fails with "the
admission read token is not a GitHub token". Redirects are refused, so the
header goes to `api.github.com` only.

Why these two may: both run before the signing supervisor is provisioned and
before the signing key enters the job. Neither hands later steps an
authority: the preflight writes a selector that the root provisioner checks
again with its own reads, and the review record is bound by hashes to the
bytes that the supervised command signs. The token reads the same public
data as an anonymous read, so the decisions do not change. It gives these
reads the workflow token's own budget instead of the anonymous budget of the
runner address (the workflow token has 1,000 requests an hour for the
axiom-encode repository, shared by every use of `github.token` in its
workflows), which other users of that address spend too (a run on
2026-12-18 saw that budget go from 59 to 41 before its own reads, and the
root provisioner then met a used-up budget).

What stays anonymous, by design: the root provisioner (it builds the root
attestation that the supervised runtime trusts), the revalidations of the
promotion command (they run while the signing key is held) and the
publication recheck (after a signed commit exists). They read through the
default reader, which sends no `Authorization` header, and their steps hold
no token. `tests/test_reviewed_pr_admission.py`, `tests/test_prepare_reviewed_pr_promotion.py`
and `tests/test_review_record_promotion.py` pin this.

The preflight's answers then state the token's budget, not the anonymous one
that the rest of the job reads from. So a preflight with a token takes one
more read, anonymous, of the run object after its admission passed; that
answer decides nothing, and only its budget headers decide whether the
preflight waits for the reset before the rest of the job. With two complete tree
listings, a run with the token uses `1 + (11 + 2k) + 12 = 24 + 2k` anonymous
reads (26 for one unit, 36 for six). Without the token it uses `34 + 4k`,
or `35 + 4k` with review records. If an admission takes `t` tree reads,
add `t - 2` for the provisioner and, without the token, another `t - 2`
for preflight.

## Dispatch

Use the ordinary exact SHA/corpus/engine/citation inputs, `open_pr=true`, and
`pr_base_branch` equal to the reviewed candidate branch. Set `replace_rulespec_path`
to its canonical new module. The existing source input carries a strict wrapper,
so this adds no workflow-dispatch input beyond GitHub's current 25-input limit:

```json
{
  "schema": "axiom-encode/reviewed-pr-promotion/v1",
  "rulespec_pr": 2044,
  "transaction": {
    "schema": "axiom-encode/atomic-source-transaction/v5",
    "source_bundle": [],
    "canonical_refresh_bundle": [],
    "primary_required_test_cases": [],
    "require_complete_source_unit": true,
    "manifest_only_refresh": false,
    "reviewed_candidate_promotion": true
  }
}
```

The number above is illustrative, not an admission. The candidate primary must
carry its source pin (see "Candidate requirements" above), or the dispatch is
refused before the approval. All remaining generation,
repair, import, legacy and queue inputs must be empty. Production-signing approval
still applies. A moved candidate or main base requires a new dispatch on the new
head; an API error requires investigating the API state, not disabling the checks.

The signed RuleSpec PR still requires green exact-head CI before merge. This
feature does not automatically merge it.

## Several units in one candidate

**Switched on.** `MULTI_UNIT_PROMOTION_ENABLED` in
`src/axiom_encode/reviewed_pr_admission.py` is `True`. While it is not exactly
`True`, everything in this section is refused and every single-unit read,
record and error is the same as before the switch existed. The switch is a
constant on encoder main, read at call time. There is no environment variable,
CLI flag, dispatch input or repository setting, and a change to it needs a
code-owner review while `main` requires one (off since December 2026).

The hosted canary ran on 2026-12-16 and passed, with the limits stated there
(see "The hosted canary"), so the batch form is open for every candidate that
meets the rules below. Nothing dispatches a batch by itself: a run is a batch
only when an enrolled owner's dispatch names `units`. A dispatch without
`units` is a single-unit promotion and reads, records and refuses exactly as
before.

Why: per-unit owner approval is gone (#2301). The limit that remains is
RuleSpec CI: one head takes 3 to 4 hours, and each landing needs the newest
`main`. With one unit per candidate, each unit pays for one CI run and one
merge. With the switch on, one candidate pull request carries several new
units, and they share one signing run, one CI run and one merge.

### Rules

With the switch on, a dispatch that names its units (below) admits a candidate
whose change set is exactly `k` units, `1 <= k <= MAX_PROMOTION_UNITS`:

- Each unit is a complete pair: its new primary and its new companion. A unit
  without its companion, or a companion without its primary, is refused.
- Every path is new on `main` and has status `added`.
- No other file is changed, added, deleted or renamed. The one exception is the
  derived reverse index (`.axiom/index/provisions_to_rules.json`), which is
  permitted as for a single unit. It is one file for the repository, not one
  per unit.
- No primary and no citation is named twice, so no path belongs to two units.
- Every unit is checked as the selector of a single-unit promotion is
  (country, canonical path, primary YAML).
- Every other rule of this lane is unchanged and is checked once for the
  batch: exact head, base `main` at its current head, same repository, the
  live central signing run, the admission basis (enrolled owner dispatch, or
  owner approval), the veto, and the complete tree delta.

A dispatch without a unit list is a single-unit promotion. It refuses a
candidate that holds a second unit, with the error it gave before
(`candidate PR changes files outside its new module scope`), with the switch
on or off.

### How the batch is named

The `source_bundle_json` wrapper takes one more optional key, `units`: the
citation of every unit of the candidate.

```json
{
  "schema": "axiom-encode/reviewed-pr-promotion/v1",
  "rulespec_pr": 2044,
  "units": ["us/statute/7/2015/a", "us/statute/7/2015/b"],
  "transaction": { "...": "as for a single unit" }
}
```

- The `citation` and `replace_rulespec_path` inputs name one of the units. Any
  one; they do not order or select anything. The commit message, the lane
  pull request and the run's artifact name every unit.
- The preflight maps each citation to its canonical path and writes a batch
  selector with the units in path order.
- The admission reads the live change set of the pull request at the exact
  head and requires it to equal the named units. A list that names fewer units
  than the candidate holds is refused (the other files belong to no named
  unit). A list that names more is refused (a named unit is missing). So the
  input cannot select a part of a candidate.
- The list is needed because a citation cannot be computed back from a path.
  The paths are never trusted from the input: they must equal the pull
  request's own.
- `units` with one citation is a batch of one. Its record and its manifest
  equal those of a single-unit promotion of that unit.
- While the switch is off the wrapper does not know the `units` key: it is
  refused with the error an unknown key had before
  (`reviewed PR promotion requires exactly transaction and rulespec_pr`).

### One signing run

`promote-reviewed-candidate` reads the units from the root-provisioned
admission, not from its arguments, and processes them in path order:

1. Every unit: binding, canonical path, no existing manifest, exact bytes at
   `HEAD` against the admission record.
2. No unit may import another unit of the same batch (below).
3. Every unit: complete-source validation of its exact bytes, the same call as
   for a single unit, twice: without the files of the other units, then with
   every unit present (below).
   `--axiom-rules-engine-ref <commit>` names the engine commit that this
   validation must run. It is not required. With the same engine binary it
   changes no verdict on the module
   ([validator checks](validator-checks.md#the-engines-record-of-a-test-case)).
   It must be the engine that the checkout pins for its workflows, if it pins
   one: naming a commit does not approve it
   ([validator checks](validator-checks.md#the-commit-that-the-law-checkout-pins)).
4. The admission is read live again, once.
5. Every unit: the signature.
6. One transaction installs every manifest, then verifies every installed
   manifest.

The result is one signed manifest per unit, at the unit's own canonical
manifest path, in the form of a single-unit promotion: the same schema
(`axiom-encode/applied-rulespec/v5`), tool, fields and signature form. With
the clock held, each manifest is byte-identical to the manifest that a
single-unit promotion of that unit writes on the same checkout. One recorded
value describes the checkout and not the unit:
`validation_execution.policy_pre_apply` (`pre_apply_content_sha256`,
`pre_apply_file_count`) is the content of the candidate head, which holds
every unit of the batch, although each unit is validated without the others
(below). A verifier reads each manifest by itself and does not recompute that
value, so it needs no change. The units of one batch share `run_id` and
`reviewed_rulespec_ref`. The admission record in the runtime attestation is a
separate form (`axiom-encode/live-reviewed-pr-batch-admission/v1`) with one
record per unit; each record equals the record of a single-unit admission.

### All or nothing

- A unit that fails step 1, 2 or 3 stops the run before any signature is
  requested, also for units that already passed.
- A refused live admission (step 4) stops the run before any signature.
- A failed signature (step 5) stops the run before any manifest is written.
  Signatures of earlier units then exist only in the memory of the stopped
  process.
- A manifest that fails verification after the install (step 6) removes every
  manifest of the transaction.
- An error of one unit names it: `unit <citation> (<path>): <reason>`. This
  holds for steps 1, 3 and 5 and for the verification of an installed
  manifest. Three errors are for the whole batch and name no unit: the import
  refusal (it names the two files), a refused live admission, and a failure of
  the one install transaction itself (a write error, or a unit file that
  changed after validation).

A failed batch is repaired in the candidate (fix or remove the unit) and
dispatched again on the new head. There is no partial result to keep.

### Each unit is validated twice

Validation of a unit runs in a temporary copy of the checkout (the apply
overlay). A unit of a batch is validated in two passes, and both must pass.

**Pass 1, isolated.** The primary and the companion of every other unit are
removed from the copy before anything is validated, and so is a directory that
held nothing else. The tree is the tree of a candidate that holds this unit
alone. So nothing the unit needs can come from another, still unsigned, unit:
an import, a companion input or output key, a proof import target, an absolute
reference in a formula, a relation target, or any other route finds no file,
and the unit is refused exactly as its single-unit promotion is refused. This
holds by construction, not by a list of reference kinds.

**Pass 2, batch.** The copy is the whole candidate head: the tree that exists
after the batch lands. Some checks are stricter when a related module exists
(a parent that opens an exception list must import an existing child
exception; same-section term and subsection imports). A unit that is valid
alone but is refused beside another unit of the batch stops the batch here.
The error says `with the other units of the batch present`.

The signed manifest records the isolated pass. The second pass is a check
only.

What the rule guarantees, exactly:

- A batch is signed if and only if every unit passes alone (`main` plus the
  unit) and every unit passes in the final tree (`main` plus all units).
- For two units these four verdicts are the four turns of the two possible
  single-unit landing orders. So a batch of two is signed exactly when the two
  units could land one at a time in either order.
- For more units the trees in between (`main` plus some of the units) are not
  validated. If every check is of one of two kinds, "needs a module to exist"
  or "is stricter when a module exists", a verdict that passes in the smallest
  and in the largest tree passes in every tree in between, and the batch is
  signed exactly when the units could land one at a time in every order. The
  checks found in review are of these two kinds. This is not proven for every
  check of the validator.
- It is stricter than "some landing order exists". A unit that needs another
  unit of the batch can land after it, one at a time; the batch is refused
  (pass 1). Promote such units in separate candidates, in order.

Other properties:

- Only the temporary copy is changed. The checkout is never written by this
  step; the final check that only the manifests changed still holds.
- It fails closed: a file of another unit that is not a regular file of the
  copy, or whose path leaves the copy through a link, stops the validation of
  the unit before any file is removed.
- A unit that an existing module depends on cannot be part of a batch. The
  dependent comparison reads a baseline from the checkout, outside the
  isolation, so such a unit is refused in a batch and must be promoted alone.
  (A new module with a dependent on `main` is not expected: the dependent
  would import a module that does not exist.)
- The cost: a batch of `k` units runs `2k` validations (a batch of one runs
  one).
- The record: `metadata.json` of the run carries `promotion_validation`
  (`axiom-encode/promotion-batch-validation/v1`): the planned passes, and for
  each unit its `hidden_paths`. It is a plan computed from the unit citations
  (citation, primary, companion, hidden paths, planned passes), not evidence
  that the passes ran; the evidence is the run's success and the signed
  manifests. With `rulespec_base` (the candidate head) the tree
  of each isolated pass can be rebuilt. The signed manifests are unchanged.

### Imports between units of one batch

Refused early, with a clearer message than the isolation gives. A unit whose
primary imports another unit of the same batch stops the run before
validation, and the error names both files. Since each unit is validated
alone, this check is no longer the only barrier; it tells the operator what to
do. Promote the imported unit first, then the importer in a later candidate.

The check uses the validator's own import resolver
(`_resolve_rulespec_import_file_static`). It resolves every import of each
primary and refuses when the resolved file is the primary or the companion of
another unit of the batch. So the spelling does not matter: a different case
of the prefix, an empty or unknown prefix, quotes and surrounding slashes are
all followed to the file the validator would read. The import items are read
twice: from the parsed YAML, and as the validator reads the `imports` block
from the text. The check fails closed: a primary that is not a readable YAML
mapping, an import item that is not a string (also a mapping-form item), and
an import that the resolver refuses as unsafe each stop the batch.

### Limits

- `MAX_PROMOTION_UNITS` is 6. GitHub allows 60 anonymous requests an hour
  per address. With complete listings and no job token, two admissions and
  three revalidations cost `2 x (11 + 2k) + 3 x 4 = 34 + 4k <= 60`,
  so `k <= 6` (58 reads). Review records add one more. **Without the job's
  token there is no room for six units once a listing is cut.**
- Each admission allows at most 26 tree reads, including discarded answers.
  With the token in preflight, six units cost 34 other anonymous reads,
  leaving exactly 26 for the provisioner's tree reads. For one changed
  top-level folder present on both sides, a cut base listing costs five
  tree reads if both folder listings fit (one cut listing, two roots and
  two folders). If only the head listing is cut, the cost is six. Each
  additional changed top-level folder present on both sides costs two more
  if its listings fit. Further cuts can exhaust the allowance and stop
  admission.
- The budget is per address and per hour. Hosted runners mostly have different
  addresses, so runs that start together mostly need no gap for it: three
  batches of four that started within four minutes on 2026-12-19 (UTC) were all
  signed, before the preflight read with the job's token. It is not a promise:
  a batch of four on the same day (run 50417523111) failed in the root
  provisioner because the budget of its address was used up. One job can also
  leave from more than one address, so the preflight's wait for the reset
  cannot rule that out. A process after the preflight fails closed (see "The
  hourly anonymous limit" above); dispatch such a run again.
- The selector file is at most 4096 bytes (the root provisioner's bound). A
  batch whose selector is larger is refused.
- Other bounds are far away: 100 changed files in one page of the pull request
  (a batch of 6 has 12 or 13), 1,024 files in one install transaction.

### What one batch costs

| | One unit per candidate, `k` units | One batch of `k` units |
|---|---|---|
| Dispatches | `k` | 1 |
| `production-signing` approvals | `k` | 1 |
| Signing runs | `k` | 1 (validation time grows with `k`) |
| RuleSpec CI runs on a signed head | `k` | 1 |
| Merges, each on the newest `main` | `k` | 1 |

### The hosted canary

The switch went on for these batches, with items 3 to 5 of the list below open.

**Result (evening of 2026-12-16, New York time).** The batches are described
below.

| Batch | Units | Signing run | Outcome |
|---|---|---|---|
| 1 | 2 | 49918224615 | Signed: one manifest per unit (rulespec-us#3811, lane pull request #3822). |
| 1 | 4 | 49929387875 | Signed: one manifest per unit (rulespec-us#3823, lane pull request #3824). |
| 2 | 2 | 49955254584 | Refused by the early import message, which names both files. No signature, no lane pull request. |
| 3 | 2 | 49963792077 | Refused in pass 2 (`with the other units of the batch present`). No signature, no lane pull request. |

A single-unit promotion with the same encoder commit (run 49906569934, about
one hour earlier) was signed as before. Where the result differs from the plan:

- **RuleSpec CI.** A lane pull request gets no RuleSpec CI, because its base is
  the candidate's branch and not `main`. The green CI on the signed units of
  both batches is that of the merge train that landed them (rulespec-us#3836).
  The plan asked for a green lane pull request, which cannot exist; the
  criterion under "Pass" is corrected.
- **Batch 1 ran twice,** with 2 and with 4 units.
- **Batch 3 stopped at its first unit.** So the hosted run shows only that
  unit alone in pass 1. The other unit was validated alone only locally, on
  2026-12-24, with the `validate` command of a later encoder.
- **Batch 3 was refused with another message than planned.** The two units
  define the same three rules, and the planned refusal was the upstream
  placement violation. Pass 2 found it, then an automatic repair replaced the
  duplicates with imports, and the run reported only the numeric-recall
  findings of the changed module (#2656). A second hosted refusal test, run
  50346702747 on 2026-12-18, was refused the same way. Since #2916 a promotion
  stops at its first findings and reports them. No hosted run has shown that
  message yet; a repeat is planned, and the batch form does not wait for it.

By 2026-12-24, 28 batch runs of 2 to 5 units had signed 111 units, and 103 of
them were on RuleSpec `main`. No batch of 6 has been signed.

**Why the switch went on first.** A signing run can only be a run of `main`:

- both jobs of `targeted-signed-reencode.yml` run only when `github.ref` is
  `refs/heads/main`;
- the `production-signing` environment has one deployment branch policy,
  `main` (read from the environment's settings);
- the admission refuses a run whose `head_branch` is not `main`;
- the signer is started with this workflow at `refs/heads/main` as its only
  allowed workflow ref.

So a batch cannot be tried from another branch, and the switch has no other
form than the constant on `main`. The canary was therefore run on `main` with
the switch on. What limits the exposure of a batch, then and now: it needs a
dispatch by an enrolled owner that names `units`, the `production-signing`
approval, and every check of this section; a signed batch is still only a
pull request in the RuleSpec repository, which needs green CI on the signed
head and a merge.

**The three batches.** All units are encoder output, unedited.

1. A batch of two or three units that must be **signed**: one run, one signed
   manifest per unit, one lane pull request that names every unit, green
   RuleSpec CI on the signed head.
2. A batch that must be **refused because a unit names another unit** of the
   batch. With an import, the refusal is the early one and names both files.
   Nothing is signed.
3. A batch that must be **refused in pass 2**: every unit is valid alone, and
   one is refused beside another (for example two sibling modules that export
   the same rule name, or a parent that opens an exception list beside its
   child exception). The error says `with the other units of the batch
   present`. Nothing is signed.

**Pass.** Batch 1 is signed and RuleSpec CI is green on its signed units;
batches 2 and 3 fail in the promotion step with the stated error, request no
signature and open no pull request; and a single-unit promotion dispatched in
the same window behaves as before.

**Stop rule and rollback.** If a batch that must be refused is signed, or batch
1 is refused for a reason that is not in the candidate, or a manifest of a
batch does not verify in RuleSpec CI: dispatch no further batch, close the lane
pull request of that run without merging, and set
`MULTI_UNIT_PROMOTION_ENABLED` back to `False` in a reviewed change (the
constant and its comment, the first two paragraphs of "Several units in one
candidate", the one test that pins the shipped value). A run started while the
switch was on can be re-run by the owner who dispatched it after the switch is
off again (see "Known limit" under "Admission basis"); look at the recent runs
of the workflow after a rollback.

**State of the review's items.** Each item was named as necessary before the
switch goes on; items 3 to 5 were open when it did, and item 5 still is.

1. **No unit passes because of another unit, and no unit is refused beside
   another.** Done: each unit is validated twice ("Each unit is validated
   twice"). The import refusal through the real resolver is the early
   message. Proven on the staging code with the real overlay and a probe
   validator, and with the engine by items 3 and 4.
2. **Workflow packaging.** Done in `targeted-signed-reencode.yml`. For a run
   that names its units, the packaging step expects one changed manifest per
   unit at the unit's canonical position and nothing else: a manifest of an
   unnamed unit, a missing manifest, a deleted manifest, or a manifest whose
   citation is not its unit's fails the run. Every unit gets the tool and
   exact-ref check and the check that its manifest covers exactly its own
   pair. `apply-manifests.json` lists every manifest in path order. The unit
   of the `citation` input keeps `context-manifest.json`; each other unit
   gets `promotion-unit-NN-context-manifest.json`. The one commit, the title
   and body of the lane pull request and `metadata.json` (`promotion_units`)
   name every unit. A run without a unit list packages as before; it still
   ignores a manifest of another citation. Tested by running the workflow's
   embedded code, and by the hosted runs of item 3.
3. **A hosted canary** on real candidates: the first run with the real
   engine. Done on 2026-12-16 (the result above).
4. **The engine reads only the overlay.** Done by a test, not by a hosted
   batch: batch 2 used an import, so it was refused before the engine ran.
   `tests/test_overlay_isolation_real_engine.py` removes an imported module
   from the overlay as the lane does. The validator's own compile step then
   refuses the importer, with a complete checkout above, beside or inside the
   overlay; and so does the engine by itself, with a complete checkout named
   in the environment or as its working directory. The test covers an import.
   For the engine, the other routes ("Each unit is validated twice") rest on
   the same fact: it has no source of modules but its `--rulespec-root`
   arguments. `tests/test_multi_unit_promotion_isolation.py` tests those
   routes on the overlay with a probe validator.
   CI runs the test on the engine commit of `ci.yml`; on 2026-12-24 it was
   also run on the commit that the signing runs use, `89571cc2a938`.
5. **The derived index.** **Open.** Decide whether its content must reflect
   exactly the `k` units. Today nothing in this lane checks the content of
   the index, for a batch as for a single unit.

### What is not built

- Nothing dispatches a batch automatically, nothing merges it, and there is no
  evidence gate for an oracle result in this lane. For the reviewer verdict a
  dispatch can require a published record per unit ("Review record"); that is
  a hash-bound record, not proof that a model reviewed.
- A limit above 6 units (see "Limits").

## Review record

**Switched off unless a dispatch asks for it.** A promotion dispatch whose
wrapper carries `"require_review_record": true` is signed only when the body of
the candidate pull request holds, for every unit, one review record with the
status `passed` that is bound to the exact bytes the run signs. Without the key
no pull request body is read, the supervised command is the command it was,
and the run artifact is unchanged. The switch is in the dispatch input. There is no
repository variable, environment variable or setting for it.

**Every run says which it was.** An auditor does not have to infer "not
enforced" from a missing section:

- the run summary has the line `Review record required: yes` or `Review
  record required: no` (step `Decide the review record switch`, in every run);
- the lane pull request body has the same line; with `yes` it is the first
  line of the `Review record` section, which also gives each record's status,
  the two file hashes and the SHA-256 of the body that was read;
- the dispatch record (`dispatch-record.json`) has `review_record_required`:
  `true`, `false`, or `null` when the source input cannot be read or the key
  has another value than `true` (the run then refuses). The dispatch record
  keeps `source_bundle_json` itself only as present or absent.

The key is in the wrapper and not a workflow input because the workflow has 25
dispatch inputs and GitHub refuses a 26th.

```json
{
  "schema": "axiom-encode/reviewed-pr-promotion/v1",
  "rulespec_pr": 2044,
  "require_review_record": true,
  "transaction": { "...": "as before" }
}
```

The value must be exactly `true`. `false`, a string or a number is refused: a
dispatch that names the key and means "off" is a mistake, not a default.

### What is reviewed, and where

The generalist reviewer runs on the machine that encoded the candidate, on the
local subscription. The hosted signing runner has no reviewer CLI and holds no
model credential; this does not change. `promote-reviewed-candidate
--require-review` (which runs a reviewer inside the promotion) stays off in the
hosted workflow.

The encoder runs one model reviewer on a candidate: the generalist reviewer.
The four named reviewers (RuleSpec, formula, parameter, integration) belong to
`axiom-encode validate`, not to an encode, so a record lists one reviewer. The
`reviewers` field is a list, so a record with more reviewers is a later schema
version, not a different shape.

The encode run and `review-record create` choose the model of this reviewer in
the same way, but each from its own environment, so the two can differ. The
default is the Claude CLI; the Codex CLI is used when Claude is not installed or
when `AXIOM_ENCODE_REVIEWER_CLI=codex` is set. With the Codex CLI,
`AXIOM_ENCODE_REVIEWER_CODEX_MODEL` names the model. The local encode runner
sets both variables for the encode only. So read `reviewers[].backend` and
`reviewers[].model` in the record, and do not take the encode's verdict as the
record's.

### The record

`axiom-encode/candidate-review-record/v1`, one per unit:

| Field | Content |
|---|---|
| `citation`, `rulespec_path` | The unit |
| `reviewed.rulespec_sha256`, `reviewed.companion_sha256` | SHA-256 of the module and of the companion as reviewed |
| `reviewed.commit` | The candidate commit that was reviewed (information; the hashes bind) |
| `encoder.version`, `encoder.commit` | The encoder that ran the review |
| `status` | `passed`, `partial`, `failed`, `unavailable`, `skipped` (the status of the v2 record), or `error` |
| `error` | Why an attempt gave no usable record; a text for the status `error`, else `null` |
| `calls[]` | Every reviewer call that was made, in order: `index`, `total`, `status` (`passed`, `failed`, `error`), `score`, `prompt_sha256` (the digest of the exact prompt, so of everything that call was shown) |
| `raw_output_sha256` | SHA-256 of the raw reviewer output, which `create` writes beside the record |
| `reviewers[]` | `name`, `backend`, `model`, `prompt_sha256`, `status`, `score` |
| `findings[]` | `reviewer`, `severity` (`blocking` or `non_blocking`), `text`, `truncated`, `review_call` (`index` and `total` of the call of a chunked review, else `null`) |
| `findings_sha256` | SHA-256 of the canonical one-line JSON of `findings` |
| `generalist_review` | The complete `axiom-encode/generalist-review/v2` record (#2229): verdict, digests, coverage of every reviewer call |
| `run.id`, `run.attempt` | The local run, and which review of this unit this is |
| `created_at` | UTC time of the review |

The status, the reviewer, the prompt digest and the score are copies of the
embedded v2 record, and a reader refuses a record in which they differ. The v2
record already existed; it holds no reviewer prose by design, because it can
enter a signed manifest. The findings text is new here. This record is never
placed in a signed manifest.

**Severity.** The reviewer returns blocking and non-blocking issues, and the
pipeline hands them on as text only, with two marks that it writes in one
place (`non_blocking_issue_text`, `review_call_issue_text` in
`harness/validator_pipeline.py`): an optional `[review call N of M] ` of a
chunked review, then an optional `[non-blocking] `. The record reads exactly
that grammar. The call becomes `review_call` and is not part of the text.
Every text without the exact non-blocking mark is `blocking`, also a text in
an unknown form: nothing unknown becomes non-blocking.

**Chunked reviews.** A candidate that does not fit one call (module over
6,000, companion over 3,000 or source over 4,000 characters) is reviewed in
several calls. `calls` lists each one. Whether the calls showed every byte is
the statement of the embedded v2 record (`coverage`, `files[].complete`),
which is reused, not repeated: when the calls cannot show every byte of both
files and of the source, no call is made, `calls` is empty and the status is
`unavailable` there and so here, never `passed` (`partial` in older records). A
`passed` record must also list every planned call as made and passed, in
order, with prompt digests that give the prompt digest of the review.

**An attempt always leaves a record.** Once `create` has read the two files
of the unit, it writes the record file whatever happens: `passed`; a review
that did not pass; and `error`, with the reason, when the source could not be
resolved, the reviewer crashed, or the result could not be recorded (for
example a passed review with a finding outside the grammar, which stays
blocking). It writes the raw reviewer output to `<record file>.raw.txt`. The
exit status is 0 only for `passed`. A record that is not `passed` is
evidence and can be rendered and published like any other; the signing run
admits only `passed`.

A finding text is cut at 1,000 characters (`--max-finding-chars`, at most
4,000) and marked `truncated`. A review with more than 64 findings is refused,
not shortened.

### Commands

```bash
# 1. Review the committed candidate unit and write its record (one reviewer call).
uv run axiom-encode review-record create \
  --repo ../rulespec-us --citation <citation> --corpus-path ../axiom-corpus \
  --out records/<unit>.json --run-id local:<encoding_runs id> --attempt 1 \
  --corpus-release-public-key <key> --apply-public-key <key> --eval-public-key <key>

# 2. Render the block for the candidate pull request body (repeat --record-file per unit).
uv run axiom-encode review-record render --record-file records/<unit>.json

# 3. Check a body or record files as the signing run does.
uv run axiom-encode review-record verify \
  --repo ../rulespec-us --citation <citation> --body-file body.md
```

`create` reviews the bytes committed at `HEAD` of the checkout and refuses a
working file that differs from them. It gives the reviewer the source text
that the promotion gives its reviewer (the body of the cited source unit),
through the same reviewer code and prompt as `--require-review`. It writes the
record also when the review does not pass or the attempt fails, and exits 1
then. It signs nothing and changes no file of the checkout. The three public keys are those of a
verification-only local encode; without them the reviewer gets the scrubbed
environment of a protected run, which is not made for a subscription CLI.

**A record from the encode itself.** Step 1 is a second reviewer call for
bytes that a plain `encode` has already reviewed. To keep that first review
instead, give the encode a file name:

```bash
uv run axiom-encode encode <citation> ... --write-candidate-review-record records/<unit>.json
```

The run then writes the same two files as `create` (the record, and
`<file>.raw.txt` with the raw reviewer output), with the same builder, and
prints one line:

```text
candidate_review_record=written status=<status> advisory_findings=<N> file=<file>
candidate_review_record=not_written status=<status> advisory_findings=<N> reason=<reason>
```

**Only `written status=passed` admits a candidate.** Then commit the module
and its companion test unchanged and go on with step 2. Any other written
record is at the same path and admits nothing. It exists so that the verdict
stays known, and no candidate goes into a train with it. The option adds no
model call, changes no prompt, and never changes the result of the encode.

| `status` | Meaning | File |
|---|---|---|
| `passed` | The review passed. | Only for a clean candidate, and only when the check of the signing run admits the record for the exact bytes on disk. |
| `failed`, `partial` | The review did not pass. | `failed` also for a candidate that is not clean. |
| `error` | The review did not pass, and its findings are withheld (a local detail, or more than 64 findings). The field `error` says why, without finding text. | Yes. |
| `unavailable` | The review came to no verdict for the bytes on disk. | No. |
| `unbound` | A review ran, but the module can have no record (for example zero rules). | No. |
| `none` | No reviewer ran on the final candidate. | No. |

The line can also say `not_written` with a status that has a verdict. For
`passed`, the candidate is not clean, or the findings cannot be recorded (a
local detail, or more than 64 findings). For any verdict, the module or its
companion test changed after the review, or the write failed. The field
`reason` says which. Nothing can be handed over then: a runner treats a
`not_written status=failed` as a review that did not pass.

**A second review of the same bytes.** Only the publisher refuses one: a later
record for the same bytes is refused by `scripts/publish_candidate_review.py`,
and only when the first record was given to it. The check of the signing run
reads no ledger, and `create` reads none either. So for a train that an owner
dispatches, the rule for the runner is the only guard: a runner that has a
record that did not pass must not review the same bytes again, and must not
use a later pass for them.

The publisher searches no directory. Hand a record over with `--record <file>`
and the ledger of the review machine: one file for each call, in the order in
which the reviews were made. The review is then in the ledger, also when
nobody is enrolled and nothing is published. The publisher takes at most three
versions of one module (`MAX_REVIEWS_PER_MODULE`), and each record it was
given counts, also one of a failed encode. The recommended rule is therefore:
hand over the record of each candidate that passed validation, whether its
review passed or not. Keep the record of a candidate that is not clean with
its attempt.

Limits and conditions:

- A repair or a retry makes a new review. The record is the last one's, for
  the last bytes. A failed review of bytes that a repair or a retry replaced
  leaves no record; only `run.attempt`, which counts the reviews of that run,
  shows that there was one.
- `reviewed.commit` is null, because the candidate is in no commit yet. The
  two file digests bind the review. `encoder.commit` is the commit at the
  start of the run.
- The reviewer inside `encode` also reads the advisory validator findings of
  the run, except those of a `people_only` check; `create` has none to show.
  `advisory_findings` in the output line counts all that it may read; the prompt shows at most 10 and gives the number of the
  others. The v1 record has no field for them, only the digest of the prompt
  really sent; a v2 schema should add one. The signing run compares neither.
  It takes the record in the pull request body, and refuses the unit when the
  body holds two.
- No finding text with a machine-local path, an e-mail address, or the login
  name in a path or before an `@` is written: a passed review with such a
  finding leaves no record, any other an `error` record. The whole finding is
  searched, also the part that the record cuts off. A login name alone in
  a sentence is not found and is written, because it can be an ordinary word.
  The raw output is not searched: keep it local.
- The file must not exist, its directory must, and it must be outside the
  RuleSpec checkout. This is checked before the first model call. The option
  is refused with `--apply`, with `--skip-reviewers` and for a replacement,
  which still needs `create --replacement-base`.

`render` writes one block per record. The block starts and ends with a marker
line, holds a readable part (status, hashes, reviewer, every finding with its
mark) and ends with one fenced `json` block that carries the record on one
line.

**The JSON is the record; the readable part must equal it.** A reader parses
the JSON, renders it again, and refuses the body unless the block is exactly
that rendering, character for character. So the text a person reads cannot
say something else than the record a program checks. A finding is shown as
one code span: GitHub makes no mention, link, issue reference, markup or HTML
inside it. A backtick in the text is shown as `'` and an HTML comment opener
is respelled in the readable part only; the JSON keeps the exact text. A run
id may hold letters, digits, `.`, `_`, `:` and `-` only (at most 100).

A block is accepted only at the top level of the body: the two marker lines
exactly, with no other character on the line (also no leading space or
no-break space), not inside a code fence, not inside a `<details>` element,
not quoted. Anything else refuses the whole body.

The record travels in the pull request **body**. A comment is not read: every
GitHub account can comment on a public repository, and a second read costs
anonymous API budget. A body holds 65,536 characters; `render` refuses above
60,000 and names `--max-finding-chars`.

### What the signing run does

1. **Before the supervisor is provisioned** (step `Read candidate review
   records`, in the protected `encode` job, so after the environment
   approval): one read of the candidate pull request, with the job's
   read-only workflow token ("Which reads send a credential"). The response
   carries the head commit and the body together; the body is used only when
   the head is the dispatched `rulespec_ref`. The body is read once. Its
   SHA-256 goes into the run summary. The step refuses the run unless every
   unit has an admitting record for the files committed at the checked-out
   head.
2. **In the supervised command** (`promote-reviewed-candidate
   --require-review-record <file>`): the command reads the document that step
   1 wrote, never GitHub. It recomputes the SHA-256 of the module and of the
   companion from the bytes it read at the reviewed `HEAD`, which are the
   bytes its manifest signs, and checks the records before validation and
   again immediately before the first signature.
3. **After signing**: the lane pull request body gets a `Review record`
   section (candidate pull request, head, body SHA-256, signing run and
   attempt, each record in full; status and hashes only when the records do
   not fit). The text is written by the token-free step that prepares the
   lane branch; the step that holds the repository token reads it as a file
   and runs no command on it. The run artifact gets `candidate-review-records.json` (what was
   read), `candidate-review-records.md` and `candidate-pull-request-body.md`.

A unit is admitted when exactly one record names it and that record:

- is well formed, with an embedded v2 record that is valid for the two files;
- has the unit's citation and module path;
- has the status `passed`;
- has `reviewed.rulespec_sha256` and `reviewed.companion_sha256` equal to the
  bytes to be signed;
- has findings that equal `findings_sha256`;
- names an encoder version that is not newer than the signing encoder.

What is recorded and **not** checked, stated plainly:

- `reviewed.commit`. It is not compared with the candidate head. A candidate
  must sit on the newest `main`, so its head changes with every update of the
  branch while the two files stay the same; a check of the commit would force
  a new review for each update. The two file hashes bind the review.
- The source digest. The embedded v2 record names the digest of the source
  text that the reviewer was shown (`reviewed.source_sha256`). It is not
  compared with the `source_sha256` pin of the module: the two are digests of
  different forms of the text (the reviewer's excerpt, the resolver's stored
  body). The promotion checks the pin against the corpus as before.
- The prompt digest and the reviewer model. Recorded only; no list of allowed
  prompts or models exists.
- A lowest encoder version. This lane has no rule for the encoder version of
  a candidate and the repository configures no floor, so none is applied to
  the record. The one rule is "not newer than the signing encoder".

Refused, each with its reason: no record, two records for one unit (also equal
ones), a status that is not `passed`, a changed module, a changed companion,
another citation, another path, JSON that cannot be read, a damaged or nested
block, a marker of another version, a block that is not at the top level, a
readable part that differs from the JSON, an edited finding, a body read at
another head, a response that is not the pull request, a failed read. In a
batch, one unit without an admitting record refuses every unit; nothing is
signed.

The switch is parsed once, by the step `Decide the review record switch`. The
reader step runs when that value is `true`, and the step that builds the
supervised command compares the value with its own parse of the wrapper. When
they differ the step stops at that comparison, before any command is queued. So spacing or an escape in the key cannot turn the check
on in one place and off in the other.

The read costs one API request for the run, not one for each unit; with the
job's token it is not an anonymous request.
These counts assume two complete tree listings per admission. For extra
tree reads see "Which reads send a credential".
With the key, and without the job's token in the preflight and this read, a
run of `k` units reads `35 + 4k` times anonymously: 39 for one unit, 59 for
six, against GitHub's limit of 60 an hour for one address. With the token it
reads `24 + 2k` times anonymously, whether or not the key is set. Seven units
are refused by `MAX_PROMOTION_UNITS` before anything is read. A batch of six
leaves one request without the token: the preflight of a second dispatch or a re-run from the
same address in the same hour waits once for the stated reset of the limit
and reads again; when a later read of that run is refused it fails closed,
and the refusal names the limit and the count of a run without a wait.
Nothing is cached across runs.

### What the gate guarantees, and what it does not

It guarantees:

1. No unit is signed by such a run without a published review record, bound
   by hash to the exact module and companion that are signed.
2. The findings of that record are public before and after the landing: in
   the candidate pull request, in the lane pull request and in the run
   artifact, and the readable text equals the record. They are the findings
   that the record's author published. Whoever can edit the body can replace
   the record, with its digest, by another well-formed one (see below).
3. A file that changed after its review is refused.
4. A second review is visible: the record carries its attempt number, and the
   run records its own run attempt and the SHA-256 of the body it read.

It does **not** guarantee:

1. **That a model produced the record.** The record is not signed. The pull
   request author and every account with write access can write or edit a
   body, and an enrolled owner, who starts the signing run, can write a record
   by hand. The same holds for an agent session that has an owner's token.
2. **That the review is right.** A reviewer passes wrong rules and refuses
   right ones. `passed` is one model's verdict on one reading.
3. **That the first review passed.** A refused review can be run again until
   one passes. The attempt number is written by the machine that reviews; it
   makes an honest rerun visible and does not stop a dishonest one.
4. **That later dispatches use the switch.** The key is per dispatch. A
   dispatch without it signs as before.
5. **Anything at landing.** The signed manifest does not carry the record.
   RuleSpec CI does not check it.

### Not built

- **Phase 2, the record under the signature (#2319).** The promotion manifest
  carries the embedded v2 record in the existing `generalist_review` field,
  and a new `candidate_review_record_sha256` field that binds the published
  findings, only for a target whose protected base sets `encoder_verifier =
  "main"` with no hold: the rule that `encode --apply` uses today. The
  manifest reader refuses a promotion manifest without a `passed` record
  whose file digests equal `applied_files`, behind a `[workflow_toolchain]`
  setting of the target. A pinned (older) verifier never sees the field,
  because it is not written for a pinned target. The signature then states
  that the signing run verified a passed review record for exactly these
  bytes. It still does not state that a model produced the record.
- **Phase 3, a record signed where the review ran.** The local trusted
  supervisor signs the record with a key that the unprivileged user and the
  encoder child cannot read, and the signing run verifies it against an
  enrolled public key. That is evidence that a provisioned supervisor ran the
  reviewer. A model credential in CI would give the same and was declined.
- **The operations page.** `encodings.encoding_runs.outcome` (JSONB) is the
  field for the record, under the key `candidate_review_record`; the page can
  then show status, score and findings for each unit. Nothing writes it yet.
- A counter of reviews per unit that the reviewing machine cannot reset.

## Reviewed replacement (inactive)

A reviewed replacement puts new bytes at the path of a landed module (see
`docs/local-reviewed-replacements.md` for the writer and its receipt, and
`docs/reviewed-replacement-review-record.md` for the review binding). This
section is the hosted wiring of that writer. It is off, because the admission
constant is `False`: every entry point refuses unless both lane constants,
`reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED` and
`reviewed_replacement_receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED`, are
exactly `True`. No input, variable or setting turns them.

**Dispatch.** The promotion wrapper takes one more optional key,
`replacement`, read only while both constants are on. With either off the
wrapper's parser refuses the key with the same error as any unknown key. Its
value is the dispatch request: the generator evidence and the
behaviour-change record that the writer signs into the receipt, and the
review binding. Before the dispatch, the local step
`review-record create --replacement-base <base> --replacement-admission-file F`
(F holds exactly `generator` and `behavior_change_record`) runs the review in
replacement mode on the subscription. It writes the pull request body record
and `<record>.replacement-binding.json`, whose content is `review_binding`.
The whole-tree validation of the writer takes hours, so try the candidate first:
the workflow `whole-tree-validation-timing.yml` runs it on the same runner class
without a signature, a secret or an approval (inputs `rulespec_ref`,
`candidate_ref`, `module_path`, `citation`). Its report lists what the
behaviour-change record must declare (`record_must_declare`) and, apart from it,
the rules that the candidate adds (`added_rules`). Read both. A pass there is no
admission: the signing run validates again
(`docs/reviewed-replacement-cross-jurisdiction.md`, "Validation time").

```json
{
  "schema": "axiom-encode/reviewed-pr-promotion/v1",
  "rulespec_pr": 2044,
  "require_review_record": true,
  "replacement": {
    "generator": {"identity": "codex:gpt-5", "evidence_sha256": "<64 hex>"},
    "behavior_change_record": null,
    "review_binding": {"schema": "axiom-encode/replacement-review-binding/v1", "...": "..."}
  },
  "transaction": {"...": "as above"}
}
```

A replacement names one unit (no `units`) and always requires
`require_review_record: true`. The generator identity has the form the receipt
admits and is never the central validator. The parser checks only the form
of `review_binding` (an object with the binding schema). The writer verifies
it (see "Writer" below and `docs/reviewed-replacement-review-record.md`).

**Generator evidence.** `generator.identity` and `generator.evidence_sha256`
are a dispatcher claim. No step of the lane can check them against an encoder
run: a replacement candidate is a pull request, and nothing on the hosted
runner names the run, trace or prompt that made its bytes. The new-module lane
has no such field to bind either (its manifest names the fixed reviewed
candidate runner, not a generator). The lane checks the form, binds the claim
into the review binding (`generator_sha256`) and signs it into the receipt, so
a later change of the claim is visible; it does not make the claim true. The
parser (`reviewed_replacement_run.generator_problems`), the local review step,
the trusted attestation reader
(`runtime_attestation.reviewed_replacement_admission_problems`) and the
receipt refuse a digest that stands for no evidence: 64 zeros and the
SHA-256 of empty input. Binding the digest to verifiable evidence (for example
the digest of a published encoder trace, read back by the preflight) is an open
owner decision.

**Preflight.** `prepare_reviewed_pr_promotion.py prepare` binds the candidate
to the live signing run (`reviewed_replacement_run.verify_replacement_run`):
the run, its enrolled dispatcher (or an exact-head owner approval, as the
admission basis in force requires), the reviews, the candidate admission
of `reviewed_replacement_admission.verify_replacement_candidate` and the
trusted review status of the exact head (see "Trusted review status" below),
with the reviews read again at the end. It writes the run-scoped selector file
`reviewed-replacement-selector.json` and the step output `replacement=true`.

**Provisioner.** The provision step passes
`--reviewed-replacement-selector` instead of `--reviewed-pr-selector`, and
only with the program engine. The root provisioner runs the exported
encoder's own run binding in a separate `-I -B` interpreter. In that
interpreter `axiom_encode` is an empty package whose path is the exported
tree: the package `__init__` is not run, and a module loaded from outside the
tree refuses. The binding takes the live reads again, and the provisioner
writes two keys into the runtime attestation:

- `reviewed_replacement_admission`: exactly the six members the writer
  reads, `workflow_commit`, `selector` (with `actor` and `run_id`), `record`,
  `generator`, `behavior_change_record` and `replacement_review_binding`.
  The hosted lane always requires a review record, so it always writes the
  binding; the writer and the protected reader require all six;
- `reviewed_replacement_run`: the whole run admission, for the publication
  recheck.

The step then reads the members with the protected runtime's reader
(`runtime_attestation.load_reviewed_replacement_admission`). It refuses
members for another run, country, pull request, head, path or citation, and a
generator, behaviour-change record or review binding that differs from the
dispatch wrapper
(the selector file crossed the runner's temporary directory). It also
requires the composer.

**Writer.** The encode step adds `--replace` to `promote-reviewed-candidate`
only when the wrapper's parser and the preflight output agree, with
`--require-review-record`, and only with the composer. The writer re-runs the
candidate admission (live for the pull request and the two refs, see "Read
budget"), runs the replacement check and whole-tree validation, re-runs the
candidate admission again, and signs the receipt.

The writer in `cli.py` (#2700 and its follow-ups) requires
`--require-review-record` and refuses `--require-review`: the review is made
in the local step, never in the writer. The writer needs a passed pull
request body record for the exact new bytes at the reviewed head. The binding
must verify against the base bytes, its own replacement-check report, the
attested generator and behaviour-change record, and the record's review.
Missing, stale or other-bytes input refuses before signing. The manifest
signs the binding as `replacement_review`.

**Run authorization recheck.** Before it signs, the replacement writer
rechecks the run authorization live (`revalidate_replacement_run` on the
attested `reviewed_replacement_run`): the run is still in progress at the same
commit, the dispatcher (or the exact-head approvals) is unchanged, main is
still the base, and no changes-requested review is new. A withdrawn approval
refuses before any signature, as in the new-module writer.

**Provenance guard.** The step "Verify generated provenance" runs
`guard-generated` on the signed checkout. For a replacement its `--base-ref`
is the reviewed base commit, read from the attested admission record
(`record.base_commit`), because the receipt check compares the recorded
predecessor digests with the bytes at that base; at the candidate head those
bytes are already replaced. The step stops when the record is for another
candidate or its base is not an ancestor of the candidate head. Every other
run keeps the dispatched RuleSpec ref.

**Trusted review status.** Nothing in this lane is signed by a reviewer:
the review record sits in the pull request body and the binding in the
dispatch, which anyone with write access and the dispatch right can write.
The option B status closes that hole, and the replacement run requires it in
code:

- the run binding (preflight and root provisioner) reads the status list of
  the exact head (LIST endpoint, every page) and refuses unless it was read
  to its end and holds exactly one `axiom/candidate-review` status by an
  enrolled publisher (`auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS`, empty
  as shipped), with state `success` and a description
  `replacement-sha256:<64 hex>`. A status by another account has no weight;
  a second trusted status of any state refuses. The provisioner attests the
  status as `review_status` of the run admission;
- `revalidate_replacement_run` (the writer right before it signs, and the
  publication recheck) reads the list again and refuses unless it holds
  exactly that one trusted status;
- the writer refuses unless the description is `replacement-sha256:` and
  `candidate_review_status.replacement_review_digest` of the pull request
  body record it admitted and the attested binding. No other review form
  exists for a replacement: the writer refuses `--require-review` (a review
  made in the writer, whose digest no status names) and an admission without
  the binding.
- A status list longer than `MAX_STATUS_PAGES` pages reads as incomplete and
  refuses: anyone with write access can block a head that way, but not admit
  it.

The publisher names that digest with
`scripts/publish_candidate_review.py --replacement-binding`. Until a
publisher is enrolled, every replacement run refuses.

**Publication recheck.** `verify-publication` revalidates the run admission
(`revalidate_replacement_run`) in an isolated child of the protected
runtime's interpreter, which reads the attestation itself and gets no read
token: the run is still in progress at the same commit with the same
dispatcher, the head and base are unchanged, main is the base, the
reviews give the same decision, and the head has the same one trusted review
status. An attestation with both a
new-module and a replacement admission is refused.

**Read budget.** After the preflight, one replacement job takes 39 reads
(`reads_after_preflight`): the root provisioner's admission (4 + 15, and one
of the status list), the writer's two candidate re-verifications (2 x 4), its
run revalidation (4 + 1), the publication recheck (4 + 1) and the review
record read (1). The review record read sends the job's token, so 38 use the
anonymous budget of the runner address (60 an hour). The count assumes one
page each of changed files, of reviews and of the status list, and no pin
cascade.

The writer's re-verifications read from GitHub only what can change while
the run is open: the pull request (first and last), the main ref and the
candidate branch ref
(`reviewed_replacement_admission.reverify_replacement_candidate`). As in the
new-module lane, the byte-bound immutable content is not downloaded again:
the comparison of the two commits, the pull request's file list at that
exact head and base, the two trees and the blobs come from the writer's own
checkout of the exact head (`local_immutable_reader`), for the attested base
and head only; any other object refuses. The verifier runs whole on them,
with every check, and the record it rebuilds must equal the attested record.
The root provisioner still reads every object from GitHub.

**Not built.** No model reviewer runs in the hosted job; the passed review
record and its binding stand in its place (see "Trusted review status"
above). An oracle comparison of old, new and reference values is not part of
this lane.

**Pin cascade publication (inactive).** A receipt, with `pin_cascade` or
without, is published by one check,
`reviewed_replacement_pin_cascade.verify_publication`, which reads the checkout
through `prepare_signed_backfill.verify_cascade_publication`. The checkpoint
calls it before it stages the signed changes, and the packaging step calls it
again on the committed result of a cascade. It refuses unless all four switches
of the cascade are on, also for a signed receipt. The receipt alone says what
may change:

| Side | Path | Change |
| --- | --- | --- |
| signing run, on the candidate | canonical owner of the primary and of each pinner | added, or modified when the receipt supersedes it |
| signing run, on the candidate | every other owner that the receipt supersedes | deleted |
| candidate, on the receipt's base | the primary and each pinner module | modified |
| candidate, on the receipt's base | the companion of the primary | modified, added when the base has none, or unchanged |

Any other added, changed or deleted path refuses, and so does a named path
that is missing or changed in another way, a mode change or a symlink. Each
module must have a canonical RuleSpec path. Each pinner must replay from its
base bytes through its recorded hash rewrites, and its owner manifest must
state the census and the rewrites of the receipt. Each rewrite must move a pin
of the primary or of another listed pinner from the hash of that file's old
bytes to the hash of its new bytes; every reader of a receipt, the guard
included, checks this. A pin that was already stale on the base is recorded
and stays as it is. The derived index
`.axiom/index/provisions_to_rules.json` is not in the receipt by path, so a
cascade candidate that changes it refuses at admission, and here too. The
check verifies no signature; the guard does, before staging and again before packaging. The packaged evidence of a cascade
lists each pin refresh and each deleted owner, and the manifest inventory has
one item per pin refresh, without the citation of the unit.

A replacement without a cascade takes the same check at the checkpoint, with no
pinner: the run writes the canonical owner and deletes exactly the other owners
that the receipt supersedes, also those in an older layout
(`<jurisdiction>/.axiom/encoding-manifests/` or the historical root). Its
candidate may also add or modify the derived index, as its admission permits;
the receipt binds the bytes of the index in the read set of the candidate. The
packaging step compares the receipt with the written and deleted owners itself.
Two receipts, a deleted owner that the receipt does not name, a named owner
that is still there, and a receipt next to an ordinary promotion refuse. An
ordinary promotion still deletes no owner.

**Installer.** The provisioner takes the new flag
`--reviewed-replacement-selector` and can write the two new attestation keys.
A runtime that will run a replacement needs a reinstall with this
provisioner. While the lane is off nothing changes for an installed runtime.

## Rollout

Merge this one reusable encoder implementation only after independent review,
required signing-code-owner approval and green CI. Existing pending candidate
admission PRs can continue to merge and sign through the static lane meanwhile;
Arizona encoding must not wait for this rollout. A production canary on an
approved exact-head candidate is required before calling the new lane operational.
