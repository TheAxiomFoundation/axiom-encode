# Central encode queue

One shared list of what to encode next, for every machine and every person.

- It holds the priority list of (program, jurisdiction) packages and the units
  of each package.
- A worker reserves units with an atomic claim. A claim is a lease that
  expires, so the work of a stopped machine returns to the queue.
- It shows what is reserved or encoding now, by which machine and person.
- People add packages and change their order.

**Status: first milestone.** Nothing calls the queue yet. No runner, workflow,
admission or signing path reads it, and it changes no validation. The module
is `axiom_encode.encode_queue`; the command is `axiom-encode queue` (also
`python -m axiom_encode.encode_queue`).

## State of a unit

```
ready -> reserved -> encoding -> candidate -> signing -> in_train -> landed
              |          |           |           |           |
              +----------+-----------+-----------+-----------+--> refused (category)
              |          |           |           |           +--> blocked (what unblocks it)
              +----------+--> ready (release, or the lease expired)
```

| State | Meaning | Who sets it |
| --- | --- | --- |
| `ready` | Can be claimed | Derived: no ledger entry, or an expired lease |
| `reserved` | A worker holds a lease and has not started | `claim` |
| `encoding` | The worker runs the encode | `heartbeat --encoding` |
| `candidate` | A clean candidate exists (a RuleSpec pull request) | `report`, or the build when it finds an open pull request for the target file |
| `signing` | A signing run is dispatched | `report` (landing tool) |
| `in_train` | The signed unit is in a landing pull request | `report` (landing tool) |
| `landed` | The module is on RuleSpec main | `report`; the next build removes the unit |
| `refused` | The encoder or the reviewer refused the unit; needs a category | `report` |
| `blocked` | Cannot proceed; says what unblocks it | `report`, a package status, or the build |

Rules:

- `reserved` and `encoding` hold a lease (default 30 minutes, 1 minute to
  6 hours). The owner extends it with `heartbeat`.
- **The lease clock is the store's, not the worker's.** With the GitHub
  backend it is the `Date` header of GitHub's answer. A worker with a wrong
  clock cannot take a live lease or lose its own. A lease is taken from its
  owner only 120 seconds after it expired.
- A lease is used with its id **and** its owner (machine and person). The
  ledger is public, so the id alone proves nothing.
- After the lease expired and another worker claimed the unit, the first
  worker's `heartbeat` and `report` are refused with "Stop this unit". If
  nobody claimed the unit again, a late `report` is still accepted, so a slow
  encode keeps its result. A build in between does not change that: it keeps
  the expired lease of a unit that is still a member. It removes the expired
  lease of a unit that left the package; that late `report` is refused.
- **A unit has at most one live lease in the whole queue.** A live lease in
  the ledger of any package (also a paused one) blocks the claim of that unit
  in every package. See "Membership is derived" for a unit that moves to
  another package. For this, a claim, a report by a person, and a
  heartbeat, report or release on an expired lease read the ledger of every
  package; one damaged ledger refuses them all. An answer that names a
  damaged document is not a lost lease: the worker keeps its work and sends
  again after the repair.
- `heartbeat` answers per lease. A lost lease does not stop the extension of
  the valid ones.
- A unit is never ready for an encoder version that it was refused under.
  The versions are remembered through later claims, releases and expiries.
  After 3 refusals the unit is `blocked` until a person sets it `ready`.
- A refusal with no recorded encoder version holds for every version. That is
  the case when a person refuses a candidate that the build derived from an
  open pull request. The unit stays `refused` until a person sets it `ready`.
- Units of a package that is `paused` or `blocked` are never claimed.
- The states after the encode hold no lease. The landing tool reports them.

### Requests can be sent again

A worker that got no answer (a timeout) sends the same request again:

- `claim --request-id ID`: the same id returns the same units while their
  leases are held. It never reserves a second set. The units are found in
  every package, also when their package is paused by then.
- A claim with no request id gets one that is made once, before the first
  attempt, and is printed as `request_id` in the answer. When the claim
  gets no answer from GitHub, the refusal on stderr names the id. The
  retries inside one call use that one id, so a write that lands late is
  found. A caller
  that can send a claim again (every runner) must pass its own id, or send
  the printed one.
- `report` and `release`: the same call after it was applied gets the same
  answer (`"repeated": true`). A different outcome for a closed lease is
  refused. Only the owner of the closed lease gets that answer.

## Where the state lives

| Document | Content | Written by |
| --- | --- | --- |
| `packages.json` | The priority list: id, program, jurisdiction, rank, status, what unblocks it, who added it; the `holds: required` marker | `add`, `move`, `package`; `holds publish` (the marker) |
| `units/<package>.json` | The derived units of one package, with build inputs (corpus ref, RuleSpec ref, bundle date) and document counts | `build` only |
| `ledger/<package>.json` | One entry per unit of the package that is not simply `ready`: lease, owner, outcome, attempts, refused versions | `claim`, `heartbeat`, `release`, `report`, `build` |
| `lists/holds.json` | The hold list: units that must not be claimed, encoded or published now (see "Holds") | `holds publish` only |

A backend stores the documents with one revision for all of them. Every
write is a compare-and-swap on that revision: read, decide, commit only if
the revision did not move, else read again. Two workers that race for one
unit therefore cannot both win.

### No stored value is trusted

Anyone with write access can edit the queue branch. So every document is
checked when it is read:

- Each document has a strict schema. An unknown field, a missing field or a
  wrong type refuses the operation with a one-line message.
- A citation must match the citation grammar: `<jurisdiction>/<kind>/...`,
  at least three segments, only the characters that corpus citation paths
  use (letters, digits, space, `. _ : ( ) -` and the en dash), no empty or
  dot-only segment, at most 300 characters.
- **The RuleSpec target path is never stored.** `claim` computes it from the
  citation each time (`citation_rulespec_path`). A `target_path` field in a
  queue document is an unknown field.
- A lease must be consistent: it ends at most one lease length after its last
  heartbeat, its heartbeat is not in the future, and its length is 1 minute
  to 6 hours. A far-future lease is invalid.
- Free text (`note`, `unblock`) is at most 500 characters with no control
  character.

A document that fails a check stops the queue for everyone until a person
repairs it. That is deliberate: the queue never guesses.

### Backends

- `--store-dir DIR` (or `AXIOM_ENCODE_QUEUE_DIR`): a local directory with a
  lock file. For tests and for one machine.
- `--repo OWNER/NAME` (or `AXIOM_ENCODE_QUEUE_REPO`), `--branch`
  (default `encoding-queue-state`), `--prefix` (default `central-queue`),
  `--cache-dir` (or `AXIOM_ENCODE_QUEUE_CACHE_DIR`): a branch of a GitHub
  repository. All calls go through `gh api`, so a worker needs only its `gh`
  login with write access to the repository. No new secret is stored on a
  machine.

How the GitHub backend writes and fails:

| Case | Behaviour |
| --- | --- |
| Write | One GraphQL `createCommitOnBranch` request with `expectedHeadOid`. GitHub applies it only when the branch still points at the commit that was read |
| The branch moved (stale head) | Read again, decide again, write again |
| Any other refusal (a branch rule, no permission) | An error at once. It is not retried |
| Rate limit (403 or 429 with the server's hints, or `RATE_LIMITED`) | Wait `Retry-After` (or until the reset time, at most 300 s), then send the same request; at most 4 waits |
| No answer (timeout, lost connection, 5xx) | Read the branch and look for the request id of this write (`Queue-Request:` in the commit message). Found: done. Not found: decide again; request ids make the repeat safe |
| The branch does not exist | An error. The queue never creates its branch, and a missing branch is never an empty queue |
| Read | Branch head, tree, and only the blobs that are not in the cache. Blobs are cached by SHA and checked against it |

Why a GitHub branch and not a database table: a database claim needs a
credential on every worker (a service key on each laptop, or a new public
endpoint that decides who may claim). Every worker already has `gh`. The ops
page already reads this branch. The history of the branch is the audit log.

The queue documents are public when the repository is public. Use a machine
label, not a host name, for `--machine`.

## Write volume

GitHub's secondary limit allows roughly 166 content-creating requests per
hour per login. So a machine must not write once per unit. The rule:

- **One batch per machine per interval.** `axiom-encode queue apply --ops`
  (and `EncodeQueue.apply`) runs a list of claim, heartbeat, report and
  release operations in **one commit**. The runner of a machine collects the
  operations of all its workers and sends one batch every 180 seconds, with
  a random offset per machine.
- **Claim in batches.** One claim takes up to 40 units; a machine refills all
  its free workers in one operation.
- **Heartbeats ride along.** A lease with more than half its time left is not
  rewritten, so a batch with nothing new writes nothing.
- **One ledger shard per package.** A commit carries only the shard it
  changed.

Numbers for 5 machines with 8 workers each, one batch per 180 seconds
(simulation in `tests/test_encode_queue.py`, 20 intervals, 400 units):

| | Writes per hour | Write requests per commit | API calls per commit |
| --- | --- | --- | --- |
| Machines write at different seconds (the normal case) | 100 commits, 100 requests | 1.0 | 4.2 |
| All five write in the same second, every time (worst case) | 100 commits, about 300 requests | 3.0 | 12.3 |
| Same load with one write per unit operation (not supported) | about 1,200 | — | — |

The count depends on machines and the interval, not on workers or units: 20
commits per machine per hour. With a random offset the expected stale rate is
about 4 percent, so about 104 requests per hour for 5 machines. If all five
machines use one login that is under the limit of 166; an interval of 300
seconds gives 60 per hour. Machines with different logins each have their
own limit.

### History growth

At 100 commits per hour around the clock the branch gets at most 72,000
commits a month, each with one changed shard (tens of kilobytes, compressed
by git). A squash would be a force-update, which the compare-and-swap forbids.
The bound is a **new branch per generation**:

1. A person (later: a scheduled job) creates the next branch, for example
   `encoding-queue-state-2026-12`, with one commit that holds the current
   documents.
2. The same step writes `"moved_to": "<new branch>"` into `packages.json` of
   the old branch, as a normal compare-and-swap write.
3. From that commit on, every operation on the old branch is refused with
   "this queue is closed; it moved to branch ...". A worker with an old
   configuration can never write to the old generation.
4. The old branch is deleted after a retention time. Its history goes with it.

This milestone implements step 3 (the refusal). The rollover command is part
of the scheduled-build milestone.

## Membership is derived

`axiom-encode queue build --corpus <checkout> --rulespec <checkout>
[--open-prs prs.json]` computes the units of every package:

1. The in-scope documents of the jurisdiction in the program bundle
   (`manifests/program-bundles/<program>.yaml` in the corpus checkout).
2. The rows of the pinned corpus under those documents, 150 to 3000
   characters, the largest unit when a parent and a child both qualify,
   without index and example headings, with a valid citation.
3. Minus units on RuleSpec main: the target file exists, or a module cites
   the unit, a parent of it or a part of it. A unit under two overlapping
   documents is counted once.
4. A unit whose target file is in an open pull request keeps `open_pr` and
   shows as `candidate`. `prs.json` is the output of
   `gh pr list --state open --limit 1000 --json number,files` on the RuleSpec
   repository. **Always pass `--limit`.** Without it `gh` lists 30 pull
   requests, and a unit with an open candidate outside the list shows as
   `ready`. The build cannot see that a list was cut. It prints a warning
   (stderr, and `warnings` in the answer) when the list has exactly 30
   entries and when there is no `--open-prs`; `status` shows a line for each
   package that was built with no list. If the repository has more open pull
   requests than the limit, raise the limit.

Units are ranked: money or percent amounts first, then computation parts
(income, deductions, benefit amount, assets), then 300 to 2500 characters.

- A unit belongs to one package: the highest-ranked package that lists it.
- **A unit that moves to a higher-ranked package keeps its one lease.** When
  the unit is under a live lease, the lease stays in the ledger of the old
  package, marked `superseded`. The unit is not claimable in the new package
  until that lease is released, reported or expired. `status` shows the unit
  in the new package with the state and the owner of the lease
  (`lease_package` names the ledger), and once in `active`. The owner sees
  `"superseded": true`, stops and releases; its result is not recorded.
- A superseded lease is never extended by `heartbeat`. It ends at the time
  it has, also when its owner does not stop. After it expired and the unit
  was claimed in another package, the old owner's `heartbeat` and `report`
  are refused with "Stop this unit". The worker must treat that answer as
  final and discard the unit. The queue does not delete the old entry at
  that moment; if a later build moves the unit back and the other lease
  ends, the old lease id would be accepted again.
- **A build never goes back in RuleSpec history.** `--rulespec` must be a git
  checkout. The build records its commit (`inputs.rulespec_ref`);
  `--rulespec-ref`, if given, must name that same commit. When the previous
  build of a package recorded a commit, the new commit must be the same or a
  descendant. A checkout that is behind, on another line of history, or
  that cannot be compared (a shallow clone, a commit that is not in the
  checkout) is refused, because a stale checkout would put landed units back
  as `ready`. There is no override. The checkout must be the root of the
  repository with no changed and no untracked file, because the build reads
  the working tree. A sparse checkout, and a file marked skip-worktree or
  assume-unchanged, is not detected: do not use them.
- **Build only from RuleSpec main.** A build from a commit that never reaches
  main (a local or unmerged commit) is accepted when it descends from the
  previous commit, and every later build from main is then refused. The only
  recovery is an edit by hand of `inputs.rulespec_ref` in
  `units/<package>.json` on the queue branch, by a person who checked the
  membership.
- A package with no in-scope document in the pinned corpus is blocked, and
  the build writes what unblocks it.
- A unit that landed on main is not a member of the next build, and its
  ledger entry is removed.
- **A unit under a live lease is never removed.** Its lease is marked
  `superseded`. The owner sees `"superseded": true` in the answer to its next
  heartbeat, stops the unit and releases it. A report on a superseded lease
  is answered with state `superseded` and is not recorded.

The build makes no network call and no model call.

## Commands

```
axiom-encode queue [--store-dir DIR | --repo OWNER/NAME] <command>

add      --program snap --jurisdiction us-nc [--before PACKAGE] --person P
move     PACKAGE [--before PACKAGE] --person P
package  PACKAGE --status active|paused|blocked [--unblock TEXT] --person P
policy   PACKAGE [--assigned-to P | --unassign] [--one-attempt | --retries] --person P
assigned-citations [--format lines|json]
seed     --package ID --worklist FILE --rulespec DIR [--open-prs FILE] --person P
build    --corpus DIR --rulespec DIR [--open-prs FILE] [--package ID ...] --person P
status   [--json] [--encoder-version V]
holds publish [--queue-file [LABEL=]FILE ...] [--signing-file [LABEL=]FILE ...]
         [--drop-source LABEL ...] [--allow-shrink] [--repair] [--clear] --person P
holds show [--json]
claim    --machine M --person P [--count N] [--package ID] [--lease-seconds S]
         [--request-id ID]
heartbeat --machine M --person P --lease CITATION=LEASE_ID [--lease ...] [--encoding]
release  CITATION --lease-id ID --machine M --person P
report   CITATION --state candidate|refused|blocked|signing|in_train|landed|ready
         [--lease-id ID --machine M] --person P [--category C] [--unblock TEXT]
         [--candidate-pr N] [--signing-run N] [--train-pr N] [--note TEXT]
apply    --ops FILE|-      (a JSON list of claim, heartbeat, report, release)
```

`--machine` and `--person` default to `AXIOM_ENCODE_QUEUE_MACHINE` and
`AXIOM_ENCODE_QUEUE_PERSON`.

Machine commands print JSON. Exit code 0: done. Exit code 1: refused, the
queue is unchanged and the reason is one line on stderr (never a traceback).
`claim` with nothing to do prints `{"claimed": []}` and exits 0. `apply`
prints one result per operation (`"ok": true|false`); a refused operation
does not stop the others.

An operation of `apply` is the command with its options as fields:

```json
[
  {"op": "report", "citation": "...", "state": "candidate", "lease_id": "...",
   "candidate_pr": 2392, "machine": "m1", "person": "octocat"},
  {"op": "heartbeat", "leases": {"<citation>": "<lease id>"}, "encoding": true,
   "machine": "m1", "person": "octocat"},
  {"op": "claim", "count": 4, "encoder_version": "0.2.2399",
   "request_id": "m1-000042", "machine": "m1", "person": "octocat"}
]
```

## Pools, one attempt, seeded worklists

- **Assignment.** `policy PACKAGE --assigned-to P` lets only person `P` claim
  the package; a claim with `--package` of another person's package is
  refused, and a claim without `--package` skips it. A unit belongs to one
  package, so two people never get the same unit. `--unassign` opens it.
- **One attempt.** `policy PACKAGE --one-attempt` blocks a unit, for every
  encoder version, once it was refused, or once a lease expired after the
  worker marked it `encoding` (a stop or crash may have reached the model).
  A lease that expired while `reserved` is not an attempt. A `release` is
  the worker's statement that the unit did not reach the model; the service
  trusts it. The kit releases only units that never started, or whose every
  attempt was a limit before the encoder opened a run (no run id, no
  tokens). A limit after the start is blocked as "limit mid-attempt". A build or seed that would drop an
  attempted unit from a one-attempt package is refused. A person requeues
  with `report --state ready`.
- **Seed.** `seed` sets the units of one package from a reviewed worklist
  (CSV with `citation_path`, in claim order) instead of a derived build. It
  drops rows on RuleSpec main, marks rows with an open pull request as
  `candidate`, and keeps every earlier member that has a ledger entry, so a
  new list cannot erase an attempt. `build` skips a seeded package unless it
  is named with `--package`.

## Holds

The queue owner keeps holds: units that must not be encoded or signed now,
for example corpus rows whose text is not the text of the source, or results
with a start date that has no basis. The owner's hold files are on the
owner's machine. `holds publish` copies them into the queue, so that every
machine that claims from the queue obeys them.

```text
axiom-encode queue --repo OWNER/NAME --branch central-queue-state holds publish \
  --queue-file corpus-holds.tsv --signing-file start-dates=signing-holds.tsv \
  --person <login>
axiom-encode queue ... holds show [--json]
```

- **One list, replaced as a whole.** Each publish writes the whole list in one
  commit. Publish all the hold files every time. A publish that changes
  nothing writes nothing (`"changed": false`). Because a publish replaces
  everything, three guards refuse a publish that looks like a mistake (the
  queue is then unchanged):

  | Guard | To publish anyway |
  | --- | --- |
  | A source of the published list has no file in this publish | `--drop-source LABEL` for each source to remove |
  | The holds of a source shrink by more than 20 percent | `--allow-shrink` |
  | The publish has no file | `--clear`, the only way to empty the list |
  | The stored list fails its check, or is missing although `packages.json` has `holds: required` (any publish, `--clear` too) | `--repair`; the answer lists the ledger units it freed (`repair_freed`) |

  The answer gives the holds per source before and after (`per_source`), and
  stderr prints one line per source. A source whose rows all fall outside
  the queue gives zero holds; if it had holds before, that publish needs
  `--allow-shrink`. Without a trusted stored list the first two guards
  cannot compare, and a held unit that was never claimed has no ledger entry
  that shows its hold. So every publish over a damaged or lost list waits
  for `--repair`: the owner checks the files, and the repair publish is
  taken as it is.
- **The marker in `packages.json`.** The first publish sets the top-level
  field `holds: required` in `packages.json`. From then on the queue must
  have a hold list: a missing `lists/holds.json` counts as damaged, so
  claims and the heartbeat that starts an encode are refused, `status` shows
  the list as damaged, and the next publish needs `--repair`. Only
  `--clear --repair` removes the marker (and leaves an empty list).
  Code older than the hold list refuses this unknown field in
  `packages.json`, so an older kit stops at the whole queue instead of
  claiming units it cannot check. **Every contributor must update the kit
  before the first publish.**
- **Trust.** Anyone who can write the queue branch can edit the list by
  hand. A hand edit that leaves a valid but smaller list is at the same
  trust level as an owner publish: the queue checks the document, not who
  wrote it, and the publish guards apply only to `holds publish`.
- **Two file formats**, read by their header. Any bad line, an unknown header,
  or a `# rows: N` line that is not the number of rows refuses the whole
  publish; the queue is then unchanged.

  | Header | Other lines | Match |
  | --- | --- | --- |
  | `citation_path`, `hold`, `class` (tab-separated) | `#` comments; exactly one `# rows: N` | `tree`: the row, every unit below it (its text comes from the row) and every unit above it (a parent takes the text of its children) |
  | Any tab-separated header with a `unit` column | `#` comments | `unit`: the named unit only |

  The second format is read by column name: `unit` is required, `class` is
  read when there is one (with no `class` column the source label is the
  class), and other columns (reason, date, release condition) are ignored. A
  row with more fields than the header is refused. Rows of one source that
  name the same unit are one hold; their classes are joined with `+`.
  Only the citation and a short class are published (`hold:class` for the
  first format). Reasons, dates and other columns stay on the owner's
  machine.
- **Kind.** `--queue-file` gives kind `queue`, `--signing-file` kind
  `signing`. The queue treats both kinds the same; the kind says which list
  of the owner a hold came from.
- **Source.** Each file has a label: the text before `=`, or the file name
  without its extension. The label is all the list says about the file, never
  a path.
- **Only units of the queue.** The owner's files hold tens of thousands of
  rows for every jurisdiction (about 9 MB as a queue document), and every
  claim reads the list. So the list keeps only the rows that apply to a unit
  of the queue: a member of a package, or a unit with a ledger entry. The
  answer counts the rows it left out (`outside_queue`). A `unit` row that
  names no unit of the queue, but has units of the queue below it, holds
  those units (fail closed); the answer counts them in `held_below`.
- **A seed or build after a publish.** The list records the members it was
  filtered against (`checked`, a digest per package). When a seed or build
  changes the members of a package, a new unit may be held by a row that the
  publish left out. So the units of that package are not claimed until the
  owner publishes again: a claim with `--package` is refused, `status` shows
  the package as blocked with that reason (`holds_stale`), and `seed` and
  `build` print a warning. Publish again after every seed or build.
- With no published list, nothing is held and nothing is checked. A list that
  fails its check stops every claim; `status` shows it as damaged and every
  package as blocked. Only a publish with `--repair` replaces it (see the
  guards above). A seed or build may still run and may drop a unit that only
  a hold blocked, but no unit is claimed until the repair publish, which
  holds the unit again if a file still names it.

What a hold does:

| When | What happens to a held unit |
| --- | --- |
| Claim, and a dry-run preview | Never leased. The answer lists it under `held` with its holds; `status` shows it `blocked` and names the hold |
| A publish while the unit is `reserved` (claimed, not started) | In the same commit the unit is `blocked` with category `queue-hold` and an `unblock` text that names the hold. `attempts` does not change. The lease ends: the owner's heartbeat and release are refused ("Stop this unit"); a report of the same block is answered as a repeat |
| The heartbeat that marks a `reserved` unit `encoding` | The same block, if the unit is held by then (for example a list written by hand): the answer is `"ok": false, "held": true` |
| The unit is `encoding` | Nothing changes: the encode started. Its result is reported as usual. The publish lists it under `encoding_held` |
| A hold is removed (the next publish) | A unit that only a hold blocked is ready again, with no attempt spent: its ledger entry goes, or keeps earlier attempts, refused versions and requeues. A unit that another hold still names stays blocked, and its `unblock` text names the holds that are left. A unit blocked or refused for another reason, or an expired `encoding` unit, does not change |

A unit blocked by a hold is not an attempt: under `one_attempt` a person can
requeue it with no `--override-one-attempt`, and a seed or build may drop it.
So only the queue writes the category `queue-hold`: a report with it is
accepted only from the lease holder of a `reserved` unit that is on the list
now (the kit's check before the encode). Every other report with that
category is refused.
No ledger field is new, so the ledger schema stays at v2; the list has its own
schema, `axiom-encode/central-queue/holds/v1`, checked like every other
document.

The contributor encode kit (`axiom-encode contributor`,
`docs/contributor-encode-queue.md`) is the first worker that uses the queue;
its default state branch is `central-queue-state`. A machine outside the
queue excludes the queue's units with `assigned-citations` (one status read).

## How a worker will use it (worker-wiring milestone, not in this change)

A parallel local runner keeps its own rules (no run on battery, one runner
per machine, subscription login only). Only its source of units changes. The
runner process is the per-machine agent: its worker threads put operations
in a list, and one thread sends the list every 180 seconds (plus a random
offset per machine) with `apply`:

1. `report` for each unit that finished since the last batch: `candidate`
   for a clean candidate, `refused` with the first failed check or finding as
   the category. `release` for an infrastructure error, a rate limit, a
   timeout or an interrupt.
2. One `heartbeat` (with `encoding`) for all leases it still holds. For a
   lease that answers `"ok": false` or `"superseded": true` the runner stops
   that unit and discards its result.
3. One `claim` with `count` = free workers plus a small reserve, and a new
   `request_id`. The units of the answer replace the worklist rows.
4. When a batch gets no answer, the runner sends the same list again with
   the same request id.
5. At shutdown: one last batch that releases every lease it still holds.

The landing tools then report `signing`, `in_train` and `landed`, and a
scheduled `build` reconciles the queue with RuleSpec main.

## Preconditions for wiring

- The disabled workflow `.github/workflows/snap-dispatch-queue.yml` pushes to
  the same branch `encoding-queue-state`; remove this second writer or move it
  to another branch before the queue is wired, because each of its pushes
  moves the branch head, and the branch head is the queue revision.
- Every runner passes its own `request_id` with each claim and sends the same
  id again after no answer.
- The scheduled `build` uses a full (not shallow) RuleSpec checkout of main
  and an open pull request list with an explicit `--limit`.

## Limits of this milestone

- The GitHub backend is tested against a fake of the GitHub API with a real
  expected-head check. It has not written to a real branch. The exact error
  type GitHub returns for a stale head and for a rule refusal must be
  confirmed in the first live canary.
- Optimistic concurrency fits tens of writers per branch, not hundreds.
- A `candidate` whose pull request was closed without a merge stays a
  `candidate` in the ledger until a person sets it `ready`.
- The machine and person of a request are not authenticated by the queue.
  They are labels; write access to the repository is the trust boundary.
