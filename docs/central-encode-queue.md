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
| `packages.json` | The priority list: id, program, jurisdiction, rank, status, what unblocks it, who added it; the `holds: required` and `attempts: required` markers | `add`, `move`, `package`; `holds publish` and `attempts publish` (the markers) |
| `units/<package>.json` | The derived units of one package, with build inputs (corpus ref, RuleSpec ref, bundle date) and document counts | `build` only |
| `ledger/<package>.json` | One entry per unit of the package that is not simply `ready`: lease, owner, outcome, attempts, refused versions | `claim`, `heartbeat`, `release`, `report`, `build` |
| `lists/holds.json` | The index of the hold list: units that must not be claimed, encoded or published now (see "Holds"). The rows are in its shards, `lists/holds/*.json` (see "Lists in shards") | `holds publish` only |
| `lists/holds-guard.json` | The input of the hold list's shrink guard: per source, the holds that its files named at the last publish, and the SHA-256 of that list. Not part of the list: no reader opens it (see "Lists for every citation") | `holds publish` only |
| `lists/attempts.json` | The index of the attempt list of machine 1: units that the owner's local chain attempted (see "Attempts of machine 1"); shards in `lists/attempts/` | `attempts publish` only |
| `lists/direct_claims.json` | The index of the list of direct claims (see "Direct claims"); shards in `lists/direct_claims/` | `claim --citation`, `heartbeat --claim`, `release`, `report` of a direct claim, `direct-claims init` |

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
   documents: all of them, `lists/holds-guard.json` too. Without it the
   first hold publish on the new branch refuses a trimmed `scope: all` list
   until `--repair` (see "Lists for every citation").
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
         [--drop-source LABEL ...] [--allow-shrink] [--repair] [--clear]
         [--scope all] --person P
holds show [--json]
attempts publish [--results [LABEL=]FILE ...] [--drop-source LABEL ...]
         [--allow-shrink] [--repair] [--clear] [--scope all] --person P
attempts show [--json]
attempts export --format tsv [--git-remote URL [--git-cache DIR]] [--output FILE]
         [--person P]
check    --citation C [--encoder-version V] [--git-remote URL [--git-cache DIR]]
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
  everything, these guards refuse a publish that looks like a mistake (the
  queue is then unchanged):

  | Guard | To publish anyway |
  | --- | --- |
  | A source of the published list has no file in this publish | `--drop-source LABEL` for each source to remove |
  | The holds of a source shrink by more than 20 percent | `--allow-shrink` |
  | The publish has no file | `--clear`, the only way to empty the list |
  | The stored list fails its check, or is missing although `packages.json` has `holds: required` (any publish, `--clear` too) | `--repair`; the answer lists the ledger units it freed (`repair_freed`) |
  | The guard file `lists/holds-guard.json` is damaged, or it is missing or names another list where the guard cannot know the count of a `scope: all` list (see the guard table in "Lists for every citation"; not for `--clear`) | `--repair`; the guard then counts the stored holds |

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
  | Any tab-separated header with a `unit` column | `#` comments | `unit`: the named unit and every unit below it (its text is part of the held unit), never a unit above it |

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
- **Only units of the queue** (without `--scope all`; see "Lists for every
  citation" below). The owner's files hold tens of thousands of
  rows for every jurisdiction (about 12 MB as a queue document), and every
  claim reads the list. So the list keeps only the rows that apply to a unit
  of the queue: a member of a package, or a unit with a ledger entry. The
  answer counts the rows it left out (`outside_queue`). A `unit` row that
  names no unit of the queue, but has units of the queue below it, holds
  those units (fail closed); the answer counts them in `held_below`. A
  `unit` row on a member also names, as holds of their own, the members
  below it (also counted in `held_below`), so that code which reads a unit
  hold as one unit (an older kit) holds them too.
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

## Attempts of machine 1

Machine 1 is the queue owner's local encode chain. It encodes from its own
worklists, outside the queue. One attempt per unit must hold across machine 1
and the queue, so each side tells the other what it attempted:

- **Machine 1 to the queue:** `attempts publish` copies machine 1's runner
  results into the queue as the attempt list, `lists/attempts.json`. The
  queue never claims a unit that machine 1 attempted.
- **The queue to machine 1:** `attempts export` writes every unit that the
  queue claimed, attempted or decided as a hold file. Machine 1's filter
  reads it and leaves those units out of its worklists.

```text
axiom-encode queue --repo OWNER/NAME --branch central-queue-state attempts publish \
  --results runs/<run>/results.jsonl [LABEL=runs/<run>/results.jsonl ...] \
  --person <login>
axiom-encode queue ... attempts show [--json]
axiom-encode queue --branch central-queue-state attempts export --format tsv \
  --git-remote https://github.com/OWNER/NAME.git --git-cache <folder> \
  --output central-attempts.tsv [--person <login>]
```

### The attempt list

- **Input.** Each `--results` file is a `results.jsonl` of the local runner,
  one record per attempt (schema `axiom-encode-bulk/attempt/v1`). Only four
  fields are read: `citation`, `outcome`, `encoder_version` and the time
  (`ended_utc`, else `started_utc`). Paths, findings and every other field
  stay on machine 1. A line that is not JSON, a record with no citation,
  outcome or time, a bad citation or a bad version refuses the whole
  publish (a run that is still writing: publish again when it ends).
- **Outcome.** The runner outcome maps to one of four attempt outcomes:

  | Attempt outcome | Runner outcomes |
  | --- | --- |
  | `candidate` | `clean_candidate` |
  | `refused` | `refused`, `deferred_module`, `non_computational`, `incomplete_output` |
  | `blocked` | `already_cited_on_main`, `context_incomplete` |
  | `unknown` | `unknown`, `timeout`, `interrupted`, `infra_error`, `rate_limited`, and every outcome not in this table (fail closed) |

  `review_retry_not_run` is a note, not an attempt, and is not published.
  `infra_error` and `rate_limited` are `unknown` on purpose: the runner
  record does not say whether the encode reached the model, so the unit is
  blocked (fail closed). When the owner knows that such an attempt never
  reached the model, the owner frees the unit as below ("Free a unit").
  A record with no encoder version is published with an empty version.
- **One entry per unit and version.** All rows of one citation and encoder
  version, from every source, are one entry. It has the most blocking
  outcome of the rows (`candidate`, then `unknown`, `refused`, `blocked`)
  and the latest time; `sources` lists every source with a row of that
  unit and version (sorted). So repeated runs of a unit do not grow the list, and a
  repeat never makes a unit less blocked. Each source records how many
  pairs it named (`named`); the shrink guard compares these counts. The
  list holds at most 200,000 entries (about 14,000 after the first month).
  A publish over the cap is refused, which would leave new attempts
  unpublished, so watch the count in `status`.
- **Source.** Each file has a label: the text before `=`, or else the name
  of the run folder (the folder of `results.jsonl`). A default label that
  comes from two different folders (for example `run-r1` of two trials)
  is refused, and so is a default label that is also given with `=`: give
  each file its own `LABEL=`. Files given the same `LABEL=` are one source,
  on purpose. The label is all the list says about a file.
- **The same guards as the hold list.** One list, replaced as a whole, in
  one commit; no commit when nothing changed. A publish is refused when it
  leaves out a published source (`--drop-source LABEL`), when it loses a
  published attempt of a unit that is still in the queue, makes one less
  blocking (for example `candidate` to `refused`, or an entry that moves
  from the tree rule to its own unit only; see "Landed modules"), or a
  source shrinks by
  more than 20 percent (`--allow-shrink`), and when it has no file
  (`--clear`). An entry is judged by all of its sources: dropping a source
  excuses a lost or less blocking entry only when every source of the
  entry is dropped. A stored list that fails its check, or a missing list
  with the marker, needs `--repair`.
- **The tree rule.** An attempt applies to its own unit and to every unit
  above or below the attempted citation (the tree rule of the corpus hold
  format), for every outcome: the text of those units overlaps, so an
  encode of one encodes the text of the other (fail closed). The one
  exception is an entry of a `rulespec-main-empty` source, which blocks
  its own unit only (see "Landed modules"). The version
  rule below is the same for a tree match. The answer of a publish counts
  the units of the queue that only the tree rule blocks (`held_by_tree`,
  with the first units in `held_by_tree_units`); `status` gives the count
  per package and in its `attempts` summary, and the `unblock` text names
  the overlapping unit.
- **Only units of the queue** (without `--scope all`). The list keeps only
  the attempts that apply
  to a member of a package or to a unit with a ledger entry (by the tree
  rule), and records the members it was filtered against (`checked`). After a seed or build, the units of the
  changed package are not claimed until the next publish (`attempts_stale`
  in `status`; `seed` and `build` print a warning). Publish again after
  every seed or build.
- **The marker.** The first publish sets the top-level field
  `attempts: required` in `packages.json`. It is a separate field, not a
  second value of `holds`, so each list is required, repaired and cleared on
  its own. From then on a missing `lists/attempts.json` counts as damaged.
  Only `--clear --repair` removes the marker. Code older than the attempt
  list refuses the unknown field, so an older kit stops at the whole queue.
  **Every contributor must update the kit before the first publish.**
- The list has its own schema, `axiom-encode/central-queue/attempts/v1`,
  checked like every other document. No ledger field and no category is new.

What a published attempt does:

| Package | The unit is not claimed |
| --- | --- |
| `one_attempt` | For every encoder version, whatever the outcome |
| No `one_attempt` | For the version of the attempt. A `candidate`, an `unknown` outcome, or an attempt with no version: for every version |

- The claim and the dry-run preview list the unit under `attempted`;
  `status` shows it `blocked` with the text "attempted on machine 1 at
  <version> (...)", and lists the attempts under `machine_attempts`.
- A publish changes no lease. It lists the leased units it names under
  `reserved_attempted` and `encoding_attempted`.
- The heartbeat that marks a `reserved` unit `encoding` refuses a unit that
  machine 1 attempted: the lease ends with no attempt (`"ok": false,
  "attempted": true`). The contributor kit also reads the list again right
  before the encode and releases such a unit. Neither spends an attempt of
  the queue: the attempt list keeps the unit from every later claim.
- An `encoding` unit is not changed: its encode started. Two encodes of one
  unit are then possible; the export below lets machine 1 avoid the unit
  before it starts.
- `contributor publish` does not publish a candidate when machine 1 has a
  `candidate` attempt on the same unit or on a unit above or below it
  (`not published, a candidate on machine 1`): that would be a second
  candidate pull request for the same text.

### Landed modules

A module on RuleSpec main must keep every party from encoding its unit
again. Inside the queue, `build` and `seed` already drop such units. For a
unit outside the queue, publish the landed modules as attempts, **with
`--scope all`**: a list filtered to the queue keeps only the rows that touch
a unit of the queue, so without it the landed rows of every other unit are
dropped (the scope comes with #3379, which goes first):

```text
uv run python scripts/landed_attempts.py --rulespec <rulespec-us git repository> \
  --ref origin/main --allow-uncited us/statutes/42/1437l.yaml \
  --dry-run                                    # the counts only; writes nothing
uv run python scripts/landed_attempts.py --rulespec <rulespec-us git repository> \
  --ref origin/main --allow-uncited us/statutes/42/1437l.yaml \
  --output landed.jsonl --empty-output landed-empty.jsonl
axiom-encode queue ... attempts publish --scope all --results run-r1=... ... \
  --results rulespec-main=landed.jsonl \
  --results rulespec-main-empty=landed-empty.jsonl --person <login>
```

- **Git only.** The script reads one commit with `git rev-parse`,
  `git ls-tree` and one `git cat-file --batch`: no working tree, no network,
  no GitHub API. No `GIT_*` variable of the caller reaches git. Fetch the
  ref first.
- **What is a landed citation.** Every `*.yaml` file outside a dot folder
  that is not a `*.test.yaml` companion and starts with `format: rulespec/`:
  its `module.source_verification.corpus_citation_path` and every entry of
  `module.source_verification.corpus_citation_paths`. A
  `corpus_citation_path` inside a rule (the source of one formula) names
  text that the module uses, not its unit, and is not read. A quoted
  `format:` value (`"rulespec/v1"`) counts too, and so does a block-style
  value on the next line (`format:` or `format: >-`, then an indented
  `rulespec/v1`).
- **Fail closed.** A module file that is not valid YAML, a module (by its
  `format:` line) that is not a regular file (mode 100644; an executable),
  a
  `corpus_citation_paths` that is not a list, or a citation that is not a
  valid queue citation refuses the whole run. So does a module with no
  module-level citation (none, or only `corpus_citation_paths: []`): its
  path is printed, and `--allow-uncited PATH` (repeatable) accepts it by
  name; the summary lists each accepted module (`accepted_uncited`), and a
  name that is not an uncited module is refused. On `rulespec-us` main of
  2026-12-27 one such module exists: `us/statutes/42/1437l.yaml`. **An
  accepted module blocks nothing:** its unit stays unblocked until its
  citation is fixed in `rulespec-us`. No file is written.
- **The output** is a runner `results.jsonl`: one line per citation, sorted,
  with `outcome` `already_cited_on_main`, `ended_utc` = the time of the
  newest commit on the first-parent line of the ref that changed one of the
  citation's modules (its landing: a merge gives the merge time, a rename
  the rename time; one `git log` pass, a fraction of a second, with the
  signature check of the user's git config switched off), and no
  `encoder_version`. The publish maps it to `blocked` with no version,
  which blocks **every** encoder version; the tree rule blocks the units
  above and below the citation too. Extra fields (`rulespec_commit`,
  `modules`) stay on the machine: the publish reads only the four fields.
  The same commit gives the same file, so a publish with no new landing
  writes nothing, and a new landing changes only the lines of its own
  citations.
- **Size** on `rulespec-us` main of 2026-12-27: 5,584 modules, 18,885
  citations, about 5 seconds.
- A module removed from main (for example by a replacement) drops its
  citations. If the list loses an entry that applies to a unit of the queue,
  the shrink guard asks for `--allow-shrink`.
- **Zero-rule modules block their own unit only.** A module has zero rules
  when its top-level `rules` is missing, `null` or `[]`; `status`
  (`deferred` too), `module.deferred_outputs`, `inputs` and `imports` are
  not rules, and any other `rules` value counts as rules (fail closed). A
  zero-rule module counts as empty only when its file is the target path
  of every citation it names (`build.at_own_target`). One that cites a
  broader citation than its file (`.../275/24/a/3.yaml` citing
  `us/regulation/7/275/24`) or a narrower one keeps the tree rule: its file
  blocks the unit at its own path in the build and the kit, so the attempt
  list must block it too. A citation that only such empty modules name (no
  module with rules names it, also not in the source of a rule) goes to
  `--empty-output`. Its source `rulespec-main-empty`
  (`model.ATTEMPT_UNIT_ONLY_SOURCES`) blocks the citation's own unit, for
  every version, and never the units above or below it: such a module
  encodes nothing, so the text around it is not encoded. A new encode of
  the empty unit itself goes through the replacement lane. Only a
  version-less `blocked` entry that no other source names is unit-only;
  every other entry keeps the tree rule.
- **The label takes only the landed import.** The publish refuses a line
  under `rulespec-main-empty` that is not `already_cited_on_main` with no
  version, that lacks `rulespec_commit` or `modules`, or that has
  `runner_version` or `citing_modules` (a runner's skip line).
- **The build uses the same rule** (`build.scan_rulespec_landed`, in
  `build`, `seed` and the kit's `units_on_main`). Its citation regex stops
  at a space, so a citation with a space (4 New Hampshire `He-W` rows on
  2026-12-27) is not empty there: 706 empty paths against the import's
  710, fail closed. The scan now reads every module as YAML: about 3.8 s
  against 0.5 s on `rulespec-us`, once per kit screen batch and per build
  or seed.
- **Without `--empty-output`**, every citation goes to `--output` and
  blocks the tree, as before. The label is a plain `local-runner` source:
  code without this rule reads the list and blocks the tree for it (more,
  never less).
- **The first split publish needs `--allow-shrink` once, after a list
  without the split.** It moves entries from `rulespec-main` to
  `rulespec-main-empty`. No entry is lost, but an entry that moves from the
  tree rule to its own unit blocks less: the publish counts it as a
  downgrade, as a weaker outcome. So a wrong split (a citation with rules in
  the empty file) is refused the same way. On `rulespec-us` main of
  2026-12-27 (scope all): 710 of 18,897 citations.
- **The guard sees only entries published before with the tree rule.** On
  a first publish of the landed import (no `rulespec-main` source in the
  list yet), and for a citation that lands for the first time, a wrong
  split is not caught and no flag is needed. So publish the landed import
  once without `--empty-output` first, then the split publish with
  `--allow-shrink`.
- **Keep the runner files the same for the split publish.** Make the first
  split publish with the same runner files as the previous publish, so
  that `--allow-shrink` excuses only the move from the tree rule to
  unit-only. The refusal message lists everything the flag would excuse;
  read it before you pass the flag.
- **Known wording.** The `unblock` text of such a unit says "attempted on
  machine 1 at an unknown version (blocked, rulespec-main, ...)". A source
  kind of its own (for example `rulespec-main`) would fix the wording, but
  code older than the kind would refuse the list. That is a follow-up.

### Free a unit

No person override frees a unit that machine 1 attempted. To free it:

1. Leave its attempt out of the next `attempts publish` (edit or leave out
   the result file, or `--drop-source` its source). The publish needs
   `--allow-shrink`, because it loses a published attempt of a unit that is
   still in the queue.
2. If the unit also has a central ledger entry (a refusal or a block of the
   queue), requeue it: `queue report CITATION --state ready --reason TEXT
   --person P` (with `--override-one-attempt` when the package needs it).

The same steps remove an `unknown` attempt from `infra_error` or
`rate_limited` that never reached the model.

### Known limits

- **The export uses the exporting machine's clock.** The state branch has no
  clock, so a `reserved` or `encoding` lease is judged live or expired with
  the clock of the machine that exports. A wrong clock can show a live lease
  as expired (an expired `reserved` lease is not a row) or the reverse.
- **An encode that started is not stopped.** When machine 1 publishes an
  attempt of a unit that is already `encoding` in the queue, the queue lets
  that encode finish (the publish lists it under `encoding_attempted`). Two
  encodes of the unit are then possible. Only the export, read by machine 1
  before it starts, prevents this from machine 1's side.

### The export for machine 1

`attempts export --format tsv` prints one row per unit of the queue that is
`reserved`, `encoding`, a candidate or a later landing step, `refused`,
`blocked`, or `ready` after an attempt (an earlier attempt, a refused
version, or an expired `encoding` lease). It also prints one row per `ready`
member with no attempt of a package assigned to a person (see "Members of an
assigned package" below). A `ready` unit with no attempt in a package with no
assignee, and an expired `reserved` lease there, are not rows. The file is a
signing hold file, the second format of "Holds":

```text
# The units of the central encode queue that machine 1 must not encode:
# claimed, encoding, candidate, refused, blocked, attempted or assigned there.
# schema: axiom-encode/central-queue/attempts-export/v1
# revision: <commit of the state branch>
# at: <time of the read>
# rows: <N>
# match: tree rows block the unit, every unit above it and every unit below it
unit	class	reason	date	match
us-az/manual/des/a	central-refused	refused in the central queue, package snap-us-az; attempts 1; versions 0.2.2399; category ci/x	2026-11-25T12:00:00Z	tree
```

- `class` is `central-<state>` (`central-reserved`, `central-encoding`,
  `central-candidate`, `central-signing`, `central-in-train`,
  `central-landed`, `central-refused`, `central-blocked`,
  `central-attempted`, `central-assigned`). `reason` names the package, the
  attempts, the versions, the category, a candidate pull request and the
  assignee. `date` is the time of the ledger entry (for `central-assigned`,
  the time that the package's units were built).
- **Members of an assigned package.** `queue check` and a direct claim refuse
  every member of a package assigned to another person, on the member, above
  it and below it. So the export writes a `central-assigned` row with `match`
  `tree` for each such member that has no other row (a `ready` member with no
  attempt). A member that has a row already (claimed, encoding, decided or
  attempted) keeps that row and its class, and has no second row
  (`apply_build` keeps a unit in one package only, the first by rank).
  `--person P` leaves out the members of packages
  assigned to `P`, as `queue check --person P` judges them; without it every
  assigned package gives rows. Machine 1 encodes outside the packages, so its
  export runs without `--person`.
- **Schema.** `central-assigned` is a new class value, and the schema stays
  `attempts-export/v1`. `read_hold_file` checks a class only as text: not
  empty and at most `MAX_HOLD_CLASS` characters, with no list of values.
  Today machine 1's filter does not read the export. The planned filter
  wiring (step 2 of "How machine 1 uses the export", outside this
  repository) is to skip each row with the class as its rule and to block
  every `central-*` class under the tree rule. A reader that keeps a closed
  list of `central-*` classes must add this one.
- A row names one unit, and its `match` column says how far it reaches.
  Every row is `tree` today: it blocks the unit, every unit above it and
  every unit below it, as the queue's own tree rule does. A filter that
  matches the `unit` column exactly honors a row for that unit only, and
  misses the units above and below it. **Nothing on machine 1 reads the
  `match` column yet** (the owner's filter wiring, step 2 below, is still to
  come).
- **Read the columns by their header name.** The `match` column came after
  the first four, and a later column can come too. A reader takes `unit`,
  `class`, `reason`, `date` and `match` by the names in the header row,
  never by position.
- **`# rows: N`.** `read_hold_file` checks `# rows: N` only for the corpus
  format, not for this one. So machine 1's filter must check the count
  itself to refuse a cut file.
- **Only the backend on its command line.** The export reads
  `--git-remote` or `--store-dir`. It never takes `$AXIOM_ENCODE_QUEUE_DIR`
  or `$AXIOM_ENCODE_QUEUE_REPO`, and `--repo` is refused.
- **Read only, with git.** `--git-remote URL` fetches the state branch with
  `git fetch` (depth 1, no tags) and reads the documents from that commit.
  No GitHub API call is made, so the export does not use the API budget of
  the signing workflow.
  - The remote is an `https`, `ssh`, `git` or `file` URL, or `user@host:path`.
    Every other transport is off; `ext` and `fd` are named off on every git
    call. A remote that starts with `-` or has `::` is refused, and so is a
    user or host that starts with `-` (ssh would read it as an option).
  - The branch must pass `git check-ref-format --branch`.
  - No `GIT_*` variable of the caller reaches git, except those of ssh and
    TLS.
  - `--git-cache DIR` is the bare repository that the fetch updates. A
    folder that does not exist is made, as a bare repository with the file
    `axiom-queue-export-cache`. A folder that exists must be one that the
    export made; any other folder is refused. Without `--git-cache` the
    export uses a temporary folder and removes it at the end.
- With `--store-dir` it reads a local store, also read only. A folder with
  no `packages.json` (a mistyped path) is refused before anything is made
  there. `--output FILE`
  writes the file in one step; without it the TSV goes to stdout.
- The lease of a `reserved` or `encoding` unit is judged with the clock of
  the machine that exports (the branch has no clock). An expired `encoding`
  lease is a row (`central-attempted`); an expired `reserved` lease is not.

### How machine 1 uses the export

Machine 1's worklist filter is the owner's live file, outside this
repository. Today it reads the `unit` column and leaves out exactly the
units that the export names: it does not apply the tree rule, so a row (a
direct claim on `.../doc`, for example) does not keep machine 1 off
`.../doc/p1`. The wiring that the export needs:

1. Export on a schedule, before each worklist is built, to a file next to the
   chain's other hold files. Write it with `--output`, so the file is
   replaced in one step.
2. Add a rule to machine 1's worklist filter that reads the export like its
   list of machine-2 claims: read the `unit` column by name, skip `#` lines,
   check that the number of rows is `# rows: N` (the reader of the queue does
   not check it for this format), and leave out each unit that
   the file names. Apply the tree rule to every row whose `match` is
   `tree` (also leave out the units above and below a named unit), as the
   queue does for machine 1's attempts. This step is the owner's wiring
   and is not done yet. Record each skip with the class as its rule (for example
   `central:central-refused`).
3. Fail closed: when the file is missing, older than the chain allows, has a
   bad header or a wrong row count, select no unit and write the reason to
   the selection error log.
4. After each machine-1 run ends, publish its `results.jsonl` with
   `attempts publish` (all runs, every time, because a publish replaces the
   list).

## Lists for every citation (`--scope all`)

A list filtered to the queue says nothing about a citation outside the
queue. The owner's first publish kept 0 of about 50,000 holds, because all
of them are outside the seeded units. A party that encodes outside the
queue (for example direct signed encodes) cannot check a citation against
such a list. `--scope all` keeps every row:

```text
axiom-encode queue --repo OWNER/NAME --branch central-queue-state holds publish \
  --scope all --queue-file corpus-holds.tsv --signing-file LABEL=FILE ... --person <login>
axiom-encode queue --repo OWNER/NAME --branch central-queue-state attempts publish \
  --scope all --results LABEL=runs/<run>/results.jsonl ... --person <login>
```

- The list records `"scope": "all"` and no `checked` digest. It was not
  filtered, so a seed or build never makes it stale: the "publish again
  after every seed or build" step goes away for it.
- For units of the queue the list blocks the same units in both scopes,
  for code that applies the rules of `HoldIndex`. The filtered list keeps
  every `tree` row that touches a member, and names each member below a
  held `unit` row as a hold of its own. A list with `scope: all` keeps each
  row as the file names it: there a `unit` row holds the units below it only
  for code that has the unit-below rule, so an older kit holds the row's own
  unit only (it refuses the list anyway, see below).
- **Rows below a held row of the same source are left out.** A `unit` row
  holds every unit below it, and a `tree` row also holds the units above
  it (`HoldIndex`). So a row on a citation below a row of its own source
  holds nothing more, and a `scope: all` publish does not store it. The
  matches that drop rows are `HOLD_MATCHES_CLOSING_BELOW` (both matches
  today); a new match outside it drops nothing. The rule:
  - The drop is derived from the rows of this publish only, never from the
    list before. When the row above goes from its file, the row below is in
    the next list again, with its own class. Its `added_at` and `added_by`
    are those of that publish (the row was not in the list before). No
    decision reads them; they are for display only.
  - A row below a row of **another** source stays: `queue check`, the
    `unblock` text and `holds show` keep naming its own source and class.
    A `tree` row below a `unit` row always has another source, so it stays;
    it also holds the units above the `unit` row.
  - A list filtered to the queue drops nothing: it names each member below
    a held member as a hold of its own.
  - No claim, check or kit decision changes: each asks whether
    `HoldIndex.holds_for` finds a hold, and the row above answers. Only the
    display loses the class of a row below (its source is the same).
  - The list keeps its format: no field is new. Code that has the shards
    but not this rule reads such a list, and every `holds_for`, check,
    claim and export decision is the same (a test runs the code of the
    commit before this change on a list with dropped rows). So kits,
    machine 1 and other checkouts can update in any order.
  - The answer gives the dropped rows per source (`covered`), and stderr
    adds "N left out below a held row of the same source". Measured with
    the owner's files on 2026-12-28: 79,910 holds (19.3 MB) without the
    drop, 54,963 holds (13.5 MB) with it.
- The guards are the same. The shrink guard counts what the files name
  (`named`, before the drop), never what is stored, so the drop is no loss
  and cannot hide one. In the answer, `per_source.<label>.after` is that
  named count, `before` is the count of the last publish, and `guard` says
  how the guard knows `before` (the table below). A publish from
  `scope: all` back to the filter shrinks the list and needs
  `--allow-shrink`.
- **The guard file `lists/holds-guard.json`** keeps the `named` counts,
  outside the list. Schema `axiom-encode/central-queue/holds-guard/v1`:
  `list_sha256` (the SHA-256 of the whole list as the store writes it, the
  shards joined) and `named` (per source, a count). It is written in the
  commit of the hold index, so the two change together. It is not under
  `lists/holds/`, so the cleanup of old shards never deletes it. Readers of
  the list never open it. What the guard counts as `before`, per source of
  the stored list:

  | Stored list and guard file | `before` | `guard` |
  | --- | --- | --- |
  | A guard file of this list (`list_sha256` matches) | its `named` | `exact` |
  | No list, or a list filtered to the queue (it drops nothing) | the stored holds | `stored` |
  | A `scope: all` list with at least one row below a held row of the same source, in any source, and no guard file of it (not for a list edited by hand) | the stored holds | `stored` |
  | The same list without such a row, for a source with no stored hold or a match that drops nothing | the stored holds | `stored` |
  | The same list without such a row, for any other source | unknown: the publish is refused | `refused` |
  | A damaged guard file of this list: not JSON, not the schema, no count of a source of the list, or a count below the holds that the list stores of a source | the publish is refused | (refused) |

  The third row is exact: this code leaves out every such row of every
  source, so a list that still has one was written whole by code without
  the drop, and it stored every row. It holds only for a list that a publish
  wrote: one row below a held row, added by hand in one source, makes every
  source `stored`, also a source whose rows were left out. That is the case of the first publish
  after this change over a list of older code (in the 2026-12-28
  measurement, 24,947 such rows). The fifth row is the case where rows may
  have been left out and the counts are lost, for example after a hand
  delete of the guard file, a restore of the list from history, a rollover
  that did not copy the guard file, or a publish by older code that wrote a
  list with no such row. Counting the stored holds there would let a
  source lose up to its named holds minus 80 percent of its stored holds
  without a word, so the publish is refused.

  For the last two rows, check the hold files, then publish with
  `--repair`. The guard then counts the stored holds, the answer says
  `guard: refused` for the sources it could not compare, and the publish
  writes a new guard file.
- **A publish by older code over a trimmed list** (code with the shards but
  without this rule) is not refused. It reads the list, stores every row of
  its files, and leaves the guard file as it is, which then names another
  list. Its own guard compares with the stored rows of the trimmed list, so
  it misses a loss of a source that still names at least 80 percent of that
  source's stored rows (a test shows 11 named -> 3 passing against 1 stored
  row). The next publish of this code finds a list with rows below a held
  row (third row of the table, exact) or without any (fifth row, refused).
  Publish holds only from an updated checkout.
- Code older than the field refuses the list (an unknown field), so an older
  kit stops at the whole queue. **Every contributor must update the kit
  before the first `--scope all` publish.**
- **Size.** The hold list holds at most 200,000 holds; the attempt list at
  most 200,000 entries. A whole list over 25,000,000 bytes (serialized as
  the store writes it) is refused whole, never cut, and nothing is written.
  For a `scope: all` list the refusal says to make the files smaller: for
  the hold list, the rows that no longer apply and the rows that a row of
  another file already holds; for the attempt list, the results files and
  entries that no longer apply. A higher limit is a guard change. The store
  keeps each list in shards of at most 3 MB (see "Lists in shards").
  Measured with the owner's files: on 2026-12-28, 54,963 holds are 13.5 MB
  (79,910 and 19.3 MB without the drop); in December 2026, about 14,000
  attempts 2.8 MB (about 34,000 with the landed modules). Every transaction parses,
  checks and indexes the lists: about 1 to 1.5 seconds of CPU; a lookup takes
  microseconds. Each machine downloads a changed shard once (blobs are
  cached by SHA).
- **What is public.** Citations, the hold class (`<hold>:<class>` of a corpus
  row, or the class column or source label of a `unit` row), source labels,
  attempt outcome, encoder version, time and run label, and the login of the
  publisher. No reason, date column or path. Check the class column of each
  signing file (`cut -f <column> | sort -u`) before the first publish: a
  class is published as it is.

## Check one citation

`queue check --citation C` prints what keeps `C` from an encode, for `C`,
every unit above it and every unit below it.

**`check` is a point-in-time read, not a reservation.** A party that will
encode makes a direct claim (`queue claim --citation`); exit 0 from `check`
alone never reserves the unit, and another party can claim it a second
later.

```text
axiom-encode queue --branch central-queue-state check --citation <citation> \
  --git-remote https://github.com/OWNER/NAME.git --git-cache <folder> \
  [--encoder-version V] [--person LOGIN]
```

**Exit code:** 0 only when `free` and `complete` are both true; 3 when
either is false (the JSON is printed in both cases); 1 when the check cannot
run; 2 on a usage error (a missing or bad argument). A script that reads the JSON on any answer writes
`... check ... || [ $? -eq 3 ]`.

| Field | Content |
| --- | --- |
| `holds` | Each hold that applies, with `relation`: `unit`, `above` (the hold row is above `C`) or `below` |
| `attempts` | Each attempt that applies, with `relation` and the `match` of the tree rule |
| `blocking_attempts` | How many of them block `--encoder-version` (all of them without it, and all of them when `one_attempt` is true) |
| `one_attempt` | `C`, a unit above it or a unit below it is a member of a `one_attempt` package, so every attempt blocks, as the claim of that package judges it |
| `queue` | Units of the queue on, above or below `C` that are claimed, encoding, decided or attempted (the rows of the export, except `central-assigned`: `members` and `assigned_elsewhere` judge those) |
| `members` | Members of a package on, above or below `C`, with the person the package is assigned to and its `one_attempt` |
| `assigned_elsewhere` | How many members are in a package assigned to another person than `--person` (every assigned package without it) |
| `free` | No hold, no blocking attempt, no such unit of the queue and no member assigned elsewhere |
| `complete` | Both lists are published with `scope: all`. Otherwise `free` says nothing about a citation outside the queue |

It reads like `attempts export`: only the backend on its command line
(`--git-remote` with `git fetch`, or `--store-dir`), never the GitHub API and
never `$AXIOM_ENCODE_QUEUE_DIR` or `$AXIOM_ENCODE_QUEUE_REPO`. It writes
nothing.

## Lists in shards

GitHub stores a `createCommitOnBranch` file of 4.1 MB and refuses one of
8.3 MB (measured by the queue owner with synthetic files and this store
code). So the hold list, the attempt list and the list of direct claims are
each stored as one index and a set of shards (`encode_queue/shards.py`); the
same code path serves all three lists and every backend (the local folder,
the GitHub branch and the `git fetch` reader).

- **Shards.** `lists/<name>/<jurisdiction>[.<n>].<sha256[:16]>.json`. The
  rows are sorted stably by jurisdiction (the first segment of the
  citation), so each jurisdiction is one run; a list sorted by citation (the
  hold and attempt lists) keeps its order and its bytes. No reader depends
  on the row order. A run over 3,000,000 bytes is cut, in order, into
  numbered parts (`.1`, `.2`, ...) of at most that size. The same list
  always gives the same files. The name ends in the digest of the file's
  bytes, so a shard never changes: a new list writes new names, and an older
  index still points at intact files.
- **The index** is `lists/<name>.json`: the list's header (`schema`,
  `published_at`, `published_by`, `sources`, `scope`, `checked` and so on)
  under `header`, the total row count, and per shard its path, jurisdiction,
  part, full sha256 and row count.
- **Limits.** No file of the queue may pass 4,000,000 bytes, and no commit
  may carry more than 3,500,000 bytes of additions (before base64; GitHub
  stored one 4.1 MB file, about 5.5 MB in base64, so the cap keeps a
  margin). A write over either limit is refused with a message that names
  the limit (and, for a list, the shard rule).
- **Write order.** A change of a list is decided once and written as a
  chain: its new shards first, its index last. When the new shards and the
  rest of the change fit in one commit (a direct claim, a small publish),
  that is one commit. Otherwise the shards go in commits of at most
  3,500,000 bytes, each on the revision that the one before it made
  (`expectedHeadOid` on GitHub, the revision counter under the lock in a
  folder), and the index commit goes on the last one. A publish of N shard
  commits takes N + 1 commits, whatever the clock does. Only another writer
  in between (a conflict) sends the transaction back to a new snapshot and
  a new decision.
- **Clean-up.** Every index commit deletes every file in the shard form of
  that list (`lists/<name>/...`) that the new index does not name: the old
  shards and the orphans of a stopped or conflicting publish. A deletion
  carries no bytes. A reader at an older revision still reads its shards
  there (by blob sha), and the shards of a concurrent publisher only make
  its own index commit conflict and decide again. A file in any other form
  is never deleted, so an index edited by hand cannot make a write delete
  another file.
- **A stop in between** (a crash, a refused write) leaves the old index,
  which still reads its own shards: the list is the old one, whole. The new
  shards change nothing that a reader sees; the next publish finds them by
  blob sha (no download) and writes only what is missing, and its index
  commit deletes the ones it does not name.
- **The reader** goes only through the index. It refuses the whole list when
  the index or a shard is missing, a file is over 4,000,000 bytes, a shard
  does not hold the bytes of the digest that the index names, a row count
  differs, or a shard holds a row outside its jurisdiction. A list that is
  refused counts as damaged: no unit is claimed, the direct claims are
  refused, and the export fails (fail closed). A claim is never checked
  against part of a list.
- **Lists written before shards.** A single-file list of at most 4,000,000
  bytes is still read as it is; the next write replaces it with an index and
  shards. A single-file list over 4,000,000 bytes (only a hold or attempt
  list published with `--scope all` can be that large) is refused as
  damaged; the way out is `holds publish ... --repair` or `attempts publish
  ... --repair`, which writes it in shards. The list of direct claims has no
  single-file history of that size.
- **Older code** (before shards) checks `lists/<name>.json` as the whole
  list. The index fails that check (another schema, unknown fields), so the
  older code counts the list as damaged and claims nothing, and it never
  reads a shard: it never acts on part of a list. **Every runtime and kit
  must update before the first write in the new layout**, which is the next
  publish, claim or `direct-claims init` after this change.
- **Direct claims** take the same path: at most 50,000 entries of about 650
  bytes (about 1,150 with a note of 500 characters) is 30 to 58 MB, far over
  4 MB. The cap of 25,000,000 bytes for a whole list binds first, at about
  38,000 claims without notes. One claim rewrites only the shards of its
  jurisdiction and the index, in one commit.

## Direct claims

A party that encodes outside the packages (a direct signed run) claims one
named citation first: `queue claim --citation C --hold-hours H`. The guide
for such a party is `docs/central-queue-for-other-encoders.md`.

- **Store.** `lists/direct_claims.json` (schema `axiom-encode/central-queue/direct-claims/v1`): one entry per claim,
  kept after it closes. `queue direct-claims init --person <login>` writes the
  empty list and `direct_claims: required` into `packages.json`; until then
  `claim --citation` refuses and names the rollout. From then on a missing
  list is damage, which refuses every claim, and code older than direct
  claims refuses the whole queue (unknown field). **Run `direct-claims init` last,
  after machine 1's runtime and every kit read direct claims, and after
  machine 1's filter applies the tree rule to the export rows.** The queue
  owner runs it by convention; the command binds it to the gh login (with
  `--repo`, `--person` must be the login), and the branch history records
  who ran it. There is no owner allowlist: a new field in `packages.json`
  would make every kit refuse the queue. Neither `direct-claims init` nor a
  publish repairs a lost list: restore it from the branch history.
- **Ids.** `direct:<32 hex>`. The same `--request-id` gives the same claim
  while it is live.
- **The claim checks** the citation, every unit above it and every unit
  below it in one commit: holds, attempts that block its version (the rule
  of the attempt list; every attempt and every closed claim when a unit of
  the tree is a member of a `one_attempt` package), other direct claims,
  the rows of the export (units claimed, encoding, decided or attempted in a
  package), and members of packages assigned to another person. These are
  the checks of `queue check`, so its `free` (with `claims_open`) says
  whether the claim passes at that moment.
- **Only the login-bound commands** open the claims and sweep a claim.
  `queue apply --ops` refuses a `direct_release` with `sweep` and an
  operation that opens the claims (`claims_init`, `direct_claims_init`).
- **States.** `claimed` (live until `expires_at` plus the 120-second grace,
  then `expired`), `released` (with category `not-dispatched`,
  `run-stopped-before-model`, or `owner-sweep-no-run` with `--sweep`) and
  `reported` (with an attempt outcome, `--signing-run`, `--candidate-pr`).
  A sweep is the queue owner's by convention; it acts as the gh login
  (`--person` must be it with `--repo`), records it as `closed_by`, and the
  branch history records who ran it. The claim owner's report after a sweep
  is still taken: the claim becomes `reported`, keeps `swept_at`,
  `swept_by` and the sweeper's note as `swept_note`, and blocks as that
  attempt.
  `heartbeat --claim C=ID [--hold-hours H]` extends a live claim.
- **What a claim blocks.** A live claim blocks every encode of its tree. A
  reported claim blocks as an attempt with its outcome. An expired claim
  with no report blocks as an attempt with outcome `unknown` (every
  version). A released claim blocks nothing.
- **The package claim** skips a unit that a direct claim blocks
  (`claimed_directly` in the answer, at most 40 listed). It also skips a
  unit whose ancestor or descendant has a lease in **another** package: a
  live lease, or an expired `encoding` lease (the encode may have reached
  the model; the direct claim counts it as attempted too), and a unit that
  has such a lease itself in another package's ledger. Their text
  overlaps. Leases in one package keep their order. **An `encoding` lease
  that a crashed worker leaves blocks its tree across packages until a
  report or a release** of that lease; it never frees itself.
- **Heartbeat.** A `reserved` lease on a unit that a direct claim blocks
  ends as `attempted`, with `direct: true`, and the unit never starts (a
  lease that expired once, then a direct claim, then the old heartbeat).
- **The kit** reads the claims again right before an encode, with the
  attempt list, and does not publish a candidate whose tree has a reported
  `candidate` claim.
- **Status, check, export.** `status` shows the open claims (`direct_claims`) and blocks the
  units under one. `check` lists the claims (`direct_claims`) with `relation` and counts
  `blocking_claims`. `attempts export` writes one row per claim that is not
  released, with class `central-direct-live`, `central-direct-expired` or
  `central-direct-reported`, and `match` `tree`. Every claim that is not
  released is a row of its own, also on a citation that has another row.
  Machine 1 honors a row for its exact unit only until its filter applies
  the tree rule (see "How machine 1 uses the export").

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
