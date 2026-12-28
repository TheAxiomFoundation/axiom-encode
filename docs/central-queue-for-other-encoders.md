# The central queue for other encoders

**Direct claims open only after the rollout.** Until the queue owner runs
`queue direct-claims init`, every `claim --citation` is refused with a message
that names the rollout. That step writes `direct_claims: required` into the
queue, and from then on every runtime and kit that is older than direct
claims refuses the whole queue. The rollout goes in this order:

1. The owner updates machine 1's runtime.
2. Every contributor updates the kit.
3. Machine 1's worklist filter applies the tree rule to the export rows
   (the owner's wiring).
4. The owner runs `queue direct-claims init`. The queue owner runs it by
   convention; the command binds it to the gh login, and the branch history
   records who ran it.
5. The first direct claim.

Ask the queue owner before your first claim.

This page is for a party that encodes outside the queue's packages, for
example with direct runs of the signing workflow
(`targeted-signed-reencode.yml`). The central queue on the state branch
`central-queue-state` of `TheAxiomFoundation/axiom-encode` is the one place
where every party says what it encodes. Claim a citation in it before you
encode, and report the result after. Then no other party encodes the same
text, and you do not encode text that another party has already done.

## What you need

- A checkout of `axiom-encode` at `main`, at a commit that has direct
  claims (`queue claim --citation`).
- Python 3.13 through `uv`: run `uv sync --locked` in the checkout, and run
  each command below with `uv run`.
- `gh`, logged in as a GitHub user with write access to the branch
  `central-queue-state`. The read-only check needs no login.
- Two labels for every command that writes: `--person` is your GitHub
  login, and `--machine` is a short name for the line that encodes (not a
  host name). You can set them once in `AXIOM_ENCODE_QUEUE_PERSON` and
  `AXIOM_ENCODE_QUEUE_MACHINE`.

## What blocks a citation

A citation is blocked when one of these applies to it, to a unit above it
or to a unit below it (their text overlaps):

| Entry | Blocks |
| --- | --- |
| A hold (`lists/holds.json`) | Every encode. A `unit` hold blocks its unit and the units below it, never a unit above. |
| An attempt (`lists/attempts.json`) | `candidate` and `unknown`: every encoder version. `refused` and `blocked`: the same encoder version. An attempt with no version: every version. |
| A live direct claim (`lists/direct_claims.json`) | Every encode in the queue and every other direct claim, until it is reported, released or expired. Machine 1 honors it for the exact unit only, until the owner's filter applies the tree rule to the export rows. |
| A reported direct claim | As an attempt with the reported outcome. |
| An expired direct claim with no report | As an attempt with outcome `unknown`: every encoder version. |
| A unit of a package that is claimed, encoding, decided or attempted | Every direct claim. |
| A member of a package assigned to another person | Every direct claim by you. The export for machine 1 names it (class `central-assigned`). |

The queue owner publishes the modules that landed on RuleSpec main as
attempts with outcome `blocked` and no version, so they block every version.

## The rule for the signing workflow

**Third-party runs never pass `queue_id` or `queue_item_id` to the signing
workflow.** Those inputs belong to the queue dispatcher: with `queue_id`
set, the workflow skips its attempt budget (the check that a citation is not
encoded again too often), and the two inputs change the run's concurrency
group. A direct run passes `citation` and the other encode inputs only. The
direct claim, not those inputs, is what tells the queue about the run.

## Steps

1. Check the citation. This reads the branch with `git fetch` and writes
   nothing:

   ```text
   uv run axiom-encode queue --branch central-queue-state check \
     --citation <citation> --encoder-version <version> --person <login> \
     --git-remote https://github.com/TheAxiomFoundation/axiom-encode.git
   ```

   **`check` is a point-in-time read, not a reservation.** Exit 0 alone
   never reserves the unit: make the direct claim in step 2 before you
   encode. The command prints JSON and exits 0 only when `free` and
   `complete` are both `true`. It exits 3 when either is `false`, 1 when
   the check cannot run, and 2 on a usage error. Continue only when `free` is `true`: then the claim in step
   2 passes the same checks, and is refused only if something changed in
   between (`claims_open` must be `true` too). `complete: false` means that a list
   names only the queue's units, so `free` says nothing about a citation
   outside the queue: ask the queue owner to publish the lists with
   `--scope all`.

2. Claim the citation:

   ```text
   uv run axiom-encode queue --repo TheAxiomFoundation/axiom-encode \
     --branch central-queue-state claim --citation <citation> \
     --hold-hours 48 --encoder-version <version> \
     --machine <line> --person <login>
   ```

   The answer has `claim_id` and `request_id`. Keep both. The claim lasts
   `--hold-hours` (1 to 168, default 48). The claim checks everything in the
   table above in one commit. An answer `<citation> is not free: ...` names
   what blocks it: do not encode that citation. If the command gives no
   answer, send it again with `--request-id <request_id>`: you get the same
   claim, never a second one.

3. Dispatch the signing workflow for the citation. Pass no `queue_id` and
   no `queue_item_id` (see the rule above).

4. If the run takes longer than the claim, extend the claim before it ends:

   ```text
   uv run axiom-encode queue --repo TheAxiomFoundation/axiom-encode \
     --branch central-queue-state heartbeat \
     --claim <citation>=<claim_id> --hold-hours 48 \
     --machine <line> --person <login>
   ```

5. Report the result when the run ends:

   ```text
   uv run axiom-encode queue --repo TheAxiomFoundation/axiom-encode \
     --branch central-queue-state report <citation> --claim-id <claim_id> \
     --outcome <candidate|refused|blocked|unknown> \
     --signing-run <run id> [--candidate-pr <number>] \
     --machine <line> --person <login>
   ```

   | Outcome | When |
   | --- | --- |
   | `candidate` | The run opened a candidate pull request. |
   | `refused` | A gate refused the encode. |
   | `blocked` | The run reached the model but gave no usable result. |
   | `unknown` | You cannot tell what happened. |

   A report is an attempt. It is never taken back.

6. Release the claim instead only when the encode never reached the model:

   ```text
   uv run axiom-encode queue --repo TheAxiomFoundation/axiom-encode \
     --branch central-queue-state release <citation> --claim-id <claim_id> \
     --category <not-dispatched|run-stopped-before-model> \
     --machine <line> --person <login>
   ```

   The citation is free again at once.

## Attempts and holds

Your attempts reach the queue through the report of each claim (step 5).
Do not run `queue attempts publish` or `queue holds publish`: each replaces
a whole list that the queue owner keeps, and their guards refuse a list that
drops another party's rows. To keep a citation from every party for a while,
claim it. To hold it for longer, ask the queue owner to add a hold.

## When a claim expires

A claim with no report or release counts as an attempt with outcome
`unknown` two minutes after it ends. It then blocks every encoder version of
the unit, the units above it and the units below it. Its owner can still
report or release it. The queue owner can free it only after checking that
no signing run exists for it (`release ... --sweep --category
owner-sweep-no-run`). The queue owner runs the sweep by convention; the
command binds it to the gh login, and the branch history records who ran
it. `queue apply` never sweeps. If your run did reach the model
after all, report it even after a sweep: the report is recorded and blocks
the unit again.

## When the queue refuses

- `the list of direct claims fails its check or is missing`: stop. Do not
  encode, and tell the queue owner. A lost list is never read as empty.
- `this queue is closed; it moved to branch ...`: use that branch.
- An answer about a lease or an owner: you used a `claim_id` that is not
  yours, or on another citation.

See `docs/central-encode-queue.md` for the whole queue.
