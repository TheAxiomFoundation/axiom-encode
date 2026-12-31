# Contributor encode queue

Run encodes on your own machine, on your own pool, from the central encode
queue (`docs/central-encode-queue.md`). Each unit goes to one machine and one
attempt. Your output is a candidate pull request in `rulespec-us`; signing and
merge trains stay with the queue owner.

## How the pools are split

- A unit belongs to one package, for example `income_tax-us-pa`. The queue
  owner assigns each package to one person (`queue policy --assigned-to`).
  The queue refuses a claim on a package of another person.
- Your packages have `one_attempt`: a refused unit, or a unit whose encode
  started and stopped, is blocked for every machine and every version.
  Requeue (`queue report --state ready --reason TEXT`) keeps the reason in the
  ledger and is refused for the assignee. Only `limit-before-verdict` units
  are requeued freely; a unit with a gate verdict needs
  `--override-one-attempt`, recorded as an override. A unit on RuleSpec main
  or in an open pull request is never handed out.
- The queue owner publishes a hold list (`queue holds publish`,
  `docs/central-encode-queue.md`, "Holds"). A held unit is never handed out.
  `queue holds show` prints the list. Update the kit before the owner's first
  publish: the publish marks `packages.json`, and a kit older than the hold
  list then refuses the whole queue.
- The queue owner also publishes the attempt list of machine 1, the owner's
  local chain (`queue attempts publish`, `docs/central-encode-queue.md`,
  "Attempts of machine 1"). A unit that machine 1 attempted, or a unit above
  or below it, is never handed out, and `publish` skips a candidate that
  machine 1 also has as a candidate. The same update rule applies: a kit older than the attempt list
  refuses the whole queue after the owner's first publish.

## Install (once)

The kit and the runner run on macOS only (the pinned Codex CLI archive is
`darwin-arm64`).

Install the runtime of the version in `src/axiom_encode/__init__.py` on
`origin/main`; `contributor preflight` prints it (`signing_version`). That and
the `COMMIT` command in step 4 are the source of truth. Example only: on
2026-12-14 the version was `0.2.2445`, encoder commit
`7051158e81942cfc0c381f9083d0be814f7c9632`.

A version bump on main does not force a new install. Preflight accepts an
installed runtime from the contributor runtime floor (`runtime_floor`,
`CONTRIBUTOR_RUNTIME_FLOOR` in `src/axiom_encode/encode_queue/kit.py`) up to
the signing version, and refuses a runtime outside that range. The floor does
not move with a version bump. It moves up only when a merged change makes the
output of an older runtime invalid or unsafe (for example a validator
false-positive fix, or a change to the runner's encode command), to the lowest
version that carries the change and that the provisioner can install. The
`Contributor runtime floor` workflow (`scripts/contributor_runtime_floor.py`)
finds both after each version bump. When the floor is behind, it writes one
warning on main that names the version and the pull requests, and it
succeeds, so main does not turn red; a manual run of the workflow fails
instead. A maintainer then opens the one-line floor pull request. A pull
request author declares `Contributor floor: raise` (or `none`) in the body
when the inference from `Validation effect` and the encode input files is
wrong, for example for a security fix.

The floor names a commit too: `CONTRIBUTOR_RUNTIME_FLOOR_COMMIT`
(`runtime_floor_commit`), the merge of the floor's version bump on main. The
bump's own commit declares the same version, but it lacks the pull requests
that landed between its base and its merge, so the version alone does not
identify a good runtime. Build the runtime from the merge commit (`COMMIT` in
step 4), never from the bump's own commit. Preflight reads
`runtime-attestation.json` in `<runtime_prefix>/python` as data. In your
`axiom-encode` checkout, after the fetch of `origin/main`, it refuses the
runtime when:

- the file is missing or unreadable;
- its version is not the folder version;
- its `axiom_encode.commit` is not a 40-hex commit;
- that commit is not on the first-parent line of `origin/main` (a bump's own
  commit is the second parent of its merge, so it is never on that line; a
  commit that the checkout does not know is refused too);
- that commit's own `src/axiom_encode/__init__.py` does not declare the
  attested version; or
- that commit does not contain the floor commit.

The provisioner writes the attestation only when it gets the `--encoder-*`
arguments of step 5. A runtime installed without them has no attestation and
is refused: install it again with those arguments, from `COMMIT`.
Preflight reports the commit as `runtime_attested_commit`. A floor raise moves both values: the
`Contributor runtime floor` workflow names the version and its merge commit.
Both local runners (the parallel runner that the kit starts, and the
serial runner) also refuse to start, before any unit runs, when the installed
runtime's `encode --help` does not name a flag that the runner passes. When preflight refuses your
runtime as older than the floor, install the runtime of main. Landing does not
depend on your runtime version: the signing run validates and signs the
candidate files with main's encoder, and your claims record the version of
your runtime.

1. Install `uv`, Rust (`cargo`) and the Go version that `go.mod` names. Clone
   `axiom-encode` (main) and run `uv sync --python 3.13 --extra dev`.
2. Check out `rulespec-us` (main), and `axiom-corpus` and `axiom-rules-engine`
   at the owner's commits. Build and bind the engine: in the `axiom-encode`
   checkout, in a shell that has `cargo`, and again after each change of
   `engine_ref`, run
   `uv run axiom-encode engine-bind --axiom-rules-engine-path <engine_path> --pin <engine_ref>`.
   `cargo build` alone is not enough: it writes no receipt, and an encode
   without one stops before the model call. No part of `engine_path` may be a
   symlink. Preflight refuses such an engine. Keep this checkout for the
   encodes: the program engine of step 4 needs its own when its pin differs.
3. Log in with subscriptions only: `codex login` (ChatGPT) and `claude`.
4. Prepare the runtime in a new folder `<prep>`, without sudo:
   - `VERSION` = the version on main; `COMMIT` =
     `git log -1 --first-parent --format=%H origin/main -- src/axiom_encode/__init__.py`
     (the merge commit of the version bump). Use this merge commit, not the
     bump's own commit: preflight refuses a runtime whose attested commit is
     not on main's first-parent line or does not contain
     `CONTRIBUTOR_RUNTIME_FLOOR_COMMIT`.
   - `<prep>/axiom-encode`: a clone of `axiom-encode`, detached at `COMMIT`,
     clean, with `uv sync --no-config --locked --python 3.13 --extra api --no-dev`.
   - `<prep>/site-packages`: staged from `<prep>/axiom-encode` with the
     commands of the "Install encoder" step of
     `.github/workflows/targeted-signed-reencode.yml` (`uv export` of the
     lock, three `uv pip install --target` calls, then the freeze check), with
     `site_packages=<prep>/site-packages` and `<prep>` in place of
     `$RUNNER_TEMP` for the other files.
   - `<prep>/axiom-encode-signing-supervisor`: in `<prep>/axiom-encode`, the
     production build of `docs/trusted-signing-supervisor.md`
     (`CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags='-buildid=' ...`),
     then copy the binary to `<prep>`; `--build-kind` must print `production`.
   - The program engine: a clean `axiom-rules-engine` checkout at the
     `axiom_artifact_rules_engine_ref` pin of `rulespec-us`
     (`.axiom/workflow-toolchain.toml`), built and bound with
     `uv run axiom-encode engine-bind --axiom-rules-engine-path <engine checkout> --pin <engine pin>`
     (`docs/trusted-signing-supervisor.md`, "Program engine").
5. Install the runtime. This is the one step that needs your password. Run it
   yourself, in your own terminal; never put it in a script or give it to an
   agent:

   ```text
   test ! -e /opt/axiom-verification-$VERSION && \
   sudo <prep>/axiom-encode/.venv/bin/python \
     <prep>/axiom-encode/scripts/provision_verification_supervisor.py \
     --destination /opt/axiom-verification-$VERSION \
     --supervisor <prep>/axiom-encode-signing-supervisor \
     --site-packages <prep>/site-packages \
     --apply-root "$APPLY_ROOT" --eval-root "$EVAL_ROOT" \
     --corpus-release-root "$CORPUS_RELEASE_ROOT" --git /usr/bin/git \
     --encoder-origin-repository github.com/TheAxiomFoundation/axiom-encode \
     --encoder-commit "$COMMIT" --encoder-git-root <prep>/axiom-encode \
     --install-pinned-codex-cli \
     --program-rules-engine-binary <engine checkout>/target/release/axiom-rules-engine \
     --program-rules-engine-commit <engine pin>
   ```

   The three roots are public keys; the queue owner gives them to you. Then
   check the install (no sudo): `runtime-attestation.json` in
   `/opt/axiom-verification-$VERSION/python` names `COMMIT` and `VERSION`, and
   `contributor preflight` passes (it checks the attested commit, and reports
   it as `runtime_attested_commit`).
6. Write `~/.config/axiom-encode/contributor.toml` (outside every git folder):

   ```toml
   machine = "<a label, not the host name>"
   person = "<your GitHub login>"
   runtime_prefix = "/opt/axiom-verification-<version>"
   corpus_path = "~/axiom-kit/axiom-corpus"
   corpus_ref = "<commit>"
   engine_path = "~/axiom-kit/axiom-rules-engine"
   engine_ref = "<commit>"
   rulespec_path = "~/axiom-kit/rulespec-us"
   results_root = "~/axiom-encode-contributor/results"
   [queue]
   repo = "TheAxiomFoundation/axiom-encode"

   [trust]  # public keys
   corpus_release_public_key = "<key>"
   apply_public_key = "<key>"
   eval_public_key = "<key>"
   ```
   You need write access to `axiom-encode` (queue branch `central-queue-state`)
   and `rulespec-us`.

### Corpus files

An encode opens the whole corpus release that `rulespec-us` pins: every
provisions file of every jurisdiction, not only the scopes of your units. It
stops before the model call when one is missing and cannot be placed. Git holds
only part of these files. `contributor preflight` places the missing ones in
`corpus_path`, from the local cache (`~/.axiom/corpus-cache`), from git, or
from R2 when you have a read credential file (never from `R2_*` variables), and
refuses the start when a file has no source. It warns when a file differs from
the release: a unit that reads such a file stops. It places files only when
nothing else refuses the machine. The encode itself sees neither the cache nor
the credentials, so run preflight, or this command, after you fill the cache:

```text
uv run axiom-encode corpus-fetch --corpus-path ~/axiom-kit/axiom-corpus \
  --rulespec-root ~/axiom-kit/rulespec-us --verify
```

It must exit 0 and report `0 skipped, 0 modified, 0 failed`. Preflight compares
present files by size only; `--verify` hashes them. No part of `corpus_path`
or `rulespec_path` may be a symlink, and the corpus checkout must be at
`corpus_ref`, the commit that `rulespec-us` pins. The release object
(`releases/<release>/<content_sha256>.json` in the corpus checkout) is not in
git either. Without R2 credentials, ask the queue owner for both: a bundle of
the missing files that you unpack into the cache is enough, because each file
is checked against the pinned release. You do not need the `sources` files.
More: [Corpus bytes outside git](corpus-bytes-outside-git.md).

## Run

```text
export AXIOM_ENCODE_CONTRIBUTOR_CONFIG=~/.config/axiom-encode/contributor.toml
git -C <axiom-encode> pull
git -C ~/axiom-kit/rulespec-us fetch origin main && git -C ~/axiom-kit/rulespec-us checkout --detach origin/main
uv run axiom-encode contributor preflight     # checks; places missing corpus files
uv run axiom-encode contributor run --dry-run # one batch, no model call, no queue write
uv run axiom-encode contributor run           # the one command
```

`run` refuses to start when: the runtime is older than the contributor
runtime floor or newer than the signing version (the version on
`origin/main`); its attestation is missing, names another version, or names a
build commit that is not on main's first-parent line, that declares another
version, or that does not contain the floor commit; your checkout is not the signing version, or does not contain the merge of that version's bump on `origin/main` (a checkout at a bump's own commit, a shallow clone, or a folder that git cannot read); `rulespec-us` is not clean at
`origin/main`; an API key or provider variable is set (names are listed;
`--allow-env-names` starts anyway and still removes them for the runner); the
`gh` login is not `person`; the Codex login file is missing; another encode or
signing supervisor runs; the rules engine is not at the pinned commit or
its binary has no receipt for it (setup, step 2); the pinned corpus release cannot be opened
([Corpus files](#corpus-files)); the disk is nearly full; the lid is closed or the
battery is low. Then each batch (one unit per worker) is claimed, screened
(open PR or module on main: not encoded), run with `scripts/local_encode_runner/`
and reported. Results go to `results_root`; a summary prints at the end.

Holds:

- `run` also refuses to start when the owner seeded or built one of your
  packages after the last publish of the hold list. Ask the owner to publish
  it again (`queue holds publish`). It refuses too when the hold list is
  damaged. If that seed or build, or the damage, comes during a run, the
  next claim is refused: the kit gives back the units that batch
  already claimed and stops, with the reason in the summary and in
  `kit-run.json`. Run the kit again after the owner's next hold publish.
- The kit reads the hold list again after the claim, right before the units
  are marked `encoding`. A unit that was held since its claim is not encoded:
  it is reported `blocked` with category `queue-hold`, and the kit prints
  `held, not encoded: <unit> (<hold>)`. That is not an attempt. The unit is
  claimable again when the owner removes the hold and publishes the list.
  The run record (`kit-run.json`) lists such units under `held`, and the
  batch outcomes count them as `held`.
- If the hold list cannot be read, or the queue does not take the kit's
  report of a held unit, the kit releases the batch and stops. If the queue
  refuses the report of one held unit (the hold was removed in between), the
  kit releases that lease and does not encode the unit; the run record lists
  it under `released`, and the outcomes count it as `released`.
- `run --dry-run` prints `held, not previewed: <unit> (<hold>)` for each held
  unit that a claim passes over.
- The attempt list of machine 1 has the same checks. `run` refuses to start
  when it is damaged or was not published again after a seed or build. The
  kit reads it again right before the encode: a unit that machine 1
  attempted since its claim is released, not encoded, and is not an
  attempt. The kit prints `attempted on machine 1, not encoded: <unit>`; the
  run record lists it under `attempted`. If the list cannot be read, the kit
  releases the batch and stops.

## When a batch stops

- **Usage, rate or auth limit.** Before the encoder started a run: the unit
  goes back. After: blocked as `limit-before-verdict` or `limit-after-verdict`.
- **Many timeouts:** lower `workers`. **One check refused most of a batch:**
  stop and report it (see below).
- **A unit ended as `unknown`:** the runner did not recognise how its encode
  ended. The unit is blocked and the run stops after the batch; the message
  names the encode status. Report it before you run again. (A validated
  module that only defers its outputs, encode status
  `standalone_deferred_only`, is recorded as `deferred_module`; a
  gate-clean module that proves the unit encodes nothing, encode status
  `standalone_non_computational`, as `non_computational`. Neither is
  `unknown`.)
- **Ctrl-C, or a crash** (then `contributor recover --run F`): started units block.

## Publish candidates

```text
uv run axiom-encode contributor publish --run <results>/run-<stamp>
```

A candidate that is on the hold list now is not published; the kit prints
`not published, on the hold list`. Per other clean candidate with a passed
review: a branch `contrib/<login>/<unit>`
on the newest main with only the module and test (origin must be
`TheAxiomFoundation/rulespec-us`), the review record for the PR body (one
reviewer call), and the push and draft-PR commands (`--push` runs them). For
an existing candidate branch: `contributor record --branch B --citation C --out F`.
The branch's worktree is `<rulespec-us checkout>-contrib-<login>-<unit>/rulespec-us`:
the reviewer reads only a checkout folder with that last name.
`<unit>` is the citation with hyphens; a long one is cut and ends in a digest.
When the review does not pass, is only partial, or gives no verdict (for example
because the Claude login is missing), the kit removes that worktree and its local branch
and keeps the record files in `<run>/review-records/`. A second publish of the
unit from that run then stops: send the files that the message names to the
queue owner, who decides on another review. After the owner's yes, move those
files to another folder (delete nothing) and publish again.

## What happens after publish

The queue owner reads the published branches with
`scripts/contrib_branch_intake.py` (code:
`src/axiom_encode/encode_queue/contrib_intake.py`). It reads with git only
(no GitHub API call) and never writes to a branch or to `rulespec-us`:

```text
gh pr list --repo TheAxiomFoundation/rulespec-us --state open \
  --search head:contrib/ --json headRefName,isCrossRepository,body \
  --limit 200 > bodies.json        # one call; or give --review-record files
uv run python scripts/contrib_branch_intake.py --rulespec <rulespec-us checkout> \
  --out <intake inbox> --seen <intake state folder> --pr-bodies bodies.json \
  --corpus-ref <ref> --corpus <ref>=<path> --login <login> --program <program>
```

- `--corpus REF=PATH` must give the same path as the intake's own config
  entry for that ref.
- `--program` sets `program` for every unit of the run: run once per package
  (with `--login`). Without it, `program` is a program name that is a whole
  word of the citation, else `other`.
- The script fetches `main` and `contrib/*` (into `refs/axiom-contrib-intake/`)
  and prints one line per branch: `accepted`, `harvested` (the same bytes are
  already in `--out` or a `--seen` folder; nothing is written) or `refused`
  with the reason.
- A git, YAML or encoding error in one branch refuses that branch only. Exit 0:
  no branch refused; 1: a branch refused; 2: the run stopped (failed fetch,
  wrong origin, bad arguments, or a failed write to `--out`).

A branch is refused unless all of these hold:

1. Its commits beyond `origin/main` are one line of non-merge commits on a
   base that is an ancestor of `origin/main`.
2. Its change set is exactly one added module and its added companion (the
   admission scope rule of the promotion lane). Any change to
   `.axiom/index/provisions_to_rules.json` is refused, as in the lane;
   `publish` never changes the index.
3. Both files are regular files (mode `100644`): no symlink, gitlink or
   executable. Neither is on `origin/main`.
4. The module has `source_verification.corpus_citation_path` and
   `source_sha256` and at least one rule.
5. Exactly one passed review record binds these exact bytes. The record's
   citation is the module's own `corpus_citation_path`, the module is at that
   citation's RuleSpec path, and the branch name is the one `publish` gives it.
6. The corpus ref is known: from a `--bundle` that lists the unit as clean,
   else `--corpus-ref`.

The contributor's review record is not signed. Here it is only a prefilter
that binds the bytes, not review evidence: the owner's own reviewers still
review every unit. The script writes no review record to `--out`, so the
intake never imports the contributor's record as an earlier review.
`intake.json` keeps only its digest and status (`prefilter_review_status`).

Per accepted branch the script writes:

- `<out>/<key>/unit.json`: the intake's unit fields, key
  `<short>.<module sha256[:12]>`. `base` is the `origin/main` commit of the
  run, so the review builds on the current main, as promotion admission
  requires. `source` is `null`: the reviewer resolves the source text from
  `corpus` at `corpus_ref`. `unit.json` is written last.
- The module and companion bytes at `<generated>.yaml` and
  `<generated>.test.yaml`.
- `<out>/<key>/intake.json`: branch, login, head, the branch's own base
  (`branch_base`), main, `source_sha256`, and the review record digest and
  status.

The local intake does not read `--out` by itself. The owner must change it:

1. Fetch `main` in the intake's own rulespec-us clone before each import, so
   that it has each unit's `base`.
2. In the harvest, read `<inbox>/*/unit.json`. Skip a unit whose key is
   already in the intake state.
3. Check the SHA-256 of `<generated>.yaml` and `<generated>.test.yaml`
   against `primary_sha256` and `companion_sha256`.
4. Skip a unit whose `path` or `companion` is in the tree of `base`, and a
   module with no rules.
5. Import earlier records of the same bytes as for the intake's own units,
   then write `unit.json` into the intake state, last.
6. Decide what happens when one citation comes both from an own run and from
   a contributor branch: the keys differ, so both units would exist.

## Report a refusal that looks wrong

1. `uv run axiom-encode contributor bundle --run <run folder> --out bundle.json`
   (outcomes and finding ids only; no source or module text).
2. Open an `axiom-encode` issue `Refusal looks wrong: <citation> <finding id>`
   with why the source supports the encoding, and `bundle.json`.

## Do not

- Edit generated bytes by hand, or change validators, prompts or the runner.
- Merge to main, dispatch a signing run, or approve your own candidate.
- Push to a candidate branch after its review record (it binds the bytes).
- Run a second encode, A/B or Codex session on the same login during a run.
