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
  started and stopped, is blocked for every machine and every version. Only
  the queue owner requeues it. A unit on RuleSpec main or in an open
  pull request is never handed out.

## Install (once)

1. Clone `axiom-encode` (main) and run `uv sync --python 3.13 --extra dev`.
2. Check out `rulespec-us` (main), and `axiom-corpus` and `axiom-rules-engine`
   at the owner's commits; `cargo build --release --locked` the engine.
3. Log in with subscriptions only: `codex login` (ChatGPT) and `claude`.
4. Install the runtime of main (prepare as `docs/trusted-signing-supervisor.md`,
   "ChatGPT subscription generation", says). The one step that needs your
   password is this command; run it yourself, in your own terminal:

   ```text
   sudo .venv/bin/python scripts/provision_verification_supervisor.py \
     --destination /opt/axiom-verification-<version> \
     --supervisor build/axiom-encode-signing-supervisor \
     --site-packages <prep>/site-packages \
     --apply-root "$APPLY_ROOT" --eval-root "$EVAL_ROOT" \
     --corpus-release-root "$CORPUS_RELEASE_ROOT" --git /usr/bin/git \
     --encoder-origin-repository github.com/TheAxiomFoundation/axiom-encode \
     --encoder-commit <main commit> --encoder-git-root "$PWD" --install-pinned-codex-cli
   ```

   `<version>` is in `src/axiom_encode/__init__.py`; the roots are public keys.
5. Write `~/.config/axiom-encode/contributor.toml` (outside every git folder):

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

## Run

```text
export AXIOM_ENCODE_CONTRIBUTOR_CONFIG=~/.config/axiom-encode/contributor.toml
git -C <axiom-encode> pull
git -C ~/axiom-kit/rulespec-us fetch origin main && git -C ~/axiom-kit/rulespec-us checkout --detach origin/main
uv run axiom-encode contributor preflight     # checks only
uv run axiom-encode contributor run --dry-run # one batch, no model call
uv run axiom-encode contributor run           # the one command
```

`run` refuses to start when: the runtime or your checkout is not the signing
version (the version on `origin/main`); `rulespec-us` is not clean at
`origin/main`; an API key or provider variable is set (names are listed;
`--allow-env-names` starts anyway and still removes them for the runner); the
`gh` login is not `person`; the Codex login file is missing; another encode or
signing supervisor runs; the disk is nearly full; the lid is closed or the
battery is low. Then each batch (one unit per worker) is claimed, screened
(open PR or module on main: not encoded), run with `scripts/local_encode_runner/`
and reported. Results go to `results_root`; a summary prints at the end.

## When a batch stops

- **Usage, rate or auth limit.** A unit refused before the encoder started a
  run goes back. A limit that came after the start blocks the unit ("limit
  mid-attempt"); the owner decides. Wait for the reset, then `run` again.
- **Many timeouts.** Lower `workers`, close heavy programs, start again.
- **One check refused most of a batch.** Stop and report it (see below).
- **Ctrl-C:** started units are blocked, others go back. **The kit died:** run
  `contributor recover --run <run folder>` (the same rule).

## Publish candidates

```text
uv run axiom-encode contributor publish --run <results>/run-<stamp>
```

Per clean candidate with a passed review: a branch `contrib/<login>/<unit>`
on the newest main with only the module and test (origin must be
`TheAxiomFoundation/rulespec-us`), the review record for the PR body (one
reviewer call), and the push and draft-PR commands (`--push` runs them). For
an existing candidate branch: `contributor record --branch B --citation C --out F`.

## Report a refusal that looks wrong

1. `uv run axiom-encode contributor bundle --run <run folder> --out bundle.json`
   (outcomes and finding ids only; no source or module text).
2. Open an `axiom-encode` issue `Refusal looks wrong: <citation> <finding id>`
   with why the source supports the encoding, and `bundle.json`.

## Do not

- Edit generated bytes by hand (modules, tests, records).
- Change validators, prompts or the runner for now.
- Merge to main, dispatch a signing run, or approve your own candidate.
- Push to a candidate branch after its review record (it binds the bytes).
- Run a second encode, A/B or Codex session on the same login during a run.
