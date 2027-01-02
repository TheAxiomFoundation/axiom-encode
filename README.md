# Axiom Encode

AI-assisted Axiom RuleSpec encoding infrastructure. This repo owns the automation layer for turning source legal text into jurisdiction-repo `*.yaml` RuleSpec artifacts and validating them with `axiom-rules-engine`.

## What this does

`axiom-encode` sits between the corpus and the jurisdiction rules repos in
the Axiom pipeline:

```
axiom-corpus (signed source releases)
  → axiom-encode (model generation + compile/proof/oracle gates)
  → rulespec-* repos (RuleSpec YAML + companion tests + signed apply manifests)
```

Given a citation (for example `26 USC 32(a)(1)`), it resolves the exact
provision text from the signed corpus release pinned by the target RuleSpec
checkout, prompts a model to draft the RuleSpec encoding, and only applies
output that passes the validation gates: RuleSpec compilation, proof-tree
validation against release-bound source text, companion tests, and oracle
comparisons where configured. Applies are recorded as signed manifests under
the target repo's `.axiom/encoding-manifests/`.

A checkout whose `.axiom/toolchain.toml` still declares the legacy
commit-ref schema (a repo mid-migration to signed-release pins) fails
current `axiom-encode` toolchain validation by design; the legacy file's
`axiom_encode_version` field names the encoder release that matches it.

## Who runs this

The Foundation team, on its supervised encoding runtime: generation runs on
operator-controlled compute, and the migrated jurisdiction repos require
RuleSpec content changes to carry the signed encoding manifests this
pipeline produces. The chartered admission model — where generation runs,
what gets signed, and what CI is allowed to do — is
[axiom-encode#1192](https://github.com/TheAxiomFoundation/axiom-encode/issues/1192).

**Local contributions:** personal Codex generation works, but a locally
validated draft alone does not satisfy the current US apply-manifest guard.
The selected contributor path is **enrolled producers**: generation runs on
an authenticated supervised runtime, whose host-held producer key signs
generation evidence; the notary verifies that evidence and signs acceptance
under the approved [v33 design](docs/notary-admission-design.md).
Repository write access and a verification-only supervisor do not enroll a
producer. See the [local contribution admission work plan](docs/local-contribution-admission.md)
for enrollment, host custody, revocation, and the deployment prerequisites.
These documents do not enable admission; the existing US guard remains in
force until the notary is implemented and activated for that repository.

Signed re-encodes run centrally through this repository's
[`targeted-signed-reencode.yml`](.github/workflows/targeted-signed-reencode.yml),
behind the `production-signing` environment approval. The former key-migration
and reusable caller-signing lanes were retired on 2026-10-14; jurisdiction
repositories do not receive signing keys. See
[signing deployment and secrets discipline](docs/trusted-signing-supervisor.md#workflow-deployment-and-secrets-discipline).

If you are not running the supervised pipeline, you generally do not need
this repo:

- **Use the encodings** — consume published RuleSpec from the `rulespec-*`
  repos and the signed corpus releases they pin.
- **Contribute sources** — scrapers and corpus ingest live in
  [axiom-scrapers](https://github.com/TheAxiomFoundation/axiom-scrapers) and
  [axiom-corpus](https://github.com/TheAxiomFoundation/axiom-corpus).
- **Report problems** — a wrong or missing encoding is an issue on the
  relevant `rulespec-*` repo; fixes route through the supervised pipeline.

## Installation

```bash
uv sync --locked --extra dev
```

This installs exactly what `uv.lock` pins, including the test and lint tools.
CI builds its test environment with `uv sync --locked --python 3.13 --extra dev`.
Without [uv](https://docs.astral.sh/uv/), create and activate a virtualenv,
then `pip install -e ".[dev]"`, which resolves the latest compatible releases
rather than the locked set.

## Usage

For contributor enrollment development, the [producer-lineage diagnostics](docs/producer-lineage-preflight.md)
check repository write eligibility and authenticated lineage under explicit
public trust inputs. They do not enroll a runtime or grant admission; the
current RuleSpec manifest guard remains in force.

The [notary contributor package](docs/notary-contributor-package.md) describes
the v33 enrolled-producer implementation, external signing/publication services,
CI integration and the custody and pilot evidence required for activation. Its
[deployment runbook](deploy/notary/README.md) includes contributor commands.

```bash
axiom-encode encode "26 USC 32(a)(1)" \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --policy-repo-path ~/TheAxiomFoundation/rulespec-us \
  --axiom-rules-engine-path ~/TheAxiomFoundation/axiom-rules-engine \
  --output /tmp/axiom-encode-encodings \
  --apply

axiom-encode validate ~/TheAxiomFoundation/rulespec-us/us/statutes/26/32/a/1.yaml \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --axiom-rules-engine-path ~/TheAxiomFoundation/axiom-rules-engine
axiom-encode proof-validate ~/TheAxiomFoundation/rulespec-us/us/statutes/26/32/a/1.yaml \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus
axiom-encode test \
  --root ~/TheAxiomFoundation/rulespec-us/us \
  --axiom-rules-engine-path ~/TheAxiomFoundation/axiom-rules-engine
axiom-encode inventory --root ~/TheAxiomFoundation/rulespec-us
```

`encode` validates generated output in a temporary overlay of the canonical
RuleSpec checkout before applying it. Standalone `validate` and
`proof-validate` accept only files inside that checkout; generated files under
the output directory are not a second validation layout.

`test --root` accepts exactly one jurisdiction content root in the canonical
`rulespec-<country>/<jurisdiction>` layout. Cross-country imports require an
explicit `--rulespec-dependency-root` pointing to the canonical country
checkout; ambient environment and sibling checkout discovery are not used.

### Engine pin differentials

Bind both engine checkouts with `engine-bind --axiom-rules-engine-path <checkout>
--pin <40-hex-ref>` first. The differential requires verified binding receipts,
checks each checkout's HEAD independently, and does not change a policy pin:

```bash
axiom-encode engine-pin-diff --root /path/to/rulespec-dk/dk \
  --old-engine /path/to/old-engine --old-engine-ref "$OLD_REF" \
  --new-engine /path/to/new-engine --new-engine-ref "$NEW_REF" \
  --as-of 2026-10-27 --out-dir /path/to/evidence
```

Optional positional paths are relative to `--root` and select modules, companion
files, or directories. Cross-country imports use `--rulespec-dependency-root`;
composition modules also require `--axiom-compose-path`. Each engine compiles its
own artifacts through the validation pipeline. Companion requests reuse the
`test` request builder and preserve all outputs together, in Explain and Fast.
Parameter-only expectations retain `test`'s shared parameter evaluator and are
recorded separately as `companion_parameters`, not represented as runtime-derived
outputs. They reuse translated flat inputs, including table rows; parameter
errors never replace runtime outcomes, and parameter changes have an independent
DIFF comparison even alongside an expected derived refusal.
Boundary probes inventory dated single-version derived rules, including the
engine's top-level `formula` shorthand, and query the day before, the day of,
and the day after each effective start and end. They prefer a direct or
dependent-output companion; missing companions are marked `no_case`.

Boundary periods retain their original duration; inputs and relations move by
the same day delta. Current-period probes run Explain on both engines: months
use calendar months, tax years retain their fiscal start, benefit weeks retain
their weekday, and custom periods tile the original duration from its start.
Calendar periods are finalized before translating input and relation intervals,
preserving their coverage when month or fiscal-year lengths change. Date-valued
facts are not changed. Published requests and independently compiled artifacts
live under `--out-dir`, outside `--root`'s repository and every
`--rulespec-dependency-root` checkout. Compilation uses a fresh private temporary
directory under the system temporary directory, removed afterward. The command
rejects a symlinked output directory or any symlink inside an existing output directory, and creates output
without following links.

`report.json` retains refs, binary digests, module blob SHAs, requests, values and
errors. `report.md` lists classification counts and every non-PASS comparison.
Only a precisely identified out-of-window formula refusal is expected, and only
after an old success or an old date refusal at the same period start (a dated
parameter with no value yet, or another rule with no formula version); companion
cases affected this way are flagged for encoder repair. Matching missing-input
refusals count as incomplete coverage. DIFF, new-engine PARITY_BREAK, and
incomplete preparations or executions exit nonzero.
Old-only parity breaks are evidence, not a migration gate. Do not move a pin
with an unexplained on/after-start outcome change or new Explain/Fast disagreement.
Cross-pin classification uses Explain as the established companion-runner
baseline; each engine's Explain/Fast comparison and all four raw outcomes are
retained, so an old Fast defect alone cannot turn into a blocking migration diff.

Git probes for RuleSpec checkout identity and configuration use a 10-second
timeout per attempt and retry once on timeout. On loaded hosts, set
`AXIOM_ENCODE_GIT_PROBE_TIMEOUT_SECONDS` to a finite positive number of seconds
up to 300 to change that budget. Identity checks reject checkout admission after
exhausted timeouts or Git launch failures. Configuration-discovery failures disable
caching, so each inspection performs fresh identity checks. Invalid timeout
values are rejected before Git is launched.

`encode` resolves the requested citation to exactly one active
`corpus.provisions` row before model generation. Each RuleSpec checkout must
pin one signed release object in `.axiom/toolchain.toml` through
`[toolchain].axiom_corpus_release` and
`[toolchain].axiom_corpus_release_content_sha256`, and bind the exact raw bytes of the
canonical `known-validation-gaps.yaml` through
`[toolchain].validation_waiver_set_sha256`. Corpus-backed commands require an
explicit canonical local `axiom-corpus` checkout and an authenticated signing
broker initialized from the protected three-root config. The corpus-release
root comes only from that broker, never from the environment. Commands verify
`releases/<name>/<content_sha256>.json` and authorize artifacts only through its
signed `content.artifacts` inventory; there is no mutable `current` release,
directory-scan authorization, legacy layout, ambient checkout discovery, or
remote corpus resolver. Multiple matching active
rows are rejected as ambiguous. If the named release or an unambiguous provision
is unavailable, encoding stops before calling a model. Supabase run/session sync
is a separate telemetry feature and never supplies legal source text.

For enacted amendments, request the principal provision with amendment and
commencement evidence attached from the pinned corpus release. See
[Encoding enacted amendments before commencement](docs/amendment-encoding.md)
for the dated-version pattern, the exact discovery metadata ingest must supply,
and blockers for direct amending-provision requests with unresolved context.

A corpus checkout that keeps its bytes outside git (`.axiom/corpus-locks/`) gets
the pinned release's provisions placed on binding, each file verified against the
release's sha256 and placed only where the checkout's own lock pins those bytes;
`axiom-encode corpus-fetch` does the same explicitly. See
[docs/corpus-bytes-outside-git.md](docs/corpus-bytes-outside-git.md).

`encode` defaults to `--backend codex` with `gpt-6-luna`. Each section gets
up to two validator-rejected generations on that model, then one generation
with `gpt-6-sol`; use
`--escalate-after`, `--escalation-model`, or `--no-escalation` to override that
policy. Pass `--model gpt-6.1-sol --escalation-model gpt-6.1-sol` to select
GPT-6.1 Sol explicitly. The same default reaches `eval` and
`eval-source` (default runners `claude:opus` and `codex:gpt-6-luna`; `--runner`
replaces the whole list, so pass `--runner claude:opus --runner
codex:gpt-6.1-sol`) and the Codex reviewer (`AXIOM_ENCODE_REVIEWER_CLI=codex`,
or the fallback when the Claude CLI is missing; set
`AXIOM_ENCODE_REVIEWER_CODEX_MODEL=gpt-6.1-sol`). Model availability depends on
the signed-in account and Codex CLI; an actual account rejection includes
guidance for selecting an available model. Claude/Fable capacity is reserved
for orchestration, gating, and review rather than YAML generation. The Codex
backend authenticates through the Codex CLI's `~/.codex/auth.json`
(created by `codex login`, or an `OPENAI_API_KEY` recorded there); `CODEX_HOME`
overrides the directory and `OPENAI_API_KEY` in the environment also satisfies
the check. When neither is present `encode` stops with a clear error before
starting a run. Other backends stay available explicitly with
`--backend claude`, `--backend claude-api` or `--backend openai`. Without
`--model` and `--escalation-model`, both Claude backends use `claude-opus-5-6`
for each. Both put every context file whole in the prompt and stop if a copy
changed after it was prepared; `--backend claude` runs the Claude CLI without
tools and sends the prompt on standard input. It ends with a clear error when
there is no `claude` program on the run's `PATH`, or when the CLI returns no
completed answer.

`encode` verifies the pinned corpus release before it starts a run. A protected
run gets the trust roots from its attached signing broker. Without a broker,
pass the public roots on the command line for a verification-only local run,
as `axiom-encode ci` does:

```bash
uv run axiom-encode encode us/statute/26/1 \
  --corpus-path ../axiom-corpus \
  --axiom-rules-engine-path ../axiom-rules-engine \
  --policy-repo-path ../rulespec-us \
  --corpus-release-public-key "$AXIOM_CORPUS_RELEASE_PUBLIC_KEY" \
  --apply-public-key "$AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY" \
  --eval-public-key "$AXIOM_ENCODE_EVAL_SIGNING_PUBLIC_KEY" \
  --no-sync
```

The three values are the public keys in the repository's Actions variables of
the same names; the encoder never reads them from the environment itself.

An `encode` without `--apply` leaves a candidate that a reviewed-candidate
promotion signs as it is. So the encoder binds it before validation and review:
it sets `module.source_verification.corpus_citation_path` and `source_sha256`
to the resolver's attested values by a minimal text edit (only those lines; no
YAML re-dump) and prints `source_binding=bound`. A candidate it cannot bind (it
names another source, or the block is in flow style or uses anchors) fails the
try and ends with `outcome=source_unbound`; it is not a clean candidate. The
prompt is unchanged: the model does not have to copy the digest. Bind an older
candidate with `axiom-encode bind-source-verification --expect-source-sha256`
([docs/reviewed-pr-promotion.md](docs/reviewed-pr-promotion.md)).
This run conveys no signing capability. It refuses `--apply`, and it refuses
to start when a signing broker is attached, `AXIOM_ENCODE_TRUSTED_RUNTIME=1` is
set, or it runs in CI (`GITHUB_ACTIONS=true` or `CI` set). Without a broker and without these keys, `encode` stops with
`A protected signing broker is required to verify the pinned corpus release
object`.

The generalist reviewer runs the `claude` CLI (or the `codex` CLI fallback) on
the signed-in subscription. Only in the verification-only local run above,
and only when no signing broker is attached, the trusted runtime is off and
the run is not in CI, the encoder resolves the reviewer binary from your
`PATH` and starts it with a small allowlisted environment:
your account home and user name, the per-user `TMPDIR`,
`CODEX_HOME`/`CLAUDE_CONFIG_DIR` when set, and your `PATH` in the same order
(relative entries made absolute), so an `#!/usr/bin/env node` launcher finds
the same `node` as in your shell, followed by the reviewer binary's directory
and the system directories. API keys and other ambient variables are not
forwarded. `--backend claude` starts the `claude` CLI in the same environment
under the same conditions. Every
other run, including a run under the verification supervisor of #1622, keeps
the sandboxed reviewer environment unchanged. If no reviewer CLI can start,
the run prints `generalist_review=error reviewer_unavailable: ...` and records
a failed review; it does not skip the review silently. Run `claude` or
`codex login` once before a local encode. Broader local setup is tracked in
#1622.

Use `encode --codex-reasoning-effort high` to select Codex's reasoning effort
for every generation and retry. The default is `low`; the value is passed as
Codex's `model_reasoning_effort` config setting and recorded in the generation
trace. Other backends ignore this option. Available effort values depend on
the selected Codex model.

`proof-validate` checks explicit RuleSpec proof trees without reviewers or
oracles. Proof atoms must cite immutable release-bound corpus text or an
explicit hashed RuleSpec import; mutable source-claim references are rejected.
Strict proof validation is enabled per file with
`module.proof_validation.required: true`.

`inventory` counts checked-in RuleSpec files in the exact canonical country
checkout passed to `--root`, separating source/provision encodings from
composition modules and reporting rule-kind totals. It does not discover
sibling repositories. Use `--json` when feeding the current inventory into
status reports or dashboards.

### Work review findings into a module that passes the checks

`encode` can start from a repair candidate: a RuleSpec file and its companion
tests, named by the four `--repair-candidate-*` options. A candidate that passes
the checks comes back as it is. No model runs, `--review-findings` have no
effect, and the log prints `review_findings=no_effect`. To have the findings
worked in, add `--generate-from-repair-candidate`:

```bash
axiom-encode encode <citation> <usual runtime options> \
  --review-findings findings.txt \
  --repair-candidate-root <root> \
  --repair-candidate-path <path> \
  --repair-candidate-rulespec-sha256 <sha256> \
  --repair-candidate-tests-sha256 <sha256> \
  --generate-from-repair-candidate
```

The first try then calls the model with both files and the findings. The prompt
says that the files pass the checks; the run does not check that first, so use
the switch for such a candidate only. The encoder lays the answer over the
candidate, validates the result in full, and prints `repair_candidate_changes:`
with each rule, input, test case or other part that differs. What the answer
leaves out stays as it was, also a deferred output that is named like a rule;
only a stated removal takes something away: `repair_remove: true` for a named
item, null for another key. A candidate that the encoder could not give back
whole, because names do not tell its parts apart, or whose source block it
cannot bind, is refused before the model runs. The encoder also refuses an
answer that equals the candidate. Quotes around a number or a date, white space,
comments, the order of named items, the source hash, the import hashes and what
the encoder itself edits in every answer are no difference. After such an
answer, or after one that it cannot lay over the candidate, the next try starts
from the candidate again. The encoder can write both files anew, so their
comments can be lost. The switch is not available with `--apply`,
`--repair-candidate-tests-only` or `--replace-rulespec-path`.

In such a run, a rule whose start alone changes can come as a short answer:

```yaml
format: rulespec/v1
rules:
- name: first_rate
  repair_start: '2025-04-01'
  repair_start_proof:
    corpus_citation_path: <bound amendment document>
    excerpt: <the words that date this paragraph>
```

The encoder keeps every other word of the rule, an old proof of its start
included. It sets the start of the rule's one version and adds the quote as an
`effective_period` proof, which the proof check then reads in the cited
document. A rule that the answer does not name keeps its start. The encoder
refuses the answer, and names the rule, when the rule has more than one version
or is not in the candidate, when the proof is missing, when the day is not a real
one written as `YYYY-MM-DD`, when the answer says anything else about the rule,
and when `repair_start` comes in any other run.

A short answer is also refused when its own `rules`, or those of the candidate,
hold a YAML anchor, an alias or a merge key (`<<`), because one line can then
belong to several rules. For a candidate that an earlier try of the run wrote, the
text that the model sent decides, not the staged copy with its anchors written
out. Write the whole rule in that case; the prompt of a try on such a candidate
doesn't offer the short form.

In such a run the encoder refuses every answer that has two sections for one
file, every answer that writes its rules as one mapping, without a dash before each
rule, and every answer whose module writes a key twice in one mapping; for the key
it names both values. In a short answer a key that a merge brings in counts too.
Repeated keys in the companion test file are not looked for here.

The log (`repair_start:first_rate:2024-01-01->2025-04-01`) and `repair_starts` in
the run's `pipeline_repairs` record name each rule that a short answer moved. A
rule written whole with another start is not among them. When a later try writes
a moved rule whole, its entry stays; `start_now` or `quote_now` in it says what
stands there if the start or the quote is no longer the recorded one. A rule that a
try removes loses its entry. A new short answer for the same rule removes the proof
entry of the earlier one only if nobody changed it. No check proves that the quote
dates the rule's own paragraph: read that for each moved rule.

### Encode a register page in a new module

A `<jurisdiction>/rulemaking/...` page (a Federal Register document, a state
register notice) has no default module path, so `encode` stops at it. To
re-encode a module that is built on such a page, name it with
`--replace-rulespec-path`. For a page that no module cites, add
`--new-rulemaking-module`:

```bash
axiom-encode encode <jurisdiction>/rulemaking/... <usual runtime options> \
  --new-rulemaking-module
```

The module goes to the path that the citation gives,
`<jurisdiction>/policies/rulemaking/...`. In doubt the switch stops:

- The page's own corpus row must state one first day in force, in `effective_date`
  or `effective_start`; a `_month_only` field beside it must fit. No row of the
  document may say in `document_subtype`, `document_type`, `rule_status`, `status`,
  `type` or `action` that something is proposed. A value there must be text of plain
  letters, digits, blanks and common signs, with no hyphen at the end of a line. One
  exact `document_subtype` is an exception:
  `state_register_emergency_and_proposed_rule_notice`, an emergency rule in force that
  the same notice proposes as a permanent rule. The switch reads no
  title and no text for this. Whether the document is in force remains a question for
  the judge who reads the encoding.
- No module, companion test or manifest may stand at the path, and no rule file of
  the checkout may cite the page, a page under it or a citation above it. A rule
  file that can't be read or is longer than 10 MiB stops the switch, and so does an
  unclear citation with the word "rulemaking" in it.
- With `--apply`, the draft may bring these three files only. Right before the first
  one is created, the switch looks for both again. Each file is written whole under a
  private name and then gets its own name only where nothing is, the manifest last.
  Right before that, the earlier files are read again. No other file is replaced or
  deleted.
- If the installation fails, its files stay and the message names them; the next run
  stops at them, also after a killed run. Look at each file by hand, and delete it only
  if nobody else has changed it. A killed run can also leave a file whose name begins
  with a dot and ends in `.part`. It is no rule file and can be deleted.

Run one `encode` at a time in a checkout.

## Run telemetry and repair manifests

`axiom-encode encode` records each completed eval-backed run in the local
encoding DB and creates a linked SDK-style session with
`session_id=encode-<run_id>`. The session stores concise request/result/outcome
events, issue events when the final workflow fails, token counts, model, cwd,
and `axiom-encode` version so the public ops dashboard can show run health and
session telemetry from the same encode path.

When Supabase write credentials are configured, `encode` syncs the run and
checks the session for publication on the public dashboard.

```bash
export AXIOM_ENCODE_SUPABASE_URL=...
export AXIOM_ENCODE_SUPABASE_SECRET_KEY=...
axiom-encode encode "26 USC 32(a)(1)" \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --policy-repo-path ~/TheAxiomFoundation/rulespec-us \
  --axiom-rules-engine-path ~/TheAxiomFoundation/axiom-rules-engine \
  --output /tmp/axiom-encode-encodings
```

The command prints `supabase_sync=run+session` when both records are uploaded.
If the credentials are missing, a `WARNING: run ... was NOT synced` line goes to
stderr — the run will not appear on the ops dashboard until reconciled. Use
`axiom-encode sync-agent-sessions --session encode-<run_id>` to replay a
single local session sync. Without `--session`, the command checks every
session with a non-empty encoder `run_id`. A folder or version alone never
qualifies a session.

Both paths [check the complete session](docs/local-run-telemetry-sync.md#encoder-session-uploads)
before uploading any part of it. They clear the working directory and replace
local paths and email addresses. If a check fails, `encode` warns and prints
`supabase_sync=run` when the run row succeeded. Its exit status is unchanged.

The run row goes through the same scrub and the same check, but it is always
sent, because the dashboard counts runs by it. A text that still fails the check
is replaced by `<withheld: ...>` with the kind of finding,
and a module that fails becomes empty. The row lists those
fields in `outcome.withheld_text`, and `encode` prints a `run_text_withheld=`
line to stderr. Neither shows the text.
[Which fields can hold free text](docs/local-run-telemetry-sync.md#run-rows)
is documented with the check.

`sync-transcripts` and the `sync-agent-sessions --all` option have been removed.
`transcript-stats` still reads the local transcript database.

Because automation often runs in throwaway checkouts (where the local encoding
DB is deleted with the workspace), the signed apply manifests committed under
`.axiom/encoding-manifests/` in each rulespec repo are the durable record of
applied encodings. Reconcile Supabase with them at any time — the sync is
idempotent (rows are keyed by the manifest's original run id) and uses
`data_source=apply_manifest`:

Run `sync-applied-runs` under the same protected signing supervisor and three-root
configuration used by apply. Verification-only invocations omit signer
descriptors. Add `--dry-run` to preview.

The sync scans canonical country checkouts, not retired flat jurisdiction
repositories, and verifies every manifest against the configured Ed25519 public
key before using it as telemetry evidence. Verification never requires access
to private signing material.

Failed encode runs write a sibling `*.repair.json` file next to the generated
RuleSpec candidate. That manifest includes the run ID, session ID, citation,
trace path, generated output path, and actions for inspecting the trace,
and rerunning the same citation. The manifest does not include a manual repair
action; live RuleSpec changes should come from a new encode run. When
`--apply` validates and applies cleanly, the final outcome is successful even
if standalone validation failed before the generated file was checked in the
policy-repo overlay, and no repair manifest is written.

When a generated `source:` or `excerpt:` value has an unquoted `:` that YAML
rejects, the eval-time repair puts that one value in quotes and the eval result
records it. `auto_repaired_unquoted_source_scalars` lists each quoted line (for
example `excerpt:102`, the line number when the encoder quoted it) and
`generated_output_repaired_by_encoder` is `true`. The two fields are set
together, and both are absent when the repair did not run.
`generated_output_sha256` is then the digest of the repaired file. The encode
outcome (`encoding_runs.outcome_json` in the local database, `outcome` in the
synced table) copies both fields. The `--apply` repair of
the same class writes its own lines under the same outcome key, without the
flag. Signed eval-suite verdict evidence includes both fields of the eval
result, so a persisted result whose record was deleted or changed fails suite
admission.

The record covers the edits of one invocation only. It does not follow the
file. A retry that keeps or overlays an earlier attempt's RuleSpec file (a
tests-only repair, an accepted `--repair-candidate-root` candidate, a repair
overlay) starts with no entries, although the file can hold quotes that the
earlier attempt added. A repair-overlay retry parses the model's new output
before this repair runs, so there the repair does not quote that output: an
unquoted `:` fails the overlay and the retained candidate is restored. An eval suite never retains a candidate, so the record
of a suite result covers every quote that this repair added to its file. Absent
fields mean only that this repair did not run; other deterministic repairs do
not set them. The result keeps no copy of the text before the repair. The
`claude` and `openai` traces hold the model's response text and the `codex`
trace holds its event stream. The `claude-api` trace is metadata only, so a
`claude-api` run keeps no pre-repair text.

## Applying generated RuleSpec

Generated concept names are reviewed against the naming contract in
[`axiom-rules-engine/docs/concept-naming.md`](https://github.com/TheAxiomFoundation/axiom-rules-engine/blob/main/docs/concept-naming.md):
fragment patterns, the upstream-concept rule, and lowercase acronym tokens
with uppercase reserved for source-stated legal designators (the name lint
rejects accidental mixed case; all-uppercase tokens pass it, so casing is a
review item). `encode --apply` does not update the display acronym
registries described in the contract's Acronyms section; new acronym tokens
are flagged in review and closed by registry updates or an owned follow-up.

Live jurisdiction RuleSpec must be installed with `axiom-encode encode --apply`,
not by editing YAML in place. `--apply` validates the generated main file,
companion test, and direct dependent RuleSpec modules inside a temporary
policy-repo overlay, copies the validated files into the target rules repo, and
writes a signed JSON apply manifest under `.axiom/encoding-manifests/`.
For model-generated RuleSpec, the apply step mechanically stamps
`module.source_verification.source_sha256` and records the resolver-owned source
attestation in that manifest. The attestation binds the release-object content
digest, subordinate selector digest, provision artifact digest and row identity,
stored source-body digest, resolved corpus-text digest, and source/effective dates. Model output cannot
override those values, and apply fails if the attestation is incomplete or does
not match the RuleSpec source path.
Apply and retire commands must be launched by a trusted supervisor that attaches
the signing-broker socket before Python starts. The broker holds the Ed25519
signing capability out of process while the private key remains in an external
signer; the CLI receives only the broker capability. All three pairwise-distinct
apply, eval, and corpus-release public roots come from one root-owned,
caller-nonwritable JSON config; environment values do not define signing trust.
Without an attached broker initialized from that protected config, the encoder
refuses to install or retire RuleSpec.

The trusted supervisor is a separate Go-standard-library deployment artifact;
installing the Python package alone does not install it. Build it reproducibly
from the same reviewed revision:

```bash
mkdir -p build
CGO_ENABLED=0 go build -trimpath -buildvcs=false -ldflags='-buildid=' \
  -o build/axiom-encode-signing-supervisor \
  ./cmd/axiom-encode-signing-supervisor
```

After a trusted external signer has exposed an operation-scoped Unix socket on
inherited descriptor 3, launch apply through an immutable root-owned Python
runtime and `axiom-encode` package:

```bash
build/axiom-encode-signing-supervisor \
  --apply-signer-fd 3 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode encode ... --apply
```

Use `--eval-signer-fd 4` with the distinct eval signer selected by the protected
three-root config for
evaluation signing, or pass both signer options when both capabilities are
required. Raw private keys are never accepted by the supervisor, broker, or
Python process.
See [Trusted signing supervisor](docs/trusted-signing-supervisor.md) for the
external signer protocol, immutable execution checks, CI build, and platform
boundary.

Retire an applied module through the signed removal path. `--policy-repo-path`
is the canonical country checkout, and each target is jurisdiction-prefixed:

```bash
build/axiom-encode-signing-supervisor \
  --apply-signer-fd 3 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode \
  retire us/statutes/26/32/a/1.yaml \
  --policy-repo-path ~/TheAxiomFoundation/rulespec-us \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --reason "superseded by the replacement source module"
```

By default, `retire` requires a verified model `encode --apply` manifest and
includes its companion test automatically. To retire a protected module and its
companion that no manifest or receipt covers, pass `--unreceipted` explicitly:

```bash
# Run under the same protected apply-signing supervisor shown above.
axiom-encode retire \
  uk-arun/policies/arun/council-tax-reduction.yaml \
  --unreceipted \
  --policy-repo-path ~/TheAxiomFoundation/rulespec-uk \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --reason "superseded by section encodings after the corpus rebind"
```

The explicit flag prevents an expected receipted retirement from silently
becoming an unreceipted one. This route refuses either file if any manifest or
receipt covers it at the base. It writes a signed v5 receipt at the primary's
canonical mirrored path, with tool `axiom-encode retire-unreceipted` and the
sha256 of each deleted file's exact bytes. The receipt records its immutable
retirement base, reason, encoder identity, waiver-set identity, and generation
time; it claims no source attestation or execution. Verification replays the
recorded base and also checks the pull request's protected base, so retain the
Git history containing the retirement base. The guard checks the absence of
both files, and `--all` continues to verify the receipt after retirement. Both
routes use the same corpus, waiver, encoder-provenance, safe-target, and atomic
transaction checks. Retire any stale validation-waiver record through the
normal waiver-retirement flow after deleting its module.

Canonicalize paths of already-authenticated v5 model encodings with the
separate path-only workflow. The plan is deliberately minimal and binds one
clean RuleSpec HEAD:

```json
{
  "schema_version": "axiom-encode/rulespec-path-migration-plan/v1",
  "base_commit": "0123456789abcdef0123456789abcdef01234567",
  "moves": [
    {
      "from": "us-la/statutes/47:32.yaml",
      "to": "us-la/statutes/47/32.yaml"
    }
  ]
}
```

Run it under the same protected apply-signing supervisor:

```bash
axiom-encode migrate-rulespec-paths \
  --plan /tmp/canonical-paths.json \
  --policy-repo-path ~/TheAxiomFoundation/rulespec-us \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus
```

The destination must be the command's unique normalization of colon, whitespace,
case, or non-ASCII-dash path components. Companion tests and exact durable
RuleSpec references are derived rather than caller-authored. Legal
`corpus_citation_path` strings are preserved. The command accepts only files
with exactly one valid current-v5 model owner; legacy HMAC, manual,
deterministic, unmanifested, overlapping, or stale provenance fails closed.
It signs a plan/HEAD/tree/corpus/waiver/hash-bound receipt under
`.axiom/path-migrations/`, embeds the prior signed model manifest in each
replacement manifest, and installs moves, reference rewrites, receipts, and
manifests in one recoverable transaction.

Repository CI should run:

```bash
axiom-encode guard-generated \
  --repo "$GITHUB_WORKSPACE" \
  --corpus-path "$AXIOM_CORPUS_PATH" \
  --base-ref "$PROTECTED_BASE_REF" \
  --all
```

CI must supply `PROTECTED_BASE_REF` from its trusted review or dispatch context.
When retired source metadata migration receipts are present, `--all` requires
this protected base to admit each receipt's complete transaction, including
every rewritten importer and replacement owner. A receipt that is already in
the protected base and unchanged is settled history: the guard replays it and
judges later changes under the ordinary rules, while editing or removing it is
still refused. The receipt's own `base_commit` does not establish which base CI
trusts. Without an explicit protected base, the guard refuses the receipt and
names its path.

That guard protects atomic RuleSpec YAML under `legislation/`, `policies/`,
`regulations/`, and `statutes/` unless it matches a root-owned encoder apply
manifest whose signature, signed local release source identity, waiver-set
identity, and applied-file hashes are valid. The fifth canonical filesystem
root, `programs/`, contains declarative `axiom-compose` ProgramSpecs and is
deliberately outside every atomic RuleSpec encoding, manifest, signing,
validation, proof, waiver, import, concept, judge, and source-hash surface.
Program scope changes can be applied or checked deterministically with
`program-scope-sync`; they are admitted only by their compose-and-Rust build
gate. All YAML filenames use the canonical `.yaml` extension; `.yml` is
rejected. Running the whole-repository guard also makes a toolchain-only release
migration fail until every existing atomic manifest is regenerated against the
new immutable release.

## Source pinning and staleness

RuleSpec modules ground to legal text through exactly one
`module.source_verification.corpus_citation_path`. The block accepts only that
singular path and a `source_sha256` pin (written by `encode`; a module without it cannot be promoted) — the SHA-256 hex
digest of the full stored corpus provision body that supplied the encoding
source — plus
in-content `module.encoding_provenance` (`encoder`, `model`, `run_id`,
`reviewed_by`) and `module.validation` (oracle, `matches`/`mismatches`/
`pending` status, `last_run` date) blocks. These fields are inert at runtime.

`module.interpretations` records each reading adopted when provisions conflict,
the encoding departs from literal text, or a question has been put to the
publisher. It is also inert at runtime. **Synthetic example:** an encoder can
record an unresolved reading for the invented Example District Council Support
Scheme as follows. The citation, excerpt, and readings below are fictional:

```yaml
module:
  interpretations:
    - id: household-change-notice
      question: Must each adult notify the council separately of a household change?
      texts:
        - corpus_citation_path: xx-fictional/manual/example-district-support-scheme/notifications
          excerpt: "Applicants must notify the council when household circumstances change."
      reading: One household notification satisfies the notice requirement.
      alternatives:
        - id: separate-adult-notices
          reading: Each adult must notify the council separately.
          effect: Applicants would need to send separate notices.
      basis: The scheme addresses the household as one applicant.
      status: open
      affects:
        - example_support_change_notice_required
```

Each entry requires a module-unique `id` matching
`[a-z0-9]+(-[a-z0-9]+)*`, non-blank `question`, `reading`, and `basis`, and
non-empty `texts`, `alternatives`, and `affects` lists. A text has only
`corpus_citation_path` and `excerpt`; an alternative requires an `id` unique
within its interpretation and matching `^[a-z0-9]+(-[a-z0-9]+)*$`, a `reading`,
and an optional `effect`. Its only allowed keys are `id`, `reading`, and
`effect`. All string fields, including optional fields when present,
must be non-blank. Unknown keys are rejected throughout the block.
Each canonical corpus citation must resolve, and its excerpt must match the
corpus using the same normalization and matcher as source proof atoms.
`affects` names must be local `rules[].name` values, never deferred outputs.
Interpretation excerpts count toward neither proof obligations nor the
complete-source coverage gate.

The status controls the additional evidence blocks:

| `status` | `ruling` | `confirmation` |
| --- | --- | --- |
| `open` | Forbidden | Forbidden |
| `ruled` | Required | Forbidden |
| `confirmed` | Required | Required |
| `contradicted` | Required | Required |

`ruling` contains `by` (the ruling organisation), `date` (a real `YYYY-MM-DD`
date), and `record` (an https URL to a public PR, issue, or comment).
`confirmation` contains `by` (the publisher organisation), `date`, and the
publisher's verbatim `excerpt`, plus an optional public https `record`.
Quote dates in YAML. Use organisations, never people's names, and omit private
decision identifiers, session identifiers, and local paths. The encoder is
instructed to create `open` entries only, and repair rounds to copy a recorded
human ruling only when it is supplied through `--review-findings` (then
`status: ruled`). Validation checks the shape of `ruling` and `confirmation`
blocks, not where a ruling came from. A supplied publisher reply
permits `confirmed` or `contradicted` only with both evidence blocks. A
`contradicted` entry blocks validation: repair the module, move the old reading
into `alternatives`, and set the new reading's status.

Check every pinned module in a jurisdiction checkout against a local
`axiom-corpus` checkout:

```bash
axiom-encode check-source-staleness \
  --rulespec-root ~/TheAxiomFoundation/rulespec-us \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus
```

The command exits `0` when every `source_sha256` pin still matches the active
corpus body and `1` when any module is stale (hash mismatch, ambiguity,
resolution failure, or a provision that can no longer be found). Generation,
validation, proof checking, staleness, and oracle corpus inspection all use the
same release-aware resolver. Metadata-only parent nodes are composed from their
unambiguous active descendants; child requests resolved from a stored parent
pin the complete parent body so any parent-body change flips staleness red.

Modules without a `source_sha256` pin can be checked by their proof-atom
excerpts instead. This is a report mode; it changes no gate:

```bash
axiom-encode check-source-staleness \
  --rulespec-root ~/TheAxiomFoundation/rulespec-us \
  --corpus-path ~/TheAxiomFoundation/axiom-corpus \
  --excerpts --report-json staleness.json
```

Pinned modules still get the hash check. For every unpinned module, each
rule proof-atom `excerpt`/`quote` is tested against the text the pinned
release serves for its `corpus_citation_path`, with the resolver and excerpt
test that proof validation uses:

- `found`: the validator would accept the excerpt today.
- `not_found`: it would not. The report adds `nearest_text` (the closest
  stretch of current text, at most 40 words, searched around the excerpt's
  rarest words, with a full scan when that finds nothing close) and these labels:
  - `number_changed`: a piece of the excerpt (split at `;` and `...`)
    aligns with the source on its words, and one of its amounts is absent,
    at the same place, from every occurrence of the piece's words
    (`number_changes` lists the excerpt and source amounts). An amount
    printed elsewhere in the unit (another row, a history sentence, another
    limit) does not count. Amounts are typed: money (`$132`; a bare number in a table
    cell counts as money), percent (`185%` equals `185 percent`) and other
    quantities. Dates, years, times, citations, section references
    (`3211(a)`, `273.10`), list markers (`(1)`), codes and labels (`U-5`,
    `Fee Level 6 (L6)`) and numbers after words such as "section" or
    "heading" are never compared. Numbers between source words (PDF line
    numbers, footnote marks) do not break the alignment, up to three leading
    label words may be dropped, and at the edges of a piece amounts are read
    in order from the words, so no value comes from the next column.
  - `number_changed_low_confidence`: the same, for an excerpt with a `...`
    gap.
  - `loose_match`: the excerpt is present once case, quotation marks,
    dashes, soft hyphens, line structure and `...` gaps are ignored, so the
    finding is about quoting, not text that is gone.
- `unresolved`: the citation path no longer resolves in the release.

For `found` excerpts the report lists, under `found_annotations`, amounts
printed elsewhere in the same record with the excerpt's words
(`other_amounts`) and the amount that directly follows an excerpt that ends
on a word (`following_number`).

Not detected: a unit that keeps the old sentence and states the new limit in
other words ("Effective March 1, 2026, the limit is 200 percent"); an excerpt
that ends before a number that changed (the report shows that number as
`following_number` but does not compare it with the rule's value); a change in
a date, year or citation; and an old amount that another occurrence of the
same words still prints at the same place.

How to read a flag: `number_changed` means the quoted text and the corpus
text disagree, not that the rule is wrong. Check the official source and
place each flag in one class:

- rule value wrong: the source changed or was always different; re-encode.
- missing dated version: the old value was right until a date; add a dated
  version.
- corpus text wrong: the corpus serves an old or wrong document; fix the
  corpus, keep the rule.
- report mismatch: the texts agree; the report aligned the wrong place.

A candidate file the scan refuses is listed under `scan_refusals` and the scan
continues. The command exits `0` when the report was produced, `1` with
`--strict` when there is any stale pin, excerpt finding or refused file, and
`2` when no report could be produced. Without a signing broker, pass the
verification-only release key with `--corpus-release-public-key` (and any
`--corpus-release-retired-public-key`).

`axiom_encode.source_hash` exposes release-bound building blocks for stamping
at encode time:

- `resolved_source_verification_block(release, citation_path)` resolves a
  named-release corpus citation and safely pins its complete stored body, including
  when the requested child is sliced from a parent row.
- `provenance_block(model, run_id)` builds `module.encoding_provenance`
  with the current `axiom-encode/<version>` as the encoder.
- `check_staleness(rulespec_root, release)` returns
  `StaleModule(module_path, pinned_sha, current_sha, resolution_error)` records
  for stale modules, for programmatic use.

`axiom-encode encode --apply` owns source-pin stamping for generated RuleSpec;
callers should not derive that pin from sliced prompt text. Oracle runners can
append `module.validation` entries as results land.

## Export candidates to Axiom core

`export-core-build-spec` packages a candidate and explicitly selected dependencies
for the real `axiom-core` compiler. It preserves their exact UTF-8 bytes, including
line endings, and emits an `axiom/build-spec/v0` JSON file:

```bash
axiom-encode export-core-build-spec \
  --root us:statutes/26/32/a/1 \
  --candidate /tmp/encodings/statutes/26/32/a/1.yaml \
  --module us:statutes/26/32/b /explicit/rulespec-us/us/statutes/26/32/b.yaml \
  --out /tmp/candidate.build-spec.json
```

Supply each dependency as its whole module, even when an import selects a symbol
with `#fragment`. The exporter does not infer dependencies from eval context,
hydrate a workspace, parse or repair RuleSpec, or normalize module targets. The
core compiler checks target syntax, the complete import closure, and executable
validity; it rejects missing and unused modules. An export can therefore succeed
while compilation fails.

The JSON file contains only `format`, `root`, and `modules`. A separate stdout
receipt reports `assurance: "unvalidated_candidate"`, the SHA-256 of the emitted
JSON bytes (including the final newline), the candidate's exact-byte SHA-256,
and the module count. To bind the export to a recorded generation, pass
`--expect-candidate-sha256` with its 64-character lowercase hexadecimal
`EvalResult.generated_output_sha256`. This hashes the generated RuleSpec file;
it is distinct from the corpus-body `source_sha256` described above. Neither hash
establishes legal validity or authority to install the candidate.

For a completed in-memory evaluation, select one returned `EvalResult` and use
the library adapter. Its recorded candidate digest is mandatory:

```python
from pathlib import Path
from axiom_encode.core_export import build_spec_from_eval_result

# selected_result is the result explicitly selected by the caller after
# run_model_eval or run_source_eval returns.
spec, metadata = build_spec_from_eval_result(
    selected_result,
    root="us:statutes/26/32/a/1",
    modules=[
        ("us:statutes/26/32/b", Path("/explicit/rulespec-us/us/statutes/26/32/b.yaml"))
    ],
)
```

Missing or malformed digests, deleted candidates, and bytes changed since the
evaluation fail export. The adapter returns the existing BuildSpec and separate
`unvalidated_candidate` metadata without writing files or changing the result.
A validation failure with retained candidate bytes and a valid digest can be
exported for diagnosis; a successful evaluation grants no additional assurance.
Dependencies are explicitly selected new inputs, not inferred or authenticated
from the evaluation context. This adapter does not ingest saved reports or
automatically select a result, compile, sign, or publish it.

Inputs must be regular UTF-8 files; final-component symlinks and special files are
rejected. Parent directories are caller-selected and are not authenticated or
confined by this command. Each source, the combined sources, and the serialized
build spec are limited to 16 MiB. The output parent must already exist. The output
is created exclusively with owner-only permissions, so an existing file or
symlink is never overwritten. An interrupted write can leave a partial new file.
Generation, validation, and signed `--apply` retain their existing behavior.

Run the cross-repository tests with a built, real core executable:

```bash
AXIOM_CORE_BIN=/absolute/path/to/axiom-core/target/debug/axiom-core \
  uv run pytest --no-cov -q tests/test_core_export_integration.py
```

Without `AXIOM_CORE_BIN`, these tests skip explicitly; a configured but unusable
binary fails. Public encoder CI runs the exporter tests. Core CI runs the
cross-repository tests against a pinned encoder revision and a freshly built
core executable.

## Eval suites and readiness gates

Use manifest-driven benchmark suites when you want an explicit readiness answer instead
of ad hoc spot checks.

```bash
build/axiom-encode-signing-supervisor \
  --eval-signer-fd 4 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode eval-suite \
  benchmarks/us_snap_co_child_support_deduction_option_refresh.yaml \
  --output /tmp/axiom-encode-snap-co-child-support \
  --corpus-path ../axiom-corpus \
  --axiom-rules-engine-path ../axiom-rules-engine \
  --policy-repo-path ../rulespec-us \
  --policyengine-runtime-root /absolute/path/to/policyengine-us
build/axiom-encode-signing-supervisor \
  --eval-signer-fd 4 \
  --trusted-signing-roots /etc/axiom/signing-trust-roots.json \
  --trusted-python-runtime-root /opt/axiom/python \
  --trusted-python-import-root \
    /opt/axiom/python/lib/python3.13/site-packages \
  --trusted-python-package-root \
    /opt/axiom/python/lib/python3.13/site-packages/axiom_encode \
  -- /opt/axiom/python/bin/axiom-encode eval-suite \
  benchmarks/us_snap_federal_reconstruction_seed.yaml \
  --output /tmp/axiom-encode-snap-federal-seed \
  --corpus-path ../axiom-corpus \
  --axiom-rules-engine-path ../axiom-rules-engine \
  --policy-repo-path ../rulespec-us
axiom-encode eval-suite-archive /tmp/axiom-encode-snap-federal-seed \
  --corpus-path ../axiom-corpus \
  --axiom-rules-engine-path ../axiom-rules-engine \
  --policy-repo-path ../rulespec-us
```

- `benchmarks/us_snap_*_refresh.yaml` manifests are corpus-backed SNAP refresh lanes.
- `benchmarks/us_co_*` manifests exercise Colorado Works repair and seed cases.

Source cases have one machine source identity: a canonical
`corpus_citation_path` resolved from the RuleSpec checkout's pinned, signed
corpus release object. `name` is only a human-readable case label.

```yaml
cases:
  - kind: source
    name: snap-earned-income-deduction
    corpus_citation_path: us/statute/7/2014/e/2/B
```

The suite loader rejects the removed `source_id` field instead of translating
or retaining it as a compatibility alias. The `encode` and standalone
`eval-source` commands likewise derive their targets from their required corpus
citations; neither has a second source-identity override. A replay manifest is
regenerable only when its module already occupies the path derived from that
citation. Migrate or re-encode modules at any older logical path. Suite outputs
created under the old contract cannot be resumed, revalidated, reported, or
archived under the new contract. Rerun those suites into a fresh output
directory so every state record, ledger row, result, and report is bound to the
canonical corpus identity from the start.

Eval-suite result/evidence schema v5 content-addresses the generated RuleSpec, model
trace, and context manifest for every result. Resume, revalidation, reporting,
and archive admission safely reload those files and reject missing files or
SHA-256 mismatches. Verdict schema v5 carries a dedicated scope-domain-bound
Ed25519 signature over
the complete admission envelope: the immutable run UUID and original start time;
manifest and case identities; the manifest-declared runner set; corpus release
name, content, and selector digests; encoder, engine, RuleSpec, toolchain, and
waiver identities; plus the runner identity and mode, generated-output/trace/
context digests, prompt and token accounting, estimated and actual cost,
retrieved files and unexpected accesses, source attestation, and complete
validation verdict. Resume admission checks that signed envelope against current
inputs before rerunning compile, CI, reviewers, and configured oracles, then
compares the complete fresh metrics, success, and derivable error. Revalidation
instead authenticates the old envelope and bound generation bytes, recomputes
every result that has a generated output, and transactionally replaces the
verdict/ledger/results/summary/state closure. Old suite evidence and verdict
schemas are rejected rather than translated.

PolicyEngine cases also require `--policyengine-runtime-root` naming an absolute,
clean official `PolicyEngine/policyengine-<country>` checkout with a committed
`pyproject.toml`, committed `uv.lock`, and checkout-owned `.venv`. The canonical
active RuleSpec root determines the country; no manifest or CLI country override
exists. Axiom Encode freezes and signs the runtime's Git, lockfile, interpreter,
installed-version, module-origin, and package-tree identity, re-probes it around
oracle execution, and rejects mutation or resume/revalidation/report/archive
against a different runtime. It never discovers or installs a PolicyEngine
runtime from the environment. TAXSIM and the former `all` selector are removed.

Suite manifests are exact schemas: `runners` is the sole nonempty runner
declaration, and `eval-suite` has no CLI or ambient backend override. Manifests
must declare finite, in-range success, compile, CI, zero-ungrounded, and
generalist-review gates; PolicyEngine oracle cases must also declare their
PolicyEngine gate. Unknown fields, coercible strings, booleans-as-numbers, and
null thresholds are rejected.

Fresh `eval-suite` runs, resumed runs, and `eval-suite-revalidate` require an
externally attached broker with the eval-signing capability initialized from
the protected three-root config. Each config key accepts Ed25519 PKIX PEM or
exactly 32 raw bytes encoded with base64.
As with apply signing, run these mutation paths through the compiled trusted
supervisor with an operation-scoped external signer socket. The external signer
retains the private key and the broker verifies every returned signature.
`eval-suite-report` and `eval-suite-archive` only verify existing evidence and
use the protected broker roots without a signing capability. Never place private
signing material in the model-capable CLI, a manifest, or suite output.

Each suite reports:
- success rate
- compile pass rate
- CI pass rate
- zero-ungrounded rate
- PolicyEngine pass rate on oracle-mappable cases
- mean estimated cost

A configured maximum-cost gate fails unless every result has authenticated,
finite, nonnegative cost and token accounting; missing cost is not treated as a
free case.

The command exits `0` only when all readiness gates pass.

Use `eval-suite-archive` when a completed run is worth citing later. It first
revalidates the manifest, corpus release, RuleSpec checkout, waiver set,
encoder, engine, runners, and full case-by-runner ledger against the current
local inputs. It then copies the suite output tree into a durable local registry
under `artifacts/eval-suites` by default, rewrites archived JSON/JSONL artifact
paths away from `/tmp`, refreshes the result/evidence hashes, and appends a
record to `artifacts/eval-suites/index.jsonl`.

## PolicyEngine population oracles

Use `snap-populace-compare` to compare a SNAP composition module against
PolicyEngine over Microcosm records:

```bash
uv run --with "$HOME/PolicyEngine/microcosm/packages/microcosm-data[us]" \
  --with numpy \
  axiom-encode snap-populace-compare \
  --jurisdiction us-ny \
  --utility-projection policyengine-type \
  --positive-snap-only
```

The command runs `axiom-rules-engine` once over projected Microcosm records and
compares `us:statutes/7/2017/a#snap_regular_month_allotment` to PolicyEngine
`snap_normal_allotment`. Use `--jurisdiction us-co` or `--jurisdiction us-ny`;
add `--fail-on-mismatch` in CI when exact parity is expected, or
`--min-match-rate` when a documented upstream oracle gap makes a population
threshold more appropriate.

Microcosm oracle commands prefer a local engine-native H5 artifact before using
the `microcosm-data` package loader. To force a local dataset, set the most
specific available environment variable, for example
`AXIOM_POPULACE_US_2024_H5=/path/to/populace_us_2024.h5`. The loader also
checks `AXIOM_POPULACE_US_H5`, `AXIOM_POPULACE_H5`,
`AXIOM_POPULACE_DATASET`, and `AXIOM_POPULACE_DATA_PATH`.

Add `--external-oracle snapscreener` for a diagnostic comparison against the
public SnapScreener browser calculator. The command fetches or uses a local
`api.js`, records its SHA256 in stdout, and adds SnapScreener result columns to
`--write-csv`. This is a cross-check for implementation disagreements, not a
vendored dependency or legal source.

## Methods and paper notes

The repo now keeps paper-oriented internal documentation for benchmark-relevant
changes and current evidence.

- `docs/axiom-encode-methods-log.md` tracks the last meaningful harness changes,
  their hypotheses, and the evidence path to justify them later.
- `docs/judge-stages.md` documents the judge stages, including the TypeSafe
  System One pre-screen ahead of the statutory-fidelity referee and the
  placeholder threshold that the verifier benchmark (`benchmarks/verifier/`)
  has yet to replace.
- `docs/rulespec-proof-validation.md` defines the proof-tree contract that keeps
  immutable corpus evidence and executable RuleSpec separated.
