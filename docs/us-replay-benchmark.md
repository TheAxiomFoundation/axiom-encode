# US replay benchmark

The US replay benchmark compares validator versions offline using fixed public
candidate fixtures. It needs no model call, network, rules engine or corpus
checkout. The `replay benchmark` CI job checks the replay against the committed
snapshot and guards clean fixtures against regressions.

## What it measures

`scripts/replay_us_failure_bundles.py` runs `analyze_complete_source_unit`
(the `[complete-source-unit:*]` checks in the CI validator) over 85 fixtures in
`tests/fixtures/us_replay_benchmark/`. It supplies the citation's numeric
profile, companion test cases, imported symbol contents, resolved deferral
providers and same-act aliases from source metadata, as
`ValidatorPipeline._complete_source_unit_issues` does. `--no-context` leaves
out imported symbols, deferral providers and aliases.
Replay also supplies the source metadata's `source_as_of` and `expression_date`
to the date-silent start check. It supplies no amendment context because
fixtures record no amendment documents.

Hosted fixtures retain candidates from `targeted-reencode-failure` artifacts
of signed runs:

- `candidate.yaml` and `candidate.test.yaml` retain the final candidate and
  companion tests. For a rejected candidate, their hashes match the bundle
  inventory and the run's `issues.json`.
- `source.txt` and `source-metadata.json` retain the workspace source and its
  metadata. The source hash matches the resolver attestation.
- `issues.json` retains the run's pipeline findings.
- `context/` retains workspace modules that the candidate imports or names
  as deferral providers (`blocked_by`).
- `providers/` supplies modules that the candidate needs but the workspace
  lacks, using the RuleSpec repository at the run's `rulespec_ref`.
- `fixture.json` records the run id and URL, citation, lane, runner, encoder
  commit and version, corpus and RuleSpec refs, recorded failure classes,
  context-module origins and each file's SHA-256. Its optional
  `recorded_verdict` defaults to `rejected`; another value marks a control
  whose candidate passed production validation. Its optional `split`
  defaults to `visible`; private fixture sets may use `held_out`.

Local fixtures declare `origin: local-diagnostic`. Their metadata records the
public source, candidate and companion origins, replay commit and tree,
replay command and file hashes. They retain the rejected offline findings and
byte-identical repository inputs. They carry no hosted run URL, signed source
attestation or native bundle inventory. The same hash checks and public-data
restrictions apply, and local fixtures never count as production controls.

The Schedule 2 floor fixture retains offline findings that require live
execution evidence; its separate real-engine test checks the floor witnesses.
The NL479 fixture retains a primary-document diagnostic, separate from the
full parent-form engine replay. The T936 printed-row fixture retains an
unsigned source-only pair. None of these offline fixtures receives private
execution evidence from a separate engine test.

The New Brunswick Schedule 12 and Schedule M fixtures retain complete public
diagnostic pairs. The Schedule M companion exports the `/cases` value from
its public JSON record, with origin hashes. It does not reconstruct
historical engine companion bytes. Offline replay retains six findings for
each fixture without captured execution evidence; separate Schedule M
real-engine tests check the supported and unsupported engine profiles.

`local-schedule-n-20261113` and `local-t1170-source-20261113` retain the
historical public diagnostic inputs. Their metadata records producer
`6df4522a6ff20c78d8d70991c55f0353d49338b5`, tree
`d7746713dd0823cdf7983ce2edff73d2ec422a5f`, and each input's Git blob.
Their recorded offline replays retain 48 and 35 findings respectively, without guide
context or private execution evidence. Historical call records supply test
data and grant no fresh execution or source authority.

### The derived T1170 printed-table fixture

`local-t1170-printed-tables-20261115` retains a derived 64-rule candidate and
its full 124-case companion: 91 positive cases and 33 expected refusals.
Its `fixture.json` identifies the historical input hashes and Git blobs,
the derivation recipe and the old analyzer that recorded its rejection.
The recipe removes two unsupported cross-table rules from the 66-rule input:
`federal_2025_t1170_total_gain_eligible_zero_inclusion` and
`federal_2025_t1170_total_gain_subject_to_50_percent_inclusion`. It removes
exactly eight expected output entries from the 82-case historical companion,
then appends the positive and refusal cases from the named public records.
It retains each printed table's totals and destinations. All 14 historical
T1170 fixture files keep their original bytes.

The benchmark candidate and companion match the raw input pair in
`tests/fixtures/t1170-printed-table-diagnostic/` and the inputs that
`tests/test_capital_gift_real_engine.py` executes on the supported
`89571cc2a938707fd60a5489b951135345697296` engine profile. The derived files
carry no historical encoder-output claim, runtime observations, signed
production artifact or source authority. The separate synthetic projection
of historical compiler and process records supplies unit-test inputs; it
does not supply fresh runtime evidence.

The replay at `d4292fb5e7aa78af75912ff97fcd34c0ff535c0a` retained 35 findings
on this fixture. Offline replay supplies
no private execution evidence or authenticated release. The fixture therefore
remains a rejected example, not a clean control. `public-source-context/p113.txt` retains public
reproduction context; replay does not pass it to the analyzer or grant it
source authority.

The separate maintained Schedule N test,
`tests/test_investment_adjustment_real_engine.py`, executes 34 input cases
on the supported 89571 profile: 33 positive cases and one expected refusal.
It checks live source certification and rejects absent or copied execution
evidence. On engine `363c6a6c56f7ad130996b63f7a09cfd4c3d9b021`, the test
executes the 33 positive cases and checks that they grant no 89571 capture
authority. These input-case counts do not count distinct process requests.
Signed test releases authenticate local test fixtures; they do not
authenticate production sources or activate a protected runtime.

### Other public diagnostics

`local-usc-42-1396a-xx-outline-67eb657c` retains the signed Medicaid
community engagement text, the candidate and companion bound by the July
manual apply manifest at `rulespec-us` commit `475bff33`, and the imported
26 U.S.C. 3304 module. Its offline replay replaces findings that name phantom
provisions with findings on the provisions in the Office of the Law Revision
Counsel's outline.

To reproduce the recorded `issues.json`, copy the entire fixture directory
from this revision into `work/usc-1396a-xx/fixtures/` in a checkout of
`813cfb3818574c0b884c5dfc2c074b86d528c373`. Activate that checkout's locked
development environment and run the `diagnostic_command` from `fixture.json`
at the checkout root. The report in `work/usc-1396a-xx/main-result.json`
reproduces the recorded findings under `cases`.

The section 219(g) fixture retains a RuleSpec candidate and six companion
cases from public `rulespec-us` commit `a7c6d805`, plus the decoded public
corpus-row body at `bcf433c5`.
`tests/fixtures/proof-parenthetical-219g/provenance.json` records the Git
origins and body-export method. The separate
`tests/test_public_retained_proof_fixture.py` checks the joint-return proof
excerpt while retaining an unrelated ellipsis refusal. Completeness replay
does not run that proof check.

The section 642(b) fixture retains a refused, unsigned local candidate with
its companion, source and the two modules it imports. Numeric recall demanded
the marks of the printed footnotes, as in "the $4,150 2 2 So in original.
amount". Its `issues.json` records the five findings of the analyzer at
`encoder_commit`; the snapshot keeps three, without values 1 and 2.

The T2036 country-case-selection fixture retains an unsigned local repair
candidate and its complete 45-case companion. Its country-condition cases
exercise evidence selection alongside unrelated table cases. Offline replay
retains three findings without the authenticated secondary-source
context that ordinary validation uses. The fixture carries no native receipt
or publication result.

The NL479, New Brunswick seniors' home renovation, student-loan interest,
child-credit and retirement-income-transfer fixtures copy existing public
candidate and source bytes. The student-loan companion exports the public
JSON `cases` value without changing scalar types; the retirement-transfer
companion preserves the public JSON
`companion_raw` string as UTF-8 bytes. Their metadata records each export's
origin, JSON pointer and hashes. Offline replay retains findings that require
live execution evidence.

`local-made-up-club-size-20261225` is made up: no encoder wrote its candidate,
and it states no real law. Its rule counts over a derived relation of the module,
which no test can assert. The draft that showed this fault isn't public. The
analyzer at `encoder_commit` reported the relation as never asserted, and the
current one reports nothing.

`local-made-up-information-duty-20261226` is made up too. Its law pays another amount
to a member who had to provide information and didn't, and dates that amount with a
"when". The analyzer at `encoder_commit` asked for a pair of cases on this "when", and the
fixture has none. The current one also takes its pairs on the duty and its breach
(`docs/validator-checks.md`, "One sentence on a duty and its breach").

`local-made-up-one-household-ban-20261226` is made up too. Its sentence shortens the third
sentence of 7 CFR 273.3(a): "No individual may participate as a member of more than one
household, unless the individual is a resident of a shelter." The rule and its cases are
right, and the current analyzer reports nothing (`docs/validator-checks.md`, "A ban that an
exception lifts").

### Advisory findings

A finding of a check declared `enforcement="advisory"`
(`docs/validator-checks.md`) does not refuse a candidate in the CI validator.
The replay follows that: a row's `issues` are its blocking findings and decide
clean or refused; `advisory` lists the advisory ones. The snapshot pins them
under `advisory_findings` (the key is absent when a fixture has none), and a
changed advisory finding is snapshot drift. A fixture that is clean only
because its findings are advisory is not a guarded clean fixture.

Fifteen fixtures carry a `gates-collapsed` finding, now advisory. Fourteen stay
refused by other findings. Fixture `36596173514` had no other finding and
replays clean with one advisory finding.

### Arizona and date evidence diagnostics

The six Arizona utility fixtures (`local-az-utility-block-*`) retain the
`gates-collapsed` findings that encoder 0.2.2361 reported on bulleted
alternative lists. The current analyzer uses the exact-text readings in
`docs/reviewed-alternative-lists.md` and no longer raises those findings.
Each fixture supplies unsigned `source-metadata.json`, including
`source_as_of: 2026-07-17`, which supports its candidate's `2026-08-01` start.
Without that metadata, replay reports an effective-date finding on all six
fixtures, including the four that otherwise replay clean.

The author reports comparing these metadata files with the local run
workspaces on 2026-11-17 and changing only `rulespec_root` to
`<local-run-root>/rulespec-us/us-az`. The repository lacks those workspaces;
reviewers can check the retained citations, dates and `resolved_text_sha256`
against each fixture's `source.txt` but cannot repeat that historical
workspace comparison from the repository alone.

Every manual fixture supplies `source-metadata.json`. Replay runs the
date-silent start check with missing attestation when a fixture omits that
file. The pipeline skips that check when it has neither source metadata nor
a corpus release, so such a fixture can receive a finding outside the
pipeline's corresponding configuration.

`local-date-silent-merge-41088317595` mutates public fixture `41088317595`,
an Arizona manual unit that prints no date. No encoder run produced the
mutation. It moves the `0001-01-01` start and formula `3` of
`minimum_allotment_actual_benefit_participant_cutoff` from an explicit
version onto the rule. It adds an unused `<<` mapping with a version starting
on `2025-10-01`, which the source never prints. The source, companion,
metadata and imported context retain the parent's bytes, including its
`source_as_of` of 2026-07-17. Its formulas and companion expectations remain
unchanged.

The retained engine comparison at `363c6a6c` produced identical compiled
bytes for parent and mutation, and all 14 companion cases passed for each.
`fixture.json` identifies the mutation and its public origins;
`tests/fixtures/date_silent_merge_start/candidate.yaml` retains the same
candidate. The fixture's `issues.json` records one start-date finding from
encoder `36deb0c9`. The current analyzer reports none on parent or mutation,
and the snapshot pins both clean. These retained inputs do not track current
Arizona law.

`local-date-proof-alias-41648809989` mutates the proof fields of
`41648809989-control`. It moves `metadata.proof` to `proof` on
`expanded_categorical_eligibility_fpl_limit_rate` and changes that rule's
`effective_period` atom from `source.excerpt` to `source.quote`. Reversing
those aliases recovers the parent's parsed values and types. Source,
metadata and companion retain the parent's bytes; neither fixture supplies
imported context. Its metadata records the mutation recipe and origins, and
`tests/fixtures/date_silent_proof_alias/candidate.yaml` retains the same
candidate.

Its `issues.json` records one unsupported `2026-03-01` start from the replay
CLI at encoder `e85c629eb`. The analyzer at `b89c050a` reports no finding on
parent or mutation, so the snapshot pins the mutation clean. The maintained
real-engine control
`test_real_engine_public_proof_alias_preserves_program_and_companion`
requires identical compiled bytes and runs both unchanged 15-case companions
with the bound engine. It does not assert an output size.

The author recorded identical 19,982-byte outputs on 2026-11-15 using an
engine from `axiom-encode engine-bind --pin
363c6a6c56f7ad130996b63f7a09cfd4c3d9b021` and
`axiom-rules-engine compile --program <candidate>
--rulespec-root <checkout> --output <file>`, with the checkout's
`.axiom/toolchain.toml` set to that commit. The maintained control does not
verify that historical size. Separate proof controls accept all 20 atoms
structurally and report four unresolved-source findings for
`us-az/manual/des/archived-policy/2026-03-23-whats-changed` with the retained
source-text map. The fixture lacks that change-notice body, so those results
grant no full release-bound proof authentication.

### Snapshot and fixture size

The fixture inventory covers 70 distinct citations, including federal
statutes, CFR regulations, IRS and FNS guidance, state statutes, manuals,
Canadian guidance and forms, and one Israeli statute. Its 85 fixtures include
three units with a made-up law and one Arizona control whose candidate passed validation before a provenance
guard refused the run.

The snapshot pins 31 clean fixtures and 54 refused fixtures, with 2,799
blocking findings, 16 advisory findings, no replay errors and no regression
allowances.

At merge `0ec934377`, all 62 snapshot rows from
`f2a130a7724e999b4cdaf2602b66671c980ff5f5` retained every field. The three
Schedule N and T1170 fixtures added 48, 35 and 35 findings respectively, and
their rows matched the previous feature snapshot at
`27feed8631241a35a713f8e919ac7bf72c686a57`. Against that feature snapshot,
50 rows remained equal and 15 changed, with no fixture additions or removals.
Companion-test findings fell from 206 to 117 as 90 formula-branch test findings
disappeared and one clamp finding appeared. Boundary findings added source and
principal-output details. Clamp findings required a reached negative witness
and explained how to remove an unreachable clamp.

The date-silent merge and proof-alias fixtures remain clean. The child-credit
and retirement-transfer diagnostics retain six and 19 findings. The section
219(g) diagnostic has 26: it lost its four numeric-recall findings (135, 137,
221 and 911) when recall learned U.S. Code section lists. Compare individual
findings as well as totals.

`tests/test_us_replay_benchmark.py` checks these named fixture allowances
separately:

| Fixture | Retained bytes | Allowance |
|---|---:|---:|
| `local-t1170-printed-tables-20261115` | 762,124 | 786,432 |
| `local-schedule-n-20261113` | 236,974 | 262,144 |
| `local-date-silent-merge-41088317595` | 61,524 | 65,536 |
| `local-date-proof-alias-41648809989` | 38,278 | 65,536 |
| `local-435-554-flat-roman-20261127` | 161,766 | 196,608 |
| `local-usc-42-1396a-xx-outline-67eb657c` | 105,372 | 131,072 |
| `local-273-4-a-5-leaf-roman-20261214` | 20,222 | 65,536 |
| `local-poms-si-00520-011-b10-counterfactual-if-20261215` | 11,761 | 65,536 |
| `local-us-ar-snap-manual-page-412-section-entry-20261217` | 13,450 | 65,536 |
| `local-usda-snap-fy2026-income-standards-year-label-20261217` | 32,571 | 65,536 |
| `local-usc-26-642-b-footnote-marks-20261222` | 61,233 | 65,536 |
| `local-usda-snap-fy2027-cola-household-size-range-20261222` | 45,793 | 65,536 |
| `local-usda-snap-fy2027-cola-asset-limit-existence-20261222` | 20,327 | 65,536 |
| `local-irs-rev-proc-2021-45-page-9-page-number-20261222` | 29,773 | 65,536 |
| `local-usc-26-661-imported-gate-20261222` | 92,801 | 131,072 |
| `local-rev-proc-2026-35-page-6-tax-tables-20261222` | 56,285 | 65,536 |
| `local-us-az-snap-200-percent-fpl-slash-date-20261225` | 32,270 | 65,536 |
| `local-mn-fpg-3162` | 8,035 | 65,536 |
| `local-made-up-information-duty-20261226` | 7,367 | 65,536 |
| `local-made-up-one-household-ban-20261226` | 4,785 | 65,536 |

The Schedule N allowance rounds its unchanged diagnostic up to four 64 KiB
blocks. All other fixture directories total 5,242,827 bytes under their
unchanged 5 MiB cap of 5,242,880 bytes. The full set occupies 7,045,538 bytes
under 7,733,248. The test checks each named fixture and the shared subtotal;
other fixtures cannot consume a named allowance. It counts files inside
fixture directories and excludes the root snapshot.

### Imports bound by identity

The replay binds each named import (`<module>#<rule>`) to its context module
with that module's bytes, digest and canonical target, as the CI validator
does. Two checks evaluate an imported Judgment through these bindings:
`tests/boundary-unexercised` for a reviewed text, and
`tests/formula-branch-unwitnessed` for any text. Other checks read the imported
module's inputs and rounding rules through them. Before the replay had the
bindings, it could report such a finding where CI did not. No fixture's result
changed for that reason. An import of a whole module binds nothing, here or in
production.

`local-usda-snap-fy2027-cola-asset-limit-existence-20261222` holds page 7 of
USDA's fiscal year 2027 SNAP memo. The text says "at least one member", and the
answer is a count in the imported statute module (`docs/reviewed-existence-rows.md`).
Its `fixture.json` records two changes to the encoder's refused candidate: a named
import and an import proof.

### The page number above an amount

`local-irs-rev-proc-2021-45-page-9-page-number-20261222` holds page 9 of
Rev. Proc. 2021-45, whose text opens with the printed page number `- 9 -` and then an
amount. The proof check took the second dash for a minus sign and refused the
module's first proof. Numeric recall asked for a named value for the 9, and no
longer does. The replay doesn't run the proof check, so
`tests/test_proof_typographic_evidence.py` runs it on the same draft.

### Formula behind a gate over an import

The draft of 26 USC 661 subtracts the deductions allocated to each class of income,
as subsection (b) says. Its formulas sit behind a yes-or-no rule that reads an
output of section 651. The checker kept the asserted value of that rule as the
word `holds`, couldn't test it as a condition, and so ran none of the formulas. It
then reported that no case showed the allocation sentence. The formulas now run
with the asserted value of the rule, and the draft has no blocking finding.

### Tax tables read as schedules

Page 6 of Rev. Proc. 2026-35 prints the end of Table 3 and all of Tables 4 and 5.
The checker read the page as one calculation and asked for one formula that carries
every number of three tables, so no draft could pass. It now reads each table as a
schedule whose rows add up, and asks for a case inside every row and at every
bound. The draft has no blocking finding.

### A date beside a share of the poverty level

`local-us-az-snap-200-percent-fpl-slash-date-20261225` holds an unsigned encoder draft of
Arizona's page on 200 percent of the federal poverty level, as the encoder wrote it. The
page dates each use of the percentage, as in "Effective 03/01/2026". The checker took the
slashes for a division and found no case that shows it. The draft multiplies the rate by
the monthly level, and has no blocking finding now (`docs/validator-checks.md`, "A dated
share of the poverty level").

### A percentage of the poverty amount by its acronym

`local-mn-fpg-3162` holds one sentence of Minnesota's manual, "equal to or greater than
100% FPG, but equal to or less than 133% FPG", with a made-up candidate. The checker
didn't take "FPG" for the base of the two percentages, so it missed a case at each limit
although the test file has both. The candidate has no blocking finding now.

## Public fixtures and the private held-out set

The repository contains public, visible fixtures. Keep held-out cases and
labels outside it, including case ids, expected outcomes and counts. Also
keep these out of the repository:

- hand failure-class labels (`expected_class` and related keys);
- sources from a private-only corpus, including 12 CFR 1005 and 1006;
- raw failure bundles.

Maintainers build the private held-out set from cases that have never entered
the repository and replay it locally with
`replay --fixtures <private fixture directory>` and
`compare --split <private map>`. `compare --split` prints held-out totals;
`--show-held-out` lists cases for the maintainer. CI replays the public
fixtures and expects no held-out data. Once a case enters the repository,
it stays public and never enters the held-out set.

## The required CI check

The `replay benchmark` job in `.github/workflows/ci.yml` runs
`scripts/replay_us_failure_bundles.py ci`. On a pull request, it checks which
paths changed. It skips replay when the PR changes neither a trigger path
nor another `axiom_encode` module that replay loads. `REPLAY_TRIGGER_PATHS`
covers `src/axiom_encode/harness/`, `bare_structure.py`,
`corpus_resolver.py`, the replay script, fixture directory, `ci.yml`,
`pyproject.toml` and `uv.lock`. Renames count both paths. The merge queue and
pushes to `main` always replay. A manual branch dispatch checks errors,
snapshot drift and controls without a base snapshot.

The job fails when:

1. **Replay errors.** A fixture fails to load or authenticate, the analyzer
   raises an exception, or an import or deferral provider fails to resolve.
2. **A clean fixture or a new control regresses.** The guard protects
   fixtures that the base snapshot pins without findings or errors, and
   controls that the base does not contain. It refuses findings, errors or
   removal unless the PR records a reason in `allowed_regressions`, using
   `snapshot --allow-regression ID=REASON`. A reason cannot excuse a replay
   error; replay errors fail independently.
3. **Findings differ from `snapshot.json`.** Added, removed or reworded
   findings, or added or removed fixtures, require a snapshot rewrite in the
   same PR. The job also checks that the snapshot command would produce the
   committed values and that each new regression allowance excuses a real
   regression against the base.

The job summary lists each fixture's changes against the base snapshot.

### Updating the snapshot

To record an intended change to findings, run `snapshot` against the base:

```bash
uv run python scripts/replay_us_failure_bundles.py snapshot --base-ref origin/main --jobs auto
```

Commit `tests/fixtures/us_replay_benchmark/snapshot.json` and review its diff,
which gives each finding its own line. The command refuses replay errors and
requires `--allow-regression ID=REASON` when a base-clean fixture or new
control regresses. Each rewrite keeps the reasons you supply again. The CI
gate counts reasons that the PR adds; an unchanged reason from the base
neither excuses a new regression nor fails another PR.

`snapshot --check` reports finding drift without writing.

When two PRs change findings, their snapshots can conflict, including in
`totals`. Merge `main` into the second PR and rerun `snapshot`.

## Rule for false-positive fix PRs

Every PR that fixes a validator false positive must:

1. Add the failing candidate as a fixture with `extract`, using public
   sources. Keep private-only sources and held-out cases outside the
   repository, and keep held-out run ids out of the PR body.
2. Rewrite the snapshot and remove the new fixture's false findings.
3. Explain every change to other fixtures in the PR body. Check each removed
   finding against that fixture's `source.txt`; removing a true positive
   weakens the validator. Explain added findings too.

## Limits

- Replay runs the completeness analyzer. It does not compile candidates,
  execute companion tests, call oracles, check proof excerpts, run literal
  grounding, apply guards, invoke reviewers or sign results. It does not
  pass `source_context`. A clean replay can still fail other validation.
- Replay reads context from the retained workspace snapshot.
  `extract --rulespec-root` fills missing modules from a RuleSpec checkout
  at the run's `rulespec_ref`.
- Fixed candidates measure validator changes. They do not measure whether
  a prompt helps a model write better candidates. Use
  `axiom-encode eval-suite` for that.
- Fewer findings can reflect either a false-positive fix or a weaker check.
  Check each removed finding against the fixture's `source.txt`.

## Comparing two encoder commits

1. On `main`, run
   `uv run python scripts/replay_us_failure_bundles.py replay --jobs auto --out before.json`.
2. On your branch, run the same command with `--out after.json`.
3. Run `uv run python scripts/replay_us_failure_bundles.py compare before.json after.json`
   (add `--split <map>` for a private held-out set).

`compare` reports totals per split, added and removed findings by rule,
newly clean and newly failing fixtures, and each changed fixture. It leaves
out fixtures that error on either side and lists them under `ERRORED`.

## Adding fixtures

Download a failure artifact and extract the tar. The artifact name ends with
the run attempt:

```bash
gh run download <run_id> --repo TheAxiomFoundation/axiom-encode \
  -n targeted-reencode-failure-<run_id>-<attempt> -D bundles/<run_id>
mkdir bundles/<run_id>/x
tar -xf bundles/<run_id>/targeted-reencode-failure.tar -C bundles/<run_id>/x
```

1. Run `python -I scripts/replay_us_failure_bundles.py extract bundles/<run_id>/x`.
2. If `extract` warns about an unresolved import or deferral provider, delete
   the new fixture directory. Rerun `extract` with
   `--rulespec-root <RuleSpec checkout at the run's rulespec_ref>`. The fixture
   records each copied module's Git blob id for comparison with that ref.
3. For a control, add `"recorded_verdict": "<verdict>"` to `fixture.json`.
4. Run `snapshot --base-ref origin/main`.

The failure-artifact upload in `.github/workflows/targeted-signed-reencode.yml`
configures 90 days of retention. Check a run's artifact availability before
trying to download it.

For a larger uncommitted set, run
`python -I scripts/replay_us_failure_bundles.py replay --bundles bundles/ [--latest-per-citation]`
or `replay --fixtures <private fixture directory>`. The script treats bundles
as untrusted data: it parses their files, refuses symlinks and keeps file
paths inside the bundle.
