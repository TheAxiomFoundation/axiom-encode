# Reviewed replacement across jurisdictions (design and measurement)

Status: **design only. Not built.** The measurement below shows that the
signing runtime cannot execute the programs that read the federal SNAP
sections today. The last section names what is missing and the smallest
change that supplies it. Nothing in this document turns anything on.

This document extends "Slices 3–4" of
[local-reviewed-replacements.md](local-reviewed-replacements.md). Read the
seven rules of "Admissible shape (first version, fail closed)" there first.

## 1. The decision and the problem

Owner decision (2026-12-02): a federal module that other jurisdictions read is
replaced **in place**. Before it lands, a validation runs every module in
every jurisdiction that imports it, at any depth, and every program whose
resolved scope contains it. Clean federal files beside the old ones are not
an option.

The first-version lane refuses these modules by rule 3 (an importer outside
the jurisdiction) and rule 5 (a program reads a rule name of the primary).
On rulespec-us main `1aaae575` it refuses all eight sections 7 CFR
273.3–273.10.

## 2. The property

Let B be the protected base commit. Let C be B with the reviewed primary and
its companion replaced. Let U be every unit of the repository: every atomic
module of every recognized jurisdiction, and every ProgramSpec under
`programs/`.

> After installing the replacement, every unit of U that compiled, passed its
> companion tests and produced outputs O on B still compiles, still passes,
> and produces O′. Every difference between O and O′ is declared in the
> signed receipt.

"Outputs" means:

- for a module: the result of each companion test case, and the compiled
  artifact;
- for a program: the compiled artifact of the composed program. rulespec-us
  has **no program test cases** (0 of 134 programs have a test file), so the
  artifact is the only output that exists. Section 4.4 shows why artifact
  comparison proves the property for program behaviour.

## 3. Why the lane must not enumerate dependents with its own resolver

The first-version lane resolves program scopes with its own code
(`resolved_program_scopes`). The encoder holds a second one
(`replacement_check`) and a third one (`_owning_program_specs`, for
composition modules). Five security review rounds each found a module or a
program that the composer or the engine reads and the lane did not: co-scoped
modules, recursive program imports, implicit scopes, empty scopes, `.yml`
specs, qualified anchors that resolve to decoy files, program ids with
whitespace, auto-gate synthesized names, and recursion that stopped at an
unrecognized jurisdiction. Each fix closed one case. The class stayed open.

The measurement adds one more case the lane would miss: the Colorado SNAP
program does not name 273.10 in its scope, but the engine includes 273.10
entries in its compiled artifact through imports.

**Design rule: the lane never decides which units can be affected.** It
validates all of U on both trees with the real tools. It skips execution only
where it can prove, from byte-equal inputs to a deterministic tool, that the
result is equal.

## 4. What is executed

### 4.1 Trees

B and C are both materialized from Git objects, as exact raw blobs of the
**full** tree (the composer loads every YAML file under the root, so a
filtered tree is a different corpus). Each is a directory named
`rulespec-<country>`, because both engines accept only that name. The
existing raw materializer applies: no symlink, no gitlink, bounded sizes, no
attribute processing. rulespec-us main is 15,813 regular files, 105 MB, with
no symlink or gitlink.

### 4.2 Tools, each bound by its RuleSpec pin

| Tool | Pin in `.axiom/workflow-toolchain.toml` | Used for |
| --- | --- | --- |
| Validation engine | `axiom_rules_engine_ref` | atomic compile of every module; companion tests |
| Composer | `axiom_compose_ref` | compose every ProgramSpec |
| Program engine | `axiom_artifact_rules_engine_ref` | compile every composed program |

The program engine is the engine that builds the program artifacts that
rulespec-us publishes (`program-artifacts.yml`). Programs are validated with
it because that is what is served. The lane runs the exact command line that
`tools/build_program_artifacts.py` runs, in a neutral working directory.

### 4.3 Per unit, on B and on C

1. Module: compile atomically with the validation engine. Record the exit
   status, the normalized error (temporary paths replaced), and the artifact
   digest.
2. Program: compose with the corpus loaded from the tree root, then compile
   with the program engine. Record status, error, composed digest and
   artifact digest.
3. Deduction: when a unit's artifact digest is equal on B and C, and its
   companion test file is equal, its test results are equal. The engine run
   is a pure function of the artifact and the request. No test runs.
4. Otherwise run the unit's companion tests on B and on C, case by case.

### 4.4 Comparison rules (all must hold; anything else refuses)

Each compiled entry carries `id = <module target>#<name>`. "Primary entries"
are entries whose target is the primary.

- **Status.** compile-ok on B and compile-fail on C refuses. A different
  failure on B and C refuses. Fail on B and compile-ok on C is recorded as
  "newly compiles"; its companion tests run on C and must pass.
- **Entries outside the primary** are byte-identical on B and C in every
  artifact (canonical JSON), and the evaluation order restricted to them is
  equal. A difference refuses. This proves that no other module or program
  logic changed.
- **Primary entries.** Each entry that differs in a field other than
  `source` and `source_url` must be declared: a behaviour change
  (`changes`), an interface change, an added or a removed export, all from
  the `replacement_check` report that the receipt binds.
- **Interface readers.** When a primary entry's interface (dtype, entity,
  period, unit, `indexed_by`, semantics) changes, no entry outside the primary
  in any artifact may reference that name. A reader that must change is a
  second unit, which this lane does not admit.
- **Tests.** A case that passes on B and fails on C refuses. The dependent's
  test cannot change in the same transaction, so a declaration cannot excuse
  it.

Program behaviour follows: a program's outputs are a function of its
artifact. Its non-primary entries are unchanged. Its primary entries differ
only where declared. So O′ differs from O only through declared changes.

### 4.5 Dependents

The dependents are read from the artifacts, not resolved: a module or program
is a dependent when its artifact on B or C holds a primary entry, or its
artifact differs between B and C. This list is reported and bound. It is not
a safety input: every unit is validated whether it is listed or not.

## 5. What the receipt binds

One new signed field of the `reviewed_replacement` binding,
`cross_jurisdiction` (only when the new switch is on):

- B and C commit ids and their tree ids;
- the three tool identities (engine commits and binary sha256, composer
  commit and package tree sha256);
- the digest of the complete differential report (every unit: path, sha256,
  status and normalized error on B and C, artifact digests, test results);
- the dependents (section 4.5), each with path, sha256, kind, companion
  sha256, and B and C artifact digests;
- every pre-existing failure among the dependents (section 7), by path,
  sha256 and normalized error;
- the `replacement_check` report and declared-change digests (already bound).

## 6. What the guard checks

- **At installation** (a change that adds the receipt): every path that the
  validation read must have the same blob in the installing head as in C.
  These are all paths under a recognized jurisdiction directory and under
  `programs/`, except `.axiom` directories, plus
  `.axiom/workflow-toolchain.toml`. This replaces the recomputed closure of
  the first version. It needs no resolver: any change refuses. If main moved
  in the meantime, the replacement is signed again.
- **Persistently:** unchanged from slices 3–4 (owner layouts, primary and
  companion digests, removed-export readers, added-name collisions). Later
  changes of dependents go through rulespec-us CI, which compiles every
  module (`engine-root-load`) and every program (`program-artifacts`).

## 7. Pre-existing failures

A unit that fails on B cannot be validated. Rules:

- fail on B, the same normalized failure on C: recorded as "unvalidated,
  pre-existing failure", bound by path, sha256 and error;
- a **program** that fails on B or on C refuses, because programs are served
  and the published release builds all of them;
- if the primary itself fails on B (it does for 273.7–273.10, see below), C
  must compile it, and every primary entry in a program artifact is a "new"
  entry. It must still match the declared set.

Measured on main `1aaae575` with the validation engine `89571cc2`:
5,067 modules, 4,539 compile, **528 fail** (364 plural citation paths, 110
composition modules on the atomic surface, 41 unknown `source_verification`
fields, 12 invalid file paths, 1 unresolved import). This equals the count
that `tools/known-engine-load-failures.txt` excuses.

The 42 modules that import any of 273.3–273.10 (14 jurisdictions):
**37 fail on B**, 5 compile. Over all 12 targets: 50 importers, 42 fail.
273.10 and 33 of its importers have a companion test. The encoder's `test`
command ran 33 of these files and **executed 0 test cases on B**: every file
fails at load. It refused the 34th (in `us-mo`) because the module is outside
the four module roots. So, for the sections that matter,
the module-level baseline is empty. The only baseline of behaviour is the
program artifacts.

## 8. Measurement (main `1aaae575`)

Importers are the static transitive `imports:` closure. "Programs" are the
programs whose artifact from the **program engine** holds at least one entry
of the target. "Sig. engine" is the validation engine, the only engine in
the signing runtime.

| Target | Importers | Jurisdictions (foreign) | Depth 1/2/3/4 | Importers failing on B | Target compiles (sig. engine) | Programs | Programs that compile: program engine / sig. engine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7 CFR 273.3 | 9 | 7 (6) | 3/6/–/– | 8 | yes | 11 | 11 / 0 |
| 7 CFR 273.4 | 10 | 7 (6) | 5/5/–/– | 8 | yes | 11 | 11 / 0 |
| 7 CFR 273.5 | 9 | 7 (6) | 4/5/–/– | 8 | yes | 11 | 11 / 0 |
| 7 CFR 273.6 | 9 | 7 (6) | 3/6/–/– | 8 | yes | 11 | 11 / 0 |
| 7 CFR 273.7 | 12 | 7 (6) | 5/7/–/– | 12 | **no** | 12 | 12 / 0 |
| 7 CFR 273.8 | 6 | 5 (5) | 5/1/–/– | 6 | **no** | 11 | 11 / 0 |
| 7 CFR 273.9 | 26 | 13 (13) | 22/4/–/– | 26 | **no** | 11 | 11 / 0 |
| 7 CFR 273.10 | 34 | 14 (13) | 9/23/2/– | 34 | **no** | 11 | 11 / 0 |
| 7 USC 2014 (a, c, d, g) | 0 each | – | – | – | yes | 3–9 | all / 0 |
| 7 USC 2014(e)(2) | 10 | 3 (2) | 5/3/2/– | 6 | yes | 11 | 11 / 0 |
| 7 USC 2014(e)(2)(B) | 12 | 3 (2) | 2/5/3/2 | 6 | yes | 11 | 11 / 0 |
| 7 USC 2014(e)(6)(A) | 7 | 3 (2) | 5/2/–/– | 6 | yes | 11 | 11 / 0 |
| 7 USC 2017(a) | 5 | 2 (2) | 4/1/–/– | 5 | **no** | 11 | 11 / 0 |
| FY2026 COLA maximum allotments | 37 | 14 (13) | 6/12/17/2 | 37 | **no** | 11 | 11 / 0 |
| FY2026 COLA deductions | 41 | 14 (13) | 11/11/17/2 | 41 | **no** | 11 | 11 / 0 |

Notes:

- 7 USC 2014 is already split into paragraph modules on main; each is
  measured.
- The 11 programs for 273.10 are the SNAP FY2026 programs of AL, AZ, CA, CO,
  FL, GA, MA, NC, NY, SC and TN. Colorado's scope does not name 273.10; the
  engine includes it through imports. Seven of the eleven use
  `auto_gate_outputs`.
- All 134 programs compile with the program engine `98af0dce`. With the
  signing-runtime engine `89571cc2`, 20 compile (TANF, tax and payroll
  programs); **none of the 11 SNAP programs compiles**: 109 programs fail on
  plural `corpus_citation_paths` (for SNAP, through 273.7) and 5 on unknown
  `source_verification` fields.

### Validation time (measured on a 12-way laptop; per tree)

| Step | Serial | Measured wall |
| --- | --- | --- |
| Atomic compile of 5,067 modules (validation engine, 0.93 s each) | 78.5 min | 6.6 min with 12 workers |
| Load the composer corpus once (5,217 YAML files) | 55 s | 55 s |
| Compose 134 programs after one load | 0.75 s | 0.75 s |
| Compile 134 programs (program engine) | 23 s | 23 s |
| Companion tests of 273.10 and its importers (load failures only on B) | 48 s | 48 s |

For a 273.10 replacement, B and C together cost about **17 minutes** on 12
workers and about **40 minutes** on a 4-core hosted runner. The composer is
the exception: the provisioned launcher composes one spec per process and
reloads the corpus each time, so 134 programs on two trees cost
2 × 134 × 55 s ≈ **4.1 hours** serial through the launcher, against about 2
minutes when the corpus loads once.

## 9. Attack analysis

Each finding of the five review rounds of slices 3–4, and what makes it
impossible here.

| Finding | Why it cannot happen |
| --- | --- |
| R1-1 dependent census incomplete; later importer | No census is trusted. Installation requires every read path equal to C. |
| R1-2/R1-5 Git wrapper, `git archive` | Same raw-blob materializer, full tree, no attributes. |
| R1-3 `--all` skips checks | Persistent checks unchanged; installation check is tree equality. |
| R1-4 oracle contract from candidate | Unchanged from slices 3–4 (base bytes). |
| R1-6 program jurisdiction | Jurisdiction is not a safety input any more. |
| R1-7 status after commit | Unchanged (inside the transaction). |
| R1-8 switch-off behaviour | New switch gates parser, imports and readers; tests compare bytes. |
| R1-9, R2-1 duplicate keys, escaped key | Unchanged strict decoding on the parsed field. |
| R2-2, R3-1 co-scoped and recursively imported modules | Every module is compiled; non-primary entries must be identical in every artifact. |
| R2-3 program-only change returns early | Unchanged persistent checks; installation tree equality. |
| R3-2 dependent companion changed after signing | Covered by tree equality. |
| R4-1, R5-1 implicit or empty scope | The real composer composes every spec as production does. |
| R4-2 traversal stops at an unrecognized jurisdiction | No traversal. The engine resolves imports. |
| R4-3 program dependency not executed | Every program is composed and compiled on both trees and compared. |
| R5-2 `.yml` programs | Every file under `programs/` must be a `.yaml` ProgramSpec, as the publishing build discovers them; any other file refuses. |
| R5-3 qualified anchors to decoy files | The composer and the engine resolve them; the lane does not. |
| R5-4 program id whitespace | Not read by the lane. |
| R5-5 auto-gate synthesized names | The composer synthesizes them on both trees; a changed non-primary entry refuses. |
| Pre-existing R1-10/R1-11 (rollback replay, stale old-layout owner) | Out of scope; #2413. |

New attack surfaces and their closure:

- **Tool substitution.** Each tool is bound by pin and binary digest; the
  digests are in the receipt.
- **Non-determinism.** Each unit compiles twice on B; differing digests
  refuse.
- **Environment.** No `AXIOM_RULESPEC_REPO_ROOTS` from the caller; the lane
  sets it per tree, with a neutral working directory.
- **Cost exhaustion.** Bounded tree size; a time limit per unit refuses.

## 10. What stays refused

Rules 1, 2, 4, 6 and 7 of the first version stay in force. Only rules 3 and
5 are lifted, and only when the cross-jurisdiction validation ran and is
bound. Also refused: an interface change that a non-primary entry reads, any
dependent test that goes from pass to fail, any program that fails on B or C,
composition files (#1723), the generalist review.

## 11. Splitting a section file

Replacing one glued section file by paragraph files at child paths (plus
possibly a thin parent) is a **separate slice**. It reuses this validator
unchanged, but needs four things this slice does not have:

1. admission of added paths and a deleted or rewritten parent;
2. an owner census and a receipt for N new paths;
3. a declared move map (`old id → new id`), because entry ids change from
   `…/273/10#x` to `…/273/10/a#x`;
4. comparison modulo the move map: an entry that moved must be
   byte-identical apart from its id.

Importers that read names from the old file are validated the same way:
their artifacts must be identical modulo the move map. An importer that
imports the old path by name compiles only if the thin parent still exposes
the name; otherwise it fails on C and the split refuses until that importer
is a second unit.

## 12. What is missing today, and the smallest change

The design needs the composer and two engines inside the signing runtime.

| Need | In the signing runtime today | Smallest change |
| --- | --- | --- |
| Composer at `axiom_compose_ref` | **Yes**: provisioned launcher, passed as `--axiom-compose-path` | (performance) a second launcher that loads the corpus once and composes many specs: `scripts/provision_axiom_compose_runtime.py`, axiom-encode |
| Validation engine at `axiom_rules_engine_ref` | **Yes** | none |
| Program engine at `axiom_artifact_rules_engine_ref` | **No.** `targeted-signed-reencode.yml` and the trusted supervisor bind one engine only (`rules_engine_ref`). | Check out, build and `engine-bind` a second engine at the RuleSpec pin `axiom_artifact_rules_engine_ref` in `targeted-signed-reencode.yml` and in the supervisor provisioning, axiom-encode (signing lane, code owner review) |
| Real composer and program engine in tests | **No.** The `real-engine` CI job builds one engine and no composer. | Add both to the `real-engine` job in `ci.yml`, axiom-encode |

Without the program engine, the validation engine compiles **none** of the
programs that read 273.3–273.10, and none of their importers' companion tests
execute. A lane built on the signing runtime as it is would validate
nothing for these sections. The one alternative that needs no second engine
is to make rulespec-us use one engine for both pins. That needs every program
to compile with `89571cc2`, which needs 273.7 and the modules with unknown
`source_verification` fields fixed first: the replacements this lane is for.

## 13. Remaining work after the program engine is provisioned

1. Universe validator module behind a new switch (`Final`, exact `True`
   only), with the differential report: about 3 days.
2. Writer, receipt field and guard installation check: about 2 days.
3. Real-tool tests (both engines and the composer in CI), every review case
   above as a test, mutation testing: about 4 days.
4. Section split slice: about 4 days after that.

Each step goes through the review cycle of `CLAUDE.md`.
