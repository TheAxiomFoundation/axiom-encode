# Reviewed replacement across jurisdictions (design and measurement)

Status: **built; the readers and the validator are on, the writer is off**
(`docs/reviewed-replacement-activation.md`; the section split of section 11 is
switched off). No replacement can be admitted while the writer is off
(section 13.6 names the engine that it needs). The measurement below shows
that the signing runtime cannot execute the programs that read the federal
SNAP sections today. Section 12 names what is missing and the smallest change
that supplies it. Section 13 explains why the served programs execute on
the validation engine although it cannot compile them, and recommends an
engine plan. Nothing in this document turns anything on.

This document extends "Slices 3–4" of
[local-reviewed-replacements.md](local-reviewed-replacements.md), whose
first-version resolver this design replaced.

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

**Scope (coordinator decision, 2026-12-02, after review round 5 of #2408).**
The whole-tree validation of this document is the dependent analysis of
**every** replacement, also the narrow, same-jurisdiction one (for example
the Arizona State files). The hand-made resolver of slices 3–4
(`resolved_program_scopes`, `dependent_closure`, `export_readers`,
`co_scope_names`, `unsupported_program_dependencies`) and the rules of the
first-version shape that exist only because of it are **removed**, not kept
beside this design. Kept from #2408: the receipt field and its binding, the
writer mechanics (trusted admission, raw materialization, owner census,
journaled install), the guard readers, the UTF-8 file-name fix, and the
admission of #2403.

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
compiles all of U on both trees with the real tools. A companion test is
skipped only when a positive structural rule shows that every input it can
read is byte-identical on B and C (section 4.3); anything the rule cannot
show runs the test, because the executor reads input declarations from
source YAML that artifacts omit, also through modules that a case names and
their imports.

## 4. What is executed

### 4.0 Trusted inputs and refusals

Two review rounds each found a new way for a tool to read a file that the
receipt does not bind: a manifest that installation replaces (round 2,
finding 1) and an absolute `extends` outside the tree (round 2, finding 2).
So the lane does not start the tools on a tree until a static scan has
shown that every file any tool can read is a module of the tree. The
dynamic validation only ever runs on such trees.

Refused up front, on both trees (`enumerate_units`, `reference_issues`,
the raw materializer):

1. a symlink, gitlink or non-regular entry anywhere;
2. a YAML file under a jurisdiction with another suffix than `.yaml`, and
   any file under `programs/` that is not a `.yaml` ProgramSpec;
2a. a path under a jurisdiction or `programs/` that the tools would rewrite
   (review round 7). The composer turns a module's file name into an import
   (`<country>:<path without .yaml>`), and the program engine trims
   whitespace and the quotes `'` and `"` from an import's ends, splits it at
   the first `#` and the first `:`, trims whitespace and `/` from the path,
   and appends `.yaml` unless the path ends in `.yaml` or `.yml`. So a
   module, test or program path may use any Unicode character except the
   quotes `'`, `"` and the backtick, `#`, and control characters; no path
   segment (and no file name without its suffix) may start or end with
   whitespace; the path must be in Unicode form NFC; a module's name without
   `.yaml` must not end in `.yaml` or `.yml`; and no two files of the tree
   may be equal once case and Unicode form are folded (a case-insensitive or
   normalizing file system would serve one for the other). Inner spaces,
   `:` inside a segment, `%` and dots are allowed: no tool rewrites them.
   On rulespec-us `1aaae575` no path is refused by this rule;
3. a YAML file (any directory, `.yaml` or `.yml`, test files included)
   that does not parse, or that duplicates a key at its top level (a test
   file: at any level), because serde_yaml (the engines) refuses a duplicate
   that PyYAML (composer, executor) silently resolves;
4. an `extends` key in any YAML file, at any depth, decided on the decoded
   mapping keys (an escaped `"\u0065xtends"` decodes to `extends` in every
   parser; review round 3, finding 1). Every rule of this list is decided
   on the decoded structure, never on raw text;
5. any reference that is not an exact canonical reference to a module unit
   of the tree: `<jurisdiction>:<path>[#fragment]`, no surrounding or inner
   whitespace or quotes, no empty, `.`, `..` or `~` segment, no `$`, `%`,
   glob or URL character, no file suffix, and `<jurisdiction>/<path>.yaml`
   must be in `Units.modules`. This covers relative and escaping paths,
   absolute paths, home and environment expansion, URLs, missing targets,
   wrong suffixes and non-module files (a `.md` or `.json` beside a module
   is never a target);
6. a reference into an owner-manifest directory
   (`<jurisdiction>/.axiom/encoding-manifests/...`), by name, besides rule 5
   (install paths are `.json` and are never units);
7. a reference `us:<path>` when `<path>.yaml` also exists at the tree root
   (the program engine tries the tree as a standalone repository first);
8. any path component inside the tree named `_axiom` or `rulespec-*` (a
   rule repository the program engine would search inside the tree);
9. outside the tree: an isolated parent holding anything else, or an
   ancestor holding an entry named like a rule repository for any prefix
   the tree could import (section 4.3).

The reference fields, read from each tool's source at its RuleSpec pin:

| Tool (pin) | Fields it resolves to a file |
| --- | --- |
| Program engine (`axiom_artifact_rules_engine_ref`, `rulespec.rs` `load_rulespec_document_inner`, `resolve_rulespec_import`, `candidate_rule_repo_roots`) | top-level `extends` (joined to the file's directory; an absolute path replaces it; no suffix added); top-level `imports`: `<prefix>:<path>` searched under `AXIOM_RULESPEC_REPO_ROOTS`, beside and above the importing file, in `_axiom` and the working directory; any other string is a relative or absolute filesystem path with `.yaml` appended |
| Validation engine (`axiom_rules_engine_ref`, `rulespec.rs` `resolve_import_target`, `FsModuleSource`) | top-level `imports`: exact `<prefix>:<atomic root>/<path>[#fragment]` under the explicit `--rulespec-root` only; `extends` refused |
| Composer (`axiom_compose_ref`, `core.load_corpus_from_roots`, `spec.ProgramSpec`) | every `*.yml`/`*.yaml` under the root except test files is a corpus module, with its top-level `imports` (must contain `:`); a ProgramSpec's `program`, `scope` anchors (every key but `jurisdictions`, `include`, `exclude`; `<prefix>:<path>`, or a path under `federal` = `us`, `state` = the program's jurisdiction, or the key itself) and `scope.jurisdictions`; it emits the composed program's `imports` from these |
| Test executor (`cli._execute_rulespec_test_file`, `companion_entities.declared_input_entities`) | every `<prefix>:<path>#<name>` string of a case, and the `imports` of the module it names (transitively); its authorized roots |

Runtime evidence, kept as a second line:

- every compiled entry's `id` names a module of the tree; an entry without
  an `id` refuses unless it is one of the composed document's own rules
  (an absolute `extends` to a file in no `rulespec-*` directory yields
  entries without an `id`);
- the test executor's authorized roots are exactly the tree (no dependency
  roots), or the run refuses;
- the test executor gets the bound composer, so a composition module's
  companion test is composed and executed; a missing or non-executable
  composer refuses (round 3, finding 2).

`tests/test_reviewed_replacement_universe.py`
(`test_trusted_inputs_generator_refuses_or_validates_without_a_decoy`)
tests this statement with a generator: small trees with one injected
reference form (canonical in tree, with fragment, missing, with suffix,
escaping, non-module file, into manifests, relative in tree and escaping,
absolute, home, environment, URL, whitespace, and `extends` in tree,
escaping, absolute and into manifests) at one of four places (a module, a
non-module YAML file, a program anchor, a test case). Decoys stand at every
escape target, in a non-module file of the tree, in a RuleSpec-shaped owner
manifest and in a module under an owner-manifest directory. Every tree is
refused by the scan or validated with the real engines and composer, and a
validated tree's artifacts and test outcomes never contain decoy content.
Separate tests show that the decoys are real: with the scan off, the
program engine reads an absolute `extends` and the origin check accepts its
entries (round 2, finding 2), and a manifest read through `extends`
compiles before installation and fails after it (round 2, finding 1).

Measured on rulespec-us main `1aaae575`: the scan refuses nothing on
either tree (15,813 files) and takes about 10 seconds per tree.

### 4.1 Trees

B and C are both materialized from Git objects, as exact raw blobs of the
**full** tree (the composer loads every YAML file under the root, so a
filtered tree is a different corpus). Each is a directory named
`rulespec-<country>`, because both engines accept only that name, at
absolute paths of equal length (`<tmp>/b/` and `<tmp>/c/`). The
existing raw materializer applies: no symlink, no gitlink, bounded sizes, no
attribute processing. rulespec-us main is 15,813 regular files, 105 MB, with
no symlink or gitlink.

C is the tree that installation produces, not the candidate commit as it
is: every superseded owner manifest is deleted and the canonical owner path
holds a fixed placeholder, because the signed manifest's bytes exist only
after signing (they bind the validation report). So the validated tree and
the installed tree differ only in the bytes of that one file, and rules 5
and 6 of section 4.0 prove that no unit reads it. B is the base as it is.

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

Each tree is materialized alone in an isolated directory, and every compose
and compile runs in a work directory inside it. The pinned program engine
looks for rule repositories beside and above every importing file, so the
lane refuses a layout where any ancestor is named like a rule repository or
holds an entry named `rulespec-<prefix>`, `rulespec-<country>` or `_axiom`
for any prefix the tree could import (a superset taken from every unit's
text). After compiling, every compiled entry's origin must be a module file
of the tree; anything else refuses. A test with a decoy repository beside
the tree shows that the engine does read it when the layout check is off,
and that the origin check then refuses.

1. Module: compile atomically with the validation engine. Record the exit
   status, the first line of the error for people, and the sha256 of the
   complete labelled diagnostic; two failures are the same only when the
   whole diagnostic is.
2. Program: compose with the corpus loaded from the tree root, then compile
   with the program engine. Record the same, and the artifact digest.
3. Companion tests run on B and on C (on C only for a module that newly
   compiles), case by case, in worker processes (the executor is bound by
   Python, so threads do not scale). Cases are identified as the executor
   names them (`name`, or `case_<index>`), with their position; duplicate
   names refuse. A companion test on one tree only refuses.

   **Selection (default `affected`; `all` runs every test).** Round 2,
   finding 3 showed a test of an unrelated module that supplies an input
   through another module's import closure, so a test is skipped only on a
   positive rule. The input closure of a companion test is the test file,
   its module, every module that an exact reference string (a canonical
   module reference, with or without `#name`, as a key or a value) in the
   test file names, and, transitively, every module that such a module's
   imports or reference strings name.
   Composition modules always run (the composer reads the whole corpus).
   A test is skipped only when its closure is known on both trees, the two
   closures are the same set of paths, and every file in it has the same
   bytes on B and C, and when the test passes the executor's static checks
   (its cases load, its case names are distinct, no case expects a scoped
   refusal): a test that fails them errors at the run or setup stage, which
   refuses even when identical on both trees. The closure is unknown, and the test runs, when a file
   in it does not parse or has a duplicate key, carries an import that is
   not an exact canonical reference to a module file of the tree, or when
   the test file names a module that is not in the tree or holds a `#`
   string that is not an exact reference. A skipped unit whose compile result is not identical
   (or the same pre-existing failure) refuses: the closure missed a file the
   engine reads (the engine runs as a subprocess, and its compile of the
   unit is the check on what it reads; a case run reads only the compiled
   artifact). Every test that runs is run under a Python audit hook that
   records the tree files the Python executor opens; a non-composition test
   with a known closure that opens a tree file outside it refuses (in both
   modes, so `all` is stricter than before, never looser), because then the rule
   that skips the others is wrong. Each skipped unit carries the count and
   digest of its closure (`units[].tests`); the report records the mode and
   the counts (`companion_test_selection`), and the receipt binds the mode,
   the counts and the digest of the skipped list (`companion_tests`). The
   `all` mode is a parameter of the validation API; the writer uses
   `affected`.

### 4.4 Comparison rules (all must hold; anything else refuses)

Each compiled entry carries `id = <module target>#<name>`, except a composed
program's own rules (transformations), which carry none and are keyed by
name under a fixed composition label. "Primary entries" are entries whose
target is the primary.

- **Status.** compile-ok on B and compile-fail on C refuses. A different
  failure on B and C (by the digest of the full diagnostic) refuses. A
  module that fails on B and compiles on C is recorded as "newly compiles";
  its companion tests run on C and must pass. A program that fails on B
  refuses, whether or not it compiles on C: a published program must be
  validated on both trees.
- **Entries outside the primary** are byte-identical on B and C in every
  artifact (canonical JSON), and the evaluation order restricted to them is
  equal. A difference refuses. This proves that no other module or program
  logic changed.
- **Primary entries.** Each entry that differs in a field other than
  `source` and `source_url` must be covered by its `Permission`, built from
  the `replacement_check` report that the receipt binds. Each declaration
  grants one capability, never "the whole entry": `added` lets the entry
  appear, `removed` lets it disappear, `type_changed` lets exactly its
  listed fields change, and a behaviour change lets the definitions
  (`expr`, `versions`, `rounding` and the resolved unit definition) change
  from its date, with the timeline before that date equal. Entries are
  compared on their **effective definition**: the entry plus everything the
  runtime resolves into it. Both engines' `ProgramSpec::to_program` resolve
  an entry's `unit` against the program's unit table (a currency's
  `minor_units` becomes the precision of the entry's `rounding`); the other
  tables an entry resolves at runtime (relations, other entries) are
  compared on their own. So a unit definition change (for example USD
  `minor_units` 2 to 0) is a behaviour change of every entry that uses the
  unit, applies at every date, and needs that entry's dated behaviour
  declaration; a module-level `units` declaration does not cover it
  (review round 4, finding 1). Declarations combine by intersection: a capability granted by
  one declaration keeps its own restriction, and the same capability
  declared twice keeps the stricter one (the later date, the common
  fields). So an interface declaration never cancels a behaviour date
  (round 2, finding 4). A property test checks every combination of
  declarations, in any order, against an independent oracle. The program
  engine compiles a rule with one open-ended version as "applies at every
  date", so adding a dated version changes the timeline before the declared
  date, and that refuses.
- **Interface readers.** When a primary entry's interface (dtype, entity,
  period, unit, `indexed_by`, semantics) changes, no part of any artifact's
  program outside the primary's own entries may reference that name: other
  entries in full, relations (their derivation predicates), units and the
  module block (round 3, finding 3: a relation predicate read the entity of
  the primary). A reader that must change is a
  second unit, which this lane does not admit.
- **Tests.** A case that passes on B and fails on C refuses; for a module
  whose artifact changed, a test that cannot run on C refuses. A test that
  errors identically on both trees is accepted only when the failing stage
  is the module's own atomic compile, established by the code path: the
  lane compiles a non-composition module itself, exactly as the executor
  does, before any case, and the module's status is `pre-existing-failure`.
  For a composition module the lane runs the pipeline's composition path
  one step at a time, so its stage is known from the code path:
  `owner-resolution` (not exactly one owning ProgramSpec), `composer` (the
  composer failed, timed out, raised an OS error or wrote no program),
  `composed-compile` (the composer produced a program and the engine
  refused to load or compile it), then `run`.

  **Owner decision 2026-12-03 (option C).** An identical failure on both
  trees is also accepted when both are `composed-compile` failures with the
  same engine diagnostic (work directory labelled) and the module's atomic
  status is `pre-existing-failure`. `owner-resolution`, `composer`, `run`,
  `setup` and any mixed pair refuse, also when identical (review round 4,
  finding 2). The executor's own owner resolver is not trusted: its "no
  owner" refuses. When the composed program fails on B and compiles on C
  (the replacement repairs it), every companion case must run and pass on
  C; the reverse refuses. The accepted composed-compile failures are listed,
  path and diagnostic digest, in the report and in the receipt
  (`accepted_composed_compile_failures`).

  **Owner decision 2026-12-05 (D1).** The lane finds a composition
  module's owning ProgramSpecs on both trees. A program owns a module when
  the program engine loads the module for that program's composed program:
  the closure of the composed program's imports, followed recursively
  through the tree's module files with the engine's own resolution (both
  key forms, the engine's root order). Each import, the composer's own
  included, is read exactly as the engine reads it (`engine_import_target`);
  an import the engine would read differently from its raw text refuses. The composer's imports alone are not
  enough: it indexes modules under its corpus keys and can stop short of
  what the engine loads (review round 6). An import that resolves to no
  file, or to a file that is not a module, makes that program's closure
  unknown, which refuses. After each program compile, every compiled
  entry's origin module must be in that closure, or the lane refuses. The pipeline's resolver can add owners but never
  remove one; an owner only the composer shows is added and tested. Any
  ProgramSpec or module the resolver's loader cannot read refuses, and so
  does a program the composer did not compose: a read failure or a missing
  composition is never taken for an absent owner (review round 5). A module with several owners has its companion run under each
  owner, each composed by the pinned composer, and every owner must satisfy
  the rules above (an accepted identical composed-compile failure is listed
  per owner; a first compile on C needs every case to pass under that
  owner). The owners used are listed in the report and the receipt
  (`composition_owners`). A module that no program loads and the resolver
  gives no owner, on either tree, is accepted and
  listed (`unowned_composition_modules`); an owner on one tree only, or
  different owners on the two trees, refuses.

  **Limit of unowned modules, in plain words.** An unowned composition
  module is served by no program, and its companion test cannot run on
  either tree. The lane records it and does not validate it.

  **Limit, in plain words.** For these composition modules an identical
  first failure can hide a second fault behind it. Their companion tests
  cannot run on either tree until the composed program compiles. Where a
  program artifact exists for them, the comparison of program artifacts by
  both engines still applies; nothing else is checked for them. A setup error (a missing
  tool, an executor exception, a malformed test file) on both trees is not
  evidence that the trees agree: it refuses (round 3, finding 2). For a module
  whose artifact is identical, any change of a case's outcome refuses
  (also fail to pass): nothing in its compiled behaviour changed, so the
  difference comes from an input outside the declared changes. The
  dependent's test cannot change in the same transaction, so a declaration
  cannot excuse it.

Program behaviour follows: a program's outputs are a function of its
artifact. Its non-primary entries are unchanged. Its primary entries differ
only where declared. So O′ differs from O only through declared changes.

### 4.5 Dependents

The dependents are read from the artifacts, not resolved: a module or program
is a dependent when its artifact on B or C holds a primary entry, or its
artifact differs between B and C. This list is reported and bound. It is not
a safety input: every unit is validated whether it is listed or not.

## 5. What the receipt binds

The `reviewed_replacement` binding (schema v2) has a `cross_jurisdiction`
field in place of the resolver-derived dependents of v1:

- the read sets of B and C: the sha256 and count of every `git ls-tree`
  entry of the commit (mode, type, object id, size and path) except the
  exact paths the install writes or deletes: the canonical owner path and
  each superseded owner path (`install_paths`). Every other file, other
  manifests and `.axiom` files included, is bound;
- the three tool identities: the validation engine (commit from its
  binding receipt, binary sha256), the program engine (commit and sha256 as
  the runtime attestation records them), the composer (commit and package
  tree sha256 from its runtime attestation, launcher sha256);
- the digest of the complete report (every unit: path, kind, status,
  normalized errors and artifact digests on B and C, test results);
- the number of units;
- the dependents read from the artifacts (section 4.5): path, kind, status
  and the B and C artifact digests;
- the pre-existing failures (section 7), by count and the digest of their
  exact list (the list is in the report);
- the declared names that the comparison accepted.

The `replacement_check` report and declared-change digests stay bound as in
v1.

## 6. What the guard checks

- **At installation** (a change that adds the receipt): the read set of the
  installing head commit must equal the bound candidate read set, and the
  read set of the guard's actual base (the tree the change is installed
  onto) must equal the bound base read set. No resolver, no closure: any
  change of any bound path refuses. If main moved after signing, the actual
  base differs and installation refuses, so installing the candidate can
  never revert a change that validation did not see; the replacement is
  signed again on the new main.
- **Persistently:** no other owner layout names the module, and the primary
  and companion keep their signed digests. Nothing else is persistent:
  later changes of any other file go through rulespec-us CI.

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
| Static reference scan (section 4.0), both trees | 16 s | 16 s |
| Every companion test (5,060 files, 16,781 cases), both trees, 12 worker processes | about 11 CPU-hours | **45.7 min** |

The test stage was measured on main `1aaae575` with B = C (two identical
materialized trees), through `check_companion_tests` itself: 2,741 s wall,
536 test files error at load on both trees. The test executor is bound by
Python (its checkout audits stat every directory per reference, about 4 s
per file), so threads do not scale and the lane runs tests in worker
processes. The first run gave 11 spurious refusals: the executor writes an
artifact named after the absolute module path, and the longer C path
exceeded the file-name limit for 11 modules. The trees now sit at paths of
equal length (`b/` and `c/`; unequal lengths refuse) and the mangled path is
labelled in diagnostics; a rerun of those 11 files and 13 other erroring
files gave no refusal.

For a 273.10 replacement, B and C together cost about **63 minutes** on 12
workers (17 minutes of compiles, 46 of tests) and about 2.5 to 3 hours on a
4-core hosted runner (scaled by cores, not measured). The owner chose no
selection, with a selection from a static scan of each test file's
references unioned with the import closure as the fallback if this cost
was too high. A rehearsal of a 7 USC 2014(a) replacement on the full tree
projected about 5 hours (compiles about 49 minutes, composition owner
lookups about 56 minutes, about 11,000 test jobs about 3 hours), above the
240-minute job limit of that time (360 minutes today) and too near the
new one, so the lane now uses that fallback (section 4.3,
"Selection") and finds composition owners with one import graph per tree
(`composition_owner_index`) in place of one resolver walk over every program
per module. The new index gives the resolver's answer for all 110 composition
modules of both rehearsal trees (owner lookups: about 1 minute per tree in
place of about 75 seconds per module). The same rehearsal with the change
took **93 minutes** on 8 workers on a loaded 18-core machine: compiles 46
minutes, owners and selection 5, companion tests 32 (110 runs: the primary
and every owned composition; 5,419 tests skipped with byte-identical
closures), determinism recheck 9. A 4-core hosted runner is not measured. The composer is
the exception: the provisioned launcher composes one spec per process and
reloads the corpus each time, so 134 programs on two trees cost
2 × 134 × 55 s ≈ **4.1 hours** serial through the launcher, against about 2
minutes when the corpus loads once.

`.github/workflows/whole-tree-validation-timing.yml` runs the validation on the
hosted runner: by dispatch only, on the runner class of the signing job, with no
secret, no signature and no write. `scripts/time_whole_tree_validation.py` sets
the validation switch inside its own process only, and changes no committed
switch. The first lines of its report (`mode`) say whether the run had a
stand-in or a real candidate. In both modes a pass is no approval and signs
nothing.

**Stand-in** (`rulespec_ref` alone). The unit is fixed,
`us/statutes/42/1397ff/e.yaml`, and the candidate is the base tree with one
trailing comment line in it, so **a run measures time, not correctness**. No
other module imports this unit, so two
stages are at their floor: only the unit's own companion test and the test of
every composition that a program serves run, and the determinism recheck has no
changed unit. A replaced module with importers adds the companion test of every module that reaches it,
and its real changes add rechecks. So **a run inside the job limit does not
show that the lane fits that limit for a widely imported unit**; the compile
stages are the part that carries over.

**Real candidate** (`candidate_ref`, `module_path` and `citation` as well, all
three or none). The candidate tree is the tree of that commit, so a corrected
module can meet the whole-tree validation before the signing run is approved.

- The commit is on a branch of rulespec-us and descends from `rulespec_ref`. It
  differs from it in the module, its companion test and the derived index at
  most; the module must change. Any other path refuses by name before a tool is
  built, and so does a renamed module, a symlink, a submodule, a file over the
  lane's size limit, a commit of a fork, or a citation that is not the
  module's.
- Anybody with write access can push such a commit. The script reads it as raw
  Git objects; no step checks it out, imports a file of it or runs one as a
  program. The engines and the test executor read its module and test as data,
  as they read every module of main.
- The declared changes come from the writer's own `replacement_check` and
  `declared_changes`. The signing run also has a behaviour-change record, which
  the author writes and the dispatch carries; no code builds it, and the trial
  does not see it. `replacement_check` passes only a record that declares every
  difference exactly, so each record that passes gives the declared changes that
  the trial uses. The report lists what the record must declare
  (`record_must_declare`) and, apart from it, the rules that the candidate adds
  (`added_rules`): the lane asks for no declaration of an added rule and refuses
  one. A difference that nobody meant stands in one of the two lists, so the
  author reads both. Not compared: a rule's source, summary and proof, the
  module's own summary, source pin and proof setting, and the description of an
  input.
- What no record can settle refuses before anything is compiled: for example a
  removed rule that another module reads, a `source_relation` rule whose type,
  target, authority, value or delegation is lost, a dropped
  `module.proof_validation.required: true`, or a module with no rules. The
  lane's own functions decide each of them.
- Anything but a pass ends red. The report gives the result, the refusals, the
  paths of the units that hold the module and the times.
- The validation refuses a candidate whose own companion test gains, loses,
  renames or moves a case, or has no counterpart on main. A real correction often
  changes its test, so expect this refusal. It is a result, not a fault of the
  trial: `companion_cases` in the report gives it, the case names of both sides,
  the cases that fail and the number of other refusals.
- A case of that test which fails on both trees passes the whole-tree
  validation. The signing run's validation of the module runs the cases again
  and refuses those that fail there, so the trial refuses such a case too. In a
  few forms the trial is the stricter of the two: a quoted whole number (`'120'`
  where the module gives the integer 120) fails in the trial, as it does under
  `axiom-encode test`, and passes in the signing run's validation.
- A module that another module pins cannot be tried. The lane also has a form of
  candidate that refreshes those pins (the pin cascade). The trial refuses such a
  commit by the path of the pinning module, and without the refresh the
  validation stops at the pin.
- A pass covers `replacement_check` and the whole-tree validation only. The
  signing run also checks the pull request and its review, the owner manifests,
  the behaviour-change record itself, the module's proof and source text
  against the corpus, and the cases of the module's test with a reading of its
  own. So a green run can still hold a case that the signing run refuses: a case
  of a parameter that is dated before the parameter's first version, or a case
  without a `name` or a `period`.

In both modes the report gives the selected and the
skipped tests and the units that hold the replaced module, by kind. When tests
were refused without a run (for example because the composer failed on one
program), when every selected test ended with a file error, or when no program
compiled on both trees, the result is `refused-incomplete` and the job fails:
the run is then not a measurement.
Some tests end with a file error in a normal run, so the report counts the
selected tests by the stage of that error; many of them mean that the run is
not a full measurement. The report is a JSON artifact that keeps every finished
stage if the time limit stops the run.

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
| #2424 round 2, 1: a program reads an owner manifest that installation replaces | C is the installed layout (section 4.1); no reference may name a non-module file or an owner-manifest directory, and `extends` is refused (section 4.0). |
| #2424 round 2, 2: absolute `extends` outside the tree | `extends` refused; every reference is an exact canonical reference to a module of the tree; entries without an `id` refuse unless they are composed rules. |
| #2424 round 2, 3: a test reads an input through another module's imports | A test is skipped only when its transitive input closure (references in the test file, imports and references of every named module) is byte-identical on both trees; an unknown closure runs the test; a run test that opens a tree file outside its closure refuses (section 4.3). |
| #2424 round 2, 4: an interface declaration erased a behaviour date | `Permission` records combine by intersection; property-tested. |
| #2424 round 3, 1: escaped `extends` key | The scan decides on decoded keys and decoded strings, never on raw text. |
| #2424 round 3, 2: composition companions never ran; identical setup errors were accepted | The composer is passed to the executor; identical test errors count only as the module's own compile failure. A test skipped by the selection (section 4.3) passed the executor's static checks; a run- or setup-stage error that only a run shows is not looked for in a skipped test, whose inputs are byte-identical on both trees. |
| #2424 round 3, 3: a relation predicate read a changed interface | Readers are every string of the program outside the primary's entries. |
| #2424 round 4, 1: a unit definition changed every user's value undeclared | Effective definitions: each entry carries the unit definition it names; rounding and unit are definitions that apply at every date. |
| #2424 round 4, 2: composition setup failures counted as compile failures | The failing stage comes from the code path, not from counters; only the module's own atomic compile counts. |
| #2424 round 2, 5: a read error lost its check id | Typed; a ratchet counts plain-string issue returns (none allowed in the replacement modules). |

New attack surfaces and their closure:

- **Tool substitution.** Each tool is bound by pin and binary digest; the
  digests are in the receipt.
- **Non-determinism.** Each unit whose artifact changed is compiled a
  second time on both trees, and differing digests refuse. This is a
  consistency check, not a proof of determinism: units whose results agreed
  are not compiled again, and an engine that gives the same wrong output
  twice is not detected.
- **Environment and files outside the tree.** No `AXIOM_RULESPEC_REPO_ROOTS`
  from the caller; the lane sets it per tree. The static scan of section 4.0
  admits only exact references to modules of the tree; the isolated layout
  and the origin check of section 4.3 are the second line.
- **Cost exhaustion.** Bounded tree size; a time limit per unit refuses.

## 10. What stays refused

Of the seven rules of the first-version shape, only these stay, because
they do not depend on a resolver: rule 1 (one module replaced at its own
path, with its companion) and rule 7 (not a composition file; no module
pins a proof-import hash of the primary). Rule 7's hash check scans every
module of the tree for a pin that names the primary's path, so it needs no
scope resolution. Rules 2 to 6 are replaced by the comparison of section
4.4, which covers every reader that the engine sees.

Also refused: an interface change that a non-primary entry reads, any
dependent test that goes from pass to fail, any program that fails on B or C,
composition files (#1723), and the generalist review (not run yet).

### 10.1 Pin cascade (readers on, writer off)

`src/axiom_encode/reviewed_replacement_pin_cascade.py` holds
`PIN_CASCADE_ENABLED = True`. The readers (the guard and the manifest
readers of a pin refresh) need it and the receipt switch; the admission, the
writer and whole-tree validation need it and all three lane switches.
Switched off, rule 7 above holds unchanged: the whole-tree validation
refuses a primary that any module pins.

**What a pin is.** A proof atom `import: {target: <module>#<name>, hash:
sha256:<file>}` certifies that the pinner's proof was checked against exact
bytes of the module it imports a value or a name from. The engines ignore
`metadata.proof`; the CI `validate` stage reports `Proof import hash
mismatch` for a stale pin, so leaving a pin stale fails the pinner forever.

**What the switch admits.** A replacement whose primary is pinned, together
with a refresh of the `hash:` values of the pins, in the same signed
transaction, when all of this holds:

1. **Derived, never supplied.** The cascade is computed from the base bytes
   and the new primary bytes (`derive_cascade`): every module that pins a
   changed file by target, at any nesting depth (the lane's own rule), then
   transitively every module that pins a refreshed pinner (depth 2 and more).
   Each pin must be an import atom of `rules[].metadata.proof.atoms` (the
   existing exact scanner of `proof_hash_migration`), else the cascade
   refuses. New hashes are the fixed point of
   `proof_hash_migration._resolve_base_bound_cascade`. The new primary may not
   pin a file of its own cascade.
2. **Byte-exact.** Each refreshed pinner is rebuilt from its base bytes by
   splicing only the hash spans, and compared whole with the fixed-point
   result and with the candidate's bytes. Any other byte difference refuses.
3. **Complete and closed.** Admission derives the cascade from the PR's own
   changed modules (it reads blobs one by one through the API) and records
   v3 (`axiom-encode/reviewed-rulespec-replacement-admission/v3`, the v2
   record plus `pin_cascade`: each pinner's path, level, before and after
   sha256, every rewrite with its old and new hash, and each pinner's owner
   census). The signing run derives the cascade again from the complete base
   tree and refuses unless it equals the record. Whole-tree validation checks
   the closure on the candidate tree: every pin of every changed file is
   fresh or a recorded pre-existing stale pin.
4. **Pre-existing stale pins.** A pin whose declared hash is not the base
   hash of its target is never touched. It is recorded in the receipt
   (`preexisting_stale`) and stays exactly as it is. A pinner whose other
   pins of unchanged modules are already stale keeps them; they are counted
   per pinner (`unrelated_stale_pins`).
5. **The semantic guard.** A pinner pins the file it imports values or names
   from, so a refresh is admitted only when everything it imports keeps its
   meaning: the fragments of its pins, every name of the module when a
   top-level `imports` entry brings the module in whole (the engines read a
   top-level import as the whole module), closed over the names those rules
   read inside the module. Each such name is compared on its **source
   tokens**, not on the values one YAML reader builds: PyYAML reads YAML 1.1
   and the engines (serde_yaml) YAML 1.2, which read `0321`, `010`, `1:20`,
   `1_000`, `yes` and a merge key `<<` differently. Every plain scalar of a
   guarded definition, keys included, must be in a form that every YAML
   version reads the same way, or the replacement refuses:
   - an integer `0` or `-?[1-9][0-9]*` (no leading zero, `+`, underscore,
     hex, octal or sexagesimal form);
   - a decimal `-?(0|[1-9][0-9]*)\.[0-9]+` (no exponent, no leading dot);
   - `true` or `false`;
   - a plain string that starts with a letter or `_` and is not a YAML 1.1 or
     1.2 boolean or null word in any case (`y`, `n`, `yes`, `no`, `on`,
     `off`, `true`, `false`, `null`);
   - any quoted or block scalar (a string in every version).

   An empty plain value, a plain date or timestamp, an explicit tag, an
   anchor, an alias and a merge key refuse. Two definitions are equal only
   when their token trees are equal (the same scalar kind and text at every
   position; key order is free). Allowed to differ are only the fields that
   `replacement_check` also treats as non-interface: rule `source`,
   `summary` and `metadata.proof` (`metadata.private` and every other
   metadata key are compared); module `summary`, `source_verification` and
   `proof_validation`. The module-level definition (`imports`, `inputs`,
   every other module field) must be equal.

   Refused, each with a typed finding
   (`manifest:reviewed-replacement/pin-semantics`) naming the pinner and the
   name: a non-canonical scalar; a removed, re-dated, re-typed or re-valued
   imported name; a module-level change; a guarded name that the
   `replacement_check` report declares as changed; and an **added name that
   could capture a guarded reference**: for an importer of the whole module,
   any added name (rule chosen because the importer's own free names cannot
   be computed reliably); otherwise any added name that occurs as an
   identifier in a guarded definition (a formula that read `x` as an input
   would read the new rule `x`). Pre-existing stale importers are guarded
   too; this over-refuses a change that only such an importer would see.
   The comparison is on source text because the old roots do not compile
   under the validation engine, so whole-tree validation compares no entry
   of the primary for them (`newly-compiles`): for the Arizona tables this
   guard is the only value gate.
   Imports are transitive in the engine (it flattens every imported module
   into one namespace), so an importer whose top-level import closure
   reaches the changed file counts as a whole-module importer. A name that
   another module of the importer's closure also declares is compared with
   its rule `source` and the module `source_verification` (the engine
   compares them when it merges duplicate parameters). A byte order mark
   refuses.
6. **The engine gate (the decisive gate).** The YAML guard above models YAML,
   not the engine; it is the first, cheap gate and the explanation of a
   refusal. The decisive gate asks the validation engine. In whole-tree
   validation (the signing run; admission has no engine), every importer of
   the cascade (each pinner at any depth and each pre-existing stale
   importer) is compiled twice at the same tree path: (A) with the
   replacement, (B) with the replacement swapped for a **base stub**: the
   base primary with only its retired source metadata removed (a plural
   `corpus_citation_paths` collapsed to its first path on the node's exact
   span, then `source_verification.values` removed by the migration tool's
   own `rewrite_source_metadata`; no rule is touched). Every other module of
   the importers' import closures that carries retired source metadata gets
   its own stub, identically in A and B, so a difference can come only from
   the primary. The artifacts must be equal without `metadata.provenance`
   and the descriptive entry fields `source` and `source_url` (a merge that
   reads `source` shows in the versions or as a failure). A stub that cannot
   be built, or an importer that does not compile on either side, refuses:
   the gate cannot decide (`manifest:reviewed-replacement/pin-engine`).
   Since the old roots do not compile with the validation engine, whole-tree
   validation compares no primary entry for them; this gate is what makes
   "the pinner computes the same thing" an engine fact.
   The gate runs only with the validation engine that the target
   repository pins (`workflow_toolchain.axiom_rules_engine_ref` at the base
   commit); another or no pin refuses. The receipt signs its result
   (`pin_cascade.engine_gate`: the engine commit, the stub steps, each
   stubbed neighbour with its steps, and per importer the digests of both
   compiled views and their equality); the guard replays the stub steps from
   the base bytes without an engine.

   **What the gate proves.** Each importer's compiled program (under the
   pinned validation engine the artifact is the importer's whole flattened
   program, every imported entry with its versions, values, dates, unit and
   expression) is identical against the replacement and against the base
   minus retired metadata, on a tree where neighbouring modules with
   retired metadata are stubbed identically on both sides. **What it does
   not prove.** That the landed pinner compiles on the real tree (273/11/c
   still fails under `89571cc2` until 273/24 is replaced); the served path
   uses the program engine, compared separately by the whole-tree program
   step. In effect the gate admits only metadata-only replacements of a
   pinned primary: a change to any rule of the primary refuses, read or not.
   A parameter `dtype` or rule `source` change passes the gate (the engine
   does not compute with them); the YAML guard refuses a `dtype` change and a
   `source` change of a name another import declares.
   The bound engine's identity comes from an `engine-bind` receipt beside the
   binary, whose `binary_sha256` must match the binary: a consistency check,
   not proof of origin (the same trust as the whole-tree validation's tool
   identity). The guard re-checks that the signed engine commit equals the
   base's pinned `axiom_rules_engine_ref`.
7. **Neutral for the engine, passing for CI.** Whole-tree validation compiles
   each pinner once more on the candidate tree with its stale bytes in place
   (same tree path) and requires the same outcome; it then applies the CI
   `validate` pin rule to each pinner: no mismatch except recorded stale pins
   and pins that mismatched exactly so on the base.

**Signing and ownership.** The transaction signs the primary's receipt
manifest as before, with a `pin_cascade` field, and one pin-refresh manifest
per pinner (tool `axiom-encode promote-reviewed-candidate pin-refresh`, field
`reviewed_replacement_pin_refresh`) at the pinner's canonical owner path. Each
supersedes the pinner's prior owners by exact digest, as the receipt does for
the primary. Every signature exists before anything is written; one journaled
transaction writes and deletes every owner path, with rollback. The guard
replays each pin-refresh manifest (base blob at the recorded base plus the
recorded rewrites equals the signed digest), requires the receipt at the
primary's owner path to list the pinner with the same digests, and checks the
pinner's owner census at installation and that no other owner layout names
the pinner afterwards.

**Publication.** The hosted run publishes exactly the paths that the signed
receipt names, in every jurisdiction and owner layout, and refuses any other
change of the checkout or of the candidate (`verify_publication`; the table is
in `docs/reviewed-pr-promotion.md`, "Pin cascade publication").

**Owner class (owner decision, on).** A pin-refresh manifest is
its own owner kind, never a generator owner: it re-encoded nothing. Each
superseded owner's class (`generated`, `not-generated`, `pin-refresh`,
`pin-refresh-of-generated`) and the pinner's `prior_owner_class` are recorded
in the admission record, the receipt and the binding.
`PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER = True`: an owner of any of these
classes, or no owner, may be superseded. With the switch off, a cascade is
admitted only when every pinner has an owner and each superseded owner counts as generated
(a pin refresh of a generator owner counts); otherwise it refuses
(`manifest:reviewed-replacement/pin-owner-class`, naming the pinner and its
class), at admission and again at signing. The gates that read the owner
class:

| Gate | What it does with a pin-refresh owner |
| --- | --- |
| `_generated_provenance_gate_issues` (protected content in the guard) | passes only when the recorded prior owner class is `generated`, or the owner decision is on |
| `_guard_base_manifest_claims` (the owner on the protected base that a change displaces) | admits it while its own proof holds, read from Git: the signature and the exact binding; the pinner's bytes at the recorded base replay to the signed digest, which the pinner still has at the base; the superseded owners were the owners at the recorded base |
| `_base_owner_lock_issue` (what may displace that owner) | gives the answer from before the refresh: a module with a canonical v1 owner, or with a locked owner, stays closed to a plain re-encode; a module with a verified owner, with old-layout records only or with no owner stays open |
| `_retired_source_metadata_prior_owners` (retired-metadata migration) | plan v3 takes a verified one as kind `migrated`, never as a generator owner; plans v1 and v2 refuse |
| `_cmd_migrate_rulespec_paths` (path migration) | refuses: needs one generated owner |
| `_manifest_census` (census report) | not counted as an encoder owner |
| `cmd_retire` | reads coverage only (sole owner), not the class: unchanged |

Turn `PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER` on only after the engine gate
is in place, and one owner at a time. The residual risks: the signed
equivalence rests on stubbed neighbours and on one validation engine
version (both recorded in the receipt), and the author of a manual owner
record loses that record without a consent step.

**Scope.** Still exactly one primary per replacement; the cascade adds only
pin-refresh files. No multi-primary lane.

## 11. Splitting a section file (design only, not built)

A federal section is often encoded in one file (`us/regulations/7-cfr/273/10.yaml`)
that should become paragraph modules (`.../273/10/a.yaml`, `.../273/10/c.yaml`,
and so on), possibly with a thin parent at the old path. This is a separate
slice. It reuses whole-tree validation unchanged and adds four things.

### 11.1 Admission of added paths

The admission record of #2403 admits exactly one modified primary and its
companion. A split admits one transaction:

- the old primary `P`: modified (thin parent) or deleted, with its companion
  modified or deleted the same way;
- N new modules `P/x.yaml` at child paths of `P`, each `added` with its
  companion, each absent on the base and in every owner layout;
- nothing else. Every rule of #2403 about paths, trees, case folding and
  `.axiom` holds for each path.

Each new module must be the canonical path of its own corpus citation
(`citation_rulespec_path`), so the split cannot place a module at a path that
another citation owns.

### 11.2 Census and receipt for N paths

- The predecessor census of #2403 runs for `P` as today (zero or more owners,
  all superseded).
- For each new path, the census over the three layouts must be empty on the
  base: a child path with an existing owner is not a new module.
- One manifest per new module, at its canonical owner path. Each carries the
  same `reviewed_replacement` binding, with a `split` member: the old path,
  the sorted list of new paths with their digests, and the move map. One
  binding for all N manifests, so no subset can be installed alone: the
  guard requires all N manifests, and the parent's manifest when the parent
  stays, to carry byte-identical bindings.

### 11.3 The declared move map

The receipt binds a map `old id → new id`, for example
`us:regulations/7-cfr/273/10#snap_monthly_allotment →
us:regulations/7-cfr/273/10/a#snap_monthly_allotment`. Rules:

- every rule of the old `P` is moved, kept in the thin parent, or declared
  removed;
- every rule of the new files is moved in, kept, or declared added;
- a move keeps the rule name (a rename is a removal plus an addition, with
  their own declarations);
- the map is part of the reviewed behaviour-change record, so the reviewer
  and `replacement_check` see it.

### 11.4 Comparison modulo the move map

Whole-tree validation compares the base and candidate artifacts after
replacing every old id by its new id in the base artifact (in entry ids and
in every reference inside expressions). Then section 4.4 applies unchanged:

- an entry whose id is mapped must be byte-identical apart from its id, or be
  declared changed;
- entries outside `P` and its children must be byte-identical;
- importers of `P`: if `P` stays as a thin parent that imports its children,
  an importer that reads `P#x` compiles only if the engine resolves `x`
  through the parent's imports. Whether it does is decided by the engine,
  not by the lane. If it does not, the importer fails on C and the split
  refuses until that importer is a second unit. If `P` is deleted, every
  importer of `P` fails on C and refuses the same way.

### 11.5 Guard

Installation is the same read-set equality (section 6): the candidate tree
holds the deletions and the new files, so no new rule is needed. The
persistent check covers every new path's digests and the absence (or the
signed digest) of the old path. A split cannot start before the program
engine is bound, like every replacement (section 13.6).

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

## 13. Engines (decision memo, 2026-12-02)

### 13.1 Which binary does what

axiom-api #358 (approved in review round 13) serves Arizona, New York and
California SNAP on engine `89571cc2`, which cannot compile any SNAP program
(section 8). There is no contradiction. In #358, `89571cc2` only **executes**
artifacts. An older-line engine compiles them.

| Stage | Parses ProgramSpec and module YAML into a composition | Parses RuleSpec YAML and produces the compiled artifact | Executes the artifact |
| --- | --- | --- | --- |
| (i) Hosted validation of a candidate (`targeted-signed-reencode.yml`, `promote-reviewed-candidate`) | composer `fabe0b3b` (launcher), only for a `module.kind: composition` file | validation engine `89571cc2` (`compile`, or `compile-composed` for a composition) | `89571cc2` `run-compiled` (companion tests) |
| (ii) Served API today (axiom-api main, per the #358 description) | none for SNAP: hand-cut July artifacts | an engine of the `c8e8db1` era, artifact format 1 | `c8e8db1` (engine 0.1.0) |
| (iii) axiom-api #358 | composer `fabe0b3b` in rulespec-us `program-artifacts` CI | program engine `98af0dce` `compile` (engine 0.1.2), release `program-artifacts-16a667719019`, corpus `16a66771` | `89571cc2` (engine 0.2.2), loading format-2 JSON only |

Evidence for (iii): axiom-api `data/program-artifacts.lock.json` pins that
release by sha256 per file. The served `us-az-snap.compiled.json` records
`built_by_engine.git_sha = 98af0dce`, engine version 0.1.2, format 2. The
release manifest says the same for all 134 programs (rulespec-us #1954).
`98af0dce` predates the removal of plural `corpus_citation_paths` and of
`source_verification.values`, so it still parses those modules. `89571cc2`
never sees RuleSpec YAML in #358.

### 13.2 The two engines

- `98af0dce`, merged 2026-09-28 15:35 EDT, is the tip of `release/v0.1`
  (tag v0.1.2). That branch left main on 2026-07-05 (`e19f1b7`) and has 12
  release commits since.
- `89571cc2`, merged 2026-09-28 12:15 EDT, is on main (engine 0.2.2). It has
  102 commits that `98af0dce` does not have.
- So `98af0dce` is the **older line**, although it merged three hours later.
  It lacks engine #130 (2026-07-27), which stopped lowering from erasing
  commencement dates. rulespec-us #1954 shows the effect: `98af0dce` drops a
  rule's lone open-ended version, so that rule applies at every date.

### 13.3 Why rulespec-us pins two engines

- rulespec-us #1279 (2026-08-18, `c5577811`) introduced "role-specific
  immutable engine pins": validation and generation on main's engine, and
  "artifact schema-2 publication" on `ffd82132` of the v0.1 line.
- rulespec-us #1443 (2026-10-04, `a77bf8d4`, decision d273) moved the
  artifact pin to `98af0dce` (v0.1.2, which refuses unsupported request pins).
- The reason in practice: the v0.1 line still compiles the whole corpus,
  including retired metadata. Main's engine refuses 218 of the modules that
  programs read (section 13.4).
- The encoder pin-decoupling stack (axiom-encode #2091, #2097, #2101,
  rulespec-us #2059) concerns encoder pins, not engines. It is not related.

**Consequence.** What is validated at landing is not what is served. The
lane compiles modules with `89571cc2`. Production compiles programs with
`98af0dce` and executes them with `89571cc2` (after #358). The two
compilers differ in at least one known semantic: lone open-ended versions.

### 13.4 Options

**(1) Bind the program engine in the signing runtime beside the validation
engine.**

- The lane compiles every program exactly as publication does, with
  `98af0dce`. It executes the artifacts with the engine that serves them.
- "Cleanly executable": yes for the served pipeline, compiler and executor
  byte for byte. But it validates a compiler that the validation engine
  disagrees with, and it keeps two semantics in the repository.
- Cost: one more engine build (43 s here, cached on runners).
- It is also required for option (2): moving to one engine changes served
  artifacts, and only a run of both compilers shows which outputs change.

**(2) Move to one engine pin** (artifact pin equal to the validation pin, at
`89571cc2` or later with rulespec-us #1941 and #1954).

- Must be fixed on main first: **218 modules** that programs read and that
  `89571cc2` refuses:
  - 187 with plural `corpus_citation_paths` (171 read by the tariff
    schedule programs, 71 by the tariff duty program, 8 by SNAP, 8 by FIIT,
    2 by TANF; one module can serve several families);
  - 31 with `source_verification.values` (27 read by SNAP, 4 by FIIT).
- The 11 SNAP programs need 35 of them. Nine of those 35 are federal
  targets of this lane: 273.7, 273.8, 273.9, 273.10, 273.24, 2017(a) and
  the three FY2026 COLA tables.
- Each program that `89571cc2` refuses reads at least one of these modules.
  No program fails for another reason. So after the fix, all 134 programs
  should compile with one engine. This is a measurement, not yet a proof.
- Both classes are source metadata. rulespec-us #1764 (draft) migrates all
  388 such modules mechanically. It waits on Max's migration-shape decision
  and on protected signing of every changed module.
- Served outputs change where a rule has one open-ended version (engine
  #130). rulespec-us #1954 has a checker that allows exactly that change.
- "Cleanly executable": **yes, fully**. One engine parses, compiles and
  executes at landing and in production.

**(3) Other.**

- (3a) Validate programs with both compilers and require equal executable
  semantics. This costs twice as much, and it cannot run until (2) is done,
  because `89571cc2` compiles no SNAP program.
- (3b) Publish the artifacts that the lane compiles. This is the same as
  (2), seen from the publishing side.

### 13.5 Recommendation

Make (2) the target, because only one engine makes what is validated at
landing equal to what is served. Build (1) now:

- the cross-jurisdiction lane can run against the served pipeline before
  #1764 lands;
- the move to one engine needs both compilers side by side to measure the
  served-output change;
- after the move, the two pins are equal and the second binding becomes a
  check that they agree.

Clean re-encodes of the federal SNAP sections remove 9 of the 35 SNAP
blockers, so this lane and option (2) move toward the same end state.

### 13.6 Can any replacement ship before the program engine is bound?

**No.** Whole-tree validation compiles every program on B and on C, and a
program that fails on B refuses (section 7). With only the validation engine,
114 of 134 programs fail on B, all 11 SNAP programs among them. So every
replacement refuses, also a narrow one whose module no program reads. The
encoder code can merge switched off. No replacement can be admitted until the
program engine is bound in the signing runtime, or until rulespec-us uses one
engine (option 2).

## 14. Remaining work after the program engine is provisioned

Done: the validator, the receipt field and the guard's read-set checks
(switched on), the writer (switched off), the removal of the resolver, real-tool
tests and mutation testing. Remaining:

1. The workflow slice: turn on the program-engine provisioning, select the
   replacement mode, and package the whole-tree report as retained output.
2. The section split of section 11: about 4 days.
3. The review cycle of `CLAUDE.md` for every step.

Each step goes through the review cycle of `CLAUDE.md`.
