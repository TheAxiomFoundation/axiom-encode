# Validation waiver audit scope

`axiom-encode validation-waivers audit` re-executes waived modules and compares
each result with the waiver ledger (`known-validation-gaps.yaml`). It has two
scopes.

- `--scope full` (the default) audits every waiver of the ledger.
- `--scope incremental` audits only the waivers whose result the changed paths
  can alter, and falls back to the full audit whenever it cannot prove that.

The ledger transition checks against the protected base run in both scopes,
before any selection.

## What the incremental scope proves

The incremental audit proves one statement: every waiver it did not audit has
the same result on the head tree as on the base tree. It does not re-prove that
the base tree's ledger is correct. That needs a full audit of the base commit
with the same verifier, corpus release and engine. So the full audit must keep
running where the base is established: on push to the default branch, on the
scheduled run, and in the merge queue.

Two things can change a waiver's result with no changed path in the
repository: a different verifier (encoder) and a different toolchain. The
toolchain is pinned by files under `.axiom/`, and any change of those files
forces the full audit. A verifier that is not pinned by a repository file
(verifier `main` mode) can change between two runs with no changed path. The
incremental audit cannot see that. The full audit on push, on schedule and in
the merge queue is the control for it.

## How a changed path is classified

Every changed path must be positively classified. One unclassified path forces
the full audit.

| Kind | Paths | Effect |
|---|---|---|
| module | `<jurisdiction>/{statutes,regulations,policies,legislation}/**/<name>.yaml`, a `rulespec/v1` file | selects by the rules below |
| companion | `<module>.test.yaml` next to an existing `rulespec/v1` module | selects the waivers that read it |
| manifest | `.axiom/encoding-manifests/<module path>.json`, where `<module path>.yaml` is a module path and that module exists as a `rulespec/v1` file | selects exactly what a change of that module selects |
| inert | `*.md` at the repository root or under `docs/` | selects nothing |
| unread | a path of a class that no audit reads (see "Paths that no audit reads") | if the path existed at the base: selects no atomic waiver; a YAML file selects every composition waiver only when the composer's load can change (rule 5); otherwise full audit |
| anything else | see below | full audit |

A signed encoder pull request adds a module, its companion and its applied
manifest. All three are classified, so its scope comes from the module.

The manifest rule is exact. These paths are **not** manifests of a module and
force the full audit:

- every other path under `.axiom/`. In `rulespec-us` today these are
  `toolchain.toml`, `workflow-toolchain.toml`,
  `pending-validation-fingerprints.json`, `target-validation-passes.json`,
  `reviewed-migrations.json`, `repository-structure.yaml`,
  `upstream-source-check-baseline.txt` and `legacy-replacements/**`. A file
  that a repository adds there later is unclassified too, for example the
  audit cost table or a runtime pin;
- a file under `.axiom/encoding-manifests/` that does not end in `.json`, or
  whose path is not a module path: no jurisdiction (`statutes/26/1.json`), a
  ProgramSpec (`programs/...`), a companion (`<name>.test.json`), a path with
  `.axiom`, `.github` or `programs` inside it;
- a manifest directory that is not the repository's own
  (`<jurisdiction>/.axiom/encoding-manifests/...`);
- a manifest whose module does not exist or is not a `rulespec/v1` file;
- a manifest of another country's jurisdiction;
- a deleted manifest, a symlink, a hard-linked file, a directory at the
  manifest path, and a manifest inside a configured execution input.

Two guards do not depend on the changed-path list being right:

- An empty change set forces the full audit. No changed path is not evidence
  that nothing changed: a failed diff or a wrong base gives the same input. A
  true empty diff is rare, and the full audit is the correct answer for it, so
  the audit does not fail such a run.
- A head ledger that is not the protected base ledger forces the full audit,
  whether or not the changed paths name the ledger. The audit compares the two
  ledgers themselves, their parsed records and their bytes. An unreadable
  ledger file counts as a difference.

### Paths that no audit reads

Some repository files change in most landings and are read by no waiver
audit: neither the validator nor the companion run opens them for any module.
The scope names their classes in `validation_waiver_scope.py`:

- the root files `LICENSE`, `oracle-coverage-pending.yaml`,
  `known-source-conflicts.yaml` and `known-missing-money-atoms.yaml`;
- every path under the top-level trees `tests/` and `bulk/`.

A changed path of such a class does not force the full audit when the audit
is given the base revision (`--protected-base-tree`) and the path existed
there. An added path of such a class forces the full audit, and so does every
path of such a class when the base revision is not given. The reason is the
limit of the traces below: they record a file that is opened, not a test of
whether a path exists. A path that existed before and exists now gives every
such test its earlier answer; an added path does not.

`--protected-base-tree` names a complete checkout of the revision that the
changed paths are relative to, and `--protected-base-tree-id` gives the Git
(SHA-1) tree id of that revision. The audit refuses:

- a tree without a tree id of 40 hexadecimal digits;
- a directory whose Git tree id is not that id (files, executable bits and
  symbolic links as Git stores them). An entry named `.git` directly in the
  directory is not counted, so both forms work: a tree written from the
  objects of the revision with no `.git` (what the shared workflow writes),
  and a checkout of the revision whose files are the committed bytes. A
  checkout that a line-ending rule or a filter changed has another id and is
  refused;
- a tree that is the audited checkout, is inside it, or holds it. The head
  checkout given as its own base would make every added path "exist at the
  base";
- a tree whose `known-validation-gaps.yaml` is not, byte for byte, the
  `--protected-base` file;
- a symbolic link or a non-regular file at a path it reads there.

The tree id binds the directory to the revision that the caller names. The
audit does not check that this revision is the base of the changed paths:
that is the caller's statement, as the changed paths are. A path "existed at
the base" only with its exact spelling: on a filesystem that folds case,
another spelling is absent. No workflow passes the options yet.

A changed path below a directory whose name ends in `.yaml` or `.yml` (any
case) forces the full audit, whatever its class. The composer and the
validator list YAML files by name and read each match; a directory with such
a name is listed as a file and fails that read for every program.

A changed path that existed at the base is still
matched against every waiver's read set, so a waiver whose closure names it is
selected. The composer loads every YAML file of the checkout, so a YAML file of
such a class selects every composition waiver when it can change whether that
load succeeds (rule 5).

A class is a claim about the validator, so it is not accepted on its wording.
Two executed traces check it:

- **In encoder CI.** The live read trace (see "Evidence that unselected
  waivers do not change") builds one file of every class from the scope's own
  constants, runs the real reader with the real engine for every module of its
  repository, and fails when the reader opens one of them. Two control cases
  must report: a class that the reader does read, and a reader that opens a
  file of a class.
- **On the audited tree, for every record.** With
  `--incremental-shadow-report`, the audit records each repository path that
  the parent process and its workers open while they execute the partition's
  modules and the isolated rechecks. The shadow record holds
  `read_trace.paths` (the count) and `read_trace.unread_paths_read`. An opened
  path of an unread class makes the record `inconclusive` and unsafe.

Limits of both traces: the engine child process and the composer are not
traced; a path that is only examined with `stat` or tested for existence, and
a directory that is only listed, are not recorded. A listing and an existence
test read names and file types, and those change only when a path is added,
deleted or replaced by another file type. The scope forces the full audit for
each of these: an added path of an unread class, a deleted path, a symbolic
link, and a path that is not a regular file. What stays unproven is a
validator that reads the size or the modification time of such a path without
opening it; no code of the validator does that today.

Everything else stays unclassified. A new file at the repository root, a new
top-level tree, the same file names inside a jurisdiction or under `docs/`, and
anything under `.axiom/`, `.github/` or `programs/` force the full audit. So do
a deleted path of an unread class, a symbolic link or hard link at one, and one
inside a configured execution input.

The rules that held before still hold: the waiver ledger, `.github/**`,
`programs/**`, a deleted path of any kind, a symlinked or hard-linked changed
path, a module of another country, a path inside the configured corpus, engine
or composer, a changed Git configuration input, a checkout with a symlink, and
a file that is not valid `rulespec/v1` at a module path all force the full
audit.

## Which waivers a classified change selects

A waiver is selected when one of these holds for one changed path. A manifest
counts as its module.

1. The changed path is the waived module, or its companion.
2. Validation reads the changed path: it is in the transitive closure of the
   waived module and its companion over imports and canonical targets. The
   closure keeps every candidate path of every target, present or absent, so a
   target that is added or deleted is covered. The modules below `<module>/`
   are starts of that walk too: the child-fragment check reads the exported
   rule names of every module that a child imports, wherever it is.
3. Validation searches the changed module: the changed module is in the
   waiver's own jurisdiction or in an ancestor jurisdiction, and one of these
   holds (see "Search rule"):
   - the changed module was added (it has no base version): validation
     tests whether paths that the waived module's text names exist, anywhere
     in the jurisdiction and with normalized section names, and an added
     module (or a directory it creates) changes that answer;
   - the changed module is in the directory of the waived module, is below
     the waived module (`<module>/**`), or is in a statute section that holds
     the waived module (`statutes/<a>/<b>/**` when the waived module is at
     least two levels below `statutes/<a>`; for a `statutes` below the
     jurisdiction's own, also `<jurisdiction>/statutes/<a>/<b>/**`);
   - the changed module has, or had at the base, an executable rule with the
     same name and the same signature as an executable rule of the waived
     module;
   - the base revision was not given (`--protected-base-tree`), or the rules
     of the changed module, of its base version or of the waived module
     cannot be established.
4. The waiver is a composition (`module.kind: composition`) and a ProgramSpec
   scope reaches the changed path: the path is a scope target of a ProgramSpec
   under `programs/`, or is in the transitive closure of one over imports and
   canonical targets, with every candidate path kept as in rule 2. The scopes
   of all ProgramSpecs count, not only the owner's: the validator finds the
   owner of a composition by following every ProgramSpec.
5. The waiver is a composition and a changed YAML file can change whether the
   composer's load succeeds: the composer refuses the file at the head, or it
   refused the file's base version, or the base revision was not given
   (`--protected-base-tree`). A companion (`.test.yaml`) is not loaded by the
   composer and does not count.

A composition is selected for every changed path when the ProgramSpec scopes
cannot be established: a ProgramSpec does not parse or has a scope entry that
is not a list of canonical targets, a file of a scope's closure cannot be
classified, or a file exists that the composer itself would read for a scope
target (see "Composition waivers").

6. The waiver's own read set cannot be classified: a file of its closure does
   not parse, has an import that cannot be classified, or has a directory at a
   dependency path. That waiver is audited on every run, whatever changed.

Rule 6 is per waiver. Each waiver is decided from its own read set and the
changed paths, never from another waiver. So a waiver with an established read
set is still decided normally when another waiver's closure cannot be read. A
filesystem error is not a property of one waiver: it audits every waiver the
selector was given.

For a changed (not added) module in a state jurisdiction, with the base
revision given, this means: the waivers of that state that are beside it,
above it in its section, or that hold one of its executable rules; plus the
waivers of rule 6; plus a composition waiver only when a ProgramSpec scope
reaches the module. A new module, or any module without the base revision,
selects every waiver of that state and every composition waiver that a
ProgramSpec scope reaches or that rule 5 names. A changed federal module
selects, with the base revision, only the waivers of any jurisdiction that
rule 3 names; a new one, or any one without the base revision, selects every
waiver, because every jurisdiction searches its federal ancestor. A deleted
module forces the full audit.

## Search rule

The validator reads the other modules of a waived module's search roots (its
own jurisdiction and each ancestor jurisdiction) in four directory scans:

| Scan | Reads | What it uses of a module |
| --- | --- | --- |
| Upstream placement index | every module of each search root | the name and the signature of each executable rule (`parameter`, `derived`, `derived_relation`) |
| Sibling rule names | the modules in the waived module's directory | rule names |
| Child fragments (two checks) | the modules below `<module>/`, and the module that each of them imports (one hop; the read set follows the whole closure of each child) | inputs and exception exports; the exported rule names of a child's imports |
| Same statute section | the modules of `statutes/<a>/<b>/` of the waived module's jurisdiction | defined and deferred symbols |

The last three scans are decided by where the changed module is, and the
scope selects the waiver for every module in those places. The placement
check compares each executable rule of the waived module with the index and
keeps only an entry with the same name and the same signature. A module with
no such entry, at the base and at the head, cannot change the result. The
scope computes the pairs with the function the index itself runs
(`_executable_rule_facts`), on the head file and on the base file.

### A changed module must be plain

The placement index parses every module of a search root at its own call
stack, deeper than the scope's. A module nested 472 levels parsed in the
scope ("no rules") and raised `RecursionError` in the index, which changed
the result of every waiver that searches the module: a miss. The rule is for
the class, not for that depth. Nothing is concluded from a changed module
unless its parse cannot depend on the call depth, the memory, the reader or
the loader. A changed module (its head bytes, and its base bytes) that is not
plain forces the **full audit**, before the scope parses it at all:

| Not plain | Why two readers can disagree |
| --- | --- |
| nests over 32 levels (real modules: 9 at most) | recursion limit at another stack depth |
| over 4 MiB | memory and time |
| an anchor or an alias | expansion ("billion laughs"), shared objects |
| an explicit tag | loader-specific construction |
| a number of YAML documents other than one | first document or error |
| two keys of one mapping that load as equal, a key that is not a scalar, a merge key | first, last or error |
| not UTF-8, or not ASCII when the locale is not UTF-8; a byte order mark; a carriage return | the index reads with the locale's encoding and universal line endings |
| any parse error | never "no rules" from an error |

The nesting is counted on PyYAML's event stream, which is produced without
recursion, before anything is constructed. The waived module's own pairs
follow the same rule: a waived module that is not plain is selected for every
changed module of its search roots.

The scope keeps the earlier, wider rule (every waiver below the changed
module's jurisdiction) when:

- the base revision was not given: a module that lost a rule cannot be seen;
- the index's function raises any error on a plain module;
- the waived module is absent or is not a regular file;
- the changed module was added: the validator's existence tests
  (`_rulespec_import_target_exists` for cross-reference placeholders,
  `_rulespec_path_or_child_exists_static` for same-section subsection imports)
  open nothing and look up paths that the waived module's text names, with
  normalized section names (`206.30` is section `206`), so neither the
  location nor the pairs bound them.

The selector forces the **full audit** when the checkout is below a directory
named `statutes`: the validator then finds a statute section from the absolute
path, and that section can hold the whole checkout.

Evidence:

- `tests/test_validation_waiver_scope_rule_lookup.py`: one case for each row
  of the table above, at the head and at the base, with exact bounds; the
  pairs equal the records of the real index for 13 kinds of file; the real placement check
  changes for exactly the waivers that the scope selects. An added module
  that is not beside, below or in a section key and shares no pair changes
  the real same-section check of a waived module (`206.30` normalized to
  section `206`), and is selected; the same path changed, not added, is not.
- `tests/test_validation_waiver_rule_lookup_live_trace.py` (real engine): the
  call stack of every file that a real fingerprint opens. A module outside
  the waived module's read set (its closure and the closures of its child
  modules) is opened only by the four scans: by the index only inside the
  search roots, and by another scan only in its place. A child fragment
  imports a module outside every place, and a read set without the child
  modules' imports is reported.
- `tests/test_validation_waiver_incremental_invariant.py` (real engine): for
  every generated edit the full audit runs at the base and at the head, and
  every waiver with another result is inside the selection, with and without
  the base revision. Four edits change a federal module that only the index
  reads: other rules, the same names with another formula, an exact copy of a
  waived module's rules, and the removal of such a copy. Nine more edits
  write a far module that is not plain (one for each member of the class;
  the 472-level module really changes every waived module's result with the
  real validator), and none gives a narrowed selection. The audit result of
  the waived module changes in the last two only, and the scope selects it in
  those two only.

### What a new tree entry does to the four scans

Each scan lists `*.yaml` by name below a directory and reads every match. The
narrowed rule applies only to a changed path that the scope classifies as a
module: a regular file, with the exact ending `.yaml`, that parses as a
RuleSpec module at the head. Every other new entry of a search root keeps the
full audit or is a module to the scans too:

| New entry | Scope |
| --- | --- |
| File named only `.yaml`, or ending `.yml`, `.YAML`, `.test.yml` | full audit (no class) |
| File or module below a directory named `*.yaml` / `*.yml` | full audit |
| Symbolic link named `*.yaml` | full audit |
| Any other file of a search root that is not a module, a companion or a manifest | full audit |
| `a.TEST.yaml` (the scans skip only the exact ending `.test.yaml`) | a module: the rule above applies to it |
| Module that does not parse, or is not a `rulespec/v1` mapping | no pairs in the index (same function); the location rules still apply |

`tests/test_validation_waiver_scope_rule_lookup.py` has one case for each row.

Limit: the trace test has no fixture in a statute section four levels deep,
so the same-section scan is covered by the code reading and by the location
tests, not by a traced run.

### An added path and the existence trace (shadow only)

Without a trace, an added module selects every waiver of its search roots:
validation tests whether paths exist that a waived module's text names
(cross-reference placeholders, same-section subsection imports), and those
tests open nothing. A train that adds one federal module then selects the
whole ledger.

`validation-waivers audit --scope full --write-existence-trace <file>
--verifier-commit <sha>` audits each waiver in a fresh spawned worker and
records, per waiver, the files its validation opened, the absent paths whose
existence it tested (`os.stat`, `os.lstat`,
`os.path.exists/lexists/isfile/isdir`, `Path.exists/is_file/is_dir`) and the
directories it listed outside the four scans above and checkout admission. A
scan counts as modeled only when the scan function itself lists, matched by
source file and function name; a helper's listing is recorded, and frames
of the standard library (frozen modules such as `os.walk` included) are
passed over. A read that opens each path component by directory descriptor
(`read_bounded_regular_file`, used for `.axiom/toolchain.toml`) records its
whole path, and not the single components that its opens name. A descriptor path in another letter case than the root
(macOS gives the case on disk) is placed in the root. These are
counted as unhooked: `os.access` or `os.fwalk` on a repository path, a
listing of an absent path, a listing by a descriptor that the system cannot
name, a stat relative to a directory descriptor, and a `Path.glob` or
`Path.rglob` pattern with a literal name (the standard library tests that
name with a function it bound before the hooks). A static test refuses these
calls in the validator modules; its allowlist names functions, not files.
`--verifier-commit` must be the commit of the
running encoder: the `direct_url.json` commit of a VCS install, or the `HEAD`
of a source checkout that tracks the package, with no changed tracked file
and no untracked or ignored file in the package except `__pycache__`
bytecode. Limit: bytecode forged to match its source's header runs; it
needs write access to the encoder's own files.

With `--existence-trace <file>` (and `--protected-base-tree`,
`--protected-base-tree-id`, `--verifier-commit`), an added path P selects a
waiver W when P is in `opened(W)` or `probed(W)`, when P creates a directory
in `probed(W)`, or when the deepest ancestor of P that is a directory of the
protected base tree is in `listed(W)`. The base tree decides, never the
audited working tree, where an untracked file could stand in for a
directory. An added module is then placed by its head rule pairs, and
the four scans select as above; the union is selected. The full audit runs
when the trace is of another verifier commit, when `--verifier-commit` is not
the running encoder's commit, of another tree than the
protected base, of another checkout, counts an unhooked existence test, or
when an added path is in the record of the audit's parent process. A waiver
with no record is selected. No workflow passes these options.

Limits: the engine child process and the composer are not traced; their
static read sets stay in force. A call that reaches `os.stat` through a
reference bound before the hooks were installed is not recorded.

### A stored result and its key (shadow only)

A selection leaves out the waivers that a change cannot affect. A result
store lets an incremental audit go one step further only with proof: it
reuses an earlier green result of a waiver that the selection left out.
The store can only add live audits; it never removes a selected waiver.

`--write-result-store DIR` writes `metadata.json` and one
`{path, key, result, trace}` record per waiver. It writes only when the
audit ran in full, the audit is green, every waiver ran in its own traced
worker, and the run is a permitted writer. Owner decision 2026-12-20: only
green full audits from push or schedule runs on protected main write the
store. The rule is one constant, `RESULT_STORE_WRITER` in
`src/axiom_encode/validation_waiver_result_store.py`: the event
`GITHUB_EVENT_NAME` is `push` or `schedule`, the ref `GITHUB_REF` is
`refs/heads/main`, `GITHUB_REF_PROTECTED` is `true`, and both
`GITHUB_REPOSITORY_OWNER` and the owner part of `GITHUB_REPOSITORY` are
`TheAxiomFoundation` (a fork's push and schedule runs execute in the fork).
A `pull_request`, `merge_group` or `workflow_dispatch` run never writes,
because code that is not on protected main can run in those jobs. The
reader refuses a store whose recorded writer fields break the constant.

`--read-result-store DIR` (with `--scope incremental`, or report only with
`--scope full --incremental-shadow-report`, see "The result store in the
shadow" below) reads the metadata first. The writer identity in the metadata is self-attested: any process can
set `GITHUB_EVENT_NAME=push` and `GITHUB_REF=refs/heads/main`. The reader
therefore also needs `--trusted-run-id` and `--trusted-head-sha`, and the
metadata must name exactly that run and head commit, in the repository that
the reading run names (`GITHUB_REPOSITORY`). Before it downloads
the store, the calling workflow must verify the run through the GitHub API:
the event is `push` or `schedule`, the head branch is `main`, the conclusion
is `success`, the head commit is the protected base commit, the workflow
path is the expected audit workflow, the repository is the same repository,
and the artifact digest is the digest that the API reports. A store without
these values, with other values, or whose metadata names another writer is
not read, and every waiver is audited live. The writer also refuses a
`--verifier-commit` that is not the commit of the running encoder. For each unselected waiver it computes the key now
and reuses the stored result only when the keys are equal, the stored
result is green, and the waiver has not expired today. The expiry is
checked at use and never stored.

`key(W)` is a sha256 over:

1. the waiver path, its record kind and its ledger entry;
2. the bytes, or "absent", of each file that W's validation opened, except
   files that only the placement index opened, of each file of W's import
   closure and companion (also when Python did not open it), and of what
   the audit's parent process read for every waiver (its shared segment),
   and of the inputs that the scope model reads for every waiver: the
   ledger, `.axiom/toolchain.toml` and the Git identity files, also when no
   trace saw them. Validation reads the origin and worktree through Git,
   and a global, system or included configuration can change both, so the
   effective Git configuration is keyed too (below). An opened directory is
   keyed by its state;
3. the state of each path that W's validation tested for existence, and the
   entries of each directory that it listed, the sibling, child and section
   scans included;
4. the placement index lookups of W's executable rule pairs in W's search
   roots, and the digests of modules in those roots whose rule pairs cannot
   be established;
5. for a composition, every YAML file of the checkout;
6. the resolved verifier commit (never the string `main`, and only when it is
   the running encoder's commit) and the verifier mode, the engine, composer
   and artifact-engine commits, and the sha256 of every engine binary that
   validation can bind and of the composer executable;
7. the corpus release name, its content sha256 and the trust-root digest;
8. the checkout name;
9. the exact `sys.version`, the verifier `uv.lock` sha256, the sha256 of the
   installed distributions, the runner image and the rustc version;
10. the audit flags that change outcomes, with the Git tree id of each
    dependency root.

A missing input makes the key unavailable, and the waiver is audited live.
`actions/checkout` writes Git metadata differently for a push on main and a
merge group of the same tree. The key holds `.git/HEAD` as one token when it
names a branch or a commit. Git configuration is keyed by Git's own listing
(`git config --list --includes --show-origin --show-scope`), so Git parses
comments, continued values and conditional includes: the effective entries
in load order, without `http.*.extraheader`, `branch.*` and `safe.directory`
entries, each origin named by its scope and load-order place, and each
include `path` value as one token (`actions/checkout` can keep its
credentials in an included file of a random name). The configuration
files' raw bytes are not keyed. An `includeIf "onbranch:..."` entry in any
configuration file keeps `.git/HEAD` raw. A Git probe error (for example
`GIT_CONFIG_GLOBAL` set) makes the key unavailable.

The key reuses the selector's read-set model of the same checkout, so the
selection and the key see one closure.

Known limit: the ledger is a shared input, so any edit to the ledger changes
every key and voids all reuse until the next stored full audit.

## Cost

The selector runs inside each audit job on that job's own partition of the
ledger. A partition's selection is its share of the whole ledger's selection.

Every repository-wide input is computed once per run: the checkout admission,
the candidate content roots of a jurisdiction, the placement-search roots of a
jurisdiction, and the parse of each file. A waiver's decision is then a walk
over a shared dependency graph, and the walk's cost follows the waiver's own
closure.

Measured on `rulespec-us` main at `25ddba37` (1,930 waivers, 4,888 atomic
modules), one process, on a loaded workstation:

| Selector run | Before | After |
|---|---|---|
| One Colorado waiver, one changed Arizona module | not finished after 240 s | part of the rows below |
| Whole ledger, signed Arizona change (module, companion, manifest) | not finished after 1,500 s | 45 to 88 s, by machine load |
| One of 52 partitions (37 or 38 waivers), same change | not measured | 3.0 to 4.9 s (12 partitions measured) |
| Whole ledger, companion-only change (with the country-wide walk that the ProgramSpec scope walk of rule 4 replaced) | not measured | 120 s |

Before, each target resolution re-audited the whole checkout for symlinks
(about 3,100 directories, 25 ms) and re-validated the routing caches. Each
target reference of each file was resolved four times, and no parse or
resolution was shared between waivers. The profiled Colorado waiver is a
composition, so its read set walks the closure of every module of the country.
In its 240 s profile, 188 s were 7,631 checkout symlink audits (25 million
`lstat` calls), and only 565 files had been parsed.

## Evidence that unselected waivers do not change

Three kinds of evidence support the statement above.

**Real-engine invariant tests** (`tests/test_validation_waiver_incremental_invariant.py`,
CI job `real-engine`). They build small repositories, run the full audit
before and after an edit, and require every waiver whose verdict changed to be
selected. The edits include an applied manifest alone, and a new module with
its companion and manifest in a state, in a sibling state and in the federal
jurisdiction.

**A live read trace** (`tests/test_validation_waiver_read_set_live_trace.py`,
CI job `real-engine`). It fingerprints the modules of a small repository with
the real engine, records each file the validator process opens and each
directory it lists under the repository, and requires them to be inside the
read set. A validator change that reads a file by a new route fails encoder
CI. Two control cases add such a route and require the check to report it.
The same repository holds one file of every unread class; the test, and a
second pass under the audit's own tracer (`validation_waiver_read_trace`),
require that the reader opens none of them.
Limits: the engine child process is not traced, a path that is only examined
with `stat` is not recorded, and no composition is exercised. The older replay
of recorded traces (`tests/test_validation_waiver_read_set_trace.py`) is
skipped in every job: it needs a `rulespec-us` checkout at a fixed revision,
its corpus release and trace files from a recorder that is not in this
repository (TheAxiomFoundation/axiom-encode#2325).

**A resolver comparison** (`tests/test_validation_waiver_scope_signed_pr.py`).
The shared graph's closure is compared with a closure built from the
validator's own resolver functions, and its import candidates with the
validator's candidates for prefixed, unprefixed, absent and refused spellings.

**A fingerprint replay on `rulespec-us`.** The replay computes fingerprints
without the audit's ledger comparison, with the module-level entry point the
audit's workers use, and compares two trees.

The head tree is `rulespec-us` main at `25ddba37`. A base tree is that tree
with the module, companion and manifest files of past pull requests put back to
their state before each pull request: a file the pull request added is removed,
a file it changed is restored. 80 merged pull requests with one to five changed
module files are used, in 44 states, each with files that main still holds
unchanged. They are split by state into two groups. One base tree reverts
group A, one reverts group B and one reverts both.

For each base tree the selector runs on the head tree with the reverted paths
as the changed paths. Every replayed waiver outside that selection must have
the same fingerprint in both trees. The waivers of a group's own states are
inside its selection, so they are replayed against the other group's tree.

Two more base trees test one class of change each: main with no applied
manifest at all, and main with only the companions of the 80 pull requests
reverted.

The fingerprints use encoder main, the engine and corpus release that
`rulespec-us` pins, and no composer.

Results (fingerprints computed, not argued):

| Base tree | Changed paths | Replayed waivers outside the selection | Changed |
|---|---|---|---|
| Both groups reverted (80 pull requests, 264 files) | 264 | 386, federal and states with no pull request | 0 |
| Group A reverted | 119 | 193, in 20 states of group B | 0 |
| Group B reverted | 145 | 170, in 21 states of group A | 0 |
| No applied manifest (1,319 files removed) | not a selection test | 206, in 48 jurisdictions | 0 |
| Companions only reverted (93 files) | 93 | 240 | 0 |

No replayed waiver outside a selection changed. The replay does detect a
change where the rules expect one: in the companion-only tree 28 of the 32
replayed waivers that the rule selects have a different fingerprint, and all
28 are selected. In the group B tree 28 replayed Arizona waivers are inside
the selection (a 29th is a module that one of the pull requests added, so the
base tree has no fingerprint for it), and none of them changed. The search
rule selects them because the validator indexes the new Arizona modules, not
because their result must change.

The tree with no applied manifest shows that validation reads no manifest for
any of the replayed modules. Classifying a manifest as a change of its module
is therefore a superset of what validation reads.

Not replayed, argued from the rules:

- **Federal pull requests.** When that replay ran, a federal module selected
  every waiver, so nothing was left unselected. With the base revision the
  search rule now narrows a federal change; its evidence is in "Search rule".
- **Composition waivers.** When that replay ran, any changed module selected
  them, so they were never outside a selection of these trees. The replay ran
  with no composer and does not exercise them. Rules 4 and 5 have their own
  evidence in "Composition waivers".
- **Waivers not in the sample.** The three pull-request trees replayed 749 of
  the 1,821 waivers that are not compositions: those with an audit time of
  100 s or less in one hosted run and 40 costlier ones drawn at random, with a
  cap of 90 for one state in one tree. The others follow the same rules.
- **A pull request and a waiver of two different states in the same group.**
  Each group's pull requests are tested against the other group's states, the
  federal jurisdiction and the states with no pull request. Two states of one
  group are the same case.
- **The direction.** The base tree is main without a pull request's files and
  the head tree is main with them. A pull request's own base and head commits
  were not checked out.

## Composition waivers

Validating a composition module does three things with the checkout beyond the
module's own read set:

1. **It finds the owning ProgramSpec.** The scan reads every ProgramSpec under
   `programs/`, and follows each one's scope targets and their imports until
   it reaches the composition.
2. **It runs the composer on the owner.** The composer (`axiom-compose`) first
   loads every `*.yaml` and `*.yml` file of the checkout except `*.test.yaml`
   and `*.test.yml`. It fails, for every program, on a file that is not YAML,
   whose root is not a mapping, whose `imports` is not a list, or that has an
   import that is not `<prefix>:<path>`. After the load it writes the program
   from the ProgramSpec and from the modules it finds for the scope targets
   and their imports. It names a module by its path below the checkout root
   (`us:statutes/1` is `rulespec-us/statutes/1.yaml`), so for the scope
   targets of `rulespec-us` it finds no module and writes the program from
   the ProgramSpec alone.
3. **It compiles the composed program.** The engine reads the scope targets
   and their imports.

So a file that no ProgramSpec scope reaches can change a composition's result
in one way only: by changing whether the composer's load succeeds, or whether
the composer finishes before its 300 s timeout. Rule 4 covers steps 1 and 3
and what the composer reads after its load. Rule 5 covers the load. The
selector's `composer_loads` mirrors the load and refuses more than the
composer does; it also refuses any anchor or alias, which repeats a value
without its bytes.

The composer's corpus index walks the formulas of every rule of every file it
loads, with a cost that grows with the product of a file's identifier
occurrences and its unique identifiers. A file that loads can still take the
composer past its timeout. The selector computes an upper bound of that work
(`composer_index_work`) and of the bytes over all changed composer files of a
change set. Over 200,000,000 units of work (the largest real file needs about
190,000; the pinned composer takes about 1.5 to 3.5 ns for each unit) or over
16 MiB in all, every composition is selected. It needs the file's base version too: a file that the
composer refused at the base made every composition fail there, and repairing
it changes every composition's result. `programs/**` and the composer
executable are not classified: a change of either forces the full audit.

A file that the composer itself would read for a scope target
(`rulespec-us/statutes/1.yaml` for `us:statutes/1`) would make it follow
imports by its own rule, which the selector does not model. While such a file
exists, every changed path selects every composition. Adding one is a change
of a path that rule 4 holds.

This rule is a reading of the composer at one commit, so it is checked by
execution. In the `real-engine` job,
`tests/test_validation_waiver_scope_composition_closure.py` runs the pinned
composer (`AXIOM_COMPOSE_REF` in `.github/workflows/ci.yml`) on a repository
with one program:

- a file that `composer_loads` accepts and no scope reaches leaves the
  composed program byte-identical. The cases include a module with a rule name
  that the program uses, and a module with the name of the program's output;
- each kind of file that the composer refuses fails the program, and
  `composer_loads` refuses each one;
- a file with the largest single-rule formula that the work bound accepts
  composes the same program, less than 30 s slower;
- for each case, a change of the composer's result is a selected waiver.

Known-bad cases, each of which must select: a changed scope target, a module
that a scope target imports at one or two steps, a scope target of another
ProgramSpec, a scope target or import target that did not exist before, and a
module whose base version the composer refused.

Limits. The rule holds for the composer commit that the `real-engine` job
pins. A repository that pins another composer needs that job to run on its
pin first. The engine compile of a composed program (step 3) is covered by
the read-set walk, not by a traced run: no test runs a full composition
audit and compares its fingerprint.

On `rulespec-us` main at `25ddba37`, 109 of the 1,930 waivers are
compositions: 100 generated tariff chapters, 6 state SNAP benefit
calculations and 3 federal compositions. By the per-module audit times of one
hosted run they are 2,164 of 5,524 worker-minutes (39%). Before rules 4 and 5
a signed Arizona change selected 141 waivers: 30 Arizona waivers (108
worker-minutes), 108 compositions outside Arizona (2,145 worker-minutes) and
3 waivers of rule 6: 41% of the full audit's worker time. With the base
revision given, the same change now selects the compositions only when a
ProgramSpec scope reaches the new module.

### What a new tree entry does to the composer's listing

The composer does not read a list of known paths. It lists the checkout by
name (`rglob("*.yml")`, `rglob("*.yaml")`) and reads every match. So an entry
matters by its name and type, not by the class the scope gives its path. Each
kind of entry is run with the pinned composer in
`test_real_composer_and_selector_agree_on_a_new_tree_entry`:

| Entry | Pinned composer | Scope |
| --- | --- | --- |
| A file below a directory named `*.yaml` or `*.yml` (a module, a document, a file of an unread class) | lists the directory as a file, fails for every program | full audit |
| A file whose whole name is `.yaml` or `.yml` | reads it | composer file: decided by `composer_loads` |
| `a.TEST.yaml` (the test ending in another case) | reads it | composer file |
| `a.test.yaml`, `a.test.yml` | skips it | not a composer file |
| A YAML file that is not UTF-8 | fails for every program | the load predicate refuses it |
| A symbolic link (to a file, to nothing, a directory loop) | follows or fails | full audit: a link is never classified |
| A YAML file over 16 MiB, at the head or at the base | reads it | selects every composition (over that size the scope concludes nothing) |
| A YAML file that is not UTF-8, or not ASCII when the locale is not UTF-8 | reads it with the locale's encoding | selects every composition |
| A name that is not UTF-8 | reads it | full audit: the path is not classified (run on Linux only; macOS cannot hold the name) |

Argued, not run: a file that the job cannot read (Git stores no read
permission, so a checkout cannot hold one), and a small YAML file that
expands to a very large value. The second also stops the selector, which
parses the same file: the job fails, it does not pass with a narrowed audit.

The validator's own listings (the placement index, the sibling scan, the
child fragment scans, the same-section scan) list `*.yaml` by name too. They
skip a match that they cannot read, and a path below a directory named as a
YAML file forces the full audit before any of them matters.

The 16 MiB limit is where the evidence ends, not a size that costs nothing.
The pinned composer was run on a dense 16 MiB file (list entries to the last
line): it composes the same program, one composer run takes about 10 s more,
and the parse needs about 700 MiB of memory. The composer's timeout is 300 s.
A test at the limit puts a line that breaks the load at the very end of such
a file: the composer fails and the scope selects the composition. The
largest real file (`oracle-coverage-pending.yaml`) is about 2 MiB.

## Adoption in a RuleSpec repository

This document describes the encoder only. The reusable validation workflow
does not pass `--scope incremental` yet. These later changes turn it on.

1. **Verifier.** The repository's validation must run an encoder that contains
   this selector. Either move the repository's encoder pin to such a version,
   or run the verifier in `main` mode.
2. **Reusable workflow** (`validate-rulespec.yml`, step "Enforce validation
   waiver ratchet"). Add an input, for example
   `validation-waiver-audit-scope` with the values `full` (default) and
   `incremental`. Pass `--scope incremental` to `validation-waivers audit` only
   when all of these hold: the input is `incremental`, the event is
   `pull_request`, the verifier's `validation-waivers audit --help` lists
   `--scope` and both partition flags, the changed-path file is not empty, the
   comparison base equals the event base, and the run is not a verifier
   restate (`--verifier-restate` requires the full scope). Keep the present command,
   which is the full audit, for `push`, `schedule`, `workflow_dispatch` and
   `merge_group`, and for a verifier without the flag. The audit already
   receives the changed paths and the protected base ledger; nothing else
   changes.
3. **Caller** (the RuleSpec repository's `repository-checks.yml`). Move the
   reusable-workflow pin to the commit of step 2 and pass the input.
4. **Leg selection.** Import-aware leg selection must stay off until the
   incremental audit is on. With a scoped matrix and the full audit, one leg
   owns the whole ledger.

The full audit stays on push to the default branch, on the scheduled run and
in the merge queue. A pull request that changes a toolchain file, the ledger,
a workflow, a ProgramSpec or any unclassified path still gets the full audit
from the selector itself.

## Before the flag is switched on for `rulespec-us` pull requests

The evidence above supports merging the selector. It is not enough to make the
incremental audit the gate. These six things come first.

1. **A shadow period.** Pull requests keep `--scope full`. Each leg also
   computes the selection (3 to 5 s) and fails, or alerts, when the full audit
   flags a waiver that the selection does not hold. The encoder side is
   `--incremental-shadow-report` (see "Shadow comparison" below); the
   workflow side and the period itself are still open.
2. **Canary pull requests**, never merged, that must change other waivers: a
   duplicate executable rule in `us`, a companion-only edit, a manifest-only
   backfill, an edit of a module that another state imports. Each must show
   the expected waivers in the selection and the expected failure.
3. **Proof that hosted runs return `incremental`.** The audit runs under the
   signing supervisor there. A hosted run must report scope `incremental` for
   a signed change, not a silent full fallback.
4. **The read-set trace in CI.** The live trace test of this document runs in
   the `real-engine` job. Tracing the engine child process and a composition
   is still open.
5. **A decision for verifier `main` mode.** Either force the full audit when
   the verifier commit differs from the one of the last green full audit of
   the base, or accept in writing that main can be red after a landing.
6. **Two workflow guards.** Refuse an empty change-set file in incremental
   mode, and pass the flag only when the comparison base equals the event
   base (`comparison_base == base_ref`).

One statement of this document must be checked again later. The draft
TheAxiomFoundation/rulespec-us#2059 proposes to replace the daily full
validation with an event-driven drift run. If it lands, "the full audit stays
on the scheduled run" is no longer true as written, and the control for
verifier drift must be named again.

## Shadow comparison (report only)

`validation-waivers audit --scope full --incremental-shadow-report <file>`
runs the full audit exactly as without the option. After the full audit has
printed its report, it computes the incremental selection of the same
partition, with the same guards as `--scope incremental` (empty change set,
ledger that differs from the protected base), and compares the two. The option
is off by default. It never changes the report on standard output or the exit
code.

The comparison is per partition. For a deterministic verifier, a selected
waiver is flagged by the incremental audit when and only when the full audit
flags it, because both would fingerprint the same tree with the same verifier;
so the full audit's results are reused and nothing runs twice. This derived
verdict has a limit: the isolated-recheck budget of an unpartitioned audit
depends on how many modules ran, so it differs between the scopes, and a flaky
result is not replayed. A flake that the full audit's recheck did not absorb
shows as a difference in the record, not as a second run. The record (schema
`axiom-encode/validation-waiver-incremental-shadow/v1`) has one verdict:

| Verdict | Meaning | `unsafe` |
|---|---|---|
| `agree` | Every waiver the full audit flags is selected | false |
| `incremental_missed` | The full audit flags a waiver that the incremental audit would not: the incremental gate would pass what the full gate fails. `missed` lists them; for a reuse miss (see "The result store in the shadow") `store.reused_but_live_differs` lists them | true |
| `incremental_extra` | The incremental audit flags a waiver that the full audit does not (only possible with a separate incremental report) | false |
| `inconclusive` | No comparison: the selection raised, the full audit did not finish or failed before its results (ledger transition, systemic discrepancy), the run used `--scope incremental` or `--verifier-restate`, or an input was malformed | true |

The record also holds the full audit's checked and flagged counts, and the
selection's scope, size, fallback reason and time in seconds. Every record,
also an `inconclusive` one written after the audit raised, holds `partition`
(`key` and `count`; `{"key": null, "count": 1}` for an unpartitioned audit) and
`binding`: the encoder version, the head commit of the `--root` checkout when
`git` can read it (run with no `GIT_*` variable, and only when the checkout's
top level is `--root` itself; otherwise `null`), `GITHUB_SHA` when set, and the SHA-256 of the protected base
ledger and of the changed-path file.

A record of an audit that executed its modules also holds `read_trace`: the
number of repository paths the audit opened, and `unread_paths_read`, the
opened paths of a class that the scope claims no audit reads. When that list
is not empty the verdict is `inconclusive` and the record is unsafe, whatever
the comparison said. The trace runs only with this option.

A run that is interrupted or killed (for example by a step timeout) writes no
record, and the option does not catch an interrupt to change the exit code. So
a collector must require exactly one record per partition, with the expected
binding, and treat a missing, duplicate or unbound record as unsafe.

The option refuses an output path that is, or is inside, the `--root`
checkout or any other path input of the audit (protected base ledger,
changed-path file, `--corpus-path`, `--axiom-rules-engine-path`,
`--axiom-compose-path`, every `--rulespec-dependency-root`), or that exists as
a symbolic link or as anything but a regular file. Containment and equality are
decided by file identity (device and inode) over the resolved path and its
existing ancestors, not by names, so another spelling on a case-insensitive
filesystem, a hard link or `link/..` cannot pass. Then it writes no file, and the
`inconclusive` record goes only to standard error. The record is written to a
temporary file created exclusively in the same directory, then renamed. When
the write fails, a record of this schema left at the path by an earlier run
is removed, and no other file. A workflow should still use a fresh path per
run, for example under `$RUNNER_TEMP`.
The selection of the shadow runs after the audit, in a child process, with a
hard deadline (`--incremental-shadow-deadline-seconds`, default 120, at most
600). An exit request, a crash or exhausted memory ends only the child, and a
child that still runs at the deadline is killed; each gives an `inconclusive`
record. The rest of the shadow contains every failure except a keyboard
interrupt. So the shadow cannot change the audit's exit code, and it adds at
most the deadline to the audit's time. The read trace is a second cost: with
the shadow on, every file open of the audit and of its workers also resolves
the path (about 60 microseconds for one open, measured on one machine). No
hosted timing exists yet; `selection_seconds` in the record gives the first
number, and the trace cost needs a comparison of leg times.

### The result store in the shadow

`--read-result-store DIR` with `--trusted-run-id` and `--trusted-head-sha`
may be given to a `--scope full` audit only together with
`--incremental-shadow-report`; without the shadow the option is refused. The
full audit still runs every waiver, and its report and exit code are
byte-identical with and without the three options. After the comparison,
for the waivers that the selection leaves out, the shadow makes the decision
that `--scope incremental --read-result-store` would make (the same code
path), in a second child process with its own deadline, and adds a `store`
block to the record:

| Field | Meaning |
|---|---|
| `unselected` | how many waivers the selection leaves out |
| `would_reuse` | how many of them the store would reuse |
| `audited_live` | `count` and `reasons` (reason text, cut to 200 characters, to count; the 20 most frequent, the rest under `other`) of those the store cannot vouch for |
| `store_refusal` | why the store was not opened (writer, run id, head commit, repository, metadata), cut to 200 characters, else `null` |
| `reused_but_live_differs` | each would-reuse waiver (`path`, `why`) whose full-audit result on this leg is flagged or missing, whose stored result is not a green object, or that has another `kind`, `passed` or `fingerprint` than the stored result |

Any `reused_but_live_differs` entry makes the verdict `incremental_missed`:
this is the miss detector for reuse. The block is added only after a
complete comparison, so the verdict it changes is `agree`,
`incremental_extra` or already `incremental_missed`. A refused store reuses nothing, so it gives no miss and is not
unsafe. A store decision that fails, is stopped at the deadline, or has no
complete comparison to check against gives `store.error` and changes nothing
else. One timing differs from a real incremental audit: the shadow computes
the keys after the full audit ran, the incremental audit before it runs. The
audit's workers do not write into the checkout, so the key inputs are the
same; a worker that did write there would show reuse that a real
incremental run might not make. The reuse rate of a period is the sum of
`would_reuse` over the sum of `unselected`. The record schema stays `v1`: the block is an addition, and a
collector that does not know it ignores it. With the store the shadow adds
at most two deadlines to the audit's time.

`--incremental-shadow-summary` requires `--incremental-shadow-report` and a
different file (by identity when both exist, otherwise by resolved path
without case).
`--incremental-shadow-summary <file>` appends one Markdown line to a file, for
example `$GITHUB_STEP_SUMMARY` (the signing supervisor does not pass that
variable to the audit, so the workflow passes the path). The same summary line
and the record as one JSON line are written to standard error, prefixed
`validation-waivers incremental shadow record: `, so a run whose record file
cannot be written or collected still has the record in its log.

A later change of the reusable workflow can use it in the step "Enforce
validation waiver ratchet": when the verifier's `audit --help` lists
`--incremental-shadow-report`, add
`--incremental-shadow-report "$RUNNER_TEMP/waiver-shadow-${{ matrix.shard }}.json"`
on `pull_request` events, keep `--scope full`, and upload the record as an
artifact. A separate job can then collect all partitions and fail or alert on
any `unsafe` record. Whether an `incremental_missed` record fails the pull
request or only alerts is that workflow's decision; this option only reports.
