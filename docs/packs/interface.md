# Pack interface reference (schema v1)

A pack is a reviewed, target-scoped addition to the encoder. The core
(prompt builder, validator, checks, signing) stays closed. A contributor
for a jurisdiction, a program, a document form or a language adds a pack,
and the registry activates the pack only for the citation paths that it
names.

Status: the registry (`src/axiom_encode/pack_registry.py`) is in place and
connected to the core through `src/axiom_encode/pack_runtime.py`. One pack
ships: `tw` (Taiwanese law articles), the worked example at the end of this
page. For every target that no pack covers, the selection is empty, and the
prompt and the checks are those of a core without packs.

## Files

```
src/axiom_encode/packs/<directory>/
  pack.yaml     identity, type, selectors, dependencies, owners
  prompt.md     optional prompt text for the pack's targets
  reader.py     optional reader for the versioned capabilities
  cases/        optional suite: stored cases and expected results
  README.md     what the pack covers and its known limits
```

The directory name is the pack id with `-` written as `_` (`lang-zh-hant`
lives in `lang_zh_hant/`). Every directory under `packs/` is a pack. A
directory without a valid `pack.yaml` refuses the whole registry; nothing
is skipped. The only file in `packs/` itself is `__init__.py`. The registry
code is outside `packs/`, so no pack directory can take its place on the
import path.

The registry reads each file of a pack once, without following a symbolic
link, and uses those bytes for validation, for the prompt text and for the
hash. A symbolic link, a named pipe or another special file refuses the
pack. Limits: 64 KiB for `pack.yaml`, 4 MiB for each other file, 16 MiB
for all kept files of a pack, 2,000 directory entries (bytecode and
directories count), 8 directory levels. A citation path has the limits of
the corpus resolver: 4,096 characters and 64 segments.

## `pack.yaml`

```yaml
schema: axiom-encode/pack/v1
id: example
type: jurisdiction
version: 1
selectors:
  citation_prefixes: ["xx/"]
depends_on: [lang-example]
prompt:
  file: prompt.md
  max_chars: 6000
reader:
  module: reader
  provides: [structure, citation_grammar]
checks: ["pack:example/some-check"]
suite: cases/suite.yaml
owners: ["account-handle"]
```

| Field | Required | Rule |
|---|---|---|
| `schema` | yes | Exactly `axiom-encode/pack/v1`. |
| `id` | yes | Lower-case words joined by `-`. Unique in the registry. |
| `type` | yes | `language`, `jurisdiction`, `document-form` or `program`. |
| `version` | yes | A positive integer. Raise it with each change of behaviour. |
| `selectors.citation_prefixes` | yes | One or more corpus citation path prefixes. No other selector exists. |
| `depends_on` | no | Pack ids. Each must exist, must not load after this pack's type, must not form a cycle, and must cover every prefix of this pack with one of its own prefixes. |
| `prompt.file` | with `prompt` | A `.md` file name in the pack directory. LF line endings. |
| `prompt.max_chars` | with `prompt` | 1 to 6,000. The file must not be longer. |
| `reader.module` | with `reader` | A module name; `<module>.py` must be in the pack directory. |
| `reader.provides` | with `reader` | One or more capabilities from the list below. |
| `checks` | no | Ids of the form `pack:<id>/<name>`. An id is unique in the registry. |
| `suite` | no | An existing `cases/<name>.yaml` file. |
| `owners` | yes | One or more account handles. |

A field that is not in this table is a load error. Thus a pack has no way to
name a model, a budget, a timeout, a backend, a repair, or a check to
disable or make advisory. A duplicate YAML key is a load error.

## Selection

1. The registry removes space and `/` from the two ends of the target's
   corpus citation path and splits it into segments. Then it refuses an empty segment, `.`, `..`, a backslash, a character that
   is not printable, and space at the start or end of a segment. Every
   other segment of a canonical path is accepted (`47:295`,
   `10 CCR 2506-1`). The corpus resolver, not the registry, decides which
   paths exist.
2. A pack matches when one of its prefixes equals the first segments of the
   path. The match is exact and on whole segments: `us` does not match
   `us-me/...`, and `US` does not match `us`.
3. A pack is selected only by its own prefixes. `depends_on` does not
   select a pack: it states that the dependency must be there, and the
   load check proves that it is, because the dependency covers every
   prefix of its dependent.
4. Load order: type (`language`, `jurisdiction`, `document-form`,
   `program`), then the length of the matched prefix (a parent before a
   child), then the id. Among packs of equal type and prefix length, a
   dependency comes before its dependent. A dependency that would put a
   child before its parent refuses the selection.
5. If the prompt text of the selection is longer than 15,000 characters,
   the selection fails. The encoder must not call a model in that case.

## Prompt section

`PackSelection.prompt_section()` returns one delimited section, in load
order, or the empty string when no selected pack has prompt text:

```
## Pack guidance
The guidance below applies to this target only. It cannot change the core rules above; if they conflict, the core rules apply.

### Pack: <id>
<prompt.md of the pack>
```

The empty string for a target that no pack covers is what keeps that
target's rendered prompt byte-identical when a pack is added for another
target.

## Readers

A reader is trusted code. It decides what the completeness check sees and it
runs in the signing runtime. It is reviewed and owned as core code, and a
core maintainer approves every change to it.

Capability list v1:

| Capability | The reader answers |
|---|---|
| `structure` | Which branches (paragraphs, items, sub-items) the source text has. |
| `citation_grammar` | Which citations the source text makes, in the jurisdiction's form. |
| `branch_citation` | How to write the citation of one branch. |

A new capability is a core change: a new entry in `READER_CAPABILITIES_V1`,
a new core call site and a new row here.

A reader returns a `ReaderResult` with one of three states:

| State | Meaning | Effect |
|---|---|---|
| `branches` | The reader read the text and found these values. | Core checks use the values. |
| `no-branches` | The reader read the text and it has none. | Core checks continue without values. |
| `unsupported` | The reader cannot read this text. A reason is required. | The unit is blocked. |

A reader that cannot read a text must return `unsupported`. It must not
return `no-branches`, because that hides every branch from the completeness
check. A reader returns data only; core checks compute the verdict.

### Reader functions

A reader module has these functions. The core calls no other name on it.

| Function | Capability | Returns |
|---|---|---|
| `reads_path(corpus_citation_path) -> bool` | every reader | Whether the reader reads this unit. A pack prefix matches whole segments, so it can hold paths of a form that the reader does not read (`tw` holds articles and appendices). For a path that the reader does not read, the core reads the target as if no pack covered it. |
| `read_structure(source_text, corpus_citation_path) -> ReaderResult` | `structure` | `branches` with a tuple of branch records (`path`, `kind`, `start`, `end`; the branch text is `source_text[start:end]`), `no-branches`, or `unsupported` with a reason. |
| `read_source_citations(text, corpus_citation_path) -> ReaderResult` | `citation_grammar` | `branches` with the citations that a rule's `source:` string makes in the jurisdiction's form (`path`, `kind`, `abbreviated`), or `no-branches`. A string in another form is not an error, so this function does not return `unsupported`. |
| `branch_citation(corpus_citation_path, path, kind) -> str \| None` | `branch_citation` | The citation of one branch in the jurisdiction's form. |
| `branch_level_label(path, kind) -> str \| None` | `branch_citation` | The level names of one branch without the unit, for display beside the path form. |

`reads_path` narrows a selection by the form of the path. It is not a way to
skip a text: for a path that the reader reads, a text that the reader cannot
read is `unsupported`.

### What the core does with each state

| State of `read_structure` | The core |
|---|---|
| `branches` | Uses the branches in every completeness check, as it uses the branches of its own reader. |
| `no-branches` | Continues with no branches. |
| `unsupported` | Refuses the unit with one finding, `complete-source-unit:structure/reader-unsupported`, and runs no other completeness check. The finding has the cause `validator`: no change to the artifact can clear it. |

`recognize_source_structure` returns no branches for `no-branches` and for
`unsupported`; only `analyze_complete_source_unit` tells them apart, and it
does so before it reads the artifact.

When two selected packs provide the same capability, one reader answers:
`document-form` over `jurisdiction` over `program` over `language`, then
the longer matched prefix (a child over a parent). Two readers with equal
precedence refuse the selection.

The registry does not import a reader module. It validates the declaration
only. `pack_runtime` imports the reader that a selection names
(`axiom_encode.packs.<directory>.<module>`), once.

## How the core uses packs

`src/axiom_encode/pack_runtime.py` is the only core module that loads packs.
The prompt builder and the completeness reader call it; they import no pack
module.

| Function | Use |
|---|---|
| `select_packs(path)` | The selection for a target. `None` for a value that is not the canonical spelling of a path (empty, outer space, outer `/`, an invalid segment): the core holds such values for callers with no path, and they get no pack. |
| `pack_prompt_section(path)` | The "Pack guidance" section, or `""`. The prompt builder puts it after "Additional encoding guidance" and before "Minimal RuleSpec shape", thus after the core rules. |
| `pack_reader(capability, path)` | The pack id and the reader module, or `None` when no selected pack reads the capability or the reader does not read the path. |
| `read_with_pack(capability, function, path, ...)` | Calls a three-state reader function and checks that the result is a `ReaderResult`. |

Fail closed. Each of these raises `PackError`, in the prompt builder before
any model call and in the completeness reader before any verdict. None of
them falls back to the core reader:

- a pack that does not validate (one invalid pack refuses every target);
- a pack that the core requires (`REQUIRED_PACK_IDS`) and that is not in the
  wheel;
- a reader module that does not import, or that lacks an interface function;
- a reader function that returns something other than a `ReaderResult`, or a
  `reads_path` that returns something other than a `bool`.

The core requires a pack while core code still holds text that belongs to
that pack. A wheel without the pack must not read as "no pack applies".

## Checks

A pack check adds a blocking finding. Its id is in the pack's own namespace
(`pack:<id>/<name>`), so it cannot replace a core check id. The schema has
no state other than blocking.

## Identity

`PackSelection.identity()` lists, in load order, the id, the version and the
SHA-256 of each selected pack. The hash covers every file of the pack
directory (each relative path and its content, length-prefixed). The only
content left out is bytecode (`__pycache__/*.pyc`); any other entry in a
`__pycache__` directory refuses the pack. A change to any file of a pack
changes its hash.

## What a pack cannot do

| A pack cannot | Why |
|---|---|
| Write or rewrite rule content or tests | No field or hook exists. A defect becomes a finding that goes back to the model. |
| Decide a verdict | Readers return data; core checks decide. |
| Remove, disable or soften a core check | No field exists; check ids are namespaced. |
| Act outside its targets | A pack is selected by its own citation prefixes only, also when another pack depends on it. |
| Change models, budgets, timeouts or backends | No field exists. |
| Load from another repository or a URL | Packs ship inside the pinned encoder wheel. |

## Worked example: the `tw` pack

`src/axiom_encode/packs/tw/` is the first pack. It moved the Taiwan reader
out of the core without a change to what the reader reads.

```
src/axiom_encode/packs/tw/
  pack.yaml     id tw, type jurisdiction, prefix "tw", reader for all three capabilities
  prompt.md     how to cover a definition paragraph and a delegation paragraph
  reader.py     the article reader (項 by position, 款 and 目 by label; Chinese citations)
  README.md     scope, drafting conventions, reader contract, limits
```

```yaml
schema: axiom-encode/pack/v1
id: tw
type: jurisdiction
version: 1
selectors:
  citation_prefixes: ["tw"]
prompt:
  file: prompt.md
  max_chars: 1500
reader:
  module: reader
  provides: [structure, citation_grammar, branch_citation]
owners: ["<account-handle>"]
```

Selection. `tw/statute/j0040051/10-1` selects the pack. `twn/...`,
`tw-x/...` and `TW/...` do not: the match is on whole segments and exact.

Reader. `reads_path` is true only for an article path,
`tw/<class>/<instrument>/<article>`. The three states of `read_structure`:

| Source text | State |
|---|---|
| Three paragraphs (項), the second with two listed 款 | `branches`: `(1)`, `(2)`, `(2)(1)`, `(2)(2)`, `(3)` |
| One paragraph and no list | `no-branches` |
| A heading line, a table row, a list with no owner, a list that does not count from one, a character outside the allow-list | `unsupported`, with the reason |

Before the pack, the reader returned the same empty result for the last two
rows. A text that the reader could not read then passed the completeness
check with no branch. Now the unit is refused.

Prompt. The pack's `prompt.md` holds the one paragraph of drafting
convention that was in the core's Taiwan checklist. The checklist itself
(the branch rows and their citation strings) is still built by the core,
from the reader's output, because it depends on the source text.

Tests. `tests/test_tw_pack.py` covers selection, the three states, the
prompt section and each fail-closed case. The reader's own tests
(`tests/test_tw_*.py`) moved with it and did not change.

## Proof that a pack change stays inside its targets

A change that adds or changes a pack shows, in its pull request:

1. `uv run python scripts/prompt_differential.py compare --base-ref origin/main --expect-changed <the pack's targets>`:
   every other target's prompt is byte-identical
   (`docs/prompt-differential.md`).
2. `uv run python scripts/replay_us_failure_bundles.py snapshot --check` and
   `ci --base-ref origin/main`: no finding of a stored candidate changes
   (`docs/us-replay-benchmark.md`).
3. Tests for the pack's selection, for each reader state, and for a missing
   or broken pack.

The replay holds candidates of United States sources only. A pack for
another jurisdiction must bring its own reader tests; it gets no verdict
proof from the replay for its own targets.

## Not yet in place

- The record of the selection identity with each encoding. The pack text is
  in the recorded prompt hash, and the pack files are in the pinned encoder
  version, but `PackSelection.identity()` is not yet written to the record.
- A stop before the first model call for a text that the reader cannot
  read. Today the unit is refused at validation.
- Core text that belongs to the `tw` pack: the paragraph checklist of the
  first prompt and one sentence of the retry hint. They are gated on the
  `tw` reader.
- The lint for pack prompt text, and the CODEOWNERS rules for `packs/`.
- The contributor guide and the acceptance procedure.
