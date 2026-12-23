# Pack interface reference (draft, schema v1)

A pack is a reviewed, target-scoped addition to the encoder. The core
(prompt builder, validator, checks, signing) stays closed. A contributor
for a jurisdiction, a program, a document form or a language adds a pack,
and the registry activates the pack only for the citation paths that it
names.

Status: the registry (`src/axiom_encode/pack_registry.py`) is in place. No
pack exists, and no encoder code calls the registry. Every selection is
empty, so no prompt, check or verdict changes. The first pack connects the
registry to the prompt builder and to the completeness reader, and records
the selection identity with the encoding.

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

The function signature for each capability is fixed with the first pack
that provides it, and is added to this page in that change.

When two selected packs provide the same capability, one reader answers:
`document-form` over `jurisdiction` over `program` over `language`, then
the longer matched prefix (a child over a parent). Two readers with equal
precedence refuse the selection.

The registry does not import a reader module. It validates the declaration
only.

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

## Not yet in place

- The call sites in the prompt builder and the completeness reader.
- The record of the selection identity with each encoding.
- The lint for pack prompt text, and the CODEOWNERS rules for `packs/`.
- The contributor guide and the acceptance procedure.
