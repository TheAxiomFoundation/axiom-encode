# The check of program files

A program file in a rules repository joins encoded rules into one answer. Nobody writes one by hand. This check compares every pull request with main and refuses a program file that no known script writes. It also puts two locks on changed rule files.

The code is `src/axiom_encode/program_check/`, the workflow is `.github/workflows/verify-program.yml`.

## Program files

These paths count: everything under `programs/` or `<jurisdiction>/programs/`, the records of later years under `.axiom/program-years/`, and the declared yearly series `.axiom/dated-rule-series.json`. A program file and its record are one unit. A changed unit passes in six cases:

| Case | What is compared |
|---|---|
| It is deleted | nothing is left of it, the record included |
| It is put back | the program file and its record stood on main together before, at the same path, with these bytes. This isn't enough for a program of the composer |
| Main's last change of it is undone | a program by hand stood there until the composer's took its place, and the program, its record and the request are again what they were before that |
| It is a tariff chapter | main's `tools/generate_schedule_compositions.py` writes the same bytes |
| It has a request of the composer | `programs assemble` writes the same bytes from the request and main's files |
| It is a later year | main's `tools/extend_program_years.py --check` has nothing against it |

Everything else is refused: a new or renamed program without a request, another order of lines, a comment, another file mode. A program file that is new or changed is refused if another one has its name, because the build makes one artifact for each. The name is the first and the last part of `program` with a hyphen between them. The other program goes in the same change.

**Programs of the composer.** A request (a slot map) names the program, its days and its outputs, and `axiom-encode programs assemble` writes the program from it. The request comes first, in a pull request of its own:

1. For `programs/us-xx/snap/fy-2026.yaml` the request waits at `.axiom/composer/waiting/us-xx/snap/fy-2026.request.yaml`. `programs assemble --check-all` never looks there.
2. The pull request with the program moves the request to `.axiom/composer/us-xx/snap/fy-2026.slot-map.yaml` and adds the program. The check compares three things: the request is byte for byte the one that waited on main, it doesn't wait any more, and the program is what the script writes.

**The rebuild alone decides.** The script gets main's files, and from the pull request only the request and the program to compare. What the top of the file says doesn't count, and neither does a version of the program that stood on main before. Only a change that puts back one of main's last 20 states as a whole passes without it (see below). If a page that the program reads has no signature, the program is refused.

**Nothing else comes with the program.** Pages, facts, lists of people and yearly series have to be on main first, and so do pins, scripts, tests and workflows. Beside the program, the pull request may hold its request, other program files with their records and requests, anything under `.axiom/composer/waiting/` that is a request, and texts (`.md`). So it can take out the program that the new one replaces.

One more thing may come: a waiver that main has approved already. `known-validation-gaps.yaml` may make a record active that main has as `pending`, word for word, or drop an entry that has no such record. `.axiom/toolchain.toml` then holds the new list's sha256 and is otherwise unchanged. Any other change of the two files needs a pull request of its own.

**No result is asked as a question.** A program may not ask a household for something that a page on main works out: a federal page, or one of the program's own State. The assembler refuses that, whether the page is missing from the request's `pool` or only listed under `report_unread`. If the result stays open on purpose, the request says so under `unfilled`, with the page as `unit` and the reason as `note`.

**What the script has to say** about a program stands on the run as a notice, for example that a page of another State works a question out.

A request may stay while its program is written again, for example after a page has changed. A program and its request go together.

**The way back.** Main's last change of a program can be taken back, also when other changes came after it. The new program goes with its request, which may wait again, and the older one comes back. If the older one is the composer's too, its request needn't wait, but the program is written again like any other. So it is refused if a page has changed since then.

The script needs the composer and the engine. The workflow asks first whether the change has such a program (`--pins`). If it does, the workflow fetches both at the commits that main names in `.axiom/workflow-toolchain.toml` (`axiom_assembled_compose_ref` and `axiom_artifact_rules_engine_ref`), and builds the engine. If a change ahead in the merge queue moves one of them, the program is refused until that change is merged. Without the tools the program is refused.

**Later years.** The check runs main's copy of the script, never the one of the pull request. The script decides about programs, records and the series, and what a record has to look like stands only there. It also asks whether every record still fits the rule files. A change that makes a record too old has to bring a new one. If a record doesn't fit on main already, that is a note on the run. It is refused only if the change touches the record, its program or a file that the message names. The script refuses a program that changes together with the script or its tests. It knows no deletion, no older version and no tariff chapter, so the check takes these out before it asks again.

These are refused anywhere in the repository, because a path could lead around the check: a symlink, a submodule, and a program file in another folder. The content says what a program file is: a document with `program` and `outputs` at its top, whatever the file is called. The one exception is a request of the composer, which names a program and its outputs too. It passes at the two places that its own `program_file` gives, the one where it waits and the one where it stands, if `programs assemble` can read it. That reader takes no other key, so a program file doesn't pass as one.

**Marked tests.** A page can mark a rule as a requirement (`metadata.requirement`). The check parses the page to find its marks. If a program on main names a marked rule, the program after the change has to name it too, and the rule has to keep its mark. This also holds for a version that is put back and for a file that a script writes. It is asked for each program file: a new program with another file name isn't compared with the one that it replaces. A program that was deleted and comes back is compared with its last version on main. If a mark is wrong, delete the program, correct the page, and put the program back.

## Rule files

1. A new or changed YAML file that holds rules has to stand under `legislation`, `policies`, `regulations` or `statutes`. `guard-generated` looks only there.
2. A new or changed file in these folders needs a signed record in `.axiom/encoding-manifests/` with its path and its sha256. The record has to go back to work that `guard-generated` accepts.

The second lock takes the signature check from `program_assemble` and asks the guard's own functions what a record goes back to. These count:

- a run of the encoder, a reviewed candidate, a reviewed repair, or a legacy migration,
- a pin refresh of a file that the encoder made,
- a pin refresh of any other file, under the conditions below,
- a migration that corrects the metadata of an older file or gives its rules an end date, in the change that brings the migration's receipt.

Below a program, `programs assemble --check` requires a signed record of the page that states a time and names an encoder run. The page's newest signed record has to list the page as it is now.

A record with `manual_exception` doesn't count. The guard also replays a migration and compares the corpus release, the waivers and the encoder's version. This check doesn't.

**New pins in a file that the encoder didn't make.** A signed replacement changes a file, and other files pin that file by its sha256. Those pins have to change with it. A file without a record of the encoder may take them if all of this holds:

- Main's file with the recorded pins replaced is the file of the change, byte for byte.
- The replacement comes in the same change and is signed.
- The replacement's record lists this file with the old and the new pins.
- Each old pin is the sha256 of the pinned file on main, and each new one its sha256 after the change.

Anything more is refused, a changed companion test included. The functions that prove it are the encoder's own (`reviewed_replacement_pin_cascade`).

**What stays stopped.** A new edition of the tariff schedule can't pass yet. Its generator writes the rule file of a chapter as well as the program file, and nobody signs that rule file. The guard refuses it too. A change to a chapter's program file alone passes if the generator writes it.

**Known exception.** `us-mo/manual/dss/snap/1115-000-00/1115-035-00/1115-035-25/block-1.yaml` in rulespec-us stands outside the four folders. While nobody changes it, it passes, because the check looks at changed files only. A change to it is refused, a deletion isn't. Its companion test holds no rules, so a change to that passes.

### Pages that set a rule

`programs assemble` accepts text in a rule’s `description` and `visibility`. Joined definitions must agree on `visibility`.

**A page that is loaded.** Its `sets` record replaces a derived rule with a derived rule of that page. The entity, value type, unit and period must match. No two loaded pages may set the same rule. The replacement must cover the request’s days. The record has a `target`, a `value` and a `basis`, and the basis has a `delegation` and no other key.

**The record behind it.** `source_relation.basis.delegation` cites a `delegates` record. It stands in another loaded file of the rule’s own jurisdiction and names exactly the rule that is replaced. If the law’s file has no such record, that file has to be encoded with one first. The `authority` field isn’t checked. The generated program loads the file it cites, and `--check` checks that file’s signature.

**Records of several years.** The assembler looks in the original files, so a page may cite either copy of a delegation repeated in two loaded years in the pool. Two yearly pages cite the same copy. If the cited file is a year of a declared series, each declared year that the program covers needs a record about this rule. The same holds for a page with a file for each year: each of these files needs its own `sets` record about the rule. An older file that no series declares isn’t compared with a later one. The shared year join compares a repeated record’s target and delegation citation as written. For example, two years may both cite `law#gives` or both cite `law.yaml#gives`. Mixing those spellings produces the join’s existing refusal. When each year names its own local parameter in `restates.value`, use `module#rule` without `.yaml`. The join maps those two different module addresses to the first year’s parameter.

The assembler accepts the file’s `.yaml` suffix in delegation and restatement addresses. It refuses the suffix in `sets.target` and `sets.value`. An omitted page still counts under either spelling.

The delegation refusal says when the cited file is outside the request’s pool or the assembler has not read it. When the assembler reads a file in the pool, it can identify a missing record, a different kind of record or a delegation for another rule.

**A page that says a rule again.** A `restates` record may give the address of a parameter of its own file in `value`. If the restated rule is loaded and both are plain numbers that differ on a day of the program, a note gives both addresses and both numbers. A `target` that stands nowhere in the repository gets a note too. Neither note refuses the program.

**A page that is left out.** The assembler goes through every file of the program’s State and of its country, in the pool or not. A page counts if it sets a rule on a day on which an output depends on that rule. A page whose amount is missing or stands in another file counts on every day. The years of a joined rule count as one rule. A default or a listed fact does not hide a page. A file that may have such a record and can’t be read is refused by its name.

If no loaded page sets the rule, the refusal names the rule and every such page by its full address. If another page is loaded for the rule, the request can leave a page out with a reason:

```yaml
unfilled:
  - slot: us:regulations/7-cfr/999#allowance
    unit: us-xx:policies/agency/other-page
    note: Why this page does not count for the program.
```

One entry is for one page and one rule. It is refused if that page does not set that rule on a day of the program, or if the program loads the page. The reason alone isn’t enough: as long as no other page is loaded for the rule, the program needs this one. The assembler checks a page’s replacements when it loads the page.

If a program needs two pages that set the same rule, no request can do it. One of them has to be encoded again without its record for this rule.

### What a request may name

A program loads files of its own State and of its country, and no others. That includes imports and declared years.

Each entry of `pool` and `report_unread` is the address of a file or a folder, such as `us-xx:policies/agency/manual`: without `.yaml`, without the name of a rule and without a slash at the end. It has to match a file that the assembler reads. A key may stand only once in a table of the request.

The output and the report repeat what the request says under `unfilled` and `acknowledged_incomplete`. They also name a file under `report_unread` that works out a fact the program asks for.

When the program is built, the assembler reads each loaded file once more. It refuses a file that has changed since it was read.

## What is compared with what

The new state is GitHub's merge of the pull request with main, or the merge group. A merge group is checked pull request by pull request, each against the one before it. The first old state is the newest commit on main's own line that the new state contains. Git's merge base would not do: it can name a commit of a merged branch that never stood on main. Without the whole history the check refuses.

A change that puts back one of main's last 20 states, file for file, passes if no marked test drops out. The shared validator allows such a change too.

The check reads the pull request as Git objects. It runs scripts from main only, in an empty folder and without the run's environment. The composer's programs are written by the check's own code, in a folder with main's files. Scripts and pins are main's. Pages, facts and requests are those of the step before: in a merge group, that is main with what waits ahead in the queue.

On a push or a daily run the commit is on main already. The job then says that it compared nothing.

## Repositories with rule files at their root

The check isn't for them yet. In rulespec-us-ny and rulespec-us-co, both archived, the rule files stand in `policies/` and `regulations/` at the root, without a folder for the jurisdiction, and the record reader takes such a path for a federal one. The job says so and compares nothing. Main decides whether a repository is of this kind, so a pull request can't switch the check off that way.

## Limits

- **As an ordinary check it can be left out.** A workflow of the rules repository then calls it, and a pull request can change that workflow. An organization rule that requires this workflow at a fixed commit closes that.
- **The scripts in `tools/` on main are trusted.** A pull request can't change a script and use it at once, but a later one uses what was merged.
- **The assembler is that of the check's own commit.** `composer_ref` in `.axiom/workflow-toolchain.toml` isn't asked here. After a new commit in the organization rule, the assembler may write a program in another way. The next change of the program then has to bring that.
- **A program can fall behind.** If a page changes, the program that reads it is compared again only when somebody writes it again. No workflow runs `programs assemble --check-all` yet, which would name it.
- **The request decides which pages count.** If a page isn't in its `pool`, the program is written without it. The check then refuses two things: a fact that the program asks for and a page works out, and a page that sets a rule on which an output depends. See "Pages that set a rule".
- **A tariff chapter's program file is compared with the chapter's rule file,** not with the tables behind it.
- **Taking back a later year together with its yearly series needs a pull request of its own.** If another program is deleted or put back in the same one, the script no longer sees why the series goes, and refuses.
- **A required workflow starts on new commits only.** After the rule is set, an open pull request needs a push before the check runs.
