# The check of program files

A program file in a rules repository joins encoded rules into one answer. Nobody writes one by hand. This check compares every pull request with main and refuses a program file that no known script writes. It also puts two locks on changed rule files.

The code is `src/axiom_encode/program_check/`, the workflow is `.github/workflows/verify-program.yml`.

## Program files

These paths count: everything under `programs/` or `<jurisdiction>/programs/`, the records of later years under `.axiom/program-years/`, and the declared yearly series `.axiom/dated-rule-series.json`. A program file and its record are one unit. A changed unit passes in four cases:

| Case | What is compared |
|---|---|
| It is deleted | nothing is left of it, the record included |
| It is put back | the program file and its record stood on main together before, at the same path, with these bytes |
| It is a tariff chapter | main's `tools/generate_schedule_compositions.py` writes the same bytes |
| It is a later year | main's `tools/extend_program_years.py --check` has nothing against it |

Everything else is refused: a new or renamed program, another order of lines, a comment, another file mode. A program that the composer writes can't be written again here yet, so for now it is refused too.

**Later years.** The check runs main's copy of the script, never the one of the pull request. The script decides about programs, records and the series, and what a record has to look like stands only there. It also asks whether every record still fits the rule files. A change that makes a record too old has to bring a new one. If a record doesn't fit on main already, that is a note on the run. It is refused only if the change touches the record, its program or a file that the message names. The script refuses a program that changes together with the script or its tests. It knows no deletion, no older version and no tariff chapter, so the check takes these out before it asks again.

These are refused anywhere in the repository, because a path could lead around the check: a symlink, a submodule, and a program file in another folder. The content says what a program file is: a document with `program` and `outputs` at its top, whatever the file is called. The one exception is a request of the composer (a slot map), which names a program and its outputs too. The request for `programs/us-xx/snap/fy-2026.yaml` stands at `.axiom/composer/us-xx/snap/fy-2026.slot-map.yaml`, where `programs assemble --check-all` looks for it. It passes there if `programs assemble` can read it. That reader takes no other key, so a program file doesn't pass as one.

**Marked tests.** A page can mark a rule as a requirement (`metadata.requirement`). The check parses the page to find its marks. If a program on main names a marked rule, the program after the change has to name it too, and the rule has to keep its mark. This also holds for a version that is put back and for a file that a script writes. A program that was deleted and comes back is compared with its last version on main. If a mark is wrong, delete the program, correct the page, and put the program back.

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

`programs assemble` accepts text in a rule’s `description` and `visibility`. Joined definitions must agree on `visibility`. A `restates` record may give the address of a parameter of its own file in `value`. The assembler checks that address without comparing the amounts.

A loaded page’s `sets` record replaces a derived rule with a derived rule of that page. The entity, value type, unit and period must match. Only one loaded page may set the rule. The replacement must cover the request’s days.

The page cites a `delegates` record in `source_relation.basis.delegation`. The record must stand in another loaded file and name the exact rule being replaced. This check does not verify the delegating party or the `authority` field. The assembler looks in the original files, so a page may cite either copy of a delegation repeated in two loaded years in the pool. The generated program loads the file it cites, and `--check` checks that file’s signature.

The assembler accepts the file’s `.yaml` suffix in delegation and restatement addresses. It refuses the suffix in `sets.target` and `sets.value`. An omitted page still counts under either spelling.

The shared year join compares a repeated record’s target and delegation citation as written. For example, two years may both cite `law#gives` or both cite `law.yaml#gives`. Mixing those spellings produces the join’s existing refusal. When each year names its own local parameter in `restates.value`, use `module#rule` without `.yaml`. The join maps those two different module addresses to the first year’s parameter.

The delegation refusal says when the cited file is outside the request’s pool or the assembler has not read it. When the assembler reads a file in the pool, it can identify a missing record, a different kind of record or a delegation for another rule.

For an omitted page, the assembler compares the days its replacement applies with the days an output depends on the rule. Even one shared day within the request counts. A default or a listed fact does not hide the page. If no loaded page sets that rule, the refusal names the rule and every matching pool page. It says to load one or remove them from the pool. A page that sets two rules can appear in both lists. The assembler checks a page’s replacements when it loads the page.

## What is compared with what

The new state is GitHub's merge of the pull request with main, or the merge group. A merge group is checked pull request by pull request, each against the one before it. The first old state is the newest commit on main's own line that the new state contains. Git's merge base would not do: it can name a commit of a merged branch that never stood on main. Without the whole history the check refuses.

A change that puts back one of main's last 20 states, file for file, passes if no marked test drops out. The shared validator allows such a change too.

The check reads the pull request as Git objects. It runs scripts from main only, in an empty folder and without the run's environment. In a merge group too, main is what is merged already, not what waits ahead in the queue.

On a push or a daily run the commit is on main already. The job then says that it compared nothing.

## Repositories with rule files at their root

The check isn't for them yet. In rulespec-us-ny and rulespec-us-co, both archived, the rule files stand in `policies/` and `regulations/` at the root, without a folder for the jurisdiction, and the record reader takes such a path for a federal one. The job says so and compares nothing. Main decides whether a repository is of this kind, so a pull request can't switch the check off that way.

## Limits

- **As an ordinary check it can be left out.** A workflow of the rules repository then calls it, and a pull request can change that workflow. An organization rule that requires this workflow at a fixed commit closes that.
- **The scripts in `tools/` on main are trusted.** A pull request can't change a script and use it at once, but a later one uses what was merged.
- **A tariff chapter's program file is compared with the chapter's rule file,** not with the tables behind it.
- **Taking back a later year together with its yearly series needs a pull request of its own.** If another program is deleted or put back in the same one, the script no longer sees why the series goes, and refuses.
- **A required workflow starts on new commits only.** After the rule is set, an open pull request needs a push before the check runs.
