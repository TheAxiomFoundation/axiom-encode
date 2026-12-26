# The check of program files

A program file in a rules repository joins encoded rules into one answer. Nobody writes one by hand. This check compares every pull request with main and refuses a program file that no known script writes. It also puts two locks on changed rule files.

The code is `src/axiom_encode/program_check/`, the workflow is `.github/workflows/verify-program.yml`.

## Program files

These paths count: everything under `programs/` or `<jurisdiction>/programs/`, and the declared yearly series `.axiom/dated-rule-series.json`. A program file and the record of its later years beside it (`fy-2026.years.json`) are one unit. A changed unit passes in three cases:

| Case | What is compared |
|---|---|
| It is deleted | nothing is left of it, the record included |
| It is put back | the program file and its record stood on main together before, at the same path, with these bytes |
| A script of main writes it again | the same bytes: a later year from `tools/extend_program_years.py`, a tariff chapter from `tools/generate_schedule_compositions.py` |

Everything else is refused: a new or renamed program, another order of lines, a comment, another file mode. A program that the composer writes can't be written again here yet, so for now it is refused too.

The series file passes only as the script for later years writes it.

These are refused anywhere in the repository, because a path could lead around the check: a symlink, a submodule, a program file in another folder, a copy of a program file under any name.

**Marked tests.** A page can mark a rule as a requirement (`metadata.requirement`). If a program on main names a marked rule, the program after the change has to name it too, and the rule has to keep its mark. This also holds for a version that is put back and for a file that a script writes. If a test is meant to go, delete the program first.

## Rule files

1. A new or changed YAML file that holds rules has to stand under `legislation`, `policies`, `regulations` or `statutes`. `guard-generated` looks only there.
2. A new or changed file in these folders needs a signed record in `.axiom/encoding-manifests/` with its path and its sha256. The record has to go back to a run of the encoder. One with `manual_exception` doesn't count, nor one that only renews such a record.

The second lock reads records with `program_assemble.signing_evidence` and the guard's `_applied_manifest_counts_as_generated`, so there is one answer to what a valid record is. The guard also compares the corpus release, the waivers and the encoder's version; this check doesn't.

**Known exception.** `us-mo/manual/dss/snap/1115-000-00/1115-035-00/1115-035-25/block-1.yaml` in rulespec-us and its companion test stand outside the four folders. While nobody changes them, they pass, because the check looks at changed files only. A change to one of them is refused, a deletion isn't.

## What is compared with what

The new state is GitHub's merge of the pull request with main, or the merge group. The old state is the newest commit on main's own line that the new state contains. Git's merge base would not do: it can name a commit of a merged branch that never stood on main. Without the whole history the check refuses.

A change that puts back one of main's last 20 states, file for file, passes if no marked test drops out. The shared validator allows such a change too.

The check reads the pull request as Git objects. It runs scripts from main only, in an empty folder and without the run's environment.

## Limits

- **As an ordinary check it can be left out.** A workflow of the rules repository then calls it, and a pull request can change that workflow. An organization rule that requires this workflow at a fixed commit closes that.
- **The scripts in `tools/` on main are trusted.** A pull request can't change a script and use it at once, but a later one uses what was merged.
- **A tariff chapter's program file is compared with the chapter's rule file,** not with the tables behind it.
- **A required workflow starts on new commits only.** After the rule is set, an open pull request needs a push before the check runs.
