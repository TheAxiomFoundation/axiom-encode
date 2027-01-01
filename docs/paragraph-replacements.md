# Replacing an old file one paragraph at a time

A section of law can stand on main in one old file, such as
`us/regulations/7-cfr/900/1.yaml`, while new files for its paragraphs are signed one after
the other, such as `us/regulations/7-cfr/900/1/a.yaml`. Until the old file goes, both say the
same things. Two checks would then refuse the old file:

- "Child fragment re-encoded" and "Child fragment numeric output re-encoded": a file below it
  asks the same question or, in a statute, has the same number.
- "Upstream placement violation": a file below it has a rule of the same name, with the same
  formula and the same days.

## The list

`.axiom/paragraph-replacements.yaml` in the rules repository names such files:

```yaml
format: axiom-paragraph-replacements/v1
replacements:
  us/regulations/7-cfr/900/1.yaml:
    sha256: <the digest of this file>
    issue: https://github.com/<owner>/<repository>/issues/<number>
    paragraphs:
      - us/regulations/7-cfr/900/1/a.yaml
      - us/regulations/7-cfr/900/1/b.yaml
```

The two checks leave out a pair of an old and a new file only if all of this holds:

1. The old file has exactly the digest that stands in the list, or the one of its next
   repair (below).
2. The new file stands under the old one by its exact path, and lies below it.
3. Neither of the two imports the other, also not through a third file. Whoever loads one
   would otherwise load both. A file on the way that can't be read or found counts as an
   import.

Everything else is reported as without the list: a file that isn't named, an old file that
somebody changed, a copy in a file that doesn't lie below the old one. A list that is missing
or has any other form leaves out nothing.

- A new file may stand in the list before it exists. So the list can land first, in a pull
  request of its own, and the signed files follow without touching it.
- An entry counts only while the old file has such a digest. Who repairs the old file writes
  the new digest into the entry in the same pull request, and compares the file with its
  paragraphs again. If you can, repair it before the first new file lands.
- The list changes no waiver. These two checks give an old file with a waiver the same findings
  as before; another check can still add one.

Neither of the two checks knows which file is older, and a pull request's own list counts at
once. Who reviews the list compares both.

## A repair that a signed run brings

A signed run can't change the list. So the entry names the digest of the repaired file before
the run, in a pull request of its own:

```yaml
    sha256: <the digest of this file>
    next_sha256: <the digest of this file after the repair>
```

The entry then counts for these two digests and for no other one. `next_sha256` says only for
which bytes of the old file the two checks leave out a pair, never that the file may be
signed: everything that the run checks stays as it is. Who writes it compares the repaired
file with its paragraphs.

Once main has the repaired file, a small change puts `next_sha256` in the place of `sha256`.
Until then both count, so the repair can be undone. An entry has at most one `next_sha256`,
and never the same digest twice.

## What no check sees

The reader of a new paragraph has to look for three things:

- A new paragraph can say something else than the old file, and a program or a third file can
  load both. Compare the two rule by rule, write each difference and who is right into the
  entry's issue, and name every program and file that loads both.
- A new paragraph can ask again what its neighbor already works out: `1/a` has a question
  for a result of `1/b` instead of importing it.
- A new paragraph can repeat, under other names and with other questions, a rule of an older
  file below it instead of importing it: `1/b` says again what `1/b/2` says.

The first check looks only from a file to the files below it, for the same question or, in a
statute, the same number. The second one looks only for rules with the same name, formula and
days.
