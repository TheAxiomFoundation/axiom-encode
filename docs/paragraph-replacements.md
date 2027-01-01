# Replacing an old file one paragraph at a time

A section of law can stand on main in one old file, such as
`us/regulations/7-cfr/900/1.yaml`, while new files for its paragraphs are signed one after
the other, such as `us/regulations/7-cfr/900/1/a.yaml`. Until the old file goes, both say the
same things. Two checks would then refuse the old file:

- "Child fragment re-encoded" and "Child fragment numeric output re-encoded": a file below it
  asks the same question or has the same number.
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

1. The old file has exactly the digest that stands in the list.
2. The new file stands under the old one by its exact path, and lies below it.
3. Neither of the two imports the other. Whoever loads one would otherwise load both.

Everything else is reported as without the list: a file that isn't named, an old file that
somebody changed, a copy in a file that doesn't lie below the old one. A list that is missing
or has any other form leaves out nothing.

- A new file may stand in the list before it exists. So the list can land first, in a pull
  request of its own, and the signed files follow without touching it.
- An entry ends by itself when the old file goes or changes. It then belongs out of the list.
- The list changes no waiver. An old file that has one fails with the same findings as before
  the new file came.

## What no check sees

The reader of a new paragraph has to look for two things:

- A new paragraph can ask again what its neighbor already works out: `1/a` has a question
  for a result of `1/b` instead of importing it.
- A new paragraph can repeat a rule of an older file below it instead of importing it: `1/b`
  says again what `1/b/2` says.

The first check looks only from a file to the files below it, for the same question or the same
number. The second one looks only for rules with the same name, formula and days.
