# Written-down entities of results

`existing-target-oracle-contract` says which entity each mapped result of a
replacement must have. It takes that from the names of a relation, and the names
don't say which side counts (#1763). So for some old files it asks for the wrong
entity: the child tax credit of a tax unit was asked for as a result about a
person (#3264).

`src/axiom_encode/harness/data/reviewed_result_entities.jsonl` holds the results
for which a reader has settled this. **Nothing is inferred.** With a line that
fits, the check keeps the entity that the old file declares. Without one, it does
what it did before.

## A line

| Field | Holds |
|---|---|
| `rulespec_path`, `rulespec_sha256` | the old file and the digest of its bytes |
| `rule` | the result |
| `entity` | the entity that this file declares for it |
| `citation_path`, `words` | where the law says it, and its words, letter for letter (a line break stands as a space) |
| `reason` | what follows from the words, in one sentence |

## Rules

1. A line may only say what the old file itself declares. If the law gives the
   result another entity, there is no line.
2. A line holds for one exact file. A new version has another digest and needs
   lines of its own, which take the place of the old ones.
3. A line is written only for a result for which the check asks for something
   else. The test refuses a line that changes nothing.
4. The old file goes into `tests/fixtures/reviewed_result_entities/`, byte for
   byte, and the test compares every line with it. A file without a copy stands in
   `WITHOUT_COPY` in the test, with the names of its results; the reader compares
   its path, digest and entities, and rule 3, with rulespec-us.
5. Somebody who didn't write the line compares its words with the law.

## Where a line reaches

The prompt of a replacement and the automatic repair of a draft read the same
contract. With a line, the prompt names the entity of the line, and the repair sets
it, also in a draft that says something else.

When a file is replaced, its lines no longer apply. The next replacement is asked
for the other entity again until somebody writes new lines.
