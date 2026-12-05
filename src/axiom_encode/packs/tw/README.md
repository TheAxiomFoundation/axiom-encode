# Pack `tw`: Taiwanese law articles

Type: jurisdiction. Targets: every corpus citation path whose first segment
is exactly `tw`.

## What the pack adds

| File | Content |
|---|---|
| `pack.yaml` | Identity, the prefix `tw`, the reader declaration. |
| `reader.py` | The article reader: structure, `source:` citations, branch citations. |
| `prompt.md` | How to cover a definition paragraph and a delegation paragraph. |

## Drafting conventions that the reader knows

A Taiwanese article (條) is the source unit. Its paragraphs (項) have no
printed label; a citation numbers them by position. A 項 can list
subparagraphs (款, printed `一、`), and a 款 can list items (目, printed
`（一）`). An article with one 項 cites its 款 without the 項.

## Reader contract

The reader reads only an article path, `tw/<class>/<instrument>/<article>`
(`reads_path`). For another `tw` path (an appendix, an instrument root) the
core reads the text as it does for a target with no pack.

`read_structure` returns one of three states:

| State | When |
|---|---|
| `branches` | The text has the ingested block shape and the article has 項, 款 or 目 branches. |
| `no-branches` | The text has the ingested block shape and the article is one 項 with no 款. |
| `unsupported` | The text departs from the block shape. The reason names the broken rule. The unit is refused with `complete-source-unit:structure/reader-unsupported`. |

The block shape is the boundary contract at the top of `reader.py`. The
reader does not guess: a wrong paragraph number is worse than a refusal,
because a citation or a deferral would bind to the wrong text.

`read_source_citations` reads the Chinese citation form (`第10條之1第3項`) in
a rule's `source:` string. The whole string must parse, or nothing is read.
A deferral `reason` cites a branch in the path form only.

## Known limits

- The block contract is syntactic. It trusts that ingestion keeps one 項 in
  one block. An authoritative paragraph count in the corpus row is the
  durable fix; that is a corpus change.
- Range citations (`第1項至第3項`) and relative citations (`前項`) are not read.
- A text that the reader cannot read is refused. To encode such an article,
  extend the reader (with tests) or correct the ingested text.
- The paragraph checklist of the first prompt is still built by the core
  (`_format_taiwan_paragraph_checklist`), from this reader's output.

## Tests

`tests/test_tw_*.py` (the reader, the citation grammar, the review rounds)
and `tests/test_tw_pack.py` (selection, the three states, fail closed).
