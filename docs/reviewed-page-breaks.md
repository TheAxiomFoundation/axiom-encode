# Reviewed page breaks

Some manuals are stored as one row for each PDF page. A page can end inside a
sentence or a list, and the rest stands on the next page. No code decides whether
a break cuts something. Somebody reads both pages, and the break gets an entry in
`src/axiom_encode/harness/data/reviewed_page_breaks.jsonl`.

## What an entry does

The encoder of `page` gets `neighbour` as labelled context, whole and as stored,
and so does every review of that page. This holds only while the resolver gives
each of the two pages on its own with the stored text that was read. After a
change of either text the entry does nothing until it is read again. A page
without an entry is encoded as if the list did not exist.

The neighbour helps to read the page. It proves no number: in the encoder's own
gate, a proof that rests on the neighbour counts as a stated proof that failed. A
quote under the path of a whole document rests on the neighbour when the neighbour
prints those words. The checks of a stored module don't read the list.

## Make an entry

One JSON object on one line, with these fields and no other:

- `page` and `page_sha256`: the path of the page that gets the neighbour, and the
  SHA-256 of its stored text (UTF-8, nothing stripped);
- `neighbour` and `neighbour_sha256`: the same for the page directly before or
  after it in the same document;
- `side`: `before` or `after`, where the neighbour stands;
- `words_before` and `words_after`: the last words of the first page and the first
  words of the second, without a running header or a page number;
- `reason`: one sentence on what the break cuts;
- `author`, `reviewer` and `reviewed_at` (a date).

A page has at most one entry for each side. When both pages of a break need each
other, that is two entries.

## Review an entry

The reviewer didn't write the entry. They open both stored pages in full and
answer three questions:

1. Do both digests belong to the pages that they read?
2. Does one sentence or one list run over this break, at these words?
3. Does the page need the other part to be encoded right? A break between two
   whole sentences or before a new heading needs no entry.

**A name in `reviewer` means that this person or agent opened both stored pages
and answered yes three times.** No code can check that. The loader refuses an
entry without a reviewer, and one whose author and reviewer have the same name.
That is a check of the form only: two names don't prove two readers.

## Not covered

- Pages without an entry, also when they are cut. Nothing reports them.
- A sentence that runs over more than one break. Each page gets the pages directly
  beside it.
- Units that are no page of a manual (`<document>/page-<n>`).
