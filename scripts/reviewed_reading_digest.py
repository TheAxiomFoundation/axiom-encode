"""Locate a literal phrase in the stripped UTF-8 source.

With ``--item`` also print the words around the items of the list below it.
"""

import argparse
from pathlib import Path

from axiom_encode.harness.decided_elsewhere import between
from axiom_encode.harness.reviewed_alternative_lists import (
    scanned_source_text,
    text_sha256,
)

# How much of the text behind the last item is printed; a longer one is marked as cut.
BEHIND = 400

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("phrase")
    parser.add_argument(
        "--item",
        action="append",
        default=[],
        help="the words of one item of the list below the phrase, in the page's order",
    )
    args = parser.parse_args()
    text = scanned_source_text(args.source.read_bytes().decode("utf8"))
    if not args.phrase or args.phrase not in text:
        parser.error("provide a nonempty phrase found in the source")
    print("source_text_sha256", text_sha256(text))
    start, below = text.find(args.phrase), None
    while start >= 0:
        print("physical_start", start)
        below = between(text, start + len(args.phrase), args.item) or below
        start = text.find(args.phrase, start + 1)
    if args.item and below is None:
        parser.error("each item has to stand once below the phrase, in this order")
    if args.item:
        *before, behind = (" ".join(words.split()) for words in below[1])
        for number, words in enumerate(before, 1):
            print(f"before item {number}:", words)
        more = len(behind) - BEHIND
        cut = f" [cut: {more} more characters]" if more > 0 else ""
        print("behind the last item:", behind[:BEHIND] + cut)
