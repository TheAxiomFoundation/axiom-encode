"""Locate a literal phrase or list whole clauses in the stripped UTF-8 source."""

import argparse
import json
from pathlib import Path

from axiom_encode.harness.reviewed_alternative_lists import (
    scanned_source_text,
    text_sha256,
)


def clauses(text, citation_path):
    from axiom_encode.harness import source_completeness as sc

    with sc._unit_reading_scopes(citation_path, text):
        branches = sc.recognize_source_structure(
            text, corpus_citation_path=citation_path
        )
        for start, end, _ in sc._source_clause_spans(
            text, branches=branches, corpus_citation_path=citation_path
        ):
            yield {"physical_start": start, "text": text[start:end]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("phrase", nargs="?")
    parser.add_argument("--clauses", action="store_true")
    parser.add_argument("--citation-path", default="")
    args = parser.parse_args()
    text = scanned_source_text(args.source.read_bytes().decode("utf8"))
    digest = text_sha256(text)
    if args.clauses:
        if args.phrase is not None:
            parser.error("omit the phrase with --clauses")
        for clause in clauses(text, args.citation_path):
            print(
                json.dumps(
                    dict(source_text_sha256=digest, **clause),
                    ensure_ascii=False,
                )
            )
    else:
        if not args.phrase or args.phrase not in text:
            parser.error("provide a nonempty phrase found in the source")
        print("source_text_sha256", digest)
        start = text.find(args.phrase)
        while start >= 0:
            print("physical_start", start)
            start = text.find(args.phrase, start + 1)
