"""Locate a literal phrase in the stripped UTF-8 source."""

import argparse
from pathlib import Path

from axiom_encode.harness.reviewed_alternative_lists import (
    scanned_source_text,
    text_sha256,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("phrase")
    args = parser.parse_args()
    text = scanned_source_text(args.source.read_bytes().decode("utf8"))
    if not args.phrase or args.phrase not in text:
        parser.error("provide a nonempty phrase found in the source")
    print("source_text_sha256", text_sha256(text))
    start = text.find(args.phrase)
    while start >= 0:
        print("physical_start", start)
        start = text.find(args.phrase, start + 1)
