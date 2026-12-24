"""Print the digest and the printed dates that a reviewed date reading records."""

import argparse
import json
from pathlib import Path

from axiom_encode.harness.reviewed_alternative_lists import (
    scanned_source_text,
    text_sha256,
)
from axiom_encode.harness.start_date_evidence import printed_date_spans

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    text = scanned_source_text(parser.parse_args().source.read_bytes().decode("utf8"))
    print("source_text_sha256", text_sha256(text))
    for start, end in printed_date_spans(text):
        print(json.dumps({"physical_start": start, "text": text[start:end]}))
