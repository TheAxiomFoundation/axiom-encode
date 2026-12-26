"""List possible OCR errors, without changing proof validation.

Run: uv run --with pyspellchecker==0.8.3 python scripts/scan_damage.py FOLDER

Each JSON line identifies a module relative to FOLDER, its excerpt and a
suspect word. Compare the stored source with the publisher's file before
repairing the source. Proofs must still quote what the corpus holds.
"""

import argparse
import json
import re
import sys
from collections.abc import Container, Iterator
from pathlib import Path

import yaml

from axiom_encode.harness.proof_validator import (
    proof_source_evidence_texts,
    rule_proof_atoms,
)

# Keep identifiers and hyphenated codes intact, including non-ASCII letters.
TOKEN = re.compile(r"\w+(?:[-/]\w+)*")
CONFUSIONS = {"l": "t", "rn": "m", "0": "o"}
DEFINITION = re.compile(r'["“](\w+)["”]\s+(?:means|includes)\b', re.I)


def suspect_words(excerpt: str, english: Container[str]) -> Iterator[str]:
    """Check lowercase words in English context. Skip short labels like 0 and ll."""
    defined = set(DEFINITION.findall(excerpt))
    candidates = []
    known = unknown = 0
    for word in TOKEN.findall(excerpt):
        if word.lower() in english:
            known += 1
        elif re.fullmatch("[a-z0]{3,45}", word) and any(
            word[: match.start()] + CONFUSIONS[match[0]] + word[match.end() :]
            in english
            for match in re.finditer("rn|l|0", word)
        ):
            candidates.append(word)
        elif word.isalpha():
            unknown += 1
    if known >= unknown:
        yield from (word for word in dict.fromkeys(candidates) if word not in defined)


def scan(folder: Path, english: Container[str]) -> Iterator[tuple[str, str, str]]:
    for path in sorted(folder.rglob("*")):
        if path.suffix not in {".yaml", ".yml"} or not path.is_file():
            continue
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
            continue
        for rule in payload["rules"]:
            for atom in rule_proof_atoms(rule):
                for _, text in proof_source_evidence_texts(atom.get("source")):
                    for word in suspect_words(text, english):
                        yield path.relative_to(folder).as_posix(), text, word


def main() -> None:
    from spellchecker import SpellChecker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("expected a directory")
    for module, excerpt, word in scan(args.folder, SpellChecker()):
        print(json.dumps({"module": module, "excerpt": excerpt, "word": word}))


if __name__ == "__main__":
    main()
