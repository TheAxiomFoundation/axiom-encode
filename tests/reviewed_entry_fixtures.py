"""Entries of the reviewed list for tests of what a reviewer reads."""

import json

from axiom_encode.harness import reviewed_readings as rr


def entry(path, text, words, **changes):
    """An entry for some words of a text, with a question that names the path."""

    kind = changes.pop("reading", "names_a_class")
    own = rr.EXTRA[kind]
    return {
        "citation_path": path,
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": text.index(words),
        "text": words,
        "reading": kind,
        **({own: ["its own field"]} if own else {}),
        "reason": "The words are a class.",
        "not_examined": ["The payment."],
        "reviewer_must_verify": [f"Is it a class of {path}?"],
        **changes,
    }


def list_of(monkeypatch, *entries):
    monkeypatch.setattr(rr, "load", lambda: entries)


def places(text):
    """The entries that a prompt shows."""

    lines = text.split("<<<BEGIN REVIEWED ENTRIES ")[-1].split("\nEND REVIEWED ")[0]
    return [json.loads(line) for line in lines.split("\n")[1:]]
