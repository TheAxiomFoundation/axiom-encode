"""Engine check of the faults that a blind content read found. Measurement only.

Each settled fault gives one claim per reader who found it: an output, and the
persons or values in question. Then three parties work, and none sees what the
one before it must not tell:

* A blind **author** gets the text and the claim, never the module, the error or
  the result that the reader names. It writes the facts of one test case, the
  value that the text gives, and the words that give it.
* A blind **mapper** gets the module and the facts, never the expected value. It
  writes the input values.
* The **engine** runs the module on these inputs. A program compares.

``engine confirms`` says that the module gives another value than the text case.
``engine refutes`` says that it gives the same value: this case shows no fault.
``not testable`` comes with its reason.

Two groups have a known answer. The planted faults must confirm, and the same
cases must refute on the module before the edit: this shows that author and
mapper enter a case correctly. Claims on modules that two readers called right
show how often the check gives a false alarm. Their numbers stand in the key
before the first model call.

No test case of this check goes into the companion file of a module.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal, InvalidOperation
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

from axiom_encode.harness.encodebench_content_packets import (
    PACKET_CHARACTERS,
    ContentReadError,
    check_folder,
    sha256,
    write_json,
)
from axiom_encode.harness.encodebench_content_read import (
    FAULT,
    MAX_PARALLEL,
    READER_COMMAND,
    READER_SETTINGS,
    RIGHT,
    check_launch,
    read_state,
    run_reader,
)
from axiom_encode.rulespec_citation_paths import citation_rulespec_path
from axiom_encode.yaml_serialization import safe_dump_yaml

KEY_SCHEMA = "axiom-encode/encodebench-engine-check/v1"
PLANTED = "planted"
RIGHT_MODULES = "right modules"
AUTHOR, MAPPER = "author", "mapper"
CONFIRMS, REFUTES = "engine confirms", "engine refutes"
NOT_TESTABLE = "not testable"
SPLIT = "cases differ"
PACKET_CLAIMS = 8
_SYSTEM = {
    AUTHOR: "You write test cases from the text of a rule. "
    "Follow the brief in the message.",
    MAPPER: "You enter facts in the inputs of a rule module. "
    "Follow the brief in the message.",
}
_ANSWER_KEYS = {
    AUTHOR: {"case", "decided", "facts", "month", "expected", "quote", "why"},
    MAPPER: {"case", "period", "input", "facts_without_input", "assumed", "note"},
}
_CLAIM_KEYS = {
    "id",
    "group",
    "fault",
    "reader",
    "citation",
    "module",
    "module_sha256",
    "policy_commit",
    "case_file",
    "output",
    "persons",
}
#: Fields that a person can add to a claim: the place of the module when it does
#: not follow from the citation, and modules that it imports and that have not
#: landed (target to file). ``parent`` is the module before a planted edit.
_MORE_CLAIM_KEYS = {"parent", "target", "beside"}
_CLAIM_PART = "--- PERSONS OR VALUES IN QUESTION\n"
_MODULE_PART = re.compile(
    r"^--- MODULE\n(.*?)^(--- UNITS NEAR IT \(not part of the unit\)\n)",
    re.DOTALL | re.MULTILINE,
)
_KINDS = {"judgment": "true or false", "boolean": "true or false", "text": "a text"}


def brief(party: str) -> str:
    return (
        resources.files("axiom_encode")
        .joinpath(f"data/encodebench_engine_check_{party}_brief.md")
        .read_text(encoding="utf-8")
    )


def launch(party: str) -> tuple[str, ...]:
    """The isolated launch of the content read, with the words for this party."""
    return (*READER_COMMAND[:-1], _SYSTEM[party])


def protocol_sha256(party: str) -> str:
    about = {
        "brief_sha256": sha256(brief(party)),
        "command": list(launch(party)),
        "settings": READER_SETTINGS,
    }
    return sha256(json.dumps(about, sort_keys=True))


# -- claims ----------------------------------------------------------------------


def _claim(
    folder: Path, name: str, case: Any, reader: str, output: str, persons: str
) -> dict[str, Any]:
    entry = case.entry
    module = folder / entry["module"]  # an absolute path stays as it is
    return {
        "id": f"{name}-{case.case_id}-{reader}",
        "group": entry.get("group") or f"{name} {entry['stream']}",
        "fault": f"{name}-{case.case_id}",
        "reader": reader,
        "citation": entry["citation"],
        "module": str(module.resolve()),
        "module_sha256": entry["module_sha256"],
        "policy_commit": entry.get("policy_commit"),
        "case_file": str(folder / "cases" / f"{case.case_id}.txt"),
        "output": output,
        "persons": persons,
    }


def claims_on_right_modules(
    folder: Path, name: str, count: int, seed: int
) -> list[dict[str, Any]]:
    """One claim per drawn module that two readers called right, not closely.

    The persons are the inputs of one stored test of the module, as a reader would
    write them. A ``confirms`` here is a false alarm, or a fault that both missed.
    """
    folder = Path(folder).resolve()
    draw = random.Random(seed)
    right = [
        case
        for _, case in sorted(read_state(folder).cases.items())
        if case.entry["stream"] == "production"
        and case.result == RIGHT
        and set(case.votes) == {"A", "B"}
        and not case.close
    ]
    draw.shuffle(right)
    claims: list[dict[str, Any]] = []
    for case in right:
        module = folder / case.entry["module"]
        text = module.read_text(encoding="utf-8")
        # An output without an entity is a constant: no inputs lead to it.
        choices = [
            (test, output)
            for test in _stored_tests(module)
            if _flat(test["input"])
            for output in sorted(o.rpartition("#")[2] for o in test["output"])
            if (_rule(text, output) or {}).get("entity")
        ]
        if not choices or len(claims) == count:
            continue
        test, output = draw.choice(choices)
        claim = _claim(folder, name, case, "T", output, _persons_of(test))
        claims.append({**claim, "group": RIGHT_MODULES})
    if len(claims) != count:
        raise ContentReadError(f"only {len(claims)} right modules with a test")
    return claims


def _persons_of(test: Mapping[str, Any]) -> str:
    """The inputs of a stored test in the words of a claim."""
    persons = ", ".join(
        f"{key.rpartition('.')[2]}={json.dumps(value, default=str)}"
        for key, value in test["input"].items()
    )
    return f"{persons}; period {json.dumps(test['period'], default=str)}"


def _flat(values: Mapping[str, Any]) -> bool:
    return all(isinstance(v, (bool, int, float, str)) for v in values.values())


def claims_from_read(
    folder: Path, name: str, parents: Path | None = None
) -> list[dict[str, Any]]:
    """Two claims per settled fault of a read, and two per planted fault it found.

    ``parents`` holds the modules before the planted edit, as ``<control id>.yaml``.
    """
    folder = Path(folder).resolve()
    claims = []
    for case in read_state(folder).cases.values():
        entry = case.entry
        planted = entry.get("type") == "miss_estimate"
        if not (planted or (entry["stream"] != "control" and case.result == FAULT)):
            continue
        for reader in case.fault_by:
            vote = case.votes[reader]
            claim = _claim(folder, name, case, reader, vote["output"], vote["inputs"])
            told = _numbers(vote["by_text"]) | _numbers(vote["by_module"])
            shared = sorted(told & _numbers(vote["inputs"]))
            if shared:
                # A given fact, or a result that the reader put among the inputs.
                print(f"look at {claim['id']}: {shared} also stand in a result")
            if planted:
                claim["group"] = PLANTED
                if parents:
                    parent = Path(parents).resolve() / f"{entry['id']}.yaml"
                    claim["parent"] = str(parent)
            claims.append(claim)
    return claims


def _numbers(text: str) -> set[str]:
    """The amounts in a text, without the small ones that stand everywhere."""
    found = re.findall(r"\d[\d,]*(?:\.\d+)?", text or "")
    return {n for n in (x.replace(",", "") for x in found) if len(n) > 2}


def load_claims(path: Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    claims = [json.loads(line) for line in lines if line.strip()]
    for claim in claims:
        if set(claim) - _MORE_CLAIM_KEYS != _CLAIM_KEYS:
            raise ContentReadError(f"a claim has the keys {sorted(_CLAIM_KEYS)}")
        if sha256(Path(claim["module"]).read_bytes()) != claim["module_sha256"]:
            raise ContentReadError(f"{claim['id']}: the module has another digest")
        if claim["group"] == PLANTED and not claim.get("parent"):
            raise ContentReadError(f"{claim['id']}: a planted fault names its parent")
        module = Path(claim["module"]).read_text(encoding="utf-8").rstrip()
        shown = split_case(Path(claim["case_file"]).read_text(encoding="utf-8"))[1]
        if not f"{shown.rstrip()}\n".startswith(f"{module}\n"):
            raise ContentReadError(f"{claim['id']}: the case shows another module")
    if not claims or len({c["id"] for c in claims}) != len(claims):
        raise ContentReadError("no claims, or an id is there twice")
    return claims


def _files(claim: Mapping[str, Any]) -> dict[str, str]:
    """The digest of every file of a claim."""
    names = [claim["module"], claim["case_file"], *claim.get("beside", {}).values()]
    names += [claim["parent"]] if claim.get("parent") else []
    return {name: sha256(Path(name).read_bytes()) for name in names}


def target_of(claim: Mapping[str, Any]) -> str:
    """The place of the module in the policy tree."""
    return claim.get("target") or citation_rulespec_path(claim["citation"]).as_posix()


def _rule(module: str, output: str) -> Mapping[str, Any] | None:
    content = yaml.safe_load(module)
    for rule in content.get("rules") or []:
        if isinstance(rule, Mapping) and rule.get("name") == output:
            return rule
    return None


def _period_of(claim: Mapping[str, Any]) -> str | None:
    rule = _rule(Path(claim["module"]).read_text(encoding="utf-8"), claim["output"])
    return (rule or {}).get("period")


def split_case(text: str) -> tuple[str, str]:
    """The text of a case without its module, and the module with its imports."""
    found = _MODULE_PART.search(text)
    if found is None:
        raise ContentReadError("the case file has no module part")
    return text[: found.start()] + found[2] + text[found.end() :], found[1]


def author_case(claim: Mapping[str, Any]) -> str:
    text, _module = split_case(Path(claim["case_file"]).read_text(encoding="utf-8"))
    rule = _rule(Path(claim["module"]).read_text(encoding="utf-8"), claim["output"])
    form = _KINDS.get(str((rule or {}).get("dtype", "")).lower(), "a number")
    if "format: rulespec" in text:
        raise ContentReadError(f"{claim['id']}: the text of the case shows a module")
    return (
        f"{text.rstrip()}\n{_CLAIM_PART}{claim['persons']}\n"
        f"--- QUESTION\nWhat does the text give for "
        f"`{claim['output']}` ({(rule or {}).get('entity', 'no entity')})? "
        f"Answer with {form}.\n"
    )


def _stored_tests(module: Path) -> list[Mapping[str, Any]]:
    """The stored tests with one case; one over a table has another form."""
    path = module.with_name(f"{module.stem}.test.yaml")
    if not path.is_file():
        return []
    tests = yaml.safe_load(path.read_text(encoding="utf-8"))
    tests = tests.get("cases") if isinstance(tests, Mapping) else tests
    return [t for t in tests if t.get("input") and not t.get("tables")]


def _example(claim: Mapping[str, Any]) -> str:
    """One stored test of the module, without its expected values: only the form."""
    tests = [
        test
        for test in _stored_tests(Path(claim.get("parent") or claim["module"]))
        # Not the test that a claim on a right module was made from.
        if (not _flat(test["input"]) or _persons_of(test) != claim["persons"])
        and _period_fits(test["period"], None, _period_of(claim))
    ]
    if not tests:
        return "(no example)"
    key = f"#{claim['output']}"
    fitting = [t for t in tests if any(str(o).endswith(key) for o in t["output"])]
    test = {k: (fitting or tests)[0].get(k) for k in ("period", "input")}
    return safe_dump_yaml(test, sort_keys=False).rstrip()


def mapper_case(claim: Mapping[str, Any], answer: Mapping[str, Any]) -> str:
    _text, module = split_case(Path(claim["case_file"]).read_text(encoding="utf-8"))
    identity = target_of(claim).removesuffix(".yaml").replace("/", ":", 1)
    facts = "\n".join(f"- {fact}" for fact in answer["facts"])
    return (
        f"module id: {identity}\n--- MODULE\n{module.rstrip()}\n"
        f"--- EXAMPLE OF THE FORM OF A TEST\n{_example(claim)}\n"
        f"--- OUTPUT\n{claim['output']}\n--- MONTH\n{answer['month']}\n"
        f"--- FACTS\n{facts}\n"
    )


# -- packets ---------------------------------------------------------------------


def _packets(claims: Sequence[Mapping[str, Any]], sizes: Sequence[int], room: int):
    """Claims in packets, never two of one unit together."""
    packets: list[list[int]] = []
    for number, claim in enumerate(claims):
        for packet in packets:
            if (
                len(packet) < PACKET_CLAIMS
                and sum(sizes[i] for i in packet) + sizes[number] <= room
                and all(claims[i]["citation"] != claim["citation"] for i in packet)
            ):
                packet.append(number)
                break
        else:
            packets.append([number])
    return packets


def in_packet_order(claims: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """By digest, so that the claims with a known answer stand among the others."""
    return sorted(claims, key=lambda c: sha256(c["id"]))


def _write_prompts(
    folder: Path, party: str, cases: Mapping[str, str], packets: Sequence[Sequence[str]]
) -> list[dict[str, Any]]:
    made = []
    for number, ids in enumerate(packets, 1):
        body = "\n".join(f"######## Case {n}. {cases[i]}" for n, i in enumerate(ids, 1))
        prompt = f"{brief(party)}\n# Packet: {len(ids)} cases\n\n{body}"
        name = f"{party}-{number:02}"
        (folder / name).mkdir()
        (folder / name / "prompt.txt").write_text(prompt, encoding="utf-8")
        made.append(
            {"folder": name, "cases": list(ids), "prompt_sha256": sha256(prompt)}
        )
    return made


def build(
    folder: Path,
    claims: Sequence[Mapping[str, Any]],
    *,
    expected_planted: int,
    limit_planted: int,
    expected_alarms: int = 0,
) -> dict[str, Any]:
    """The packets of the authors, and the key with what is stated before the run."""
    folder = check_folder(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ContentReadError(f"{folder} is not empty")
    planted = sum(c["group"] == PLANTED for c in claims)
    if not 0 < limit_planted <= expected_planted <= planted:
        raise ContentReadError(f"limit <= expected <= {planted} planted claims")
    claims = in_packet_order(claims)
    cases = [author_case(c) for c in claims]
    room = PACKET_CHARACTERS - len(brief(AUTHOR))
    packets = _packets(claims, [len(c) for c in cases], room)
    folder.mkdir(parents=True, exist_ok=True)
    ids = [c["id"] for c in claims]
    key = {
        "schema": KEY_SCHEMA,
        "cases": {c["id"]: dict(c) for c in claims},
        "planted": {
            "cases": planted,
            "expected": expected_planted,
            "limit": limit_planted,
        },
        "right_modules": {
            "cases": sum(c["group"] == RIGHT_MODULES for c in claims),
            "expected_alarms": expected_alarms,
        },
        "files": {k: v for c in claims for k, v in _files(c).items()},
        AUTHOR: _write_prompts(
            folder,
            AUTHOR,
            dict(zip(ids, cases)),
            [[ids[i] for i in p] for p in packets],
        ),
    }
    write_json(folder / "key.json", key)
    return key


def load_key(folder: Path) -> dict[str, Any]:
    key = json.loads((Path(folder) / "key.json").read_text(encoding="utf-8"))
    if key.get("schema") != KEY_SCHEMA:
        raise ContentReadError(f"{folder}: not an engine check")
    return key


# -- answers ---------------------------------------------------------------------


def _plain(text: str) -> str:
    text = text.translate(
        str.maketrans("\u2018\u2019\u201c\u201d\u2013\u2014", "''\"\"--")
    )
    return " ".join(text.split()).casefold()


def quote_in(quote: str, source: str) -> bool:
    """Each part of the quote stands in the text of the case, three words at least."""
    parts = [p for p in re.split(r"\s*(?:\.\.\.|\u2026)\s*", quote) if p.strip()]
    text = _plain(source)
    return (
        len(" ".join(parts).split()) >= 3
        and bool(parts)
        and all(_plain(p) in text for p in parts)
    )


def _period_fits(period: Any, month: str | None, kind: str | None) -> bool:
    """The period of a monthly output is in the month; any other one holds it.

    Without a month: can the period be right for any month?
    """
    if isinstance(period, str):
        return month in (None, period)
    try:
        first, last = (date.fromisoformat(str(period[k])) for k in ("start", "end"))
    except (KeyError, TypeError, ValueError):
        return False
    month = month or f"{last:%Y-%m}"
    if kind == "Month":
        return first <= last and f"{first:%Y-%m}" == month == f"{last:%Y-%m}"
    # A longer period than a year could reach another version of the rule.
    return (
        first <= last
        and (last - first).days < 366
        and f"{first:%Y-%m}" <= month <= f"{last:%Y-%m}"
    )


def _check_author(answer: dict[str, Any], source: str) -> None:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", str(answer["month"])):
        raise ContentReadError(f"month is {answer['month']!r}")
    facts = answer["facts"]
    if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
        raise ContentReadError("facts is a list of sentences")
    if answer["decided"] is True:
        value = answer["expected"]
        if not isinstance(value, (bool, int, float, str)) or not facts:
            raise ContentReadError("a decided case has facts and one expected value")
        if not quote_in(str(answer["quote"] or ""), source):
            raise ContentReadError(f"the quote is not in the text: {answer['quote']!r}")
    elif answer["decided"] is not False or answer["expected"] is not None:
        raise ContentReadError("decided is true, or false without an expected value")


def _check_mapper(answer: dict[str, Any], about: tuple[str, str | None]) -> None:
    month, kind = about
    if (answer["input"] is None) != (answer["period"] is None):
        raise ContentReadError("period and input go together")
    if answer["input"] is None and not answer["note"]:
        raise ContentReadError("a case without inputs says why")
    if not isinstance(answer["input"] or {}, dict):
        raise ContentReadError("input is an object")
    if answer["input"] is not None and not _period_fits(answer["period"], month, kind):
        raise ContentReadError(f"{answer['period']!r} does not fit {month}")
    for name in ("facts_without_input", "assumed"):
        if not isinstance(answer[name], list):
            raise ContentReadError(f"{name} is a list")
    for entry in answer["assumed"]:
        if not isinstance(entry, dict) or set(entry) != {"key", "why"}:
            raise ContentReadError("an assumed entry has a key and a reason")


def parse_answers(party: str, text: str, against: Sequence[Any]) -> list[dict]:
    """One JSON line per case, in order; a line that does not fit stops the packet.

    ``against`` has one text per case: for an author the text of the unit and the
    units near it, for a mapper the month of the author and the period of the output.
    """
    check: Callable[[dict, Any], None]
    check = _check_author if party == AUTHOR else _check_mapper
    answers = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("```"):
            continue
        try:
            answer = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContentReadError(f"not a JSON line: {line[:80]!r}") from exc
        if not isinstance(answer, dict) or set(answer) != _ANSWER_KEYS[party]:
            raise ContentReadError(f"the keys are {sorted(_ANSWER_KEYS[party])}")
        if answer["case"] != len(answers) + 1:
            raise ContentReadError(f"line {len(answers) + 1} is another case")
        if len(answers) == len(against):
            raise ContentReadError(f"more than {len(against)} answers")
        check(answer, against[len(answers)])
        answers.append(answer)
    if len(answers) != len(against):
        raise ContentReadError(f"{len(answers)} answers for {len(against)} cases")
    return answers


def run_party(
    folder: Path,
    party: str,
    *,
    model: str,
    parallel: int = MAX_PARALLEL,
    command: Sequence[str] | None = None,
    timeout: float = 3_600,
) -> dict[str, int]:
    """One fresh author or mapper per packet without an answer. Model calls."""
    folder = Path(folder)
    key = load_key(folder)
    check_launch(model, parallel)
    _same_files(key)
    if party == AUTHOR:
        against = {
            i: author_case(c).rpartition(_CLAIM_PART)[0]
            for i, c in key["cases"].items()
        }
    else:
        answers = read_answers(folder, key, AUTHOR)
        against = {
            i: (a["month"], _period_of(key["cases"][i])) for i, a in answers.items()
        }
    if party == MAPPER and MAPPER not in key:
        ready = [i for i in key["cases"] if answers[i]["decided"]]
        cases = {i: mapper_case(key["cases"][i], answers[i]) for i in ready}
        packets = [[i for i in p["cases"] if i in cases] for p in key[AUTHOR]]
        key[MAPPER] = _write_prompts(folder, MAPPER, cases, [p for p in packets if p])
        write_json(folder / "key.json", key)

    def start(packet: Mapping[str, Any]) -> str:
        target = folder / packet["folder"]
        prompt = (target / "prompt.txt").read_text(encoding="utf-8")
        if sha256(prompt) != packet["prompt_sha256"]:
            raise ContentReadError(f"{packet['folder']}: the prompt was changed")
        return run_reader(
            target,
            lambda text: parse_answers(
                party, text, [against[i] for i in packet["cases"]]
            ),
            model=model,
            command=command or launch(party),
            timeout=timeout,
            protocol=protocol_sha256(party),
        )

    waiting = [
        p for p in key[party] if not (folder / p["folder"] / "reader.json").exists()
    ]
    counts: Counter[str] = Counter(answered=0, rejected=0)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        counts.update(pool.map(start, waiting))
    return dict(counts)


def _same_files(key: Mapping[str, Any]) -> None:
    for name, digest in key["files"].items():
        if sha256(Path(name).read_bytes()) != digest:
            raise ContentReadError(f"{name} changed since the packets were built")


def read_answers(folder: Path, key: Mapping[str, Any], party: str) -> dict[str, dict]:
    answers = {}
    for packet in key.get(party) or ():
        target = Path(folder) / packet["folder"]
        if sha256((target / "prompt.txt").read_bytes()) != packet["prompt_sha256"]:
            raise ContentReadError(f"{packet['folder']}: the prompt was changed")
        if not (target / "reader.json").is_file():
            raise ContentReadError(f"{packet['folder']} has no answer yet")
        about = json.loads((target / "reader.json").read_text(encoding="utf-8"))
        if about["protocol_sha256"] != protocol_sha256(party):
            raise ContentReadError(f"{packet['folder']}: answered under another brief")
        lines = (target / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
        answers.update(zip(packet["cases"], map(json.loads, lines), strict=True))
    return answers


# -- the engine ------------------------------------------------------------------


class PolicyTree:
    """A scratch checkout of the policy repository, one commit at a time."""

    def __init__(self, folder: Path, policy_repo: Path, commit: str) -> None:
        # The validator takes a checkout by the name of its repository only.
        self.root = Path(folder).resolve() / "policy-tree" / "rulespec-us"
        self.default = commit
        if not self.root.exists():
            self._git("clone", "-q", "-s", "-n", str(policy_repo), str(self.root))

    @staticmethod
    def _git(*words: str) -> None:
        done = subprocess.run(["git", *words], capture_output=True, text=True)
        if done.returncode:
            raise ContentReadError(f"git {words[0]}: {done.stderr.strip()[:300]}")

    def place(self, claim: Mapping[str, Any], module: Path) -> Path:
        """Put a module at its place in a clean tree.

        Only a module with imports needs the commit of its encode. ``beside``
        names modules that it imports and that are not in that commit.
        """
        text = module.read_text(encoding="utf-8")
        imports = (yaml.safe_load(text) or {}).get("imports")
        commit = claim["policy_commit"] if imports else self.default
        if not commit:
            raise ContentReadError(f"{claim['id']}: imports, but no policy commit")
        # Nothing of the claim before may stay: a module can import another one.
        self._git("-C", str(self.root), "clean", "-q", "-f", "-d", "-x")
        self._git("-C", str(self.root), "checkout", "-q", "-f", "--detach", commit)
        files = {**claim.get("beside", {}), target_of(claim): module}
        for target, source in files.items():
            path = self.root / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(Path(source).read_text(encoding="utf-8"), encoding="utf-8")
        return path


def engine_runner(engine: Path) -> Callable[..., tuple[Any, str | None]]:
    """Runs one case with the companion runner of the validator on one engine."""
    from axiom_encode.harness import validator_pipeline as pipelines

    engine = Path(engine).resolve(strict=True)

    def run(
        tree: Path, path: Path, output: str, period: Any, inputs: Mapping[str, Any]
    ) -> tuple[Any, str | None]:
        relative = path.relative_to(tree)
        pipeline = pipelines.ValidatorPipeline(
            tree / relative.parts[0],
            engine.parent,
            local_corpus_release=None,
            enable_oracles=False,
        )
        pipeline._axiom_rules_binary_path = engine
        pipeline._axiom_rules_binary_stat = pipeline._binary_stat_signature(engine)
        seen: list[Any] = []

        def keep(**about: Any) -> None:
            seen.append(about["actual_output"])

        pipeline._compare_rulespec_output = keep  # type: ignore[method-assign]
        compiled = tree.parent / "compiled.json"
        result, payload = pipeline._compile_rulespec_to_artifact(path, compiled)
        if payload is None and "`--rulespec-root`" in result.stderr:
            # The artifact engine takes the program alone and finds its root.
            words = [str(engine), "compile", "--program", str(path)]
            result = subprocess.run(
                [*words, "--output", str(compiled)], capture_output=True, text=True
            )
            if result.returncode == 0:
                payload = json.loads(compiled.read_text(encoding="utf-8"))
        if payload is None:
            return None, f"does not build: {(result.stderr or result.stdout)[:300]}"
        identity = relative.as_posix().removesuffix(".yaml").replace("/", ":", 1)
        case = {
            "name": "case",
            "period": period,
            "input": dict(inputs),
            "output": {f"{identity}#{output}": None},
        }
        with (
            pipelines._rulespec_resolution_cache_scope(),
            pipelines._authoritative_rulespec_dependency_scope(
                pipeline.rulespec_dependency_roots
            ),
        ):
            issues = pipeline._run_rulespec_test_cases(
                rules_file=path,
                compiled_path=compiled,
                compiled_payload=payload,
                cases=[case],
            )
        if issues or len(seen) != 1:
            return None, f"does not run: {'; '.join(map(str, issues))[:400]}"
        return plain_value(seen[0]), None

    return run


def plain_value(actual: Any) -> Any:
    """``true``, ``false``, a number as text, or a text."""
    if isinstance(actual, Mapping) and actual.get("kind") == "judgment":
        return {"holds": True, "not_holds": False}.get(
            actual["outcome"], "undetermined"
        )
    while isinstance(actual, Mapping) and "value" in actual:
        actual = actual["value"]
    return actual if isinstance(actual, (bool, str)) else str(actual)


def same_value(expected: Any, actual: Any) -> bool | None:
    """Do the two values agree? ``None``: they are not of one kind.

    Numbers agree when they are equal at the coarser of their two precisions, but
    never coarser than a cent, and four places for a value below one (a rate).
    """
    if isinstance(expected, bool) or isinstance(actual, bool):
        both = isinstance(expected, bool) and isinstance(actual, bool)
        return expected == actual if both else None
    wanted, given = _number(expected), _number(actual)
    if wanted is None:
        return _plain(str(expected)) == _plain(str(actual))
    if given is None:
        return None
    least = 4 if 0 < abs(wanted) < 1 else 2
    places = max(min(_places(wanted), _places(given)), least)
    return abs(given - wanted) <= Decimal(5).scaleb(-places - 1)


def _number(value: Any) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _places(value: Decimal) -> int:
    exponent = value.as_tuple().exponent
    return max(-exponent, 0) if isinstance(exponent, int) else 0


def _knows_text(module: str, value: str) -> bool:
    """A text value counts only when the module has it, or when it is a date."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return True
    known = re.findall(r"\"([^\"\n]*)\"|'([^'\n]*)'", module)
    return _plain(value) in {_plain(a or b) for a, b in known}


def judge(
    claim: Mapping[str, Any],
    author: Mapping[str, Any],
    mapped: Mapping[str, Any] | None,
    run: Callable[[Mapping[str, Any]], tuple[Any, str | None]],
) -> dict[str, Any]:
    """The outcome of one claim. ``run`` takes the inputs."""
    line: dict[str, Any] = {"outcome": NOT_TESTABLE, "expected": author["expected"]}
    if not author["decided"]:
        return {**line, "why": f"the text does not decide: {author['why']}"}
    if mapped is None or mapped["input"] is None:
        return {**line, "why": f"no computed output: {(mapped or {}).get('note')}"}
    actual, problem = run(mapped["input"])
    if problem:
        return {**line, "why": problem}
    line["actual"] = actual
    same = same_value(author["expected"], actual)
    if same is None:
        return {**line, "why": "the two values are not of one kind"}
    wanted = author["expected"]
    if not same and isinstance(wanted, str) and _number(wanted) is None:
        module = Path(claim.get("parent") or claim["module"]).read_text("utf-8")
        if not _knows_text(module, wanted):
            return {**line, "why": "the module has no text value of this name"}
    line["outcome"] = REFUTES if same else CONFIRMS
    line["facts_without_input"] = mapped["facts_without_input"]
    # Does the outcome rest on a value that no fact gives? Only a yes or no input
    # of the case itself has one other value to try.
    turned, not_tried = [], []
    for entry in mapped["assumed"]:
        value = mapped["input"].get(entry["key"])
        if not isinstance(value, bool):
            not_tried.append(entry["key"])
            continue
        other, problem = run({**mapped["input"], entry["key"]: not value})
        if not problem and same_value(author["expected"], other) is not same:
            turned.append(entry["key"])
    line["rests_on_assumed"] = turned
    line["assumed_not_tried"] = not_tried
    return line


def run_engine(
    folder: Path,
    policy_repo: Path,
    commit: str,
    engine: Path,
    artifact_engine: Path | None = None,
    *,
    runner: Callable[[Path], Callable[..., tuple[Any, str | None]]] = engine_runner,
) -> list[dict[str, Any]]:
    """Every claim on the engine, the planted ones also on the module before the edit."""
    folder = Path(folder)
    key = load_key(folder)
    _same_files(key)
    authors = read_answers(folder, key, AUTHOR)
    mappers = read_answers(folder, key, MAPPER)
    tree = PolicyTree(folder, policy_repo, commit)
    engines = {"validation": runner(engine)}
    if artifact_engine:
        engines["artifact"] = runner(artifact_engine)
    lines = []
    for number, claim in key["cases"].items():
        author, mapped = authors[number], mappers.get(number)

        def outcome(module: str, which: str) -> dict[str, Any]:
            path = tree.place(claim, Path(module))

            def run(inputs: Mapping[str, Any]) -> tuple[Any, str | None]:
                period = mapped["period"] if mapped else None
                return engines[which](tree.root, path, claim["output"], period, inputs)

            return judge(claim, author, mapped, run)

        line = {
            "claim": number,
            **{k: claim[k] for k in ("group", "fault", "citation", "output")},
            **outcome(claim["module"], "validation"),
        }
        if claim.get("parent"):
            line["before_the_edit"] = outcome(claim["parent"], "validation")["outcome"]
        if artifact_engine:
            second = outcome(claim["module"], "artifact")
            line["artifact_engine"] = {
                k: second[k] for k in ("outcome", "actual", "why") if k in second
            }
        lines.append(line)
    (folder / "engine-results.jsonl").write_text(
        "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines), "utf-8"
    )
    return lines


# -- the result ------------------------------------------------------------------


def fault_outcome(outcomes: Iterable[str]) -> str:
    """Of the cases of one fault. One case that does not run takes nothing away."""
    ran = set(outcomes) - {NOT_TESTABLE}
    if len(ran) == 2:
        return SPLIT
    return ran.pop() if ran else NOT_TESTABLE


def _marks(line: Mapping[str, Any]) -> list[str]:
    names = ("facts_without_input", "rests_on_assumed", "assumed_not_tried")
    return [name for name in names if line.get(name)]


def _engines_differ(line: Mapping[str, Any]) -> bool:
    second = line.get("artifact_engine")
    if not second:
        return False
    if second["outcome"] != line["outcome"]:
        return True
    both = "actual" in line and "actual" in second
    return both and same_value(line["actual"], second["actual"]) is not True


def summary(folder: Path) -> dict[str, Any]:
    """The groups with a known answer against their numbers, then the others."""
    folder = Path(folder)
    key = load_key(folder)
    text = (folder / "engine-results.jsonl").read_text(encoding="utf-8")
    lines = [json.loads(line) for line in text.splitlines()]
    planted = [line for line in lines if line["group"] == PLANTED]
    found = sum(line["outcome"] == CONFIRMS for line in planted)
    quiet = sum(line["before_the_edit"] == REFUTES for line in planted)
    limit = key["planted"]["limit"]
    groups: dict[str, Any] = {}
    for group in sorted({line["group"] for line in lines}):
        mine = [line for line in lines if line["group"] == group]
        faults: dict[str, list[str]] = {}
        for line in mine:
            faults.setdefault(line["fault"], []).append(line["outcome"])
        groups[group] = {
            "faults": Counter(fault_outcome(o) for o in faults.values()),
            "cases": Counter(line["outcome"] for line in mine),
            "confirmed_without_a_mark": sum(
                line["outcome"] == CONFIRMS and not _marks(line) for line in mine
            ),
            "marks": Counter(m for line in mine for m in _marks(line)),
            "not_testable": {
                line["claim"]: line["why"] for line in mine if "why" in line
            },
        }
    return {
        "planted": {
            **key["planted"],
            "confirmed": found,
            "refuted_before_the_edit": quiet,
        },
        "usable": found >= limit and quiet >= limit,
        "right_modules": {
            **key["right_modules"],
            "alarms": sum(
                line["group"] == RIGHT_MODULES and line["outcome"] == CONFIRMS
                for line in lines
            ),
        },
        "groups": groups,
        "engines_differ": [line["claim"] for line in lines if _engines_differ(line)],
    }
