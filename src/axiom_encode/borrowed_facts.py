"""Facts that a case of the encoder's draft takes from another case.

A file that builds on long files needs every fact behind them in each of its cases. In
its draft the model may name the imported result under ``given`` instead, beside
``input`` or in a person's row of a list::

    - name: only the work requirement keeps the person out
      period: 2026-10
      input:
        us:manual/page-1#input.lives_in_a_hospital: false
      given:
        us:manual/page-2#meets_work_requirement: not_holds
      output:
        us:manual/page-1#may_take_part: not_holds

The encoder replaces the key once, before anything checks the draft. It copies the facts
behind the result out of the first case that asserts this value and agrees with the
facts given here: a case of the draft that gives all facts itself, or one in the
companion of page-2. Then the case asserts the imported result too, so the engine works
it out from the facts that stand there. A finished file never has the key.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.checks import ValidationIssue, declare_check
from axiom_encode.harness.unique_key_yaml import safe_load_unique_keys
from axiom_encode.yaml_serialization import safe_dump_yaml

Facts = dict[str, Any]
#: The key of a case, or of a row of a list.
GIVEN = "given"
#: More cases than this are never tried for one case.
MOST_TRIES = 5000

INSTRUCTION = (
    "- If the imports of this file bring many facts, a case may leave them out and name "
    f"the imported result under `{GIVEN}`, beside `input`: "
    f"`{GIVEN}: {{<jurisdiction>:<repo-path>#<imported_rule>: not_holds}}`, an amount to "
    "the cent. The encoder then copies the facts behind it into the case and adds the "
    "result to its `output`. It takes them from the first case that asserts this value "
    "and has no other answer for a fact that you give: a case of this file that gives "
    "every fact under `input` and asserts the imported result beside its own results, or "
    "a case in the `.test.yaml` of the imported file. Name only results about the kind "
    "of person or household that the case asserts. A person's result stands in that "
    "person's row of a list, and then a case of this file with the same period has to "
    "assert it for the person alone. Give every fact that this file reads itself, also "
    "if it stands behind the result too, and the facts of all other imports. Both cases "
    "of a pair name the same results. Never put a result under `input`.\n"
)

PROMPT_NOTE = """\
- A companion case with `given` stands below as you wrote it. In the checked file the
  encoder has copied the facts behind the named results into its `input` and added the
  results to its `output`. Line numbers in the findings count the lines of that file.
- Leave out each case that you do not change: the encoder keeps it as it was checked.
  Send a case that you change, or a new one, as a whole: its name, period, input, `given`
  if you use it, and output.
"""

CHECK_BORROWED_FACTS = declare_check(
    "tests:borrowed-facts/refused",
    title="A companion case has `given`, and the encoder couldn't replace it",
    requires=(
        "One case asserts all values that stand under `given` for the same imported file "
        "and agrees with the facts given here. A fact that the case's own results also "
        "read is given here. For a person's row, that case stands in this file and has "
        "the same period. A finished companion never has the key."
    ),
    why="Without a case that has them, the facts behind the named result are missing.",
    fix=(
        "Name values that a case in the companion of the imported file asserts, or let "
        "one case here give all facts under `input` and assert the imported result too."
    ),
    cause="encoder_output",
    gate="tests",
    site="axiom_encode/borrowed_facts.py:finished",
)


class Refused(ValueError):
    """Why the facts of a case can't be copied from another one."""


def _load(text: str | bytes) -> Any:
    """What a YAML file holds, or nothing if a reader could take it in two ways."""

    try:
        return safe_load_unique_keys(text if isinstance(text, str) else text.decode())
    except (yaml.YAMLError, ValueError, RecursionError):
        return None


def _map(value: Any) -> Facts:
    return value if isinstance(value, dict) else {}


def _maps(value: Any) -> list[Facts]:
    items = value if isinstance(value, list) else []
    return [item for item in items if isinstance(item, dict)]


def _cases(companion: Any) -> list[Any]:
    cases = companion.get("cases") if isinstance(companion, dict) else companion
    return cases if isinstance(cases, list) else []


def _borrowers(case: Any) -> list[tuple[tuple[str, int] | None, Facts]]:
    """The rows of a case that have the key, by list and number, and last the case."""

    rows = [
        ((key, number), row)
        for key, value in _map(_map(case).get("input")).items()
        if isinstance(value, list)
        for number, row in enumerate(value)
        if isinstance(row, dict)
    ]
    return [holder for holder in [*rows, (None, _map(case))] if GIVEN in holder[1]]


def used(companion: Any) -> bool:
    """Whether one of the cases, or a row of its lists, has the key."""

    return any(map(_borrowers, _cases(companion)))


def _split(reference: Any) -> tuple[str, str]:
    """The file and the short name of a rule, a fact or a list. The engine reads that."""

    file, _, name = str(reference).partition("#")
    return file, (name or file).removeprefix("input.").removeprefix("relation.")


def _same(left: Any, right: Any) -> bool:
    """Whether two values are the same: 80 and 80.0 are, `holds` and true aren't."""

    if {type(left), type(right)} <= {int, float}:
        return Decimal(str(left)) == Decimal(str(right))
    return type(left) is type(right) and left == right


def _words(node: Any) -> Iterator[str]:
    """Every word of a rule that may name what it reads."""

    if isinstance(node, str):
        yield from re.findall(r"[A-Za-z_]\w*", node)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in ("name", "description", "source", "metadata"):
                yield from _words(value)
    elif isinstance(node, list):
        for value in node:
            yield from _words(value)


class _Program:
    """What the rules of a file and of its imports read, by short name.

    The rule files say it, because nothing is compiled yet when the encoder asks.
    """

    def __init__(self, checkout: Path, file: str, content: Any):
        files = {file: _map(content)}
        queue = [file]
        for name in queue:
            for imported in files[name].get("imports") or ():
                if (other := _split(imported)[0]) not in files:
                    files[other] = _map(_load(_read(checkout, other, ".yaml")))
                    queue.append(other)
        self.rules: dict[str, Facts] = {}
        self.words: dict[str, set[str]] = {}
        #: A file whose program can have rules that no import names.
        self.gap = ""
        named: dict[str, set[str]] = {}
        for name, content in files.items():
            if not content or "kind" in _map(content.get("module")):
                self.gap = name
            named[name] = {_split(item)[1] for item in content.get("imports") or ()}
            for rule in _maps(content.get("rules")):
                self.rules[f"{name}#{rule.get('name')}"] = rule
                named[name].add(rule.get("name"))
                filled = _map(rule.get("source_relation")).get("target", "")
                for key in {rule.get("name"), _split(filled)[1]}:
                    self.words.setdefault(key, set()).update(_words(rule))
        self.lists = {
            _split(address)[1]
            for address, rule in self.rules.items()
            if rule.get("kind") == "data_relation"
        }
        #: What a file declares as a fact, or uses without a rule or import for it.
        self.facts: set[str] = set()
        for name, content in files.items():
            # An import without `#` brings all rules of its file.
            whole = [named[i] for i in content.get("imports") or () if i in named]
            self.facts |= {item.get("name") for item in _maps(content.get("inputs"))}
            self.facts |= set(_words(content.get("rules"))) - named[name].union(*whole)

    def reads(self, results: Iterable[str], past: Iterable[str] = ()) -> set[str]:
        """Every name behind these results, but not what only stands behind ``past``.

        A fact may be named like one of them. Then nothing is cut there.
        """

        cut = {_split(result)[1] for result in past} - self.facts
        found: set[str] = set()
        queue = [_split(result)[1] for result in results]
        while queue:
            name = queue.pop()
            if name not in found and name not in cut:
                found.add(name)
                queue += self.words.get(name, ())
        return found


def _read(checkout: Path, file: str, ending: str) -> bytes:
    path = checkout / (file.replace(":", "/", 1) + ending)
    return path.read_bytes() if ".." not in path.parts and path.is_file() else b""


class _Draft:
    """The cases of a draft, and the cases whose facts they can take."""

    def __init__(self, checkout: Path, file: str, content: Any, companion: Any):
        self.checkout, self.file = checkout, file
        self.program = _Program(checkout, file, content)
        self.own = {
            _split(rule)[1] for rule in self.program.rules if _split(rule)[0] == file
        }
        self.cases = {file: _cases(companion)}
        self.tries = 0

    def written_out(self, case: Facts) -> Facts:
        """The case with all its facts, and with the imported results it now shows."""

        if gap := self.program.gap:
            raise Refused(f"what `{gap}` reads can't be followed from here")
        if extra := set(case) - {"name", "period", "input", GIVEN, "output"}:
            raise Refused(f"such a case can't have `{min(map(str, extra))}`")
        if not isinstance(facts := case.get("input") or {}, dict):
            raise Refused("`input` isn't a mapping")
        self.tries = 0
        facts, output = dict(facts), dict(_map(case.get("output")))
        for place, holder in _borrowers(case):
            files = self._named(case, place, _map(holder[GIVEN]))
            own = {k: v for k, v in holder.items() if k != GIVEN} if place else facts
            known = {_split(name)[1]: value for name, value in own.items()}
            lent = self._borrow(case if place else None, files, known)
            past = [*_map(holder[GIVEN]), *_map(case.get(GIVEN))]
            rest = self.program.reads(_map(case.get("output")), past)
            for name in lent:
                if _split(name)[1] in rest:
                    # Otherwise the answer would hang on the case that lends.
                    raise Refused(f"its own results also read `{name}`: give it here")
            if place:
                facts[place[0]] = list(facts[place[0]])
                facts[place[0]][place[1]] = {**own, **lent}
            else:
                facts = {**facts, **lent}
                output |= _map(holder[GIVEN])
        plain = {key: value for key, value in case.items() if key != GIVEN}
        return {**plain, "input": facts, "output": output}

    def _named(self, case: Facts, place: Any, given: Facts) -> list[tuple[str, Facts]]:
        """The named results of each imported file, if the case can have them."""

        kinds = {
            self.program.rules.get(name, {}).get("entity")
            for name in _map(case.get("output"))
        } - {None}
        files: dict[str, Facts] = {}
        for name, value in given.items():
            file, short = _split(name)
            kind = self.program.rules.get(name, {}).get("entity")
            if value is None or isinstance(value, (dict, list)):
                raise Refused(f"`{name}` needs one value")
            if short in self.own:
                raise Refused(f"this file has a rule `{short}` itself")
            if not _same(_map(case.get("output")).get(name, value), value):
                raise Refused(f"`output` has another value for `{name}`")
            if not place and kind and kinds and kind not in kinds:
                raise Refused(
                    f"`{name}` is about a {kind}, and this case asserts results about a "
                    f"{min(kinds)}: name it in the row of that {kind}"
                )
            files.setdefault(file, {})[name] = value
        if not files:
            raise Refused(f"`{GIVEN}` names no result")
        return [*files.items()]

    def _borrow(
        self, row_of: Facts | None, files: list[tuple[str, Facts]], known: Facts
    ) -> Facts:
        """The facts of the first case for each file, so that they all agree."""

        if not files:
            return {}
        (file, results), *later = files
        names = self.program.reads(results)
        if row_of and names & self.program.lists:
            raise Refused("a row can't hold the list that stands behind this result")
        why = ""
        for lender, where in self._lenders(row_of, file, results):
            self.tries += 1
            if self.tries > MOST_TRIES:
                raise ValueError(f"no case after {MOST_TRIES} tries: give more facts")
            facts, now, there = {}, dict(known), set()
            try:
                for address, value in _map(lender.get("input")).items():
                    if (name := _split(address)[1]) not in names:
                        continue
                    there.add(name)
                    if name not in known:
                        facts[address] = now[name] = value
                    elif not _agree(known[name], value, names):
                        raise Refused(
                            f"`{name}` is {value} there and {known[name]} here"
                        )
                facts |= self._borrow(row_of, later, now)
                here = now.keys() | {_split(address)[1] for address in facts}
                if row_of and (more := (here & names) - there):
                    # A row takes the result on the word of that case: for these facts.
                    raise Refused(f"it doesn't give `{min(more)}`")
                return facts
            except Refused as refusal:
                why = why or f" (`{lender.get('name')}` in {where}: {refusal})"
        named = " and ".join(f"`{name}` as {value}" for name, value in results.items())
        case = "case of this file and its period" if row_of else "case"
        raise Refused(
            f"no {case} shows {named} with the facts given here{why}; let one case here "
            "give every fact under `input` and assert this result too"
        )

    def _lenders(
        self, row_of: Facts | None, file: str, results: Facts
    ) -> Iterator[tuple[Facts, str]]:
        """The cases that assert these results, first those of the draft.

        A row can't assert the result. So only a case of the draft with the same period
        lends to it, which proves the result for the same facts on the same day.
        """

        for home in (self.file,) if row_of else (self.file, file):
            if home not in self.cases:
                self.cases[home] = _cases(
                    _load(_read(self.checkout, home, ".test.yaml"))
                )
            for case in _maps(self.cases[home]):
                output = _map(case.get("output"))
                if (
                    all(k in output and _same(output[k], results[k]) for k in results)
                    and not {"tables", "expected_refusal"} & set(case)
                    and not _borrowers(case)
                    and (not row_of or case.get("period") == row_of.get("period"))
                ):
                    where = "this draft" if home == self.file else f"`{home}`"
                    yield case, where


def _agree(left: Any, right: Any, names: set[str]) -> bool:
    """Whether two cases give the same for what stands behind the result."""

    if not isinstance(left, list) or not isinstance(right, list):
        return _same(left, right)
    left, right = (
        [{_split(k)[1]: v for k, v in _map(row).items()} for row in rows]
        for rows in (left, right)
    )
    return len(left) == len(right) and all(
        one.keys() & names == other.keys() & names
        and all(_same(one[k], other[k]) for k in one.keys() & names)
        for one, other in zip(left, right)
    )


def _replaced(
    companion: Any, rules_file: Path, content_root: Path, relative: Path
) -> tuple[list[Any], list[str]]:
    """The cases with their facts in place, and for those that keep the key, why."""

    file = f"{content_root.name}:{relative.with_suffix('').as_posix()}"
    content = _load(rules_file.read_bytes())
    draft = _Draft(content_root.parent, file, content, companion)
    cases, kept = [], []
    for case in _cases(companion):
        try:
            cases.append(draft.written_out(case) if _borrowers(case) else case)
        except (OSError, ValueError) as why:
            cases.append(case)
            kept.append(f"Test case `{case.get('name')}` has `{GIVEN}`: {why}.")
    return cases, kept


def write_facts(
    rules_file: Path, test_file: Path, *, content_root: Path, relative: Path
) -> dict[str, Facts]:
    """Replace the key in the companion of a draft.

    Returns the cases as the model wrote them, each by the mark of the case that now
    stands in the file.
    """

    text = test_file.read_bytes()
    companion = _load(text) if GIVEN.encode() in text else None
    if not used(companion):
        return {}
    cases, _ = _replaced(companion, rules_file, content_root, relative)
    text = safe_dump_yaml(cases, sort_keys=False, allow_unicode=True)
    test_file.write_text(text, encoding="utf-8")
    return {
        _mark(now): draft
        for draft, now in zip(_cases(companion), _cases(_load(text)))
        if _borrowers(draft) and not _borrowers(now)
    }


def _mark(case: Any) -> str:
    return hashlib.sha256(repr(case).encode()).hexdigest()


def shown(tests: str | None, drafts: Mapping[str, Facts]) -> str | None:
    """The companion as the next prompt shows it, or nothing if that changes nothing.

    A case stands there as the model wrote it, as long as the file still holds exactly
    the case that the encoder made of it.
    """

    cases = _cases(_load(tests)) if tests and drafts else []
    short = [drafts.get(_mark(case), case) for case in cases]
    if not used(short):
        return None
    return safe_dump_yaml(short, sort_keys=False, allow_unicode=True)


def finished(
    cases: Any, *, rules_file: Path, content_root: Path
) -> tuple[Any, list[str]]:
    """The cases without the key, and for each other one why it can't stay."""

    if not used(cases):
        return cases, []
    root = content_root.resolve()
    relative = rules_file.resolve().relative_to(root)
    written, kept = _replaced(cases, rules_file, root, relative)
    refused = [_issue(why) for why in kept] + [
        _issue(
            f"Test case `{case.get('name')}` has `{GIVEN}`. Only the encoder's draft can "
            "have it: write the facts and assert the result."
        )
        for case, now in zip(cases, written)
        if _borrowers(case) and not _borrowers(now)
    ]
    return [case for case in cases if not _borrowers(case)], refused


def _issue(message: str) -> str:
    return ValidationIssue(
        f"[tests:borrowed-facts] {message}", check=CHECK_BORROWED_FACTS
    )
