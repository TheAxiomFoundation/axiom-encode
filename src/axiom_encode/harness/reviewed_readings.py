"""Exact source readings and their replacement case obligations."""

import json
import re
from datetime import date
from decimal import Decimal
from functools import cache
from itertools import combinations
from pathlib import Path

import yaml

from . import reviewed_alternative_lists as registry
from .reviewed_alternative_lists import text_sha256

ROOT = Path(__file__).resolve().parents[3]
EFFECTS = ("raises", "lowers")
FIELDS = set(
    "citation_path source_text_sha256 physical_start text reading operand_words reason not_examined reviewer_must_verify author reviewer reviewed_at review_evidence".split()
)
EXTRA = {
    "worked_out_elsewhere": "worked_out_in",
    "names_a_class": "",
    "hypothetical": "",
    "joint_condition": "pair",
    "replaced_wording": "replaced_by",
}


def require(ok):
    if not ok:
        raise ValueError("invalid reviewed reading")


def in_checkout():
    """Whether the package runs from its repository, which holds the review files.

    An installed package has no ``docs`` or review folder beside it. A signed
    run encodes from one, and CI has checked the files on the same commit.
    """
    return Path(__file__).resolve().parents[1] == ROOT / "src" / "axiom_encode"


def words(groups):
    require(isinstance(groups, list) and groups)
    for group in groups:
        require(isinstance(group, list) and len(group) >= 2)
        for word in group:
            require(isinstance(word, str) and word.isascii() and word.isalnum())


def parse(raw):
    entries = {}
    for line in raw.splitlines():
        if not line:
            continue
        row = json.loads(
            line, object_pairs_hook=registry._object_without_duplicate_keys
        )
        require(
            isinstance(row, dict)
            and isinstance(row.get("reading"), str)
            and row["reading"] in EXTRA
        )
        extra = EXTRA[row["reading"]]
        require(set(row) == FIELDS | ({extra} if extra else set()))
        for key in ("citation_path", "text", "review_evidence"):
            registry._literal(row[key], key)
            require(row[key].strip())
        registry._digest(row["source_text_sha256"], "digest")
        start = row["physical_start"]
        require(type(start) is int and start >= 0)
        key = (row["citation_path"], row["source_text_sha256"], start)
        require(key not in entries)
        entries[key] = row
        for field in ("author", "reviewer", "reason"):
            registry._one_line(row[field], field)
        for field in ("not_examined", "reviewer_must_verify"):
            require(isinstance(row[field], list) and row[field])
            for item in row[field]:
                registry._one_line(item, field)
        require(row["author"].strip().casefold() != row["reviewer"].strip().casefold())
        path = Path(row["review_evidence"])
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and (
                not in_checkout()
                or (ROOT / path).resolve().is_relative_to(ROOT)
                and (ROOT / path).is_file()
            )
        )
        if row["reviewer"] == registry.PENDING_REVIEWER:
            require(
                row["reviewed_at"] is None and not registry.owner_review_is_required()
            )
        else:
            require(
                registry._review_date(registry._one_line(row["reviewed_at"], "date"))
                <= date.today()
            )
        words(row["operand_words"])
        if extra == "worked_out_in":
            require(re.fullmatch(r"[\w./-]+", registry._literal(row[extra], extra)))
            require(names_an_item_of_another_section(row))
        if extra == "pair":
            pair = row[extra]
            require(
                isinstance(pair, dict)
                and set(pair) == {"facts", "consequences", "effect"}
                and pair["facts"] == row["operand_words"]
                and pair["effect"] in EFFECTS
            )
            if pair["consequences"] != []:
                words(pair["consequences"])
        if extra == "replaced_by":
            law = row[extra]
            require(
                isinstance(law, dict)
                and set(law) == {"citation_path", "excerpt", "from", "to"}
            )
            for field in ("citation_path", "excerpt"):
                registry._literal(law[field], field)
                require(law[field].strip())
            for day in [law["from"]] + ([] if law["to"] is None else [law["to"]]):
                require(
                    isinstance(day, str)
                    and date.fromisoformat(day).isoformat() == day
                    and day >= law["from"]
                )
    return tuple(entries.values())


@cache
def load():
    return parse(
        Path(__file__)
        .with_name("data")
        .joinpath("reviewed_readings.jsonl")
        .read_text("utf8")
    )


def lookup(cite, text, items=False):
    """The entries for a source text: those for an item of a formula, or the others."""
    try:
        return tuple(
            r
            for r in load()
            if cite
            and ("worked_out_in" in r) is items
            and cite == r["citation_path"]
            and text_sha256(text) == r["source_text_sha256"]
            and text.startswith(r["text"], r["physical_start"])
        )
    except (OSError, ValueError, TypeError, RecursionError, RuntimeError):
        return ()


def span(row):
    start = row["physical_start"]
    return start, start + len(row["text"])


def numeric(rows):
    return tuple(
        span(r) for r in rows if r["reading"] in ("names_a_class", "replaced_wording")
    )


def local(branch, text, spans):
    if (
        0 <= branch.start
        and branch.start + len(branch.text) <= branch.end
        and text.startswith(branch.text, branch.start)
    ):
        for start, end in spans:
            if branch.start <= start < end <= branch.start + len(branch.text):
                yield start - branch.start, end - branch.start


def annotate(branch, text, rows, extract):
    from dataclasses import replace

    spans = list(local(branch, text, numeric(rows)))
    if not spans:
        return branch
    numbers = tuple(
        (n.start, n.end)
        for n in extract(branch.text)
        if any(a <= n.start < n.end <= b for a, b in spans)
    )
    return replace(
        branch, structural_numeric_spans=branch.structural_numeric_spans + numbers
    )


def residual(branch, text, rows):
    value = branch.text
    for a, b in local(
        branch,
        text,
        [span(r) for r in rows if r["reading"] in ("hypothetical", "joint_condition")],
    ):
        value = value[:a] + " " * (b - a) + value[b:]
    return value


def fits(name, groups):
    return any(set(group) <= set(name.split("_")) for group in groups)


def joint(pair, inputs, left, right, changed):
    """Yield (off, on) for each side on which every fact is zero or false."""
    facts = {n for n in inputs if fits(n, pair["facts"])}
    if not facts <= left.keys() or any(
        not fits(n, pair["consequences"]) for n in changed - facts
    ):
        return
    for i, (off, on) in enumerate(((left, right), (right, left))):
        if all(off[n] == 0 for n in facts) and any(
            isinstance(on[n], (int, float)) and on[n] > 0 for n in facts
        ):
            yield 1 - i, {n: off[n] for n in facts}


def replay(name, rules, case, env, held):
    """Run one case again with some of its values held at other values."""
    from . import source_completeness as sc

    inputs = {
        k: v
        for k, v in case["input"].items()
        if not held.keys() & sc._input_key_names(k)
    }
    return sc._case_dependency_environment(
        {k: v for k, v in rules.items() if k not in held},
        case | {"input": inputs},
        formula_environment={**env, **held},
        require_asserted_value=False,
    ).get(name)


def moves(before, after):
    """Whether a replay moves a result, past the last digit that a division leaves."""
    from . import source_completeness as sc

    if after is None or sc._formula_runtime_values_equal(before, after):
        return False
    a, b = map(sc._rulespec_runtime_decimal, (before, after))
    return a is None or b is None or abs(a - b) > Decimal("1e-9")


def replacement(law, rules, cases):
    from . import source_completeness as sc

    def valid(day):
        return (
            sc._is_iso_calendar_date(day)
            and law["from"] <= day
            and (law["to"] is None or day <= law["to"])
        )

    for name, rule in rules.items():
        for i, v in enumerate(rule["versions"]):
            if not valid(str(v.get("effective_from"))) or (
                (law["to"] or v.get("effective_to"))
                and not valid(str(v.get("effective_to")))
            ):
                return False
            if not any(
                a.get("path") == f"versions[{i}].formula"
                and a.get("source", {}).get("corpus_citation_path")
                == law["citation_path"]
                and law["excerpt"] in a.get("source", {}).get("excerpt", "")
                for a in rule.get("metadata", {})
                .get("proof", rule.get("proof", {}))
                .get("atoms", [])
            ):
                return False
        if any(
            not valid(sc._normalized_case_period(c))
            for c in cases
            if name in sc._test_case_output_names(c)
        ):
            return False
    return True


def witness(
    row,
    owners,
    rules,
    cases,
    inputs,
    env,
    elsewhere=frozenset(),
    totals=frozenset(),
    unplaced=frozenset(),
):
    from . import source_completeness as sc

    if "replaced_by" in row and not replacement(row["replaced_by"], owners, cases):
        return False
    for name in owners:
        evidence = []
        held = set(elsewhere)
        for c in cases:
            data = sc._case_input_formula_environment(c)
            if (
                not isinstance(data, dict)
                or rules.keys() & data.keys()
                or env.keys() & data.keys()
                or not sc._is_iso_calendar_date(sc._normalized_case_period(c))
            ):
                continue
            values = sc._case_dependency_environment(
                rules, c, formula_environment=env, require_asserted_value=False
            )
            asserted = sc._test_case_asserted_output_value(c, name)
            if (
                asserted is sc._UNRESOLVED_CONDITION_VALUE
                or name not in values
                or not sc._asserted_formula_runtime_values_equal(
                    rules[name], values[name], asserted
                )
            ):
                continue
            reads = set()
            todo = {name}
            seen = set()
            while todo:
                current = todo.pop()
                seen.add(current)
                read = set()
                sc._case_formula_execution(
                    rules[current],
                    c,
                    formula_environment=env,
                    dependency_environment=values,
                    read_names=read,
                )
                reads |= read
                if current in totals:
                    held |= read & unplaced
                todo.update((reads & values.keys()) - seen)
            evidence.append((c, asserted, reads, values))
        for (a, x, ra, va), (b, y, rb, vb) in combinations(evidence, 2):
            left = sc._case_input_formula_environment(a)
            right = sc._case_input_formula_environment(b)
            same = sc._formula_runtime_values_equal
            if a["period"] != b["period"] or same(x, y) or left.keys() != right.keys():
                continue
            changed = {n for n in left if not same(left[n], right[n])}
            sides = (a, va, vb), (b, vb, va)
            for n in ra & rb:
                if not fits(n, row["operand_words"]):
                    continue
                if "pair" in row:
                    if n not in inputs or n not in changed:
                        continue
                    for on, facts in joint(row["pair"], inputs, left, right, changed):
                        # The fact that the rule reads is itself present. Then
                        # only the facts move back: the consequences stay.
                        if not (left, right)[on][n] > 0:
                            continue
                        case, values, _ = sides[on]
                        kept = {m: values[m] for m in held & values.keys()}
                        without = replay(name, rules, case, env, kept | facts)
                        if moves(values[name], without) and (
                            values[name] > without
                            if row["pair"]["effect"] == "raises"
                            else values[name] < without
                        ):
                            return True
                    continue
                if n in inputs:
                    given = left, right
                elif n in va and n in vb:
                    given = va, vb
                else:
                    continue
                if same(given[0][n], given[1][n]):
                    continue
                # Other inputs may move too. The operand's own value must move
                # the result of both cases. One limit that binds in no case can
                # bind when a small case is given a large case's operand, but
                # then it doesn't bind the other way round. A floor and a cap
                # that both use the operand can bind one each way.
                if all(
                    moves(
                        values[name],
                        replay(
                            name,
                            rules,
                            case,
                            env,
                            {m: values[m] for m in held & values.keys()}
                            | {n: given[1 - on][n]},
                        ),
                    )
                    for on, (case, values, _) in enumerate(sides)
                ):
                    return True
    return False


def with_exports(sc, rules, bindings, inputs):
    """Only replay closed scalar exports with unambiguous local input names."""
    result = dict(rules)
    for binding in bindings:
        name = binding.export_name
        if (
            name in result
            or name in inputs
            or text_sha256(binding.content) != binding.content_sha256
        ):
            continue
        if (
            sum(b.export_name == name for b in bindings) != 1
            or binding.import_uri not in binding.consumer_imports
        ):
            continue
        provider = yaml.load(binding.content, Loader=sc._ImportedEvidenceLoader)
        reads = sc._closed_provider_input_reads(provider, name)
        if reads and reads <= inputs and len(provider["rules"]) == 1:
            export = provider["rules"][0]
            if export["kind"] == "derived":
                result[name] = export
    return result


def evaluate(
    text,
    cite,
    payload,
    cases,
    rules,
    paths,
    clauses,
    branches,
    env,
    failures,
    bindings,
    extract,
):
    from . import source_completeness as sc

    accepted = []
    for row in lookup(cite, text):

        def holds(b):
            return bool(list(local(b, text, [span(row)])))

        containing = [b for b in branches if holds(b)]
        if numeric([row]):
            containing = [b for b in clauses if holds(b)] or containing
        owners = elsewhere = totals = unplaced = set()
        if containing:
            branch = min(containing, key=lambda b: len(b.text))
            owners = clauses.get(branch, sc._rules_covering_branch(branch, paths))

            def cites(test):
                return {n for n, cited in paths.items() if any(map(test, cited))}

            def apart(p):
                return any(x != y for x, y in zip(p, branch.path))

            here = cites(lambda p: p[: len(branch.path)] == branch.path)
            siblings = {b.path for b in branches if apart(b.path)}
            # A rule that cites another paragraph, and nothing in this one, works
            # for another item, with or without a formula clause of its own. A
            # total cites both. What it reads may be the other item too, unless
            # that rule cites this paragraph.
            elsewhere = cites(apart) - here
            totals = here & cites(siblings.__contains__)
            unplaced = paths.keys() - here
        elif not any(
            b.start <= span(row)[0] < b.end
            for b in sc.recognize_source_structure(text, corpus_citation_path=cite)
        ):
            # Words before the first child belong to the unit itself, as the
            # pair check reads them. A deferred child still has no owner here.
            owners = {n for n in paths if () in paths[n]}
        inputs = {
            i["name"]
            for i in payload.get("inputs", [])
            if isinstance(i, dict) and i.get("name")
        }
        try:
            if witness(
                row,
                {n: rules[n] for n in owners},
                with_exports(sc, rules, bindings, inputs),
                [c for c in cases or [] if isinstance(c, dict)],
                inputs,
                env,
                elsewhere.union(*(clauses.values() if numeric([row]) else ()))
                - set(owners),
                totals,
                unplaced,
            ):
                accepted.append(row)
                continue
        except (
            yaml.YAMLError,
            KeyError,
            TypeError,
            AttributeError,
            ValueError,
            ArithmeticError,
            RecursionError,
        ):
            pass
        failures.append((cite, row))
    if accepted:
        clauses = {
            annotate(b, text, accepted, extract): names for b, names in clauses.items()
        }
    return tuple(accepted), clauses


# "net income is the net income, calculated using the formula in section KE 3(2)": the
# one form of item that an entry can say another section works out, whole.
_ITEM = re.compile(
    r"(?P<item>[a-z]+(?:[ -][a-z]+){0,7}) (?:is|means) the (?:amount|(?P=item)),? "
    r"(?:calculated|computed) (?:using the formula in|under) "
    r"section (?P<section>(?:[A-Z]{1,3} ?)?\d+[A-Za-z]{0,3})"
    r"(?P<parts>(?:\([0-9A-Za-z]{1,5}\))*)"
)
# More words that make another amount of an item, or point to one.
_MORE = re.compile(
    r"\b(?:times|nil|zero|x \d|where|average|nearest|ignoring|formula in (?:sub)?section|"
    r"(?:determined|worked out) (?:under|using))\b"
)


def item_of(row):
    return _ITEM.fullmatch(" ".join(row["text"].split()))


def path_words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def names_an_item_of_another_section(row):
    """Whether the words are such an item, and the path is the section that they cite.

    That is another section of the same law, with the subsection that the words print.
    """
    found = item_of(row)
    if found is None:
        return False
    item = set(re.split("[ -]", found["item"]))
    own, cited = map(path_words, (row["citation_path"], row["worked_out_in"]))
    number, parts = map(path_words, (found["section"], found["parts"]))
    law = len(cited) - len(number + parts)
    return (
        any(set(group) == item for group in row["operand_words"])
        and law > 0
        and cited[law:] == number + parts
        and cited[:law] == own[:law]
        and own[law : law + len(number)] != number
    )


def only_lists(clause, clauses, row, text):
    """Whether a formula clause is a list that states nothing to work out but this item.

    A semicolon ends a clause, so the list goes on after it, to the next subsection or
    to a formula clause with a demand of its own. An operation, another reference or a
    condition in the rest keeps the demand. So do words that go on with the reference,
    and words in front of the item's name.
    """
    from . import source_completeness as sc

    start, end = span(row)
    if not re.search(r"(?:^|[\n:;)\u2014])\s*\Z", text[:start]) or not re.match(
        r"\s*(?:[,;:]|\.(?!\d)|\Z)", text[end:]
    ):
        return False
    subsection = re.compile(
        r"\.\s*\n(?:[^\n]*\n)?[ \t]*(?:\d{1,3}[A-Z]{0,2}[ \t]*$|\(\d)", re.M
    )
    label = subsection.search(text, end)
    stops = [c.start for c in clauses if c.start >= clause.end]
    last = min([label.start() if label else len(text), *stops])
    item = item_of(row)["item"]
    rest = f"{text[clause.start : start]}{item} is an amount{text[end:last]}"
    return not (
        _MORE.search(rest)
        or sc.source_states_explicit_computation(rest)
        or sc._UNREAD_OPERATION.search(rest)
        or sc._formula_operation_kinds(rest)
        or any(sign.search(rest) for sign in sc._MARKED_CLAUSE_OPERATIONS.values())
        or sc._source_exception_or_applicability_matches(rest)
    )


def takes_the_item(owners, rules, cases, operands, env):
    """Whether the rules for a printed formula use the item as an amount from outside.

    In a case with a result, a step of the item up and a step down each move it. In each
    case the steps 100, 200 and 300 move the result twice, or give nothing at all. A
    limit or a comparison moves it once at most. Each version needs a case that moves. A
    rule that doesn't move is a helper: such a rule reads it, and no other rule does.
    """
    from . import source_completeness as sc

    def twice(tries):
        return moves(*tries[:2]) and moves(*tries[1:])

    def uses(name, case, operand):
        """True for a case that moves, False for one that gives nothing, else None."""
        own = sc._case_input_formula_environment(case).get(operand, 200)
        step = max(abs(own) / 100, 1)
        near = (own - step, own, own + step) if own else (1, 0, 2)
        low, close = (
            [replay(name, rules, case, env, {operand: v}) for v in tries]
            for tries in ((100, 200, 300), near)
        )
        if None in low + close or not (twice(close) or not close[1]):
            return None
        return True if twice(low) else None if any(low) else False

    def read_by(name):
        formulas = (str(v.get("formula")) for v in rules[name]["versions"])
        text = " ".join(map(sc._mask_formula_comments, formulas))
        return set(re.findall(r"[^\W\d]\w*", text)) & rules.keys()

    used = set()
    for name in owners:
        shown = set()
        for case in cases:
            version = sc._selected_rule_formula_version_index(rules[name], case)
            if version is None:
                continue
            found = {uses(name, case, operand) for operand in operands}
            if True in found:
                shown.add(version)
            elif found != {False}:
                break
        else:
            if shown >= set(range(len(rules[name]["versions"]))):
                used.add(name)
    read, todo = set(used), list(used)
    while todo:
        found = read_by(todo.pop()) - read
        read |= found
        todo += found
    others = [read_by(name) for name in rules.keys() - read]
    return bool(owners) and owners <= read - set().union(*others) | used


def without_items(text, cite, payload, cases, rules, clauses, env, failures):
    """The formula clauses, without a list whose one computation is in another section.

    The rules for each clause that prints the item's name must take the item from an
    input, or from an import of the cited section or a part of it.
    """
    from . import source_completeness as sc

    # Each item that the list explains, with a name of its own.
    named = re.findall(r"(?:^|[\n:;)\u2014])\s*([a-z][a-z -]*?) (?:is|means) ", text)
    for row in lookup(cite, text, items=True):
        item = item_of(row)["item"]
        longer = [
            re.split("[ -]", n) for n in named if f" {item} " in f" {n} " != f" {item} "
        ]
        lists = [c for c in clauses if list(local(c, text, [span(row)]))]
        try:
            targets = [str(i).split("#", 1) for i in payload.get("imports") or []]
            imports = {target[-1]: target[0] for target in targets}
            places = tuple(f"{p}/" for p in sc._own_unit_targets(row["worked_out_in"]))
            operands = {
                name
                for name in {i["name"] for i in payload.get("inputs") or []}
                | {*imports}
                if fits(name, row["operand_words"])
                and not fits(name, longer)
                and (name not in imports or f"{imports[name]}/".startswith(places))
            }
            printed = [
                owners
                for c, owners in clauses.items()
                if re.search(rf"(?<![a-z] ){item}(?! [a-z])", " ".join(c.text.split()))
            ]
            listed = [c for c in cases or [] if isinstance(c.get("input"), dict)]
            if (
                printed
                and all(only_lists(c, clauses, row, text) for c in lists)
                and all(
                    takes_the_item(o, rules, listed, operands, env) for o in printed
                )
            ):
                clauses = {c: o for c, o in clauses.items() if c not in lists}
                continue
        except (
            LookupError,
            TypeError,
            AttributeError,
            ValueError,
            ArithmeticError,
            RecursionError,
        ):
            pass
        failures.append((cite, row))
    return clauses


def explain(issues, failures):
    """Say on a finding of today what would meet it. Never add a finding.

    An entry whose evidence is missing leaves today's demands in place. A module
    that meets those (the law before a replacement, a deferred clause) passes.
    """
    from . import source_completeness as sc

    for _cite, row in failures:
        if "worked_out_in" in row:
            names = " or ".join("_".join(g) for g in row["operand_words"])
            hint = (
                f" The item `{row['text']}` is worked out in {row['worked_out_in']}."
                " Import that result, or declare an input whose name holds"
                f" {names}, and use it in each rule that quotes the printed formula."
            )
            for i, issue in enumerate(issues):
                check = getattr(issue, "check", None)
                if check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id:
                    issues[i] = sc.retype(issue, issue + hint)
                    break
            continue
        words = " or ".join(" ".join(g) for g in row["operand_words"])
        quote = (
            f" and quote {row['replaced_by']['citation_path']} in every rule that"
            " covers these words"
            if "replaced_by" in row
            else ""
        )
        hint = (
            f" For `{row['text']}`, show different results in two same-period"
            f" cases changing a read operand matching {words}, through rules that"
            f" cite these words{quote}."
        )
        checks = (
            (
                sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id,
                sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id,
                sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id,
            )
            if numeric([row])
            else (sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id,)
        )
        found = [
            i
            for i, issue in enumerate(issues)
            if getattr(issue, "check", None) in checks
        ]
        found = [i for i in found if row["text"] in issues[i]] or found
        if found:
            issues[found[0]] = sc.retype(issues[found[0]], issues[found[0]] + hint)


def inventory_positions(cite, text):
    """Numbers that the encoder's own count leaves to the complete-source check.

    That count sees no cases, and one encode runs both. The complete-source
    check demands these numbers again whenever the entry's evidence is missing.
    """
    return {i for a, b in numeric(lookup(cite, text)) for i in range(a, b)}


def needs_pair(branch, text, rows):
    from . import source_completeness as sc

    if not rows:
        return True
    remaining = residual(branch, text, rows)
    return remaining == branch.text or bool(
        sc._source_exception_or_applicability_matches(remaining)
    )
