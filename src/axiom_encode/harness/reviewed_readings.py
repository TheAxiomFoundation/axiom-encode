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
    "names_a_class": "",
    "hypothetical": "",
    "joint_condition": "pair",
    "replaced_wording": "replaced_by",
    "fixed_by_law": "fixed_by",
}
PRINTED = r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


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


def result_span(row):
    """Where the source prints the amount that an entry names as the result."""
    result = row["fixed_by"]["result"]
    found = [m.span() for m in re.finditer(PRINTED, row["text"]) if m.group() == result]
    require(len(found) == 1 and printed_amount(row) > 0)
    return tuple(row["physical_start"] + place for place in found[0])


def printed_amount(row):
    return Decimal(re.sub(r"[$,]", "", row["fixed_by"]["result"]))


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
        if extra in ("replaced_by", "fixed_by"):
            law = row[extra]
            result = {"result"} if extra == "fixed_by" else set()
            require(
                isinstance(law, dict)
                and set(law) == {"citation_path", "excerpt", "from", "to"} | result
            )
            for field in ("citation_path", "excerpt", *result):
                registry._literal(law[field], field)
                require(law[field].strip())
            for day in [law["from"]] + ([] if law["to"] is None else [law["to"]]):
                require(
                    isinstance(day, str)
                    and date.fromisoformat(day).isoformat() == day
                    and day >= law["from"]
                )
            if result:
                result_span(row)
    return tuple(entries.values())


@cache
def load():
    return parse(
        Path(__file__)
        .with_name("data")
        .joinpath("reviewed_readings.jsonl")
        .read_text("utf8")
    )


def lookup(cite, text):
    try:
        return tuple(
            r
            for r in load()
            if cite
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
        [
            span(r)
            for r in rows
            if r["reading"] in ("hypothetical", "joint_condition", "fixed_by_law")
        ],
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


def quotes(rule, version):
    """The sources that the formula proof of one version quotes."""
    proof = rule.get("metadata", {}).get("proof", rule.get("proof", {}))
    return [
        a.get("source", {})
        for a in proof.get("atoms", [])
        if a.get("path") == f"versions[{version}].formula"
    ]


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
                source.get("corpus_citation_path") == law["citation_path"]
                and law["excerpt"] in source.get("excerpt", "")
                for source in quotes(rule, i)
            ):
                return False
        if any(
            not valid(sc._normalized_case_period(c))
            for c in cases
            if name in sc._test_case_output_names(c)
        ):
            return False
    return True


def stated_amounts(row, text, payload):
    """Parameters that hold, in every version, the amount that an entry points to.

    Each version quotes the source where it prints that amount, and quotes the law
    that fixes the fact, inside its dates.
    """
    start, end = result_span(row)

    def prints(source):
        excerpt = r"\s+".join(map(re.escape, source.get("excerpt", "").split()))
        return source.get("corpus_citation_path") == row["citation_path"] and any(
            m.start() <= start and end <= m.end() for m in re.finditer(excerpt, text)
        )

    return {
        rule["name"]: rule
        for rule in payload["rules"]
        if rule.get("kind") == "parameter"
        and rule.get("versions")
        and all(
            re.fullmatch(r"\d+(?:\.\d+)?", str(v.get("formula")).strip())
            and Decimal(str(v["formula"]).strip()) == printed_amount(row)
            and any(map(prints, quotes(rule, i)))
            for i, v in enumerate(rule["versions"])
        )
        and replacement(row["fixed_by"], {rule["name"]: rule}, [])
    }


def uses(name, rules):
    """Every name in a rule's formulas, and in those of the rules it reads."""
    todo, found = {name}, set()
    while todo:
        read = {
            n
            for v in rules[todo.pop()]["versions"]
            for n in re.findall(r"[^\W\d]\w*", str(v.get("formula")))
        }
        todo |= (read & rules.keys()) - found
        found |= read
    return found


def rests_on(amounts, name, rules, evidence, env, held):
    """Whether, in each version, a case's result moves with the stated amount.

    Half the amount and twice the amount must move it in opposite directions. A
    limit that doesn't bind in the case moves it one way at most, and a formula that
    only compares the amount ("if stated == 4150") moves it the same way for both.
    """
    from . import source_completeness as sc

    amount = next(iter(amounts.values()))["versions"][0]["formula"]
    proven = set()
    for case, _asserted, _reads, values in evidence:
        now = values[name]
        half, twice = (
            replay(
                name,
                rules,
                case,
                env,
                {m: values[m] for m in held & values.keys()}
                | dict.fromkeys(amounts, float(amount) * share),
            )
            for share in (0.5, 2)
        )
        if moves(now, half) and moves(now, twice) and (half < now) == (now < twice):
            proven.add(sc._selected_rule_formula_version_index(rules[name], case))
    return bool(proven) and proven >= set(range(len(rules[name]["versions"])))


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
    amounts=None,
):
    from . import source_completeness as sc

    law = row.get("replaced_by") or row.get("fixed_by")
    if law and not replacement(law, owners, cases):
        return False
    if amounts is not None:
        # The law fixes the fact, so no covering rule reads it, nor the amount that
        # another fact would give. Each one for an amount rests on the stated one.
        kinds = {rule["dtype"] for rule in amounts.values()}
        if any(
            fits(n, row["operand_words"])
            for name in owners
            for n in uses(name, rules) - amounts.keys() - owners.keys()
        ):
            return False
        owners = {n: rule for n, rule in owners.items() if rule["dtype"] in kinds}
        if not owners:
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
        if amounts is not None:
            if not rests_on(amounts, name, rules, evidence, env, held):
                return False
            continue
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
    return amounts is not None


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
            if "fixed_by" in row:
                # Its demands bind each rule of the clause. One that cites a part of
                # the clause alone must not escape them.
                owners = here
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
                stated_amounts(row, text, payload) if "fixed_by" in row else None,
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


def explain(issues, failures):
    """Say on a finding of today what would meet it. Never add a finding.

    An entry whose evidence is missing leaves today's demands in place. A module
    that meets those (the law before a replacement, a deferred clause) passes.
    """
    from . import source_completeness as sc

    for _cite, row in failures:
        words = " or ".join(" ".join(g) for g in row["operand_words"])
        if "fixed_by" in row:
            law = row["fixed_by"]
            hint = (
                f" For `{row['text']}`, a law fixes the fact, so no pair can show it."
                f" Hold {law['result']} in a parameter that quotes these words. Quote"
                f" {law['citation_path']} in that parameter and in every rule that"
                f" cites these words. Keep their versions and cases within"
                f" {law['from']} to {law['to'] or 'any later date'}. For each"
                f" version of such a rule for an amount, show a case whose result"
                f" changes with {law['result']}. Read no value matching {words} there."
            )
        else:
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
