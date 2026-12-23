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
# A whole dollar amount: "$1.5 million" doesn't print $1.5.
PRINTED = (
    r"\$(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?![\d,.'’]*\d|[\s-]*(?:hundred|thousand|million|billion|trillion)\b)"
)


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


def names_only_the_fact(row):
    """Whether each condition word of the phrase leads to the fact that a law fixes.

    An entry sets aside every condition in its phrase. One such as "unless it is a
    foreign trust" is for a pair of cases to show, so no phrase may hold it. This reads
    every condition word, whatever the pair check makes of it in one country's law.
    """
    from . import source_completeness as sc

    text = row["text"]
    cues = sorted(
        cue.span()
        for words in (sc._EXCEPTION_LANGUAGE, sc._APPLICABILITY_LANGUAGE)
        for cue in words.finditer(text)
    )
    ends = [start for start, _end in cues[1:]] + [len(text)]
    for (_start, start), end in zip(cues, ends):
        said = re.split(r"[,;.:(—]", text[start:end])[0].lower().split()
        if not any({w.lower() for w in g} <= set(said) for g in row["operand_words"]):
            return False
    return True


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
            for field in ("citation_path", "excerpt"):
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
                require(names_only_the_fact(row))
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


def places(row, text, cite, excerpt):
    """Where a quote stands in the entry's source, whatever its spaces."""
    pattern = r"\s+".join(map(re.escape, excerpt.split()))
    if not pattern or cite.strip("/").lower() != row["citation_path"].lower():
        return []
    return [m.span() for m in re.finditer(pattern, text)]


def quoting(row, text, rules):
    """The rules that quote words of the phrase, alone or with other text."""
    from . import source_completeness as sc

    start, end = span(row)
    return {
        name
        for name, rule in rules.items()
        for quote in sc._rule_source_excerpts(rule)
        if any(a < end and start < b for a, b in places(row, text, *quote))
    }


def stated_amounts(row, text, payload):
    """Parameters that hold, in every version, the amount that an entry points to.

    Each version quotes the source where it prints that amount, and quotes the law
    that fixes the fact, inside its dates.
    """
    start, end = result_span(row)
    whole = re.compile(PRINTED).match(text, start)
    # A phrase that ends inside an amount, as in "$4,150" of "$4,150,000".
    require(whole and whole.end() == end)

    def prints(source):
        quote = source.get("corpus_citation_path", ""), source.get("excerpt", "")
        return any(a <= start and end <= b for a, b in places(row, text, *quote))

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


def reads_the_fact(row, owners, amounts, rules):
    """Whether a covering rule reads the fixed fact, or the amount that it sets aside.

    The rules here include parameters: one of them can pass such an amount on.
    """
    from . import source_completeness as sc

    todo, seen = set(owners), set()
    while todo:
        name = todo.pop()
        seen.add(name)
        for version in rules[name].get("versions") or ():
            formula = sc._mask_formula_comments(str(version.get("formula")))
            read = set(re.findall(r"[^\W\d]\w*", formula))
            read -= amounts.keys() | owners.keys()
            if any(fits(n, row["operand_words"]) for n in read):
                return True
            todo |= (read & rules.keys()) - seen
    return False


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
        # Each covering rule for money rests on the stated amount.
        owners = {n: r for n, r in owners.items() if r.get("dtype") == "Money"}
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
                owners = here
        elif not any(
            b.start <= span(row)[0] < b.end
            for b in sc.recognize_source_structure(text, corpus_citation_path=cite)
        ):
            # Words before the first child belong to the unit itself, as the
            # pair check reads them. A deferred child still has no owner here.
            owners = {n for n in paths if () in paths[n]}
            if "fixed_by" in row:
                owners = {n for n in paths if paths[n]}
        quoted = quoting(row, text, rules) if "fixed_by" in row else set()
        # The demands for a fixed fact bind each rule of the clause: one that cites
        # only a part of it, and one that quotes it with other text, must not escape.
        owners = set(owners) | quoted
        inputs = {
            i["name"]
            for i in payload.get("inputs", [])
            if isinstance(i, dict) and i.get("name")
        }
        try:
            covering = {n: rules[n] for n in owners}
            read = with_exports(sc, rules, bindings, inputs)
            amounts = None
            if "fixed_by" in row:
                amounts = stated_amounts(row, text, payload)
                named = {rule["name"]: rule for rule in payload["rules"]}
                require(
                    amounts
                    and any(rules[n].get("dtype") == "Money" for n in quoted)
                    and not reads_the_fact(row, covering, amounts, named | read)
                )
            if witness(
                row,
                covering,
                read,
                [c for c in cases or [] if isinstance(c, dict)],
                inputs,
                env,
                elsewhere.union(*(clauses.values() if numeric([row]) else ()))
                - set(owners),
                totals,
                unplaced,
                amounts,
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
                f" For `{row['text']}`, a law fixes the fact, so no pair inside its"
                " dates can show it."
                f" Hold {law['result']} in a parameter that quotes these words. That"
                " parameter, and each rule that cites this clause or a part of it or"
                f" quotes these words, must quote `{law['excerpt']}` of"
                f" {law['citation_path']} in the formula proof of each version. Keep"
                " the start of each version and case, and the end of each version if"
                f" the law has one, within {law['from']} to"
                f" {law['to'] or 'any later date'}. For each version of such a rule"
                f" for Money, show a case whose result moves one way with half of"
                f" {law['result']} and the other way with twice {law['result']}. One of"
                " these rules must quote these words. None may read a value matching"
                f" {words}, also not through other rules or parameters."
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
        if "fixed_by" in row:
            # A finding on another clause says nothing of this one.
            head = " ".join(row["text"].split())[:40]
            found = [i for i in found if head in " ".join(issues[i].split())]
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
