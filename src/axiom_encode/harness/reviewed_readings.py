"""Exact source readings and their replacement case obligations."""

import json
import re
from datetime import date
from decimal import Decimal
from functools import cache, lru_cache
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


# The one form of clause that an entry for a fixed fact can stand for, whole:
# "In the case of any year in which the base amount is zero, the award is $500."
# A condition that ends at a comma needs a result, and the only result before the
# full stop is a printed amount above zero. Up to three words name the amount in the
# condition, so they hold no result of their own ("if the trust files late the credit
# is zero"), and one word names the result. No one owns either amount: "a nonresident's
# base amount" is a second condition, and so is any case other than a year or a month.
# A heading above the condition names the same amount. A capital starts the condition:
# with a small letter it goes on from words above, or from a first "if".
_ARTICLE = "(?:the|any|such|this|that|an?|its|his|her|their|your) "
_WORD = (
    rf"(?!{_ARTICLE}|(?:are|were|be|been|have|had|do|did|shall|must|may|"
    r"might|can|could|will|would|should|and|or|but|nor|not|no|only|if|when|where|"
    r"unless|until|except|which|who|whom|whose|than|of|for|in|under|to|by|from|with|"
    r"without|on|at|never|rarely|seldom|hardly|"
    r"paid|left|made|held|got|gets|took|gave|kept|lost|sold|spent) )[a-z-]+"
)
# A word before the last can be a verb if it ends in "-s" ("is", "files"), and a word
# after the first if it ends in "-ed" ("filed").
_NAME = (
    rf"(?:{_WORD}|{_WORD}(?<![^s]s) "
    rf"(?:{_WORD}(?<![^s]s)(?<!ed) )?{_WORD}(?<!ed))"
)
# Words for what a person gets. "The minimum is $500" gives no one $500.
_RESULT = (
    "(?:allowance|amount|award|benefit|credit|deduction|exemption|grant|payment|"
    "rebate|refund|supplement)"
)
# No label fits two of these, so a text that fails is not read again and again.
_LABELS = r"(?:\((?:\d{1,3}[A-Za-z]?|[A-Za-z]{1,2}|[ivx]{3,5}|[IVX]{3,5})\))"
_SECTION = rf"under section \d+[A-Za-z]*{_LABELS}*"
_ABOVE_ZERO = r"\$(?=[\d,.]*[1-9])\d[\d,]*(?:\.\d+)?"
_ZERO_ONLY_IN_CONDITION = re.compile(
    rf"(?:{_LABELS} )*"
    rf"(?:Years when (?:personal )?(?P<same>(?:[a-z-]+ ){{1,3}})is zero (?:{_LABELS} )*)?"
    r"(?:In general )?"
    r"(?:In the case of any (?:(?:taxable|calendar|fiscal) )?(?:year|month) in which|If) "
    rf"(?(same)(?={_ARTICLE}(?P=same)(?:under|is) ))"
    rf"{_ARTICLE}(?P<fact>{_NAME}) "
    rf"(?:(?P<cited>{_SECTION}) )?is zero,(?: then)? "
    rf"(?:{_ARTICLE}{_RESULT} (?:is|shall be) (?P<given>{_ABOVE_ZERO})|"
    r"(?:section|subsection|paragraph|subparagraph|clause|subclause)"
    rf" (?:\d+[A-Za-z]*)?{_LABELS}* shall be "
    rf"applied by substituting “(?P<put>{_ABOVE_ZERO})” for “{_ARTICLE}(?P=fact)(?: (?P=cited))?”)\."
)
# A colon or a dash can open a list for one case alone: "In the case of a foreign trust:
# (1) …. (2) If the base amount is zero, …".
_LEAD_IN_MARK = r"(?:[:\uff1a\u2010-\u2015\u2212]|(?<!\w)-|-(?!\w))"


def zero_form(text):
    """The words that name the zero amount in a whole clause of that form, and its result."""
    clause = _ZERO_ONLY_IN_CONDITION.fullmatch(" ".join(text.split()))
    if clause is None:
        return None
    return frozenset(re.split("[ -]", clause["fact"])), clause["given"] or clause["put"]


def stands_alone(row, text):
    """Whether no lead-in above an entry's clause can add a condition to it.

    A full stop or nothing stands right above it, and no colon or dash anywhere above.
    A list (I), (II) is no obstacle to a clause labelled with a number or a small
    letter: it stands inside such a clause, so it ended with an earlier one. A sentence
    that limits the clause is for the reviewer of the entry.
    """
    above = text[: row["physical_start"]].rstrip()
    outer = re.match(r"\((?:\d+|[a-z]|[ivx]+)\) ", row["text"])
    mark = _LEAD_IN_MARK + (r"(?!\s*\(I\) )" if outer else "")
    return (not above or above.endswith(".")) and not re.search(mark, above)


def related(one, other):
    """Whether two citation paths are the same, or one stands inside the other."""
    a, b = (path.strip("/").lower().split("/") for path in (one, other))
    return a[: len(b)] == b[: len(a)]


def names_the_fact_alone(row):
    """Whether a phrase has the one form that an entry for a fixed fact can stand for.

    It is a whole clause. Its only condition is that the amount in the operand words is
    zero, and its only result is the amount in the entry. So an entry can't set aside
    another condition, or turn a clause round that gives nothing. The law that fixes
    the fact is another text, not one above or below this one: a clause can't settle its
    own condition.
    """
    law = row["fixed_by"]
    named, printed = zero_form(row["text"]) or ((), None)
    return (
        printed == law["result"]
        and any(set(group) == named for group in row["operand_words"])
        and not related(law["citation_path"], row["citation_path"])
    )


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
        author, reviewer = (
            " ".join(row[field].split()).casefold() for field in ("author", "reviewer")
        )
        require(author != reviewer)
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
        if reviewer == registry.PENDING_REVIEWER:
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
            require(not result or names_the_fact_alone(row))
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


def quotes(rule, version):
    """The sources that the formula proof of one version quotes, one by one."""
    proof = rule.get("metadata", {}).get("proof", rule.get("proof", {}))
    for a in proof.get("atoms", []):
        if a.get("path") == f"versions[{version}].formula":
            yield a.get("source", {})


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
                and (
                    # For a fixed fact the quote is the excerpt and no more: other
                    # words around it can turn it round.
                    law["excerpt"].split() == source.get("excerpt", "").split()
                    if "result" in law
                    else law["excerpt"] in source.get("excerpt", "")
                )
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


@lru_cache(maxsize=8)
def spaced(text):
    """The text with single spaces, and where each of its characters stood."""
    words = [m.span() for m in re.finditer(r"\S+", text)]
    offsets = [i for a, b in words for i in range(a, b + 1)]
    return " ".join(text[a:b] for a, b in words), offsets


def places(text, excerpt):
    """Where a quote stands in the entry's source, whatever its spaces."""
    flat, offsets = spaced(text)
    quote = " ".join(excerpt.split())
    found, at = [], flat.find(quote) if quote else -1
    while at >= 0:
        end = at + len(quote)
        found.append((offsets[at], offsets[end - 1] + 1))
        at = flat.find(quote, end)
    return found


def quoting(row, text, rules):
    """The rules that quote words of the phrase, alone or with other text.

    The quote can cite the entry's source, a part of it, or a text that holds it.
    """
    from . import source_completeness as sc

    start, end = span(row)
    return {
        name
        for name, rule in rules.items()
        for cite, quote in sc._rule_source_excerpts(rule)
        if related(cite, row["citation_path"])
        and any(a < end and start < b for a, b in places(text, quote))
    }


def stated_amounts(row, text, payload):
    """Parameters that hold, in every version, the amount that an entry points to.

    Each version quotes the source where it prints that amount. So the parameter is
    one that quotes the phrase, and `evaluate` holds it to the fixing law.
    """
    result = row["fixed_by"]["result"]
    amount = Decimal(result.strip("$").replace(",", ""))
    start = row["physical_start"] + row["text"].index(result)
    end = start + len(result)

    def prints(source):
        cite = source.get("corpus_citation_path", "")
        return cite.strip("/").lower() == row["citation_path"].lower() and any(
            a <= start and end <= b for a, b in places(text, source.get("excerpt", ""))
        )

    return {
        rule["name"]: rule
        for rule in payload["rules"]
        if rule.get("kind") == "parameter"
        and rule.get("versions")
        and all(
            re.fullmatch(r"\d+(?:\.\d+)?", str(v.get("formula")).strip())
            and Decimal(str(v["formula"]).strip()) == amount
            and any(map(prints, quotes(rule, i)))
            for i, v in enumerate(rule["versions"])
        )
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


def gives(amounts, owners, cases):
    """Whether each rule of the clause for an amount is the stated amount, and no more.

    Its formula is the name of the parameter, or of another such rule. A factor, an
    addition, a limit or a condition can each make it another amount. A case in each
    version asserts the amount, and no case asserts another. A yes-or-no rule or a
    relation gives no amount.
    """
    from . import source_completeness as sc

    owners = {
        name: rule
        for name, rule in owners.items()
        if rule.get("kind") != "derived_relation"
        and str(rule.get("dtype")).casefold() != "judgment"
    }
    same = set(amounts)
    while True:
        more = {
            name
            for name, rule in owners.items()
            if rule["versions"]
            and {
                sc._mask_formula_comments(str(v.get("formula"))).strip()
                for v in rule["versions"]
            }
            <= same
        } - same
        if not more:
            break
        same |= more
    if not owners.keys() <= same:
        return False
    amount = float(next(iter(amounts.values()))["versions"][0]["formula"])
    for name, rule in owners.items():
        shown = set()
        for case in cases:
            asserted = sc._test_case_asserted_output_value(case, name)
            data = sc._case_input_formula_environment(case)
            if (
                asserted is sc._UNRESOLVED_CONDITION_VALUE
                or not isinstance(data, dict)
                or not data.keys().isdisjoint(same)
            ):
                continue
            if not sc._asserted_formula_runtime_values_equal(rule, amount, asserted):
                return False
            shown.add(sc._selected_rule_formula_version_index(rule, case))
        if not shown >= set(range(len(rule["versions"]))):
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
        if "fixed_by" in row and not stands_alone(row, text):
            # No evidence can meet such an entry, so it gives no steps either.
            continue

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
            listed = [c for c in cases or [] if isinstance(c, dict)]
            if "fixed_by" in row:
                amounts = stated_amounts(row, text, payload)
                named = {rule["name"]: rule for rule in payload["rules"]}
                parameters = {
                    n: r for n, r in named.items() if r.get("kind") == "parameter"
                }
                bound = {n: named[n] for n in quoting(row, text, parameters)}
                require(
                    len(named) == len(payload["rules"])
                    and any(
                        rules[n].get("dtype") == "Money"
                        and rules[n].get("kind") != "derived_relation"
                        for n in quoted
                    )
                    and replacement(row["fixed_by"], bound | covering, listed)
                    and not reads_the_fact(row, covering, amounts, named | read)
                    and gives(amounts, covering, listed)
                )
                accepted.append(row)
                continue
            if witness(
                row,
                covering,
                read,
                listed,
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
                " parameter, each other parameter that quotes these words, and each rule"
                f" that cites this clause or a part of it or quotes these words, must quote"
                f" exactly `{law['excerpt']}` of {law['citation_path']} in the formula proof of each version. Keep"
                " the start of each version and case, and the end of each version if"
                f" the law has one, within {law['from']} to"
                f" {law['to'] or 'any later date'}. The formula of each such rule for an"
                " amount is the name of that parameter alone, or of another such rule."
                f" Assert {law['result']} for it in a case for each version. One of"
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
            # Only for this clause.
            listed = sc._bounded_source_feedback_excerpt(row["text"], limit=220)
            found = [i for i in found if f"]: `{listed}`" in issues[i]]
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
    if any(
        row["reading"] == "fixed_by_law"
        and (row["physical_start"], row["text"]) == (branch.start, branch.text)
        for row in rows
    ):
        # The phrase is the whole clause, in the one form that holds no other condition
        # and no other result that a pair could show.
        return False
    remaining = residual(branch, text, rows)
    return remaining == branch.text or bool(
        sc._source_exception_or_applicability_matches(remaining)
    )
