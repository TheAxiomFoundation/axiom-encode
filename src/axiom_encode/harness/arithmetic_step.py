"""Entries for words that only describe an arithmetic step, as "excess (if any) of".

Such words hold a condition word but ask no fact: the step answers it. An entry names
the rule that is the step. The demand for a pair of cases falls away only if all that
touches this rule is known here. An unknown field, sign or quote leaves the demand.
"""

import re
import unicodedata

from .entry_evidence import covers, quotes, sets_something

_NAME = r"[a-z][a-z0-9_]*\b"
# Words that can state a condition, whether or not the check reads them as one.
_MORE = "and|are|except|if|is|not|only|or|provided|subject|that|unless|wh[a-z]+|without"
_WORD = rf"(?!(?:{_MORE})\b)[a-z]+(?:-[a-z]+)*"
# The printed words, the two ways to write the step, and what a reviewer answers.
FORMS = {
    "excess_if_any": (
        r"excess \(if any\) of",
        ("max(0, {} - {})", "max({} - {}, 0)"),
        "Which amount is taken from which, for whom (each person, each activity or all "
        "together), and what does the page do with the excess: pay it, use it as a "
        "limit, or take it into another step?",
        "Does the file take exactly these two amounts, each whole and not already "
        "limited or netted with another, for the same people, and then use the excess "
        "just as the page says, with no step left out and none added?",
    ),
    "greater_of": (
        rf"\(or, if greater, the(?: {_WORD}){{1,8}}\)",
        ("max({}, {})", "max({1}, {0})"),
        "Which two amounts does the page compare, and what does it work out from the "
        "greater one: from all of it, or only from the part above another amount?",
        "Does the file compare exactly these two amounts, work out from the greater one "
        "exactly what the page says, and use it nowhere else?",
    ),
}
# Nothing here shows that a result depends on the step, so this comes first.
_USE = (
    "Does each result that the file gives for these words really use the step, in every "
    "case? Name a case in which another result of the step changes it. The check "
    "doesn't establish this."
)
_IMPORT = (
    "Does a rule only hand on an imported result as one of the two amounts? Then look at "
    "the import behind the name: is it the page's amount?"
)
_CARRY = "(?:excess)?ifany(?:of)?|ifgreater"  # letters alone
# The engine's words and functions can't be names of rules.
_RESERVED = set(
    "abs all amend and any calendar_years_to_months ceil count count_over_periods "
    "count_where date_add_days date_add_months date_add_years days_between elif else "
    "entity exactly_one exists false floor from if input_for_year len match max "
    "max_over_periods max_where min min_over_periods min_where not only only_related or "
    "period_end period_start round sum sum_over_periods sum_top_n_over_periods sum_where "
    "to true".split()
)
# What a rule that reads the step may use, and what a rule that the step reads.
_READS = r"\b(?:if|elif|else|(?:max|min)(?= ?\())\b"
_FEEDS = rf"{_READS}|\b(?:and|or|not|floor(?= ?\())\b|[\[\]]"
_TOKEN = rf"\b{_NAME}|\b[0-9]+(?:\.[0-9]+)?\b| / |[-+*(),:]|[<>]=?|[=!]="
_FIELDS = set("name kind entity dtype period unit label description versions".split())
_FIELDS |= {"metadata", "source", "source_url"}
# A number, a yes or no, and a number of people that a rule only hands on.
_NO_AMOUNT = {"parameter": r"[0-9.]+", "Judgment": r"[\s\S]+", "Count": _NAME}
_SECTION = r"[0-9]+[A-Za-z]{0,2}(?:\.[0-9]+)?"
_CITATION = rf"[0-9]+ (?:U\.S\.C\.|CFR) {_SECTION}(?:\([0-9A-Za-z]+\))*"
# The only signs that can stand beside the words.
_BEFORE = r"[A-Za-z0-9,;:.)—][ \n]+$"
_AFTER = r"[,;.]?(?:[ \n]+[A-Za-z0-9$(“]|[ \n]*$)|—(?:[ \n]+[A-Za-z0-9(]|\()"


def _require(known):
    if not known:
        raise ValueError("not a step that is known here")


def _holds(check, *args):
    """Whether a check ends without an error. In every doubt it ends with one."""
    try:
        check(*args)
    except Exception:
        return False
    return True


def _conditions(words, start=0):
    """The places of the condition words that main's check reads in a text."""
    from .source_completeness import _source_exception_or_applicability_matches as read

    return {(start + match.start(), start + match.end()) for match in read(words)}


def valid(row):
    """Whether the words are a printed form and the entry names three ordinary rules."""
    step, words = row["step"], " ".join(row["text"].split())
    _require(isinstance(step, dict) and step.keys() == {"form", "rule", "amounts"})
    names = [str(name) for name in (step["rule"], *step["amounts"])]
    _require(isinstance(step["amounts"], list) and len(set(names)) == len(names) == 3)
    for name in names:
        _require(re.fullmatch(_NAME, name) and name not in _RESERVED)
    printed, *_ = FORMS.get(str(step["form"]), ("$^",))
    return re.fullmatch(printed, words) and len(_conditions(words)) == 1


def questions(row):
    """What the reviewer of a file has to answer, first on the use of the step."""
    return [_USE, *FORMS[row["step"]["form"]][2:], _IMPORT]


def cue(row):
    """The place in the source of the condition word that the step answers."""
    return min(_conditions(row["text"], row["physical_start"]))


def leaves_more(rows, text, start, words):
    """Whether a passage with an entry's words holds another condition word as well.

    It's read in the whole text and by itself, never with the entry's words cut out.
    """
    cues = {cue(row) for row in rows if row["reading"] == "arithmetic_step"}
    end, found = start + len(words), _conditions(words, start)
    found |= {(a, b) for a, b in _conditions(text) if start <= a and b <= end}
    return bool(cues & found) and not found <= cues


def settled(rows, text, branches, payload):
    """The entries whose named rule is the step and nothing else. In doubt none."""
    kept = [r for r in rows if _holds(_is_the_step, r, rows, text, branches, payload)]
    clauses = [_clause(row, branches) for row in kept]
    more = [leaves_more(kept, text, c.start, text[c.start : c.end]) for c in clauses]
    return [] if any(more) else kept


def _clause(row, branches):
    """The smallest marked provision that holds the entry's words."""
    start, end = row["physical_start"], row["physical_start"] + len(row["text"])
    inside = [b for b in branches if b.start <= start and end <= b.end]
    return min(inside, key=lambda branch: branch.end - branch.start)


def _letters(words):
    """A text in letters and digits alone. A letter that isn't Latin is an error."""
    for sign in words:
        latin = sign.isascii() or unicodedata.name(sign, "").startswith("LATIN ")
        _require(latin or unicodedata.category(sign)[0] in "PSZ")
    return "".join(filter(str.isalnum, words.casefold()))


def _reads(rule, step, words):
    """The names in the formula of a rule in which all is known and as in the step."""
    from . import source_completeness as sc

    [version], [first] = rule["versions"], step["versions"]
    _require(rule.keys() <= _FIELDS and version.keys() == {"effective_from", "formula"})
    _require(rule["kind"] == "derived" and rule["dtype"] in ("Money", "Judgment"))
    _require(version["effective_from"] == first["effective_from"])
    unit = {"unit": step.get("unit")} if rule["dtype"] == "Judgment" else {}
    for field in ("entity", "period", "unit"):
        _require((unit | rule).get(field) == step.get(field))
    formula = " ".join(version["formula"].split())
    if rule["dtype"] == "Judgment":  # The opposite of one other yes or no.
        formula = re.sub(rf"^not (?={_NAME}$)", "", formula)
    formula = re.sub(words, " , ", formula)
    names = set(re.findall(rf"\b{_NAME}", formula))
    _require(not re.sub(_TOKEN, "", formula).strip() and not names & _RESERVED)
    _require(not re.search(r"[\w)] ?\(", formula))
    parts = sc._formula_expression_texts(version["formula"])
    _require(all(map(sc._formula_leaf_has_executable_syntax, parts)))
    return names


def _named(name, value):
    """Whether a name stands anywhere in a part of the file, also behind a line end."""
    return re.search(rf"(?:\b|\\(?:u....|x..|.)){name}\b", str(value))


def _is_the_step(row, rows, text, branches, payload):
    from .source_completeness import _rule_cited_source_paths as paths

    unit, own, name = row["citation_path"], _clause(row, branches), row["step"]["rule"]
    start, end = row["physical_start"], row["physical_start"] + len(row["text"])
    rules = {rule["name"]: rule for rule in payload["rules"]}
    step = rules[name]
    # The file holds nothing unknown, and the words stand by themselves.
    _require(payload.keys() <= {"format", "imports", "inputs", "module", "rules"})
    _require(len(rules) == len(payload["rules"]) and not sets_something(payload))
    _require(re.search(_BEFORE, text[:start]) and re.match(_AFTER, text[end:]))
    # The rule is the step, sign for sign, of two amounts. Each is an amount of its own,
    # or an imported one that a rule hands on.
    _require([r["step"]["rule"] for r in rows].count(name) == 1)
    shapes = [s.format(*row["step"]["amounts"]) for s in FORMS[row["step"]["form"]][1]]
    _require(step["versions"][0]["formula"] in shapes and step["dtype"] == "Money")
    _reads(step, step, _READS)
    imported, origins = str(payload.get("imports")), []
    for amount in row["step"]["amounts"]:
        versions = rules[amount]["versions"] if amount in rules else []
        only = {re.sub(r"#.*|[\s()]", "", str(v.get("formula"))) for v in versions}
        only = {formula for formula in only if re.fullmatch(_NAME, formula)}
        for handed_on in only:
            _require(re.search(rf"#{handed_on}\b", imported) and handed_on not in rules)
            _require(not _named(handed_on, payload.get("inputs")))
        origins += only or {amount}
    _require(len(set(origins)) == len(origins))
    proof = [q for *at, q in quotes(step) if at == ["versions[0].formula", unit]]
    _require(any(covers(text, quote, start, end, once=True) for quote in proof))
    # Only the step quotes the condition, and it quotes the whole. The clause: who cites
    # it or quotes from it.
    first, a, b = (len(_letters(text[:x])) for x in (start, own.start, own.end))
    flat, whole, clause = _letters(text), _letters(row["text"]), set()
    carry = [(first + m.start(), first + m.end()) for m in re.finditer(_CARRY, whole)]
    for other, rule in rules.items():
        _require(re.fullmatch(rf"{_CITATION}(?:; {_CITATION})*", rule["source"]))
        cited = paths(rule, branches=branches, corpus_citation_path=unit)
        _require(rule["versions"] and (other != name or own.path in cited))
        belongs = any(path[: len(own.path)] == own.path for path in cited)
        for _path, cite, quote in quotes(rule):
            _require(re.fullmatch(r"(?:[\w.-]+/)+[\w.-]+", cite, re.ASCII))
            words = _letters(quote)
            near = unit.startswith(cite) or cite.startswith(unit)
            found = [m.start() for m in re.finditer(f"(?={words})", flat)]
            _require(found or not near and not re.search(_CARRY, words))
            for x, y in [(at, at + len(words)) for at in found]:
                holds = other == name and x <= first and first + len(whole) <= y
                _require(holds or not any(x < d and c < y for c, d in carry))
                belongs |= x < b and a < y
        given = [str(v["formula"]) for v in (rule, *rule["versions"]) if "formula" in v]
        plain = _NO_AMOUNT.get(rule["kind"]) or _NO_AMOUNT.get(rule["dtype"])
        if belongs and not (plain and all(re.fullmatch(plain, x) for x in given)):
            clause.add(other)
    # Each amount of the clause reads the step or is read by it, over known rules only.
    # No unknown rule names the step or a rule that reads it.
    reads, feeds = (
        {o: _reads(r, step, w) for o, r in rules.items() if _holds(_reads, r, step, w)}
        for w in (_READS, _FEEDS)
    )
    above, below = {name}, {name}
    for _ in rules:
        above |= {other for other in reads if reads[other] & above}
        below |= {read for other in below for read in feeds.get(other, ())}
    unknown = [rules[other] for other in rules.keys() - reads.keys() - {name}]
    _require(not _named(name, payload | {"rules": unknown}))
    _require(not any(_named(reader, unknown) for reader in above))
    _require(clause <= above | below & feeds.keys())
