"""Entries for words that only describe an arithmetic step, as "excess (if any) of".

Such words hold a condition word but ask no fact: the step answers it. An entry names
the rule that is the step. The demand for a pair of cases falls away only if all that
touches this rule is known here. An unknown field, sign or quote leaves the demand.
"""

import re
import unicodedata

from .entry_evidence import covers, quotes, sets_something

_NAME = r"[a-z][a-z0-9_]*\b"
_PLACE = r"(?:sub)?(?:section|paragraph|clause) (?:\([0-9A-Za-z]{1,5}\))+"
# Words that can state a condition, whether or not the check reads them as one.
_MORE = "and|are|except|if|is|not|only|or|provided|subject|that|unless|wh[a-z]+|without"
# The printed words, the step, a question about the page and one about the file.
FORMS = {
    "excess_if_any": (
        r"excess \(if any\) of",
        rf"max\(0, ({_NAME}) - ({_NAME})\)|max\(({_NAME}) - ({_NAME}), 0\)",
        "Which amount is taken from which, for whom (each person, each activity or all "
        "together), and what does the page do with the excess: pay it, use it as a "
        "limit, or take it into another step?",
        "Does the file take exactly these two amounts, each whole and not already "
        "limited or netted with another, for the same people, and then use the excess "
        "just as the page says, with no step left out and none added?",
    ),
    "greater_of": (
        rf"\(or, if greater, the(?: (?!(?:{_MORE})\b)[a-z-]+){{1,8}}\)",
        rf"max\(({_NAME}), ({_NAME})\)",
        "Which two amounts does the page compare, and what does it work out from the "
        "greater one: from all of it, or only from the part above another amount?",
        "Does the file compare exactly these two amounts, work out from the greater one "
        "exactly what the page says, and use it nowhere else?",
    ),
    "rounding_applies": (
        rf"If (?:any|the) (?:dollar )?amount(?: in {_PLACE})?(?:, after being increased "
        rf"under {_PLACE},)? is not a multiple of \$([1-9][0-9]*), such amount shall be "
        r"rounded to the next lowest multiple of \$\1\.",
        rf"floor\(({_NAME}) / ({_NAME})\) \* \2",
        "Which amount is rounded, after which steps, and how many times?",
        "Does the file round exactly this whole amount, not the increase alone and no "
        "amount already rounded, down to this multiple, and leave the result as it is?",
    ),
}
_CARRY = "(?:excess)?ifany(?:of)?|ifgreater|isnotamultiple(?:of)?"  # letters alone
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
_TOKEN = rf"\b{_NAME}|\b[0-9]+(?:\.[0-9]+)?\b| / |-(?!>)|[+*(),:]|[<>]=?|[=!]="
_FIELDS = set("name kind entity dtype period unit label description versions".split())
_FIELDS |= {"source", "source_url", "metadata"}
# A number, a yes or no, and a number of people that a rule only hands on.
_NO_AMOUNT = {"parameter": r"[0-9.]+", "Judgment": r"[\s\S]+", "Count": _NAME}
_CITATION = r"[0-9]+ (?:U\.S\.C\.|CFR) [0-9A-Za-z.-]*[0-9A-Za-z](?:\([0-9A-Za-z]+\))*"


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
    """Whether the words are a printed form and the entry names an ordinary rule."""
    step, words = row["step"], " ".join(row["text"].split())
    _require(isinstance(step, dict) and step.keys() == {"form", "rule"})
    _require(re.fullmatch(_NAME, str(step["rule"])) and step["rule"] not in _RESERVED)
    printed, *_ = FORMS.get(str(step["form"]), ("$^",))
    return re.fullmatch(printed, words) and len(_conditions(words)) == 1


def questions(row):
    """What the reviewer of a file has to answer, about the page and about the file."""
    return FORMS[row["step"]["form"]][2:]


def cue(row):
    """The place in the source of the condition word that the step answers."""
    return min(_conditions(row["text"], row["physical_start"]))


def settled(rows, text, branches, payload):
    """The entries whose named rule is the step and nothing else. In doubt none."""
    kept = [r for r in rows if _holds(_is_the_step, r, rows, text, branches, payload)]
    return kept if kept and _holds(_leaves_the_rest, kept, text, branches) else []


def _leaves_the_rest(rows, text, branches):
    """Without the entries' words, every other condition word is read as before."""
    cues, without = set(map(cue, rows)), text
    for a, b in cues:
        without = without[:a] + " " * (b - a) + without[b:]
    for a, b in [(0, len(text)), *((branch.start, branch.end) for branch in branches)]:
        _require(_conditions(without[a:b], a) == _conditions(text[a:b], a) - cues)


def _letters(words):
    """A text in letters and digits alone. A hidden mark is an error."""
    _require("Cf" not in map(unicodedata.category, words))
    return "".join(filter(str.isalnum, words.casefold()))


def _reads(rule, step, words):
    """The names in the formula of a rule in which all is known and as in the step."""
    [version], [first] = rule["versions"], step["versions"]
    _require(rule.keys() <= _FIELDS and version.keys() == {"effective_from", "formula"})
    _require(rule["kind"] == "derived" and rule["dtype"] in ("Money", "Judgment"))
    _require(version["effective_from"] == first["effective_from"])
    for field in ("entity", "period", "unit")[: 3 if rule["dtype"] == "Money" else 2]:
        _require(rule.get(field) == step.get(field))
    formula = re.sub(words, " , ", " ".join(version["formula"].split()))
    names = set(re.findall(rf"\b{_NAME}", formula))
    _require(not re.sub(_TOKEN, "", formula).strip() and not names & _RESERVED)
    _require(not re.search(r"[\w)] ?\(", formula))
    return names


def _is_the_step(row, rows, text, branches, payload):
    from .source_completeness import _rule_cited_source_paths as paths

    unit, name = row["citation_path"], row["step"]["rule"]
    start, end = row["physical_start"], row["physical_start"] + len(row["text"])
    rules = {rule["name"]: rule for rule in payload["rules"]}
    step = rules[name]
    # The file holds nothing unknown, and the words stand by themselves.
    _require(payload.keys() <= {"format", "imports", "inputs", "module", "rules"})
    _require(len(rules) == len(payload["rules"]) and not sets_something(payload))
    _require(re.search(r"(?:^|[\w,;:.)—])\s+$", text[:start]))
    _require(re.match(r"[,;.]?(?:\s+[\w$(“]|\s*$)|—", text[end:]))
    # The rule is the step, sign for sign, and its proof quotes the words.
    _require([r["step"]["rule"] for r in rows].count(name) == 1)
    shape, formula = FORMS[row["step"]["form"]][1], step["versions"][0]["formula"]
    _require(re.fullmatch(shape, formula) and step["dtype"] == "Money")
    _require(len(_reads(step, step, _FEEDS)) == 2)
    found = [q for *at, q in quotes(step) if at == ["versions[0].formula", unit]]
    _require(any(covers(text, quote, start, end, once=True) for quote in found))
    # No other rule quotes the condition. The clause: who cites it or quotes from it.
    inside = [b for b in branches if b.start <= start and end <= b.end]
    own = min(inside, key=lambda branch: branch.end - branch.start)
    first, a, b = (len(_letters(text[:x])) for x in (start, own.start, own.end))
    flat, words, clause = _letters(text), _letters(row["text"]), set()
    carry = [(first + m.start(), first + m.end()) for m in re.finditer(_CARRY, words)]
    for other, rule in rules.items():
        _require(re.fullmatch(rf"{_CITATION}(?:; {_CITATION})*", rule["source"]))
        cited = paths(rule, branches=branches, corpus_citation_path=unit)
        _require(rule["versions"] and (other != name or own.path in cited))
        belongs = any(path[: len(own.path)] == own.path for path in cited)
        for _path, cite, quote in quotes(rule) if other != name else ():
            words = _letters(quote)
            found = [m.start() for m in re.finditer(f"(?={words})", flat)]
            _require(found or not re.search(_CARRY, words))
            ends = [(at, at + len(words)) for at in found]
            _require(not any(x < d and c < y for x, y in ends for c, d in carry))
            _require(re.fullmatch(r"(?:[\w.-]+/)+[\w.-]+", cite, re.ASCII))
            near = unit.startswith(cite) or cite.startswith(unit)
            belongs |= near if not found else any(x < b and a < y for x, y in ends)
        given = [str(v["formula"]) for v in (rule, *rule["versions"]) if "formula" in v]
        plain = _NO_AMOUNT.get(rule["kind"]) or _NO_AMOUNT.get(rule["dtype"])
        if belongs and not (plain and all(re.fullmatch(plain, x) for x in given)):
            clause.add(other)
    # Each amount of the clause reads the step or is read by it, over known rules only.
    reads, feeds = (
        {o: _reads(r, step, w) for o, r in rules.items() if _holds(_reads, r, step, w)}
        for w in (_READS, _FEEDS)
    )
    above, below = {name}, {name}
    for _ in rules:
        above |= {other for other in reads if reads[other] & above}
        below |= {read for other in below for read in feeds.get(other, ())}
    unknown = [rules[other] for other in rules.keys() - reads.keys() - {name}]
    _require(not re.search(rf"{name}\b", str(payload | {"rules": unknown})))
    _require(clause <= above | below & feeds.keys())
