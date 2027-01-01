"""Read printed marginal tax schedules, and find the rules that carry them.

A schedule proves itself by exact arithmetic. A rule carries a schedule when it
quotes text that only this schedule has and, run at one income after another,
gives the printed tax at every one of them. How the rule writes the schedule (a
chain of conditions, a sum over brackets, tables keyed by a bracket number)
doesn't matter.
"""

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, localcontext

Span = tuple[int, int]
# Bound token precision so arithmetic and scanning cost stay bounded per row.
_M = r"\$(?:\d{1,3}(?:,\d{3}){1,4}|\d{1,15})(?:\.\d{2})?"
_ROW = re.compile(
    rf"\b(?:Not\s+over\s+({_M})\s+(\d{{1,3}})%\s+of\s+the\s+taxable\s+income\b"
    rf"|Over\s+({_M})\s+(?:but\s+not\s+over\s+({_M})\s+)?({_M})\s+plus\s+"
    rf"(\d{{1,3}})%\s+of\s+the\s+excess\s+over\s+({_M})(?!\w|[.,]\d))"
)
# The U.S. Code prints such a table with two column heads and one line per bracket.
_LAW_HEADS = re.compile(
    r"^\| (If taxable income is: +\| The tax is: +\|\n\| -+ \| -+) \|\n", re.M
)
_LAW_ROW = re.compile(
    rf"(?<=\| )(?:Not over ({_M}) \| (\d{{1,3}})% of taxable income"
    rf"|Over ({_M}) (?:but not over ({_M}) )?\| ({_M}), plus "
    rf"(\d{{1,3}})% of the excess over ({_M}))(?=\. \|(?:\n|\Z))"
)
# The page ends with it. Text after it, also a new paragraph, can change the tax.
_LAW_END = re.compile(r"\s*\Z")
# Words such as `, but not more than $5,000` belong to the row before them.
_RUNS_ON = re.compile(r"\s*(?:,|[a-z]+(?![a-z.)])|\((?!\w{1,5}\)))")
_TITLE = re.compile(r"\bTABLE\s+\d+\b")
_COLUMNS = re.compile(r"If\s+Taxable\s+Income\s+Is:\s+The\s+Tax\s+Is:\s*\Z")


@dataclass(frozen=True)
class Row:
    span: Span
    lower: Decimal | None
    upper: Decimal | None
    base: Decimal
    rate: Decimal
    bounds: tuple[Span, ...]

    def tax(self, value):
        return (self.base + self.rate * (value - (self.lower or 0))).normalize()


@dataclass(frozen=True)
class Schedule:
    span: Span
    heading: Span | None
    rows: tuple[Row, ...]
    # `If Taxable Income Is: The Tax Is:` heads two columns. It's no condition.
    columns: Span | None = None

    def row(self, value):
        """The row that taxes this income. A shared bound ends the lower row."""
        return next(r for r in self.rows if r.upper is None or value <= r.upper)


def _amount(token):
    return Decimal(token[1:].replace(",", "")) if token else None


def _read(run, heading, columns):
    if len(run) < 3 or _RUNS_ON.match(run[-1].string, run[-1].end()):
        return
    rows = []
    for i, m in enumerate(run):
        first, pct, low, high, base, rate, excess = m.groups()
        row = Row(
            m.span(),
            _amount(low),
            _amount(first or high),
            _amount(base) or Decimal(0),
            Decimal(pct or rate) / 100,
            tuple(
                (m.start(k) + 1 - m.start(), m.end(k) - m.start())
                for k in (1, 3, 4)
                if m[k] and (k != 3 or i == 0)
            ),
        )
        if (
            row.lower != _amount(excess)
            or (row.upper is None) != (i == len(run) - 1)
            or (row.upper is not None and row.upper <= (row.lower or 0))
            or (
                i
                and (
                    row.lower is None
                    or row.lower != rows[-1].upper
                    or row.rate <= rows[-1].rate
                    or row.base != rows[-1].tax(row.lower)
                )
            )
        ):
            return
        rows.append(row)
    yield Schedule(
        (heading[0] if heading else run[0].start(), run[-1].end()),
        heading,
        tuple(rows),
        columns,
    )


_ORDINARY = ContextVar("ordinary_reading", default=False)


@contextmanager
def ordinary_reading():
    """Read a printed schedule like any other text."""
    token = _ORDINARY.set(True)
    try:
        yield
    finally:
        _ORDINARY.reset(token)


def _law_tables(text):
    """The table that ends a page as the U.S. Code prints it: the two heads, then only
    whole rows."""
    for heads in _LAW_HEADS.finditer(text):
        run = []
        end = heads.end()
        while match := _LAW_ROW.match(text, end + len("| ")):
            run.append(match)
            end = match.end() + len(". |\n")
        # It starts at the first dollar.
        if run and run[0][1] and _LAW_END.match(text, end):
            with localcontext(prec=32):
                yield from _read(run, None, heads.span(1))


def schedules(text: str) -> tuple[Schedule, ...]:
    """Validate maximal runs as a whole. Each intervening gap is scanned once."""
    if _ORDINARY.get():
        return ()
    result = []
    run = []
    heading = columns = None
    end = 0
    for match in _ROW.finditer(text):
        gap = text[end : match.start()]
        if not run or gap.strip():
            with localcontext(prec=32):
                result.extend(_read(run, heading, columns))
            run = []
            heading = columns = None
            if words := _COLUMNS.search(gap):
                columns = (end + words.start(), end + len(gap.rstrip()))
                for title in _TITLE.finditer(gap):
                    stop = len(gap[: words.start()].rstrip())
                    heading = (end + title.start(), end + stop)
        run.append(match)
        end = match.end()
    with localcontext(prec=32):
        result.extend(_read(run, heading, columns))
    result.extend(_law_tables(text))
    return tuple(result)


def _printed(text, span):
    return " ".join(text[slice(*span)].split())


def _quotable(text, table):
    """The words that can name a table: its title, or a whole row."""
    spans = [table.heading] if table.heading else []
    return [_printed(text, span) for span in (*spans, *(r.span for r in table.rows))]


def owners(text, tables, excerpts):
    """Yield the tables that each excerpt names. It starts with a table's title or
    a whole row and ends inside this table, or it has a title or a whole row that is
    printed nowhere else on the page, also not in a damaged table."""
    page = " ".join(text.split())
    for version, quote in excerpts:
        words = " ".join(quote.split())
        if page.count(words) != 1:
            continue
        for index, table in enumerate(tables):
            names = _quotable(text, table)
            starts = tuple(f"{w} " for w in names)
            if (
                words in _printed(text, table.span) and f"{words} ".startswith(starts)
            ) or any(w in words and page.count(w) == 1 for w in names):
                yield version, index


def proof_text(text, table):
    """The shortest words to quote: the title, or a row printed only here."""
    page = " ".join(text.split())
    return next((w for w in _quotable(text, table) if page.count(w) == 1), None)


# Words that don't say for whom a schedule is printed.
_GENERIC = frozenset(
    "a amount an and are as by federal file filed filer filing for has if in "
    "individual is of on or person return status tax taxpayer the unit who with".split()
)
_CLASSES = frozenset(
    "estate head household joint married separate spouse surviving trust "
    "unmarried".split()
)
# Amounts and ratios that aren't the tax itself, by the noun that ends the name.
_OTHER_NOUNS = frozenset(
    "allowance band benefit bracket credit credits deduction deductions exemption "
    "interest last next payment payments penalty previous prior rate rates rebate "
    "refund withheld withholding".split()
)
_AFTER_NOUN = re.compile(
    r"_(?:after|at|before|by|excluding|for|from|in|on|other|over|per|to|under|"
    r"with|without)(?:_|$).*"
)
_AFTER_CREDITS = re.compile(r"_(?:after|less|net_of)_(?:\w+_)?credits?(?:_|$)")
_NOT_THE_TAX = "isn't named as the tax, and the table's column says `The Tax Is`"
# Filing statuses as the forms abbreviate them.
_SHORT = {
    "hoh": ("head", "household"),
    "mfj": ("joint", "married"),
    "mfs": ("married", "separate"),
    "qss": ("spouse", "surviving"),
}
_KEYWORDS = frozenset(
    "_ and ceil else false floor holds if match max min not not_holds or true".split()
)


def _words(name):
    found = set()
    for word in re.findall(r"[a-z]+", str(name).lower()):
        if word in _GENERIC or word in _SHORT:
            found.update(_SHORT.get(word, ()))
            continue
        if word.endswith("ly"):
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word not in _GENERIC:
            found.add("unmarried" if word == "single" else word)
    return frozenset(found)


def masked_title(title):
    """Blank a title's numbering, where a dash is no minus sign."""
    return re.sub(
        r"\b(?:TABLE\s+\d+|Section\s+[\w()]+)(?:\s*[-–—])?",
        lambda m: " " * len(m[0]),
        title,
    )


def _class_words(text, table):
    """The words of a title that say for whom the schedule is printed."""
    if not table.heading:
        return frozenset()
    title = masked_title(_printed(text, table.heading))
    return _words(re.sub(r"\bother than\b[^()]*", " ", title, flags=re.I))


def _table_number(name):
    match = re.search(r"(?:^|_|\b)table[_\s]+(\d+)(?=_|\b)", str(name), re.I)
    return int(match[1]) if match else None


def _names_the_tax(name):
    """The column says `The Tax Is`: no rate, credit or other amount will do."""
    name = name.lower()
    words = set(_AFTER_NOUN.sub("", name).split("_"))
    return bool(
        words & {"tax", "taxes"}
        and not words & _OTHER_NOUNS
        and not _AFTER_CREDITS.search(name)
    )


def _contradiction(name, index, classes, numbers):
    """Say how a rule's name contradicts a table's title."""
    if not _words(name) & _CLASSES <= classes[index]:
        return "is named for taxpayers that no title on this page gives this table"
    number = _table_number(name)
    if number not in (None, numbers[index]) and (numbers[index] or number in numbers):
        return "is named for another table"
    return None


def _is_income(name):
    """The column says `If Taxable Income Is`: no other amount will do."""
    return _words(name) == {"taxable", "income"} and "tax" not in name.split("_")


def _value_tables(parameters):
    """Number tables written as `values:`, which the case environment leaves out."""
    found = {}
    for name, rule in parameters.items():
        match rule.get("versions"):
            case [{"values": dict() as values}]:
                found[name] = values
    return found


class _Replay:
    """One rule under one case, run again with other inputs."""

    def __init__(self, sc, name, rules, environment, case):
        self.sc, self.rule, self.case = sc, rules[name], case
        self.environment = environment
        # What the formula reads, also through its helper rules.
        self.inputs, self.numbers, self.helpers = set(), set(), {}
        constants = sc._formula_environment_for_case(environment, case)
        seen, pending = {name}, [name]
        while pending:
            text = sc._mask_formula_strings_and_comments(
                sc._rule_formula_text_for_case(rules[pending.pop()], case) or ""
            )
            self.numbers.update(
                Decimal(n.replace("_", ""))
                for n in re.findall(r"(?<![\w.])\d[\d_]*(?:\.\d+)?", text)
            )
            for word in set(sc._FORMULA_IDENTIFIER.findall(text)) - _KEYWORDS - seen:
                seen.add(word)
                if word in rules:
                    self.helpers[word] = rules[word]
                    pending.append(word)
                elif word in constants:
                    value = constants[word]
                    for item in value.values() if isinstance(value, dict) else [value]:
                        number = sc._rulespec_runtime_decimal(item)
                        if number is not None:
                            self.numbers.add(number)
                else:
                    self.inputs.add(word)

    def given(self, name):
        """The case's own value of this input."""
        for key, value in self.case["input"].items():
            if name in self.sc._input_key_names(key):
                return value
        return None

    def tax(self, held):
        """The rule's result with these inputs, or None when it has none."""
        sc = self.sc
        kept = {
            key: value
            for key, value in self.case["input"].items()
            if not sc._input_key_names(key) & set(held)
        }
        replay = {**self.case, "input": {**kept, **held}}
        execution = sc._case_formula_execution(
            self.rule,
            replay,
            formula_environment=self.environment,
            dependency_environment=sc._case_dependency_environment(
                self.helpers,
                replay,
                formula_environment=self.environment,
                require_asserted_value=False,
            ),
        )
        if execution is None:
            return None
        return sc._rulespec_runtime_decimal(
            sc._formula_execution_runtime_value(execution)
        )


def _difference(table, run, gates, amount):
    """Say where a rule leaves the printed tax as this amount runs through the
    table: at each bound and each number that the rule uses, a cent to either side
    of them, and in the middle of each row. A change of course at a number that the
    rule computes is only seen when one of these amounts meets it."""
    first = table.rows[0]
    low = first.lower or Decimal(0)
    ends = sorted({Decimal(0), low, *(r.upper or Decimal(10**9) for r in table.rows)})
    points = {(a + b) // 2 for a, b in zip(ends, ends[1:])}
    cent = Decimal("0.01")
    points.update(p + d for p in (*ends, *run.numbers) for d in (-cent, 0, cent))
    # Whole dollars first: a finding that names one is easier to check.
    for x in sorted(points, key=lambda p: (p != p.to_integral_value(), p)):
        # The first bound of a continued table is left to the cases.
        if x < 0 or x == first.lower:
            continue
        got = run.tax({**gates, amount: x})
        result = "no result" if got is None else f"{got:f}"
        gives = f"gives {result} at `{amount}` {x:f}"
        if x >= low:
            tax = table.row(x).tax(x)
            if got != tax:
                return f"{gives}, where the table gives {tax:f}"
        # The rows before this page aren't printed here and nothing is asked for
        # them. But they have lower rates and they end at the printed base.
        elif got is not None and (
            got < 0
            or got * low > first.base * x
            or got <= first.base - first.rate * (low - x)
        ):
            return (
                f"{gives}, below the first row this page prints; give no result "
                "there, or add the rows before it"
            )
    if (run.tax({**gates, amount: Decimal(-1)}) or 0) > 0:
        return f"gives a tax at `{amount}` -1"
    if gates:
        off = dict.fromkeys(gates, False)
        if any(run.tax({**off, amount: r.lower + 1}) for r in table.rows[1:]):
            return "gives a tax also when no condition for a table holds"
    return None


def shown_incomes(text, citation, rules, parameters, cases, environment):
    """Return the incomes that executed cases show in each printed row, and for
    each schedule why a rule that quotes it doesn't carry it."""
    from . import source_completeness as sc

    tables = schedules(text)
    classes = [_class_words(text, table) for table in tables]
    numbers = [
        _table_number(_printed(text, t.heading)) if t.heading else None for t in tables
    ]
    # A continued schedule has no column heads; the page's other tables do.
    states_income = any(
        re.search(r"\btaxable income\b", _printed(text, t.span), re.I) for t in tables
    )
    environment = {**environment, **_value_tables(parameters)}
    shown, reasons, denied = {}, {}, set()
    for name, rule in rules.items():
        owned = set(
            owners(
                text,
                tables,
                (
                    (sc._formula_proof_version_index(path), excerpt)
                    for path, cited, excerpt in sc._rule_source_excerpt_atoms(rule)
                    if cited.strip("/").casefold() == citation.strip("/").casefold()
                    and sc._formula_proof_version_index(path) is not None
                ),
            )
        )
        for index in sorted({i for _version, i in owned}):
            table, first = tables[index], tables[index].rows[0]
            hits, checked, why, reads = {}, {}, None, None
            if (
                not _names_the_tax(name)
                or str(rule.get("dtype")).lower() in sc._BOOLEAN_INPUT_DTYPES
            ):
                why = _NOT_THE_TAX
            elif why := _contradiction(name, index, classes, numbers):
                denied.add(index)
            elif not states_income:
                why = "can't be tied: no table on this page names its amount"
            for case in () if why else cases.get(name, ()):
                version = sc._selected_rule_formula_version_index(rule, case)
                if (version, index) not in owned or not isinstance(
                    case.get("input"), dict
                ):
                    continue
                run = _Replay(sc, name, rules, environment, case)
                # Conditions that a title names, and whether it is this one's.
                gates = {
                    n: _words(n) == classes[index]
                    for n in run.inputs
                    if _words(n) and _words(n) in classes
                }
                if gates and not any(gates.values()):
                    why = "doesn't choose this schedule by a condition that its title names"
                    denied.add(index)
                    break
                if any(
                    (sc._boolean_value(run.given(g)) is True) != held
                    for g, held in gates.items()
                ):
                    continue
                amounts = sorted(run.inputs - set(gates))
                alone = len(amounts) == 1 and _is_income(amounts[0])
                if not alone:
                    reads = (
                        f"reads {', '.join(f'`{n}`' for n in amounts) or 'no amount'}; "
                        "this schedule depends on one amount, `taxable_income`, and on "
                        "no condition but one true or false input that is named for all "
                        "the taxpayers in its title"
                    )
                # Whatever else it reads can change the tax. So it has to follow the
                # table with each setting of its other inputs that a case gives.
                period = sc._normalized_case_period(case)
                found = []
                for n in amounts:
                    others = tuple(str(run.given(m)) for m in amounts if m != n)
                    setting = (version, period, n, others)
                    if setting not in checked:
                        checked[setting] = _difference(table, run, gates, n)
                    found.append(checked[setting])
                if None not in found:
                    denied.add(index)
                    why = found[0] if len(found) == 1 else reads
                    break
                if not alone:
                    # It follows the table on one amount: no credit, no denial.
                    continue
                x = sc._rulespec_runtime_decimal(run.given(amounts[0]))
                if x is None or x < (first.lower or 0):
                    continue
                row = table.row(x)
                got = run.tax({**gates, amounts[0]: x})
                if got is None and x == first.lower:
                    # A case can say so: the rule starts above this bound.
                    continue
                if got != row.tax(x):
                    why = f"doesn't give the table's tax at `{amounts[0]}` {x:f}"
                    denied.add(index)
                    break
                if not sc._asserted_formula_runtime_values_equal(
                    rule, got, sc._test_case_asserted_output_value(case, name)
                ):
                    continue
                hits.setdefault(row.span, set()).add(x)
                if (
                    row is first
                    and first.lower
                    and x <= first.lower + 1
                    and run.tax({**gates, amounts[0]: first.lower}) is None
                ):
                    # No case can assert a result that the rule doesn't have at
                    # the bound itself, so the first dollar above it shows it.
                    hits[row.span].add(first.lower)
            run_versions = {setting[0] for setting in checked}
            if not why and any(i == index and v not in run_versions for v, i in owned):
                why = (
                    "quotes this schedule on a formula version that no case runs in it"
                )
                denied.add(index)
            if why := why or reads:
                # The finding shows three: helper rules mustn't hide the tax's own.
                said = reasons.setdefault(table.span, [])
                said.insert(len(said) if why == _NOT_THE_TAX else 0, f"`{name}` {why}")
                continue
            for span, incomes in hits.items():
                shown.setdefault(span, set()).update(incomes)
    # Beside a rule that gives the printed tax, another one that is named as this
    # tax and gives other amounts is still wrong.
    for index in denied:
        for row in tables[index].rows:
            shown.pop(row.span, None)
    return shown, reasons
