"""Prove one New Zealand list from publisher labels, its formula and case pairs.

An opening line such as "A person is entitled if—" states no fact of its own, so
no case can switch it. It counts as shown when the row is nothing but this list,
one rule joins exactly the list's facts in the way the list does, and each fact
has its own pair of cases. Every form that isn't listed here is refused.
"""

import ast
import itertools
import re

from . import source_completeness as sc
from .proof_validator import rule_proof_atoms

_SUBJECT = r"(?:(?:a|an|the)\s+(?:person|applicant)(?:\s+\(\s*p\s*\))?|p)"
# What the person gets: at most four words before the name of the thing. A line
# that takes something away, or says more about the person or the thing, is not
# read ("ceases to be entitled", "a person receiving a benefit", "for a child").
_GIVEN = (
    r"is (?:entitled to|eligible for) (?:(?:a|an|the) )?(?:[a-z'’\-]+ ){0,4}"
    r"(?:allowance|assistance|benefit|card|credit|grant|payment|pension|subsidy|"
    r"superannuation|supplement|support)"
)
_OUTCOMES = frozenset("entitled entitlement eligible eligibility".split())
# Words that can add a fact of their own to a line.
_QUALIFIERS = frozenset(
    "in while during with within without under after before until since who whose "
    "whom that which where being having aged only unless except provided subject at "
    "on by from and or not no both either neither nor if when whenever any all "
    "every also must may other than for to of each per".split()
)
# So can these in an item, and any sign ("&", "/", "<"). The last words, and letters as
# in "Māori", add nothing, but no name is read for them, so the finding must not ask for
# one. In "a few" and "in the charge of" the small word that a name leaves out turns the
# meaning round.
_JOINED_FACTS = re.compile(
    r"[^a-z\s'’-]|"
    r"\b(?:and|or|unless|except|if|when|where|while|who|which|that|"
    r"following|neither|nor|either|both|only|subject to|provided|but|"
    r"no|non|without|never|a few|a little|in the (?:charge|control|possession) of)\b"
)
# The only notes in parentheses that add no fact: where a term is set out.
_NOTE = re.compile(
    r"(?:as (?:set out|defined|described|prescribed)|within the meaning)"
    r" (?:in|by|under|of) (?:regulations made under )?"
    r"(?:section|regulation|schedule|part|subpart|clause) \w+"
)
# Words that make no fact by themselves.
_FILLER = frozenset("p a an the of to in on for is are has have be person".split())
# The few that a name may leave out. The others can turn a fact into another one:
# "is paid rent" isn't `paid_rent`, "is to be married" isn't `is_married`, "has a
# dependent child" isn't `dependent_child`, and "is not working because of illness"
# isn't "not `is_working_because_of_illness`".
_LEFT_OUT = frozenset("a an the".split())
# Every fact is about the person, so an item and a name may start with "P".
_ABOUT_P = re.compile(r"^(?:p|(?:the )?person)\b")
# In "category A" the letter is no article, and a name would leave it out.
_LETTER_A = re.compile(r"\w.*\bA\b")
# Under "not excluded on either of the following grounds" a name may also say that
# the ground applies. Elsewhere in a name these words can turn a ground into another
# one, as in "the exclusion is excluded" or "a member of an excluded household".
_GROUND_APPLIES = re.compile(r"^excluded (?:by|under) | appl(?:ies|y)$")
_ROMAN = "i ii iii iv v vi vii viii ix x".split()
_MOST_FACTS = 10


def _word_list(text):
    text = re.sub(r"['’]s\b", "", text.lower())
    words = re.findall(r"[a-z0-9]+", text)
    # "As" isn't a plural of "a".
    return [word.removesuffix("s") if len(word) > 3 else word for word in words]


def _words(text):
    return set(_word_list(text))


_FILLER_WORDS = _words(" ".join(_FILLER))
_LEFT_OUT_WORDS = _words(" ".join(_LEFT_OUT))


def _in_order(words, text):
    """Every word stands in the text, in the same order."""
    rest = iter(text)
    return all(word in rest for word in words)


def _is_bare_opening(head):
    """A person or applicant, what the person gets, "if—"."""
    match = re.fullmatch(
        rf"{_SUBJECT}\s+(?P<verb>{_GIVEN})\s+(?P<cue>if|when)[—–:]", head, re.I
    )
    given = re.findall(r"[a-z]+", match["verb"].lower())[3:] if match else ()
    return bool(
        match
        and not _LETTER_A.search(head)
        and not _QUALIFIERS & set(given)
        and not re.search(rf"\b{sc._ENGLISH_NUMBER_WORD}\b", match["verb"], re.I)
        and [m.span() for m in sc._source_exception_or_applicability_matches(head)]
        == [match.span("cue")]
    )


def _someone_else(opening):
    """How an item starts when it isn't about the one that the line speaks of.

    Where the line names "P", "the person" is another one, such as the person that P
    cares for. Where it speaks of an applicant, so is "P".
    """
    if re.search(r"^p\b|\(\s*p\s*\)", opening, re.I):
        return re.compile(r"(?:the )?person\b")
    if re.match(r"\w+\s+applicant\b", opening, re.I):
        return re.compile(r"(?:p|(?:the )?person)\b")
    return re.compile(r"(?!)")


def _names_the_outcome(name, opening):
    """The output names all that the line gives, in the line's words and no others.

    A child disability allowance isn't a disability allowance, and a non-taxable
    grant isn't a taxable one.
    """
    words = _word_list(name.replace("_", " "))
    given = _word_list(re.search(_GIVEN, opening, re.I).group())[3:]
    return (
        bool(_OUTCOMES & set(words))
        and set(words) <= _words(opening) | _OUTCOMES
        and _in_order([word for word in given if word not in _LEFT_OUT_WORDS], words)
    )


def _read(body, labels):
    """Read a row that is one list, with an optional last list of exclusions."""
    lines = list(re.finditer(r"(?m)^.*$", body))
    if not labels or len(set(labels)) != len(labels):
        return None
    marked = set(labels)
    root = int(lines[0].span() in marked)
    if len(lines) < root + 5 or (len(lines) - root) % 2 != 1:
        return None
    opening = lines[root]
    if not _is_bare_opening(opening.group()):
        return None
    if marked != {m.span() for m in lines[:root] + lines[root + 1 :: 2]}:
        return None

    prefix = (lines[0].group(),) if root else ()
    someone_else = _someone_else(opening.group())
    paths, leaves, joins = [], [], []
    parent, owner = 0, prefix
    for label, line in zip(lines[root + 1 :: 2], lines[root + 2 :: 2]):
        level = len(paths) - parent
        # Never choose between a ninth letter and a first roman numeral.
        alphabet = _ROMAN if parent else "abcdefgh"
        if level >= len(alphabet) or label.group() != alphabet[level]:
            return None
        path = (*owner, label.group())
        paths.append((path, label.start()))
        text = line.group().lower()
        last = line is lines[-1]
        if someone_else.match(text):
            return None
        if not parent and re.fullmatch(
            r"(?:(?:p|the person) is not excluded on (?:either|any)|none) of the following"
            r"(?: grounds?| exclusions?)?[:—]",
            text,
        ):
            if level == 0 or label.group() == "h" or last:
                return None
            parent, owner = len(paths), path
            continue
        end = re.search(r"\.$" if last else r"[;,:](?: (and|or))?$", text)
        if not end:
            return None
        fact = text[: end.start()]
        notes = re.findall(r"\(([^()]*)\)", fact)
        plain = re.sub(r"\([^()]*\)", " ", fact)
        if (
            not _words(plain) - _FILLER_WORDS
            or _LETTER_A.search(line.group())
            or _JOINED_FACTS.search(plain)
            or not all(_NOTE.fullmatch(note.strip()) for note in notes)
        ):
            return None
        if not last and parent and end[1] not in (None, "or"):
            return None
        if not last and not parent:
            joins.append(end[1])
        leaves.append((fact, plain, bool(parent)))
    if (
        not joins
        or not joins[-1]
        or any(join and join != joins[-1] for join in joins)
        or (parent and (joins[-1] != "and" or len(paths) - parent < 2))
        or len(leaves) > _MOST_FACTS
    ):
        return None
    return opening, prefix, paths, leaves, joins[-1] == "and"


def _met_value(name, fact, plain, nested):
    """The input value that meets this item, or None when the name isn't its own.

    The name holds every word that says which fact it is, "not" included, in the
    item's order, and no other. A shorter name could leave out half the fact or turn
    it round ("lacks income", `income`), and so could another order ("the parent
    supports the child", `child_supports_parent`).
    """
    name = name.replace("_", " ")
    item, whole = (_word_list(_ABOUT_P.sub("", text)) for text in (plain, fact))
    needed = [w for w in item if w not in _LEFT_OUT_WORDS]
    for text in (name, _GROUND_APPLIES.sub("", name)) if nested else (name,):
        words = _word_list(_ABOUT_P.sub("", text))
        if _in_order(needed, words) and _in_order(words, whole):
            # An item under "not excluded on either of" is met when it doesn't apply.
            return not nested
    return None


def _evaluate(node, values):
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _evaluate(node.operand, values)
    if isinstance(node, ast.BoolOp):
        join = all if isinstance(node.op, ast.And) else any
        return join([_evaluate(value, values) for value in node.values])
    raise ValueError("the formula is more than names joined by and, or and not")


def _bound_facts(formula, leaves, conjunction):
    """Names and met values, when the formula is the list for every combination."""
    node = sc._parse_formula_expression(str(formula))
    if node is None:
        return None
    names = sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name)})
    if len(names) != len(leaves):
        return None
    bound = {}
    for name in names:
        fits = [
            (index, met)
            for index, leaf in enumerate(leaves)
            if (met := _met_value(name, *leaf)) is not None
        ]
        if len(fits) != 1 or fits[0][0] in bound:
            return None
        bound[fits[0][0]] = (name, fits[0][1])
    join = all if conjunction else any
    try:
        for values in itertools.product((False, True), repeat=len(names)):
            case = dict(zip(names, values))
            if _evaluate(node, case) is not join(
                [case[name] is met for name, met in bound.values()]
            ):
                return None
    except ValueError:
        return None
    return bound


def _cites(rule, citation):
    """The rule's `source`, or a proof atom with or without a text, names the row.

    Drafts also write "Social Security Act 2018, section 65(1)" in `source`, so the
    row's own number is enough there, also in "s65" and in "sections 64 to 66".
    """
    source = str(rule.get("source") or "")
    named = [source] + [
        atom["source"].get("corpus_citation_path")
        for part in (rule, *(rule.get("versions") or ()))
        for atom in rule_proof_atoms(part)
        if isinstance(atom.get("source"), dict)
    ]
    row = re.compile(rf"(?<![\w/-]){re.escape(citation)}(?![\w-])")
    last = citation.rsplit("/", 1)[-1]
    number = re.escape(last).replace(r"\-", "[ -]")
    ranges = re.findall(r"(?<![\w/(-])(?:ss?)?(\d+) ?(?:-|–|to) ?(\d+)", source, re.I)
    return (
        any(row.search(str(text or "")) for text in named)
        or bool(re.search(rf"(?<![\w(-])(?:ss?|r)?{number}(?![\w-])", source, re.I))
        or last.isdecimal()
        and any(int(low) <= int(last) <= int(high) for low, high in ranges)
    )


def _stands_alone(name, rules, bound, citation):
    """No other rule cites this row or reads its facts past the proven rule."""
    facts = {fact for fact, _ in bound.values()}
    for other, rule in rules.items():
        if other == name:
            continue
        if not isinstance(rule.get("versions"), list) or _cites(rule, citation):
            return False
        for version in rule["versions"]:
            formula = version.get("formula") if isinstance(version, dict) else None
            if facts & sc._formula_read_names(str(formula or "")):
                return False
    return True


def _shown_facts(rule, name, bound, assertions, witnesses, used, conjunction):
    """The items with a pair of their own."""
    cases = {id(case): case for case in assertions}
    start = {fact: met is conjunction for fact, met in bound.values()}
    shown = set()
    for witness in witnesses:
        pair = witness.case_pair_identity
        if (
            witness.rule_name != name
            or witness.relaxed_pair
            or not witness.boolean_effect
            or pair in used
            or len(pair) != 2
            or any(key not in cases for key in pair)
        ):
            continue
        left, right = (cases[key] for key in pair)
        if (
            sc._selected_rule_formula_version_index(rule, left) is None
            or not left.get("period")
            or left["period"] != right.get("period")
            or not sc._cases_differ_by_one_input(left, right)
        ):
            continue
        results = [
            sc._boolean_value(sc._test_case_asserted_output_value(case, name))
            for case in (left, right)
        ]
        if results == [not conjunction, conjunction]:
            left, right = right, left
        elif results != [conjunction, not conjunction]:
            continue
        # "And" starts with every fact met, "or" with none, and one fact changes.
        first, second = (
            sc._case_input_formula_environment(case) or {} for case in (left, right)
        )
        changed = [fact for fact in start if second.get(fact) is not first.get(fact)]
        if len(changed) == 1 and all(
            first.get(fact) is value
            and second.get(fact) is (value ^ (fact == changed[0]))
            for fact, value in start.items()
        ):
            shown.update(i for i, (fact, _) in bound.items() if fact == changed[0])
    return shown


def proven_openings(
    marks, missing, branches, rules, asserted, witnesses, candidates, feedback
):
    """The opening line of the list, when one rule and its cases prove the list."""
    parsed = _read(marks.body, marks.labels)
    if parsed is None:
        return set()
    opening, prefix, paths, leaves, conjunction = parsed
    expected = [(prefix, 0, len(marks.body))] if prefix else []
    for index, (path, start) in enumerate(paths):
        stop = next(
            (at for later, at in paths[index + 1 :] if len(later) <= len(path)),
            len(marks.body),
        )
        expected.append((path, start, stop))
    if [(b.path, b.start, b.end) for b in branches if b.path] != expected:
        return set()
    targets = [
        branch
        for branch in missing
        if (branch.start, branch.end) == opening.span()
        and branch.path == prefix
        and not branch.required_principal_output
    ]
    if len(targets) != 1:
        return set()
    # A pair that may have met another demand doesn't count again.
    used = {
        witness.case_pair_identity
        for branch, found in candidates.items()
        if branch not in missing
        for witness in found
    }
    best = None
    for name, rule in sorted(rules.items()):
        versions = rule.get("versions")
        if (
            rule.get("kind") != "derived"
            or rule.get("entity") != "Person"
            or rule.get("dtype") not in {"Boolean", "Judgment"}
            or not isinstance(versions, list)
            # The check finds no case pairs for a plain rule with two versions.
            or len(versions) != 1
            or not isinstance(versions[0], dict)
        ):
            continue
        bound = _bound_facts(versions[0].get("formula"), leaves, conjunction)
        if (
            bound is None
            or not _names_the_outcome(name, opening.group())
            or not _stands_alone(name, rules, bound, marks.citation_path)
            or not any(
                sc._formula_proof_version_index(path) == 0
                and citation == marks.citation_path
                and excerpt in marks.body
                and opening.group() in excerpt
                for path, citation, excerpt in sc._rule_source_excerpt_atoms(rule)
            )
        ):
            continue
        cases = asserted.get(name, ())
        shown = _shown_facts(rule, name, bound, cases, witnesses, used, conjunction)
        if len(shown) == len(leaves):
            return set(targets)
        if best is None or len(shown) > len(best):
            best = shown
    if best is None:
        state = "No rule here does that yet, so no pair counts."
    else:
        needed = "; ".join(
            f"`{fact.strip()}`"
            for index, (fact, *_) in enumerate(leaves)
            if index not in best
        )
        state = f"Still without a pair of cases: {needed}."
    feedback[targets[0]] = (
        " This line only introduces a list, so show the list instead: one yes-or-no "
        "rule with one version, for the entity `Person`, named with all the line's "
        "words for what it gives (`..._entitlement`), that quotes the line, reads one "
        "input for each item, "
        "named with all the item's own words in their order, and joins them with "
        f"`{'and' if conjunction else 'or'}` as the list does. No other derived rule "
        "may cite this text, in its `source` or in a proof, or read those inputs. "
        f"{state} In both cases of a pair, keep "
        f"every other item {'met' if conjunction else 'unmet'}."
    )
    return set()
