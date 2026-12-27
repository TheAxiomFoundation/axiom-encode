"""Read a ban whose exception lifts it, and what an output says about that ban (#3213).

"No individual may participate ..., unless C" forbids an act, and C allows it. So an
output that states the act becomes true with C, and one that states the ban becomes
false. Both sides have to be read together.

Beside a sentence that takes something away with its exception, "barred" and
"prohibited" in an output count only where it says who is or isn't eligible.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


class LiftedBan(str):
    """ "enable", where the exception lifts a ban on ``act``."""

    act: str = ""


class StatusExclusion(str):
    """ "exclude", where the sentence itself says who is or isn't eligible."""


# The dot in "U.S.C." or "§ 271.2" ends nothing. After a comma, "and" and "but" start
# another statement. "or" doesn't before a preposition: "in more than one household, or
# in more than one project area".
_STATEMENT_END = re.compile(
    r";|(?<!\.(?-i:[A-Z]))\.(?=\s)|,\s*(?:and|but|however)\b|"
    r",\s*or\b(?!\s+(?:as|at|by|during|for|from|in|on|to|under|with|within)\b)",
    flags=re.IGNORECASE,
)
_BAN = re.compile(
    r"\b(?:(?P<negated>(?:may|shall|must|will|can)\s+not|cannot)|may|shall|can|will)\s+"
    r"(?!(?:not|only|just|merely|solely|necessarily|always)\b)"
    r"(?:be\s+)?(?P<act>[a-z]+)"
)
_RELATIVE = re.compile(r"\b(?:who|whom|whose|that|which)\b", flags=re.IGNORECASE)
# The verb belongs to the relative clause itself: "a person who may not work", "the
# amount that the agency may not recover".
_OPEN_RELATIVE = re.compile(
    r"\b(?:who|whom|whose|that|which)(?:\s*$|\s+(?:the|an?|any|such|each|every|no|his|her|"
    r"its|their|he|she|it|they)\b)",
    flags=re.IGNORECASE,
)
_FINITE = (
    r"(?:may|shall|must|will|can|cannot|is|are|was|were|has|have|had|does|do|did)\b"
)
# A second statement could own the exception: "... and the agency shall pay".
_SECOND_STATEMENT = re.compile(
    r"\b(?:and|but|or|nor|yet|however|although|though|whereas)\b"
    rf"(?:\s+(?!(?:who|whom|whose|that|which|where|when|if)\b)[^\s,;:.]+)*?\s+{_FINITE}",
    flags=re.IGNORECASE,
)
_VERB_WITHOUT_LINK = re.compile(
    r"\A(?:(?!\b(?:who|whom|whose|that|which|where|when|whenever|while|if|because|"
    rf"whether)\b).)*\b{_FINITE}",
    flags=re.IGNORECASE | re.DOTALL,
)
_SUBJECT_WITH_A_VERB = re.compile(
    rf"\b(?:after|although|because|except|since|unless|until|whether|while|{_FINITE})\b",
    flags=re.IGNORECASE,
)
# A ban on a refusal ("No household shall be disqualified unless") has outputs of both
# senses without a word that tells them apart: "eligible" and "disqualified".
_BANNED_REFUSAL = re.compile(
    r"\b(?:den(?:y|ies|ied|ial)|refus\w*|reject\w*|exclu[ds]\w*|disqualif\w*|ineligib\w*|"
    r"unqualified|bar(?:s|red)?|ban(?:s|ned)?|prohibit\w*|forbid\w*|disallow\w*|"
    r"exempt\w*|fail\w*)\b",
    flags=re.IGNORECASE,
)
# What an output can say instead of the act. "Required" and "the rule applies" state the
# demand that the ban makes.
_DENIAL = re.compile(
    r"\b(?:no|not|\w+n['’]t|nor|never|neither|none|nothing|cannot|must|only|required|"
    r"(?:rule|requirement)s?\s+appl(?:y|ies)|bar(?:s|red)?|ban(?:s|ned)?|prohibit\w*|"
    r"forbid\w*|den(?:y|ies|ied|ial)|refus\w*|reject\w*|disallow\w*|exclu[ds]\w*|"
    r"ineligib\w*|disqualif\w*|unqualified|unlawful\w*|illegal\w*|invalid\w*|void|"
    r"unable|unavailable|exempt\w*|waiv\w*|excus\w*|violat\w*|breach\w*|restrict\w*|"
    r"limit\w*|cap(?:ped)?|maximum|minimum|block\w*|withh[eo]ld\w*|terminat\w*|suspend\w*|"
    r"suspension|prevent\w*|stop\w*|ceas\w*|los(?:es?|t|s))\b",
    flags=re.IGNORECASE,
)
_LIFTED_DENIAL = re.compile(
    r"\b(?:not|never|no\s+longer)\s+(?:be\s+|been\s+)?(?:barred|banned|prohibited|"
    r"forbidden|denied|refused|rejected|disallowed|excluded|disqualified|ineligible|"
    r"restricted|limited)\b",
    flags=re.IGNORECASE,
)
# In a name, "eligible_household" is a subject and "household_eligible" a statement.
_PERMISSION = re.compile(
    r"\b(?:may|can|allowed|permitted|entitled|authorized|authorised|eligible)\b"
    r"(?!\s+(?:alien|applicant|household|individual|member|person)\b)"
)
_TRUE_WHEN = re.compile(
    r"\s*(?:(?:it\s+)?is\s+)?(?:true|holds)\s+(?:if|when|where)\s+", flags=re.IGNORECASE
)
_STATUS = re.compile(
    r"\b(?:is|are|(?:may|shall|must|will)\s+(?:not\s+)?be)\s+(?:not\s+)?"
    r"(?:eligible|qualified|allowed|entitled|ineligible|excluded|disqualified|"
    r"unqualified)\b",
    flags=re.IGNORECASE,
)
_BARRED_OUTPUT = re.compile(
    r"(?<!who )(?<!that )(?<!which )"
    r"\b(?:must|shall|will|is|are|becomes?)\s+(?:be\s+)?(?:barred|prohibited)\b",
    flags=re.IGNORECASE,
)
# "transfer_prohibited" states the ban, "prohibited_transfer_made" doesn't.
_BARRED_NAME = re.compile(
    r"(?<!not )(?<!never )(?<!longer )\b(?:barred|prohibited)\b"
    r"(?=\s*$|\s+(?:after|as|at|because|before|by|due|during|for|from|if|in|on|pending|to|"
    r"under|unless|until|when|while|with|within|without)\b)"
)


def banned_act(text: str) -> str | None:
    """Return the verb that a sentence forbids, given its words before "unless".

    "No <subject> may <verb> ..." and "<subject> may not <verb> ...", with a plain
    subject and no second statement that the exception could belong to.
    """

    from . import source_completeness as sc

    ends = tuple(_STATEMENT_END.finditer(text))
    statement = sc._without_bounded_introduction(
        text[ends[-1].end() :] if ends else text
    )
    denied = re.match(r"\s*no\s+", statement, flags=re.IGNORECASE)
    for ban in _BAN.finditer(statement):
        if (denied is None) is (ban["negated"] is None):
            continue
        subject = statement[denied.end() if denied else 0 : ban.start()].strip()
        rest = statement[ban.end() :]
        if not sc._is_bounded_subject(
            _RELATIVE.sub("who", subject)
        ) or _SUBJECT_WITH_A_VERB.search(_RELATIVE.split(subject, maxsplit=1)[0]):
            # A later verb has these words before it too.
            return None
        if (
            (denied is None and _OPEN_RELATIVE.search(subject))
            or _SECOND_STATEMENT.search(rest)
            or _VERB_WITHOUT_LINK.search(rest)
            or _BANNED_REFUSAL.search(statement[ban.start() :])
        ):
            continue
        return ban["act"]
    return None


def states_only_eligibility(text: str) -> bool:
    """Whether a sentence says who is or isn't eligible and denies nothing else."""

    cue = re.search(r"(?<=\S)\s+\(?(?:unless|except)\b", text, flags=re.IGNORECASE)
    main = text[: cue.start()] if cue else text
    rest = _STATUS.sub(" ", main)
    return rest != main and not re.search(
        rf"{_DENIAL.pattern}|\bone\b", rest, flags=re.IGNORECASE
    )


def says_barred_name(name: str) -> bool:
    """Whether a name states a bar, as in ``person_barred_from_program``."""

    return _BARRED_NAME.search(name.replace("_", " ")) is not None


def says_barred_output(clause: str) -> bool:
    """Whether a described output states a bar, as in "is barred from"."""

    return _BARRED_OUTPUT.search(clause) is not None


def output_states_denial(
    rule: Mapping[str, Any] | None, *, fallback_name: str, requirement: str
) -> bool:
    """Whether an output is true when what the sentence is about is denied.

    Beside a ban, any word of denial in the output's name counts as the ban, and then
    any permission as the act. Only a name with neither leaves it to the description,
    which often repeats the sentence.
    """

    from . import source_completeness as sc

    if not isinstance(requirement, LiftedBan):
        return sc._rule_has_negative_output_semantics(
            rule,
            fallback_name=fallback_name,
            bar_words=requirement != "exclude"
            or isinstance(requirement, StatusExclusion),
        )

    # "termination_allowed" for "may not terminate": that word names the act.
    act = requirement.act[:5] if len(requirement.act) > 3 else None

    def denies(text: str) -> bool:
        return any(
            act is None or not word.group().casefold().startswith(act)
            for word in _DENIAL.finditer(_LIFTED_DENIAL.sub(" ", text))
        )

    name = str((rule or {}).get("name") or fallback_name).casefold().replace("_", " ")
    if denies(name):
        return True
    if _PERMISSION.search(name):
        return False
    description = " ".join(str((rule or {}).get("description") or "").split())
    description = re.split(r"[.;](?=\s|$)", description)[0]
    return denies(sc._described_output_clause(_TRUE_WHEN.sub("", description, count=1)))
