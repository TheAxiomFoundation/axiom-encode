"""Synthetic local copies of upstream parameters, including review boundaries."""

import pytest

from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    find_source_relation_issues,
)

HEADER = "format: rulespec/v1\nrules:\n"
OWN = "us-co:policies/page#copy"
TARGET = "us:policies/base#limit"
CHECK = "rulespec:source-relation/named-parameter-differs"
SCALAR = "formula: 205.66"
TABLE = "values: {1: 205.66, 2: 3000}"
START = "2026-01-01"
END = "2026-12-31"


def version(amount=SCALAR, start=START, end=None):
    stop = f"\n      effective_to: {end}" if end else ""
    return f"    - effective_from: {start}{stop}\n      {amount}\n"


def parameter(name, versions=version(), meta="unit: USD"):
    return (
        f"  - name: {name}\n    kind: parameter\n    {meta}\n    versions:\n{versions}"
    )


def record(own=OWN, target=TARGET, name="link"):
    return f"""  - name: {name}
    kind: source_relation
    source_relation:
      type: restates
      target: {target}
      value: {own}
"""


LOCAL = parameter("copy")
FED = parameter("limit")
LINK = record()


@pytest.fixture
def check(tmp_path):
    def run(local=LOCAL, federal=FED, edge=LINK, state="us-co", parent="us", path=True):
        root = tmp_path / "rulespec-us"
        page = root / state / "policies/page.yaml"
        base = root / parent / "policies/base.yaml"
        for file, body in ((base, federal), (page, local + edge)):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(HEADER + body)
        return find_source_relation_issues(
            page.read_text(),
            rules_file=page if path else None,
            policy_repo_path=page.parent.parent,
        )

    return run


def refused(issues, point=None):
    found = [issue for issue in issues if getattr(issue, "check", None) == CHECK]
    assert found, issues
    if point:
        assert point in [issue.subject.field for issue in found], issues
    return found


@pytest.mark.parametrize(
    "local, federal",
    [
        (version(), version()),
        (version(TABLE), version(TABLE.replace("1:", "'1':"))),
        (version("formula: 3000"), version("formula: 3000.00")),
        (version("formula: |\n        205.66"), version()),
        (version(end=END), version()),
        (
            version(end=END),
            version(start="2025-01-01")
            + version()
            + version(start="2027-01-01", end="2027-02-01"),
        ),
        (version(), version(start="2025-01-01") + version()),
        (
            version() + version(start="2027-01-01"),
            version() + version(start="2027-01-01"),
        ),
        (version(end=END).replace("effective_", ""), version(end=END)),
        (version("formula: -0.5"), version("formula: -0.50")),
    ],
)
def test_matches(check, local, federal):
    assert check(parameter("copy", local), parameter("limit", federal)) == []


def test_swapped_limits_with_correct_records(check):
    local = LOCAL.replace("205.66", "4750") + parameter(
        "second", version("formula: 3000")
    )
    federal = FED.replace("205.66", "3000") + parameter(
        "other", version("formula: 4750")
    )
    records = LINK + "    verification: {values: {limit: 3000}}\n"
    records += record(
        OWN.replace("copy", "second"), TARGET.replace("limit", "other"), "second_link"
    )
    records += "    verification: {values: {other: 4750}}\n"
    assert len(refused(check(local, federal, records), "amounts")) == 2


def test_unused_parameter(check):
    assert check() == []
    (issue,) = refused(check(LOCAL.replace("205.66", "206")))
    assert all(s in issue for s in ("link", "copy", START, "206", "205.66"))


@pytest.mark.parametrize(
    "own",
    [
        "",
        "null",
        "[]",
        "copy",
        OWN.split("#")[0],
        TARGET,
        OWN.replace("page", "other"),
        OWN + "2",
    ],
)
def test_own_reference(check, own):
    refused(check(edge=record(own)))


def test_unknown_path(check):
    refused(check(path=False))


@pytest.mark.parametrize("side", ["local", "federal"])
@pytest.mark.parametrize("change", ["computed", "duplicate", "absent"])
def test_definition(check, side, change):
    body = LOCAL if side == "local" else FED
    altered = {
        "computed": body.replace("parameter", "derived"),
        "duplicate": body * 2,
        "absent": "  - {kind: derived, name: unrelated}\n",
    }[change]
    refused(check(**{side: altered}))


def test_import_only(check):
    refused(
        check(
            federal="  - {kind: derived, name: unrelated}\nimports: [{target: 'us:policies/other#limit'}]\n"
        )
    )


@pytest.mark.parametrize(
    "target,parent,state",
    [
        (OWN, "us", "us-co"),
        (TARGET.replace("us:", "us-co:"), "us-co", "us-co"),
        (TARGET.replace("us:", "us-ca:"), "us-ca", "us-co"),
        (TARGET.replace("us:", "us-n:"), "us-n", "us-ny"),
    ],
)
def test_parent(check, target, parent, state):
    refused(
        check(
            edge=record(OWN.replace("us-co", state), target), state=state, parent=parent
        ),
        "upstream reference",
    )


@pytest.mark.parametrize("parent", ["us", "us-co"])
def test_county(check, parent):
    assert (
        check(
            edge=record(
                OWN.replace("us-co", "us-co-xyz"), TARGET.replace("us:", parent + ":")
            ),
            state="us-co-xyz",
            parent=parent,
        )
        == []
    )


@pytest.mark.parametrize("duplicate", ["local", "target"])
@pytest.mark.parametrize("spelling", ["{}", "{} ", "'\"{}\"'", "{}.yaml"])
def test_pairing(check, duplicate, spelling):
    def alias(ref):
        path, name = ref.split("#")
        return (
            spelling.format(path) + "#" + name
            if spelling.endswith("yaml")
            else spelling.format(ref)
        )

    own = alias(OWN) if duplicate == "local" else OWN + "2"
    target = alias(TARGET) if duplicate == "target" else TARGET + "2"
    issues = check(
        LOCAL + parameter("copy2"),
        FED + parameter("limit2"),
        LINK + record(own, target, "other"),
    )
    assert len(refused(issues, "one-to-one pairing")) == 2


@pytest.mark.parametrize(
    "edge",
    [LINK.replace("value:", key) for key in ("values:", "Value:", "VALUES:")]
    + [LINK.replace("      value", "    value"), LINK + "      Values: x\n"],
)
def test_spelling(check, edge):
    refused(check(edge=edge), "field spelling")


def test_verification(check):
    assert check(edge=LINK + "    verification: {values: {limit: 205.66}}\n") == []
    for values in ("{other: 205.66}", "{limit: 205.66, other: 205.66}", "{}", "[]"):
        refused(
            check(
                federal=FED + parameter("other"),
                edge=LINK + f"    verification: {{values: {values}}}\n",
            ),
            "verification.values",
        )
    issues = check(edge=LINK + "    verification: {values: {limit: 206}}\n")
    assert issues and not any(getattr(i, "check", None) == CHECK for i in issues)


@pytest.mark.parametrize(
    "versions",
    [
        version() + version("formula: 206", "2027-01-01", END),
        version("formula: 206\n      values: {1: 205.66}"),
        version("values: {1: 205.66}") + version("formula: 206", "2027-01-01"),
        version("values: {'1': 206, 1: 205.66}"),
    ],
)
def test_dead_amount(check, versions):
    federal = version("values: {1: 205.66}") if "values:" in versions else version()
    refused(
        check(
            parameter("copy", versions) + "    proof: 'The benefit is $206.'\n",
            parameter("limit", federal),
        )
    )


@pytest.mark.parametrize("side", ["local", "federal"])
@pytest.mark.parametrize(
    "amount",
    [
        "3,000",
        "3_000",
        "1e3",
        "0x10",
        "1:30",
        "true",
        "010",
        "1 + 2",
        "1 / 2",
        "other",
        "3 000",
        "+3",
        "３",
        "3.",
        ".3",
        "{a: 1}",
        "[3]",
    ],
)
def test_plain_decimal(check, side, amount):
    # Give the opposite side the same spelling to isolate syntax from equality.
    body = LOCAL if side == "local" else FED
    refused(check(**{side: body.replace("205.66", amount)}))
    refused(check(LOCAL.replace("205.66", amount), FED.replace("205.66", amount)))


@pytest.mark.parametrize(
    "a,b", [("205.65", "205.66"), ("1.000000000000000001", "1.000000000000000002")]
)
def test_exact(check, a, b):
    (issue,) = refused(check(LOCAL.replace("205.66", a), FED.replace("205.66", b)))
    assert a in issue and b in issue


@pytest.mark.parametrize(
    "table",
    [
        "values: {1: 205.66}",
        "values: {1: 205.66, 2: 3000, 3: 5}",
        TABLE.replace("3000", "3001"),
        TABLE.replace("2:", "3:"),
        SCALAR,
        "values: {1: {2: 3}}",
    ],
)
@pytest.mark.parametrize("reverse", [True, False])
def test_rows(check, table, reverse):
    a, b = (TABLE, table) if reverse else (table, TABLE)
    refused(check(LOCAL.replace(SCALAR, a), FED.replace(SCALAR, b)), "amounts")


@pytest.mark.parametrize("side", ["local", "federal", "edge"])
@pytest.mark.parametrize("extra", ["    name: fake\n", "    <<: {note: x}\n"])
def test_keys(check, side, extra):
    body = {"local": LOCAL, "federal": FED, "edge": LINK}[side]
    refused(check(**{side: body.replace("    kind:", extra + "    kind:")}))


@pytest.mark.parametrize("side", ["local", "federal"])
@pytest.mark.parametrize("extra", ["rules:\n", "<<: {note: x}\nrules:\n"])
def test_top_keys(check, side, extra):
    refused(check(**{side: extra + (LOCAL if side == "local" else FED)}))


@pytest.mark.parametrize("field", ["unit", "dtype", "indexed_by", "period", "entity"])
@pytest.mark.parametrize("other", ["B", None])
def test_metadata(check, field, other):
    right = FED.replace("unit: USD", f"{field}: B" if other else "")
    refused(check(LOCAL.replace("unit: USD", f"{field}: A"), right), "metadata")


@pytest.mark.parametrize("side", ["local", "federal"])
@pytest.mark.parametrize(
    "versions",
    [
        version(start="bad"),
        version(end="bad"),
        version(end="null"),
        version().replace("effective_from", "missing"),
        version() * 2,
        version(start=END, end=START),
        "",
    ],
)
def test_invalid_dates(check, side, versions):
    refused(
        check(**{side: parameter("copy" if side == "local" else "limit", versions)}),
        "versions",
    )


@pytest.mark.parametrize(
    "local",
    [
        version(start="2025-12-31", end=END),
        version(start="2026-01-02", end=END),
        version(end="2026-12-30"),
        version(end="2027-01-01"),
        version(),
    ],
)
def test_bounds(check, local):
    (issue,) = refused(
        check(parameter("copy", local), parameter("limit", version(end=END))),
        "effective dates",
    )
    if local == version():
        assert "missing" in issue and END in issue


def test_middle_and_gap(check):
    third = version(start="2028-01-01")
    full = version() + version(start="2027-01-01") + third
    for local in (
        version(end=END) + third,
        version(end="2026-12-30") + version(start="2027-01-01") + third,
    ):
        refused(
            check(parameter("copy", local), parameter("limit", full)), "effective dates"
        )


def test_resumption(check):
    interrupted = version() + version("formula: 2", "2026-06-01", END)
    assert check(parameter("copy", interrupted), parameter("limit", interrupted)) == []
    truncated = interrupted.replace(START, START + "\n      effective_to: 2026-05-31")
    refused(check(parameter("copy", interrupted), parameter("limit", truncated)))


@pytest.mark.parametrize("kind", ["sets", "cites", "defines", "implements"])
def test_other_types(check, kind):
    for own in (OWN + "missing", ""):
        edge = record(own).replace("restates", kind)
        assert check(edge=edge) == find_source_relation_issues(HEADER + LOCAL + edge)


def test_record_covers_no_number(tmp_path):
    citation = "us-co/policy/page"
    pipeline = ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path,
        local_corpus_release=None,
        enable_oracles=False,
        require_complete_source_unit=True,
        source_citation_path=citation,
    )

    def coverage(content):
        result = pipeline._complete_source_unit_analysis(
            HEADER + content,
            validation_source_texts={citation: "The monthly benefit is $205.66."},
            test_cases=[],
        )
        return result.missing_source_numeric_occurrence_count, [
            i for i in result.issues if "numeric" in i
        ]

    edge = LINK + "    verification: {values: {limit: 205.66}}\n"
    assert coverage(edge)[0] == 1
    assert coverage(LOCAL + edge)[0] == 0
    assert coverage(LOCAL + edge) == coverage(
        LOCAL + edge.replace(f"      value: {OWN}\n", "")
    )


def test_review_computed_rule_reads_another_copy(check):
    other = parameter("other", version("formula: 206"))
    computed = parameter("payment", version("formula: other")).replace(
        "parameter", "derived"
    )
    assert check(LOCAL + other + computed) == []


def test_review_swapped_targets_follow_swapped_limits(check):
    local = LOCAL.replace("205.66", "4750") + parameter(
        "second", version("formula: 3000")
    )
    federal = FED.replace("205.66", "3000") + parameter(
        "other", version("formula: 4750")
    )
    assert (
        check(
            local,
            federal,
            record(target=TARGET.replace("limit", "other"))
            + record(OWN.replace("copy", "second"), name="second_link"),
        )
        == []
    )


def test_without_value_keeps_legacy_messages(check):
    edge = LINK.replace(f"      value: {OWN}\n", "")
    assert check(edge=edge) == []
    assert check(edge=edge.replace(TARGET, "bad")) == [
        "Source relation target invalid: link uses `bad`, expected `<jurisdiction>:<path>#<rule>`."
    ]


def test_hidden_record(check):
    refused(check(edge=LINK + "rules: []\n"), "record or file keys")


def test_mixed_forms_even_outside_run(check):
    versions = version() + version("values: {1: 206}", "2027-01-01")
    refused(
        check(parameter("copy", version(end=END)), parameter("limit", versions)),
        "versions",
    )


def test_omitted_middle_even_with_matching_outer_bounds(check):
    first = version(end=END)
    last = version(start="2028-01-01")
    middle = version(start="2027-01-01", end="2027-12-31")
    refused(
        check(
            parameter("copy", first + last), parameter("limit", first + middle + last)
        ),
        "effective dates",
    )


def test_independent_findings(check):
    issues = check(
        LOCAL.replace("USD", "EUR").replace("205.66", "206"),
        parameter("limit", version(end=END)),
        LINK + "    verification: {values: {}}\n",
    )
    assert {i.subject.field for i in refused(issues)} == {
        "metadata",
        "verification.values",
        "effective dates",
        "amounts",
    }


def test_nested_table_on_both_sides(check):
    table = "values: {1: {a: 205.66}}"
    refused(check(LOCAL.replace(SCALAR, table), FED.replace(SCALAR, table)))


def test_amount_in_later_interval(check):
    second = version("formula: 206", "2027-01-01")
    refused(check(LOCAL + second, FED + second.replace("206", "205.66")), "amounts")


def test_bad_date_diagnostic(check):
    (issue,) = refused(check(parameter("copy", version(start="bad"))))
    assert "unreadable" in issue


def test_formula_cannot_hide_values(check):
    both = version("formula: 205.66\n      values: {1: 206}")
    refused(check(parameter("copy", both)), "versions")


def test_unmatched_upstream_version_still_requires_plain_amount(check):
    early = version("formula: other", "2025-01-01")
    refused(check(federal=parameter("limit", early + version())), "amounts")


def test_merged_edge(check):
    refused(check(edge=LINK.replace("type: restates", "<<: {type: restates}")))


def test_no_versions_key(check):
    refused(check(LOCAL.split("    versions:")[0]), "versions")


def test_non_numeric_tables(check):
    for value in ("true", "3_000", "other", "[1]", "{x: 1}"):
        table = "values: {1: " + value + "}"
        refused(check(LOCAL.replace(SCALAR, table), FED.replace(SCALAR, table)))


def test_second_start_after_gap(check):
    first = version(end=END)
    local = first + version(start="2027-01-02")
    federal = first + version(start="2027-01-01")
    refused(
        check(parameter("copy", local), parameter("limit", federal)), "effective dates"
    )
