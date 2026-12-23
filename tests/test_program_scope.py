from pathlib import Path

import pytest
import yaml

import axiom_encode.program_scope as program_scope
from axiom_encode.program_scope import ProgramScopeError, sync_program_scope


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "rulespec-us"
    spec = repo / "programs/us-sc/snap/fy-2026.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        "# preserved header\n\n"
        "program: us-sc/snap\n"
        "period: 2026-01\n\n"
        "scope:\n"
        "  federal:\n"
        "    - regulations/7-cfr/273/9\n\n"
        "  state:\n"
        "    - policies/dss/snap/page-163\n"
        "    - policies/dss/snap/page-369\n\n"
        "outputs:\n"
        "  - snap_benefit\n"
    )
    for path in ("page-159", "page-163", "page-369"):
        module = repo / f"us-sc/policies/dss/snap/{path}.yaml"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("format: rulespec/v1\n")
    return repo, spec


def test_sync_program_scope_changes_only_selected_sequence(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    before = spec.read_text()

    result = sync_program_scope(
        repo=repo,
        program_spec=Path("programs/us-sc/snap/fy-2026.yaml"),
        scope="state",
        add=["policies/dss/snap/page-159"],
        remove=["policies/dss/snap/page-369"],
    )

    assert result.changed is True
    assert result.added == ("policies/dss/snap/page-159",)
    assert result.removed == ("policies/dss/snap/page-369",)
    after = spec.read_text()
    assert after.startswith("# preserved header\n\n")
    assert after.split("scope:\n", 1)[0] == before.split("scope:\n", 1)[0]
    assert after.split("outputs:\n", 1)[1] == before.split("outputs:\n", 1)[1]
    assert "page-163\n\noutputs:" in after
    assert yaml.safe_load(after)["scope"]["state"] == [
        "policies/dss/snap/page-159",
        "policies/dss/snap/page-163",
    ]


def test_sync_program_scope_supports_jurisdiction_program_root(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    canonical_spec = repo / "us-sc/programs/snap/fy-2026.yaml"
    canonical_spec.parent.mkdir(parents=True)
    spec.rename(canonical_spec)

    result = sync_program_scope(
        repo=repo,
        program_spec=canonical_spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
        remove=["policies/dss/snap/page-369"],
    )

    assert result.changed is True
    assert result.program_spec == "us-sc/programs/snap/fy-2026.yaml"
    assert yaml.safe_load(canonical_spec.read_text())["scope"]["state"] == [
        "policies/dss/snap/page-159",
        "policies/dss/snap/page-163",
    ]


def test_sync_program_scope_rejects_wrong_jurisdiction_program_root(
    tmp_path: Path,
) -> None:
    repo, spec = _repo(tmp_path)
    wrong_spec = repo / "us-ny/programs/snap/fy-2026.yaml"
    wrong_spec.parent.mkdir(parents=True)
    spec.rename(wrong_spec)

    with pytest.raises(ProgramScopeError, match="must be nested under one of"):
        sync_program_scope(
            repo=repo,
            program_spec=wrong_spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


@pytest.mark.parametrize("program", [".", "./", "./."])
def test_sync_program_scope_rejects_dot_only_program(
    tmp_path: Path, program: str
) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace("program: us-sc/snap", f"program: {program}")
    )

    with pytest.raises(ProgramScopeError, match="safe repo-relative"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


@pytest.mark.parametrize(
    "relative_path",
    ["programs/uk/snap/fy-2026.yaml", "uk/programs/snap/fy-2026.yaml"],
)
def test_sync_program_scope_rejects_cross_country_program_root(
    tmp_path: Path, relative_path: str
) -> None:
    repo, spec = _repo(tmp_path)
    cross_country_spec = repo / relative_path
    cross_country_spec.parent.mkdir(parents=True)
    spec.rename(cross_country_spec)
    cross_country_spec.write_text(
        cross_country_spec.read_text().replace(
            "program: us-sc/snap", "program: uk/snap"
        )
    )

    with pytest.raises(ProgramScopeError, match="does not belong to rulespec-us"):
        sync_program_scope(
            repo=repo,
            program_spec=cross_country_spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_check_mode_does_not_write(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    before = spec.read_text()

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
        write=False,
    )

    assert result.changed is True
    assert spec.read_text() == before


def test_sync_program_scope_is_idempotent(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    assert result.changed is False


def test_sync_program_scope_rejects_missing_module(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)

    with pytest.raises(ProgramScopeError, match="do not resolve"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-999"],
        )


def test_sync_program_scope_rejects_module_symlink_outside_scope(
    tmp_path: Path,
) -> None:
    repo, spec = _repo(tmp_path)
    outside = tmp_path / "outside.yaml"
    outside.write_text("format: rulespec/v1\n")
    module = repo / "us-sc/policies/dss/snap/page-999.yaml"
    module.symlink_to(outside)

    with pytest.raises(ProgramScopeError, match="do not resolve"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-999"],
        )


def test_sync_program_scope_rejects_program_spec_symlink(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    real_spec = spec.with_name("real.yaml")
    spec.rename(real_spec)
    spec.symlink_to(real_spec)

    with pytest.raises(ProgramScopeError, match="must not contain symlinks"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


@pytest.mark.parametrize("path", ["../outside", "/absolute", "page.yaml"])
def test_sync_program_scope_rejects_unsafe_paths(tmp_path: Path, path: str) -> None:
    repo, spec = _repo(tmp_path)

    with pytest.raises(ProgramScopeError, match="safe repo-relative"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=[path],
        )


def test_sync_program_scope_rejects_colon_bearing_module_path(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    module = repo / "us-sc/statutes/47:294.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    with pytest.raises(ProgramScopeError, match="safe repo-relative"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["statutes/47:294"],
        )


def test_sync_program_scope_allows_already_absent_removal(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        remove=["policies/dss/snap/page-999"],
    )

    assert result.changed is False
    assert result.removed == ()


def test_sync_program_scope_preserves_unsorted_existing_order(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    text = spec.read_text().replace(
        "    - regulations/7-cfr/273/9\n",
        "    - statutes/7/2014/a\n    - regulations/7-cfr/273/9\n",
    )
    spec.write_text(text)
    module = repo / "us/regulations/7-cfr/273/10.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="federal",
        add=["regulations/7-cfr/273/10"],
    )

    assert yaml.safe_load(spec.read_text())["scope"]["federal"] == [
        "statutes/7/2014/a",
        "regulations/7-cfr/273/9",
        "regulations/7-cfr/273/10",
    ]


def test_sync_program_scope_uses_original_order_after_removal(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "    - policies/dss/snap/page-163\n    - policies/dss/snap/page-369\n",
            "    - policies/dss/snap/page-369\n    - policies/dss/snap/page-163\n",
        )
    )

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
        remove=["policies/dss/snap/page-369"],
    )

    assert result.changed is True
    assert yaml.safe_load(spec.read_text())["scope"]["state"] == [
        "policies/dss/snap/page-163",
        "policies/dss/snap/page-159",
    ]


def test_sync_program_scope_resolves_explicit_scope_to_named_jurisdiction(
    tmp_path: Path,
) -> None:
    repo, spec = _repo(tmp_path)
    text = spec.read_text().replace("  state:\n", "  us-ny:\n")
    spec.write_text(text)
    module = repo / "us-ny/policies/dss/snap/page-159.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="us-ny",
        add=["policies/dss/snap/page-159"],
    )

    assert result.changed is True
    assert yaml.safe_load(spec.read_text())["scope"]["us-ny"][0] == (
        "policies/dss/snap/page-159"
    )


def test_sync_program_scope_derives_non_us_federal_prefix(tmp_path: Path) -> None:
    repo = tmp_path / "rulespec-ca"
    spec = repo / "programs/ca-on/snap/fy-2026.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text(
        "program: ca-on/snap\n"
        "period: 2026-01\n"
        "scope:\n"
        "  federal: []\n"
        "outputs: [snap_benefit]\n"
    )
    module = repo / "ca/statutes/example/1.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\n")

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="federal",
        add=["statutes/example/1"],
    )

    assert yaml.safe_load(spec.read_text())["scope"]["federal"] == [
        "statutes/example/1"
    ]


def test_sync_program_scope_preserves_scope_comments(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    comment = "    # Page 369 remains documented for later composition.\n"
    spec.write_text(
        spec.read_text().replace(
            "    - policies/dss/snap/page-369\n",
            comment + "    - policies/dss/snap/page-369\n",
        )
    )

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
        remove=["policies/dss/snap/page-369"],
    )

    assert comment in spec.read_text()


def test_sync_program_scope_inserts_before_following_item_comments(
    tmp_path: Path,
) -> None:
    repo, spec = _repo(tmp_path)
    module = repo / "us-sc/policies/dss/snap/page-200.yaml"
    module.write_text("format: rulespec/v1\n")
    comment = "    # Page 369 has separate composition requirements.\n"
    spec.write_text(
        spec.read_text().replace(
            "    - policies/dss/snap/page-369\n",
            comment + "    - policies/dss/snap/page-369\n",
        )
    )

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-200"],
    )

    updated = spec.read_text()
    assert updated.index("page-200") < updated.index(comment.strip())
    assert updated.index(comment.strip()) < updated.index("page-369")


def test_sync_program_scope_rejects_aliased_sequence(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text()
        .replace(
            "scope:\n",
            "state_imports: &state_imports\n"
            "  - policies/dss/snap/page-163\n"
            "  - policies/dss/snap/page-369\n\n"
            "scope:\n",
        )
        .replace(
            "  state:\n"
            "    - policies/dss/snap/page-163\n"
            "    - policies/dss/snap/page-369\n",
            "  state: *state_imports\n",
        )
    )

    with pytest.raises(ProgramScopeError, match="must not use a YAML alias"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_rejects_aliased_sequence_entry(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        "program: us-sc/snap\n"
        "period: 2026-01\n"
        "shared_import: &shared_import policies/dss/snap/page-163\n"
        "scope:\n"
        "  state:\n"
        "    - *shared_import\n"
        "    - policies/dss/snap/page-369\n"
        "outputs: [snap_benefit]\n"
    )

    with pytest.raises(ProgramScopeError, match="entries must not use YAML aliases"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


@pytest.mark.parametrize("decoration", ["&state_imports", "!!seq"])
def test_sync_program_scope_rejects_decorated_sequence(
    tmp_path: Path,
    decoration: str,
) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "  state:\n",
            f"  state: {decoration}\n",
        )
    )

    with pytest.raises(ProgramScopeError, match="anchor or explicit tag"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
            write=False,
        )


def test_sync_program_scope_rejects_aliased_scope_mapping(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        "program: us-sc/snap\n"
        "period: 2026-01\n"
        "scope_defaults: &scope_defaults\n"
        "  federal:\n"
        "    - regulations/7-cfr/273/9\n"
        "  state:\n"
        "    - policies/dss/snap/page-163\n"
        "    - policies/dss/snap/page-369\n"
        "scope: *scope_defaults\n"
        "unused_scope: *scope_defaults\n"
        "outputs: [snap_benefit]\n"
    )

    with pytest.raises(ProgramScopeError, match="mapping must not use a YAML alias"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_rejects_flow_style_scope_mapping(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        "program: us-sc/snap\n"
        "period: 2026-01\n"
        "scope: {state: []}\n"
        "outputs: [snap_benefit]\n"
    )

    with pytest.raises(ProgramScopeError, match="mapping must use block style"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
            write=False,
        )


def test_sync_program_scope_rejects_scope_root_symlink(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    state_root = repo / "us-sc"
    other_root = repo / "us-ny"
    state_root.rename(other_root)
    state_root.symlink_to(other_root, target_is_directory=True)

    with pytest.raises(
        ProgramScopeError, match="scope root path must not contain symlinks"
    ):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_rejects_unsafe_scope_key(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)

    with pytest.raises(ProgramScopeError, match="lowercase identifier"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="../state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_supports_empty_block_sequence(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        remove=[
            "policies/dss/snap/page-163",
            "policies/dss/snap/page-369",
        ],
    )

    assert result.changed is True
    assert yaml.safe_load(spec.read_text())["scope"]["state"] == []

    repopulated = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    assert repopulated.changed is True
    assert yaml.safe_load(spec.read_text())["scope"]["state"] == [
        "policies/dss/snap/page-159"
    ]


def test_sync_program_scope_supports_inline_empty_sequence(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "  state:\n"
            "    - policies/dss/snap/page-163\n"
            "    - policies/dss/snap/page-369\n",
            "  state: []\n",
        )
    )

    result = sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    assert result.changed is True
    assert yaml.safe_load(spec.read_text())["scope"]["state"] == [
        "policies/dss/snap/page-159"
    ]


def test_sync_program_scope_preserves_crlf(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    original = spec.read_text().replace("\n", "\r\n")
    spec.write_bytes(original.encode())

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    updated = spec.read_bytes()
    assert updated.count(b"\r\n") == updated.count(b"\n")
    assert updated.count(b"\r\n") > 0


def test_sync_program_scope_disables_write_newline_translation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, spec = _repo(tmp_path)
    calls: list[dict[str, object]] = []
    original = program_scope.tempfile.NamedTemporaryFile

    def tracked_temporary_file(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        program_scope.tempfile,
        "NamedTemporaryFile",
        tracked_temporary_file,
    )

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    assert calls[0]["newline"] == ""


def test_sync_program_scope_empties_indentationless_sequence(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "  state:\n"
            "    - policies/dss/snap/page-163\n"
            "    - policies/dss/snap/page-369\n",
            "  state:\n"
            "  - policies/dss/snap/page-163\n"
            "  - policies/dss/snap/page-369\n",
        )
    )

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        remove=[
            "policies/dss/snap/page-163",
            "policies/dss/snap/page-369",
        ],
    )

    assert yaml.safe_load(spec.read_text())["scope"]["state"] == []


def test_sync_program_scope_rejects_non_atomic_addition(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    module = repo / "us-sc/programs/other.yaml"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text("program: us-sc/other\n")

    with pytest.raises(ProgramScopeError, match="do not resolve"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["programs/other"],
        )


def test_sync_program_scope_rejects_companion_test_addition(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    companion = repo / "us-sc/policies/dss/snap/page-999.test.yaml"
    companion.write_text("format: rulespec-test/v1\n")

    with pytest.raises(ProgramScopeError, match="safe repo-relative"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-999.test"],
        )


def test_sync_program_scope_appends_after_unterminated_final_line(
    tmp_path: Path,
) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(spec.read_text().split("\n\noutputs:", 1)[0].rstrip("\n"))

    sync_program_scope(
        repo=repo,
        program_spec=spec.relative_to(repo),
        scope="state",
        add=["policies/dss/snap/page-159"],
    )

    assert yaml.safe_load(spec.read_text())["scope"]["state"] == [
        "policies/dss/snap/page-159",
        "policies/dss/snap/page-163",
        "policies/dss/snap/page-369",
    ]


def test_sync_program_scope_rejects_absolute_program_spec(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)

    with pytest.raises(ProgramScopeError, match="relative to --repo"):
        sync_program_scope(
            repo=repo,
            program_spec=spec,
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_rejects_noncanonical_checkout(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    unrelated = tmp_path / "workspace"
    repo.rename(unrelated)

    with pytest.raises(ProgramScopeError, match="exact canonical"):
        sync_program_scope(
            repo=unrelated,
            program_spec=spec.relative_to(repo),
            scope="state",
            add=["policies/dss/snap/page-159"],
        )


def test_sync_program_scope_rejects_discovery_scope(tmp_path: Path) -> None:
    repo, spec = _repo(tmp_path)
    spec.write_text(
        spec.read_text().replace(
            "  state:\n",
            "  jurisdictions:\n",
        )
    )

    with pytest.raises(ProgramScopeError, match="does not contain RuleSpec imports"):
        sync_program_scope(
            repo=repo,
            program_spec=spec.relative_to(repo),
            scope="jurisdictions",
            add=["us-sc"],
        )


# --replace-reference: one bare condition name swapped for another.

_REF_SPEC = (
    "# header\n"
    "program: us-az/snap\n"
    "period: 2026-01\n\n"
    "scope:\n"
    "  federal:\n"
    "    - regulations/7-cfr/273/9\n"
    "  state:\n"
    "    - policies/des/cat/legacy\n"
    "    - policies/des/other\n\n"
    "outputs:\n"
    "  - snap_benefit\n\n"
    "transformations:\n"
    "  - pattern: any_of\n"
    "    name: az_income_and_resource_eligible\n"
    "    entity: Household\n"
    "    dtype: Judgment\n"
    "    period: Month\n"
    "    conditions:\n"
    "      - old_categorical_route\n"
    "      - az_ordinary_eligible\n"
)


def _rule(name: str, entity: str = "Household", period: str = "Month") -> str:
    return (
        f"  - name: {name}\n"
        "    kind: derived\n"
        f"    entity: {entity}\n"
        "    dtype: Judgment\n"
        f"    period: {period}\n"
    )


def _ref_repo(tmp_path: Path, spec_text: str = _REF_SPEC) -> tuple[Path, Path]:
    repo = tmp_path / "rulespec-us"
    spec = repo / "programs/us-az/snap/fy-2026.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text(spec_text)
    modules = {
        "us/regulations/7-cfr/273/9": _rule("snap_standard_income_eligible"),
        "us-az/policies/des/cat/legacy": _rule("old_categorical_route"),
        "us-az/policies/des/cat/new": _rule("new_categorical_route"),
        "us-az/policies/des/other": _rule("az_other_rule"),
        "us-az/policies/des/wrong-entity": _rule("new_categorical_route", "Person"),
        "us-az/policies/des/also-new": _rule("new_categorical_route"),
        "us-az/policies/des/also-old": _rule("old_categorical_route"),
    }
    for path, rules in modules.items():
        module = repo / f"{path}.yaml"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("format: rulespec/v1\nrules:\n" + rules)
    return repo, spec


def _swap(repo: Path, **kwargs):
    arguments = {
        "repo": repo,
        "program_spec": Path("programs/us-az/snap/fy-2026.yaml"),
        "scope": "state",
        "add": ["policies/des/cat/new"],
        "remove": ["policies/des/cat/legacy"],
        "replace_reference": "old_categorical_route=new_categorical_route",
    }
    arguments.update(kwargs)
    return sync_program_scope(**arguments)


def test_replace_reference_swaps_one_token_and_reports_the_line(
    tmp_path: Path,
) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()

    result = _swap(repo)

    after = spec.read_text()
    assert result.changed is True
    assert result.replaced_reference == (
        "old_categorical_route",
        "new_categorical_route",
    )
    assert result.reference_line_before == "      - old_categorical_route"
    assert result.reference_line_after == "      - new_categorical_route"
    assert after.splitlines()[result.reference_line_number - 1] == (
        "      - new_categorical_route"
    )
    expected = before.replace(
        "    - policies/des/cat/legacy\n", "    - policies/des/cat/new\n"
    ).replace("      - old_categorical_route\n", "      - new_categorical_route\n")
    assert after == expected


def test_replace_reference_check_mode_does_not_write(tmp_path: Path) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()

    result = _swap(repo, write=False)

    assert result.changed is True
    assert result.reference_line_after == "      - new_categorical_route"
    assert spec.read_text() == before


@pytest.mark.parametrize(
    "value",
    ["old_categorical_route", "Old=new", "a=a", "old=new=x", "old = new", "=new"],
)
def test_replace_reference_rejects_a_malformed_argument(
    tmp_path: Path, value: str
) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()
    with pytest.raises(ProgramScopeError, match="OLD=NEW|must differ"):
        _swap(repo, replace_reference=value)
    assert spec.read_text() == before


def test_replace_reference_rejects_old_that_occurs_twice(tmp_path: Path) -> None:
    repo, spec = _ref_repo(
        tmp_path,
        _REF_SPEC + "  # old_categorical_route is read here\n",
    )
    before = spec.read_text()
    with pytest.raises(ProgramScopeError, match="exactly once.*2 times"):
        _swap(repo)
    assert spec.read_text() == before


def test_replace_reference_rejects_missing_old(tmp_path: Path) -> None:
    repo, _ = _ref_repo(tmp_path)
    with pytest.raises(ProgramScopeError, match="0 times"):
        _swap(repo, replace_reference="absent_route=new_categorical_route")


def test_replace_reference_rejects_old_outside_conditions(tmp_path: Path) -> None:
    spec_text = _REF_SPEC.replace(
        "      - old_categorical_route\n", "      - az_other_rule\n"
    ).replace("  - snap_benefit\n", "  - old_categorical_route\n")
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match="not a bare condition name"):
        _swap(repo)


def test_replace_reference_rejects_quoted_condition(tmp_path: Path) -> None:
    spec_text = _REF_SPEC.replace(
        "      - old_categorical_route\n", "      - 'old_categorical_route'\n"
    )
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match="plain, unquoted"):
        _swap(repo)


def test_replace_reference_rejects_new_already_referenced(tmp_path: Path) -> None:
    spec_text = _REF_SPEC.replace(
        "      - az_ordinary_eligible\n", "      - new_categorical_route\n"
    )
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match="already referenced"):
        _swap(repo)


def test_replace_reference_rejects_new_without_definer(tmp_path: Path) -> None:
    repo, _ = _ref_repo(tmp_path)
    with pytest.raises(
        ProgramScopeError, match="new_categorical_route must be defined.*found 0"
    ):
        _swap(repo, add=[])


def test_replace_reference_rejects_two_definers_of_new(tmp_path: Path) -> None:
    repo, _ = _ref_repo(tmp_path)
    with pytest.raises(ProgramScopeError, match="found 2"):
        _swap(repo, add=["policies/des/cat/new", "policies/des/also-new"])


def test_replace_reference_rejects_entity_mismatch(tmp_path: Path) -> None:
    repo, _ = _ref_repo(tmp_path)
    with pytest.raises(ProgramScopeError, match="does not match"):
        _swap(repo, add=["policies/des/wrong-entity"])


def test_replace_reference_rejects_old_still_defined(tmp_path: Path) -> None:
    repo, _ = _ref_repo(tmp_path)
    with pytest.raises(ProgramScopeError, match="still defined"):
        _swap(repo, remove=["policies/des/other"])


def test_replace_reference_rejects_old_without_one_definer_before(
    tmp_path: Path,
) -> None:
    spec_text = _REF_SPEC.replace(
        "    - policies/des/other\n",
        "    - policies/des/also-old\n    - policies/des/other\n",
    )
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match="before the change.*found 2"):
        _swap(repo, remove=["policies/des/cat/legacy", "policies/des/also-old"])


def test_replace_reference_rejects_a_change_of_more_than_one_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()
    original = program_scope._splice_reference

    def faulty(text, node, new):
        # A splice that also rewrites another name must be refused, not written.
        return original(text, node, new).replace("az_ordinary_eligible", "az_x")

    monkeypatch.setattr(program_scope, "_splice_reference", faulty)
    with pytest.raises(ProgramScopeError, match="more than one condition"):
        _swap(repo)
    assert spec.read_text() == before


def test_replace_reference_rejects_a_same_line_change_of_another_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_text = _REF_SPEC.replace(
        "    conditions:\n      - old_categorical_route\n      - az_ordinary_eligible\n",
        "    conditions: [old_categorical_route, az_ordinary_eligible]\n",
    )
    repo, spec = _ref_repo(tmp_path, spec_text)
    before = spec.read_text()
    original = program_scope._splice_reference

    def faulty(text, node, new):
        return original(text, node, new).replace("az_ordinary_eligible]", "az_x]")

    monkeypatch.setattr(program_scope, "_splice_reference", faulty)
    with pytest.raises(ProgramScopeError, match="more than one condition"):
        _swap(repo)
    assert spec.read_text() == before


def test_replace_reference_swaps_one_name_in_a_flow_condition_list(
    tmp_path: Path,
) -> None:
    spec_text = _REF_SPEC.replace(
        "    conditions:\n      - old_categorical_route\n      - az_ordinary_eligible\n",
        "    conditions: [old_categorical_route, az_ordinary_eligible]\n",
    )
    repo, _ = _ref_repo(tmp_path, spec_text)
    result = _swap(repo, write=False)
    assert result.reference_line_after == (
        "    conditions: [new_categorical_route, az_ordinary_eligible]"
    )


def test_replace_reference_rejects_a_change_outside_the_reference_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()
    original = program_scope._splice_reference

    def faulty(text, node, new):
        # Same parsed payload, but a comment on another line changes.
        return original(text, node, new).replace("# header", "# changed")

    monkeypatch.setattr(program_scope, "_splice_reference", faulty)
    with pytest.raises(ProgramScopeError, match="more than one token"):
        _swap(repo)
    assert spec.read_text() == before


@pytest.mark.parametrize(
    "spec_text",
    [
        # A merge key copies the transformation, so one token is two reads.
        _REF_SPEC.replace("  - pattern: any_of\n", "  - &t1\n    pattern: any_of\n")
        + "  - <<: *t1\n    name: az_copy\n",
        # An alias elsewhere repeats the whole transformation.
        _REF_SPEC.replace("  - pattern: any_of\n", "  - &t1\n    pattern: any_of\n")
        + "extra: *t1\n",
        # An anchor alone on the condition scalar.
        _REF_SPEC.replace(
            "      - old_categorical_route\n", "      - &c old_categorical_route\n"
        ),
    ],
    ids=["merge-key", "alias", "anchor"],
)
def test_replace_reference_rejects_anchors_aliases_and_merge_keys(
    tmp_path: Path, spec_text: str
) -> None:
    repo, spec = _ref_repo(tmp_path, spec_text)
    before = spec.read_text()
    with pytest.raises(ProgramScopeError, match="anchor, alias or merge key"):
        _swap(repo)
    assert spec.read_text() == before


def test_replace_reference_rejects_a_tagged_condition(tmp_path: Path) -> None:
    spec_text = _REF_SPEC.replace(
        "      - old_categorical_route\n", "      - !!str old_categorical_route\n"
    )
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match="plain, unquoted"):
        _swap(repo)


def test_replace_reference_rejects_invalid_program_yaml(tmp_path: Path) -> None:
    repo, spec = _ref_repo(tmp_path)
    original = program_scope.yaml.parse

    def broken(text):
        raise yaml.YAMLError("broken")

    # sync_program_scope parses first; only the reference step uses yaml.parse.
    program_scope.yaml.parse = broken
    try:
        with pytest.raises(ProgramScopeError, match="invalid ProgramSpec YAML"):
            _swap(repo)
    finally:
        program_scope.yaml.parse = original


def _write_module(repo: Path, path: str, body: str) -> None:
    module = repo / f"{path}.yaml"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(body)


@pytest.mark.parametrize(
    ("rule", "match"),
    [
        (_rule("new_categorical_route", period="Year"), "does not match"),
        (
            _rule("new_categorical_route").replace("dtype: Judgment", "dtype: Money"),
            "does not match",
        ),
    ],
    ids=["period", "dtype"],
)
def test_replace_reference_rejects_period_and_dtype_mismatch(
    tmp_path: Path, rule: str, match: str
) -> None:
    repo, _ = _ref_repo(tmp_path)
    _write_module(
        repo, "us-az/policies/des/cat/new", "format: rulespec/v1\nrules:\n" + rule
    )
    with pytest.raises(ProgramScopeError, match=match):
        _swap(repo)


def test_replace_reference_rejects_old_without_entity_or_period(
    tmp_path: Path,
) -> None:
    repo, _ = _ref_repo(tmp_path)
    _write_module(
        repo,
        "us-az/policies/des/cat/legacy",
        "format: rulespec/v1\nrules:\n  - name: old_categorical_route\n"
        "    kind: parameter\n    dtype: Judgment\n",
    )
    _write_module(
        repo,
        "us-az/policies/des/cat/new",
        "format: rulespec/v1\nrules:\n  - name: new_categorical_route\n"
        "    kind: parameter\n    dtype: Judgment\n",
    )
    with pytest.raises(ProgramScopeError, match="does not match"):
        _swap(repo)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("format: rulespec/v1\nrules: {}\n", "malformed rules"),
        ("format: rulespec/v1\nrules: [\n", "cannot read scope module"),
    ],
    ids=["malformed-rules", "unreadable"],
)
def test_replace_reference_rejects_a_bad_scope_module(
    tmp_path: Path, body: str, match: str
) -> None:
    repo, _ = _ref_repo(tmp_path)
    _write_module(repo, "us-az/policies/des/other", body)
    with pytest.raises(ProgramScopeError, match=match):
        _swap(repo)


def test_replace_reference_rejects_a_scope_module_that_does_not_resolve(
    tmp_path: Path,
) -> None:
    repo, _ = _ref_repo(tmp_path)
    (repo / "us-az/policies/des/other.yaml").unlink()
    with pytest.raises(ProgramScopeError, match="does not resolve"):
        _swap(repo)


def test_replace_reference_requires_a_removal_in_the_same_call(
    tmp_path: Path,
) -> None:
    repo, spec = _ref_repo(tmp_path)
    before = spec.read_text()
    with pytest.raises(ProgramScopeError, match="--remove of the module"):
        _swap(repo, add=[], remove=[])
    assert spec.read_text() == before


def test_program_scope_sync_command_prints_the_reference_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import json

    from axiom_encode.cli import cmd_program_scope_sync

    repo, _ = _ref_repo(tmp_path)
    arguments = dict(
        repo=repo,
        program_spec=Path("programs/us-az/snap/fy-2026.yaml"),
        scope="state",
        add=["policies/des/cat/new"],
        remove=["policies/des/cat/legacy"],
        replace_reference="old_categorical_route=new_categorical_route",
        check=False,
    )
    # --check exits 1 when the file would change.
    with pytest.raises(SystemExit) as exit_info:
        cmd_program_scope_sync(
            argparse.Namespace(json=True, **{**arguments, "check": True})
        )
    assert exit_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["replaced_reference"] == [
        "old_categorical_route",
        "new_categorical_route",
    ]
    assert payload["reference_line_after"] == "      - new_categorical_route"

    cmd_program_scope_sync(argparse.Namespace(json=False, **arguments))
    out = capsys.readouterr().out
    assert "updated: programs/us-az/snap/fy-2026.yaml scope=state" in out
    assert "  before:       - old_categorical_route" in out
    assert "  after:        - new_categorical_route" in out


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        # NEW spelled with an escape in a double-quoted condition.
        ('      - "new_categorical\\x5froute"\n', "already referenced"),
        # OLD spelled with an escape in another transformation's text.
        (
            "  - pattern: all_of\n    name: az_other\n"
            '    formula: "old_categorical\\x5froute"\n',
            "exactly once.*2 times",
        ),
        # OLD split by a double-quoted line continuation.
        (
            "  - pattern: all_of\n    name: az_other\n"
            '    formula: "old_categorical\\\n      _route"\n',
            "exactly once.*2 times",
        ),
    ],
    ids=["escaped-new", "escaped-old", "continued-old"],
)
def test_replace_reference_counts_decoded_scalar_values(
    tmp_path: Path, extra: str, match: str
) -> None:
    repo, spec = _ref_repo(tmp_path, _REF_SPEC + extra)
    before = spec.read_text()
    with pytest.raises(ProgramScopeError, match=match):
        _swap(repo)
    assert spec.read_text() == before


@pytest.mark.parametrize(
    ("federal", "match"),
    [
        ("    - 1\n", "must contain only strings"),
        ("    - ../x\n", "safe repo-relative"),
    ],
    ids=["non-string", "unsafe-path"],
)
def test_replace_reference_rejects_a_bad_other_scope_key(
    tmp_path: Path, federal: str, match: str
) -> None:
    spec_text = _REF_SPEC.replace("    - regulations/7-cfr/273/9\n", federal)
    repo, _ = _ref_repo(tmp_path, spec_text)
    with pytest.raises(ProgramScopeError, match=match):
        _swap(repo)
