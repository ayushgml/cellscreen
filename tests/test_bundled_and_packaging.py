"""Tests for bundled example screens, `init --example`, and `install-skills`."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from cellscreen.bundled import install_agent_skills, resolve_example_path
from cellscreen.cli import app
from cellscreen.store import RunStore

runner = CliRunner()


def test_resolve_bundled_examples() -> None:
    for name in ("tahoe", "k562"):
        path = resolve_example_path(name)
        assert path.is_file()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["perturbations"]


def test_cli_init_with_bundled_example(tmp_path: Path) -> None:
    run_dir = tmp_path / "demo"
    res = runner.invoke(app, ["init", str(run_dir), "--example", "tahoe"])
    assert res.exit_code == 0, res.output
    manifest = RunStore(run_dir).load_manifest()
    assert manifest.dataset == "tahoe"
    assert len(manifest.perturbations) == 4


def test_cli_examples_show() -> None:
    res = runner.invoke(app, ["examples", "--show", "k562"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["dataset"] == "k562"


def test_cli_learn_lists_cancers_and_their_starter_cell_lines() -> None:
    result = runner.invoke(app, ["learn"])
    assert result.exit_code == 0, result.output
    assert "| Lung | A549, NCI-H460 |" in result.output
    assert "| Breast | BT-474, MCF7 |" in result.output
    assert "| Leukemia | K562 |" in result.output


def test_cli_learn_compares_real_measurements_within_the_selected_cancer() -> None:
    report = runner.invoke(app, ["learn", "--cancer", "Lung cancer"])
    assert report.exit_code == 0, report.output
    assert "| A549 | Lung | Less | -0.0859 |" in report.output
    assert "| NCI-H460 | Lung | More | +0.0842 |" in report.output
    assert "BT-474" not in report.output and "HT-29" not in report.output
    assert "0.05 µM" in report.output and "24 hours" in report.output
    assert "https://doi.org/10.1016/j.cell.2026.08.035" in report.output
    assert "1 treated sample" in report.output

    follow_up = runner.invoke(
        app, ["learn", "--cancer", "lung", "--drug", "paclitaxel", "--gene", "mki67"]
    )
    assert follow_up.exit_code == 0, follow_up.output
    assert "| A549 | Lung | More | +0.1776 |" in follow_up.output

    missing = runner.invoke(app, ["learn", "--cancer", "lung", "--drug", "unavailable"])
    assert missing.exit_code != 0
    assert "Paclitaxel" in missing.output and "Trametinib" in missing.output


def test_cli_learn_keeps_study_conditions_separate() -> None:
    result = runner.invoke(app, ["learn", "--cancer", "breast"])
    assert result.exit_code == 0, result.output
    tahoe, sciplex = result.output.split("## sci-Plex 3")
    assert "BT-474" in tahoe and "0.05 µM" in tahoe
    assert "MCF7" in sciplex and "0.1 µM" in sciplex

    one_line = runner.invoke(app, ["learn", "--cancer", "breast", "--cell-line", "mcf7"])
    assert one_line.exit_code == 0, one_line.output
    assert "MCF7" in one_line.output and "BT-474" not in one_line.output


def test_lesson_followups_preserve_the_displayed_experiment() -> None:
    for drug, line, excluded in (
        ("paclitaxel", "BT-474", "Dasatinib"),
        ("dasatinib", "MCF7", "Paclitaxel"),
    ):
        result = runner.invoke(app, ["learn", "--cancer", "breast", "--drug", drug])
        assert result.exit_code == 0, result.output
        followups = result.output.split("## What you can ask next")[1]
        assert line in followups and "Trametinib" in followups
        assert excluded not in followups

    mixed = runner.invoke(app, ["learn", "--cancer", "breast"])
    followups = mixed.output.split("## What you can ask next")[1].splitlines()
    assert any("BT-474" in line and "Paclitaxel" in line and "Dasatinib" not in line for line in followups)
    assert any("MCF7" in line and "Dasatinib" in line and "Paclitaxel" not in line for line in followups)


def test_install_agent_skills_copies_and_respects_env(tmp_path: Path) -> None:
    claude_cfg = tmp_path / "claude_cfg"
    codex_cfg = tmp_path / "codex_cfg"
    env = {
        "CLAUDE_CONFIG_DIR": str(claude_cfg),
        "CODEX_HOME": str(codex_cfg),
    }

    dry = install_agent_skills(agents=["claude", "codex"], dry_run=True, env=env)
    assert [r.action for r in dry] == ["would_install", "would_install"]
    assert not (claude_cfg / "skills" / "cellscreen").exists()

    installed = install_agent_skills(agents=["claude", "codex"], env=env)
    assert [r.action for r in installed] == ["installed", "installed"]
    assert (claude_cfg / "skills" / "cellscreen" / "SKILL.md").is_file()
    assert (claude_cfg / "skills" / "cellscreen" / "references" / "reference.md").is_file()
    assert (codex_cfg / "skills" / "cellscreen" / "SKILL.md").is_file()
    assert (codex_cfg / "skills" / "cellscreen" / "references" / "reference.md").is_file()

    # Without --force, existing directories are preserved
    second = install_agent_skills(agents=["claude"], env=env)
    assert second[0].action == "skipped"

    # With --force, replaces cleanly
    forced = install_agent_skills(agents=["claude"], force=True, env=env)
    assert forced[0].action == "installed"
