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
