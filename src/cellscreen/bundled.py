"""Locate bundled example screens and agent skills from either an installed wheel or a repo checkout."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_BUNDLED_DIR = _PKG_DIR / "_bundled"
_REPO_ROOT = _PKG_DIR.parent.parent

EXAMPLE_SPECS: dict[str, tuple[str, str]] = {
    "tahoe": ("tahoe_drugs.json", "4-drug Tahoe-100M small-molecule screen (Panobinostat, Vorinostat, Trametinib, Bortezomib)"),
    "k562": ("k562_crispr.json", "K562 single & combinatorial CRISPRi screen (MYC, TP53, MYC+TP53)"),
}


def resolve_examples_dir() -> Path:
    """Return directory containing bundled example JSON specs."""
    bundled = _BUNDLED_DIR / "examples"
    if bundled.is_dir():
        return bundled
    repo = _REPO_ROOT / "examples"
    if repo.is_dir():
        return repo
    raise FileNotFoundError("Bundled examples directory not found in package or repository.")


def resolve_example_path(name: str) -> Path:
    """Resolve a short example name (e.g. 'tahoe', 'k562') or filename to its JSON file."""
    key = name.strip().lower()
    examples_dir = resolve_examples_dir()
    if key in EXAMPLE_SPECS:
        filename = EXAMPLE_SPECS[key][0]
        candidate = examples_dir / filename
        if candidate.is_file():
            return candidate
    direct = examples_dir / (key if key.endswith(".json") else f"{key}.json")
    if direct.is_file():
        return direct
    valid = ", ".join(sorted(EXAMPLE_SPECS))
    raise KeyError(f"Unknown example '{name}'. Available examples: {valid}")


def resolve_skill_source(target: str) -> Path:
    """Return path to the bundled skill directory for 'claude' or 'agents' (Codex/Antigravity)."""
    if target not in ("claude", "agents"):
        raise ValueError(f"Unsupported skill target: {target}")
    bundled = _BUNDLED_DIR / "skills" / target / "cellscreen"
    if bundled.is_dir():
        return bundled
    repo = (
        _REPO_ROOT / ".claude" / "skills" / "cellscreen"
        if target == "claude"
        else _REPO_ROOT / ".agents" / "skills" / "cellscreen"
    )
    if repo.is_dir():
        return repo
    raise FileNotFoundError(f"Bundled skill directory for '{target}' not found.")


@dataclass(frozen=True)
class SkillInstallResult:
    """Outcome for one agent's global skill installation."""

    agent: str
    source: Path
    destination: Path
    action: str  # "installed" | "would_install" | "skipped"
    note: str = ""


def default_skill_destinations(env: dict[str, str] | None = None) -> list[tuple[str, str, Path]]:
    """Compute (agent_label, source_key, destination_dir) honoring CLAUDE_CONFIG_DIR & CODEX_HOME."""
    e = env if env is not None else os.environ
    home = Path.home()
    claude_dir = Path(e.get("CLAUDE_CONFIG_DIR") or (home / ".claude")).expanduser()
    codex_dir = Path(e.get("CODEX_HOME") or (home / ".codex")).expanduser()
    agy_dir = home / ".gemini" / "config"
    return [
        ("Claude Code", "claude", claude_dir / "skills" / "cellscreen"),
        ("Codex", "agents", codex_dir / "skills" / "cellscreen"),
        ("Antigravity", "agents", agy_dir / "skills" / "cellscreen"),
    ]


def install_agent_skills(
    *,
    agents: list[str] | None = None,
    force: bool = False,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
) -> list[SkillInstallResult]:
    """Copy bundled skills into global Claude Code, Codex, and Antigravity skill directories.

    Copies instead of symlinking so skills keep working even if installed via ephemeral `uvx`
    or upgraded across virtualenv paths. Refuses to overwrite non-empty existing folders unless
    `force=True`.
    """
    selected = {a.strip().lower() for a in agents} if agents else None
    results: list[SkillInstallResult] = []

    for label, src_key, dst in default_skill_destinations(env=env):
        if selected is not None and label.lower().replace(" ", "-") not in selected and src_key not in selected and label.lower().split()[0] not in selected:
            continue
        src = resolve_skill_source(src_key)

        if dst.exists() or dst.is_symlink():
            if not force:
                results.append(
                    SkillInstallResult(
                        agent=label,
                        source=src,
                        destination=dst,
                        action="skipped",
                        note="already exists (pass --force to replace)",
                    )
                )
                continue
            if not dry_run:
                if dst.is_symlink() or dst.is_file():
                    dst.unlink()
                else:
                    shutil.rmtree(dst)

        if dry_run:
            results.append(
                SkillInstallResult(
                    agent=label,
                    source=src,
                    destination=dst,
                    action="would_install",
                )
            )
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        if src_key == "claude" and not (dst / "references").exists():
            agents_refs = resolve_skill_source("agents") / "references"
            if agents_refs.is_dir():
                shutil.copytree(agents_refs, dst / "references")
        results.append(
            SkillInstallResult(
                agent=label,
                source=src,
                destination=dst,
                action="installed",
            )
        )

    return results
