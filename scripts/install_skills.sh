#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

# Respect relocated agent homes (e.g. CLAUDE_CONFIG_DIR, CODEX_HOME) so the
# skills land where each agent actually looks for them.
CLAUDE_SKILLS_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}/skills"
CODEX_SKILLS_DIR="${CODEX_HOME:-$HOME/.codex}/skills"
# Antigravity's documented global skills path.
ANTIGRAVITY_SKILLS_DIR="$HOME/.gemini/config/skills"

install_skill() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "$dst")"
  if [ -L "$dst" ]; then
    rm "$dst"
  elif [ -e "$dst" ]; then
    echo "Refusing to replace $dst: it exists and is not a symlink. Move it aside and re-run." >&2
    return 1
  fi
  ln -s "$src" "$dst"
  echo "Linked $dst -> $src"
}

install_skill "$REPO_ROOT/.claude/skills/cellscreen" "$CLAUDE_SKILLS_DIR/cellscreen"
install_skill "$REPO_ROOT/.agents/skills/cellscreen" "$CODEX_SKILLS_DIR/cellscreen"
install_skill "$REPO_ROOT/.agents/skills/cellscreen" "$ANTIGRAVITY_SKILLS_DIR/cellscreen"

echo "CellScreen skills installed globally for Claude Code, Codex, and Antigravity."
