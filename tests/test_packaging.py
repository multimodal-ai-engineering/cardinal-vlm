"""model/ must work as the wheel's cardinal._vlm copy (pyproject.toml, force-include).

So files in model/ import each other relatively and import nothing from the other
repo folders, which the wheel leaves out. scripts/check_wheel.sh tests the built wheel.
"""

import ast
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
REPO_ONLY = {"model", "pipeline", "train", "eval", "track_a", "scripts", "tests"}


def absolute_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_model_imports_only_relative_and_third_party():
    files = sorted(MODEL_DIR.glob("*.py"))
    assert files
    for path in files:
        bad = absolute_imports(path) & REPO_ONLY
        assert not bad, f"{path.name} imports {sorted(bad)}"
