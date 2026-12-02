import ast
from pathlib import Path

import pytest

from georeset_photos import __file__ as package_init

MODULES = sorted(Path(package_init).parent.glob("*.py"))


def _is_script_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and ast.unparse(node.test).replace("'", '"') == '__name__ == "__main__"'


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_a_module_runs_as_a_script_only_after_all_its_definitions(path):
    body = ast.parse(path.read_text(encoding="utf-8")).body
    guards = [i for i, node in enumerate(body) if _is_script_guard(node)]
    if guards:
        assert guards == [len(body) - 1], f"{path.name}: the __main__ block must be the last statement"
