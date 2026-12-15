import ast
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
POLICY = json.loads((ROOT / "security" / "surface-policy.json").read_text())


def test_rest_inventory_is_classified_exactly_once() -> None:
    tree = ast.parse(
        (ROOT / "adapters" / "input" / "api.py").read_text(encoding="utf-8")
    )
    actual: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(
                decorator.func, ast.Attribute
            ):
                continue
            method = decorator.func.attr.upper()
            if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
                continue
            if not decorator.args or not isinstance(decorator.args[0], ast.Constant):
                continue
            actual.add((method, str(decorator.args[0].value)))
    expected = {(item["method"], item["path"]) for item in POLICY["rest"]}

    assert POLICY["default"] == "deny"
    assert len(expected) == len(POLICY["rest"])
    assert actual == expected
