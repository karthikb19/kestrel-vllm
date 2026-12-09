"""Every Modal function scales down at once, times out, and reads specdec-runs read-only."""

import ast
import tomllib
from pathlib import Path

INFRA = Path(__file__).resolve().parents[1] / "infra"


def modal_functions(path: Path) -> list[tuple[str, ast.Call]]:
    out: list[tuple[str, ast.Call]] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.FunctionDef):
            for deco in node.decorator_list:
                if (
                    isinstance(deco, ast.Call)
                    and isinstance(deco.func, ast.Attribute)
                    and deco.func.attr == "function"
                ):
                    out.append((node.name, deco))
    return out


def keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


FUNCTIONS = [f for p in sorted(INFRA.glob("modal_*.py")) for f in modal_functions(p)]


def test_the_scan_finds_both_functions() -> None:
    assert {name for name, _ in FUNCTIONS} == {
        "upload_weights",
        "build_dataset",
        "generate",
        "parity_decode",
    }


def test_every_function_scales_down_at_once_and_times_out() -> None:
    for name, call in FUNCTIONS:
        window = keyword(call, "scaledown_window")
        assert isinstance(window, ast.Name) and window.id == "SCALEDOWN_WINDOW_S", name
        assert keyword(call, "timeout") is not None, name


def test_specdec_runs_is_only_ever_mounted_read_only() -> None:
    for path in sorted(INFRA.glob("modal_*.py")):
        tree = ast.parse(path.read_text())
        parent = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Name) and node.id == "specdec_runs"):
                continue
            above = parent[id(node)]
            if isinstance(above, ast.Assign) and node in above.targets:
                continue
            assert isinstance(above, ast.Attribute) and above.attr == "read_only", (
                f"{path.name}:{node.lineno} uses specdec_runs without .read_only()"
            )


def test_the_vllm_image_ships_every_file_pyproject_names() -> None:
    project = tomllib.loads((INFRA.parent / "pyproject.toml").read_text())["project"]
    named = [project["readme"], *project.get("license-files", [])]
    source = (INFRA / "modal_release.py").read_text()
    for name in named:
        assert f'"/opt/kestrel-vllm/{name}"' in source, name
