"""Copy Kestrel's serving code from the training repo into this package, rewriting imports.

    uv run python scripts/sync_from_specdec.py --src <training-repo checkout>

The training repo stays the source of truth; this repo is a release snapshot. Synced files are
overwritten on every run, so never edit them here: fix them upstream and sync again.
"""

import argparse
import ast
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

PLUGIN_FILES = (
    "cells.py",
    "draft_quant.py",
    "kda_chunk.py",
    "kda_kernels.py",
    "kda_nope_config.py",
    "kda_nope_model.py",
    "kda_ops.py",
    "kda_served.py",
    "kda_state.py",
    "kda_triton.py",
    "names.py",
    "stack.py",
    "step_timing.py",
    "tau_check.py",
    "w8a16.py",
)
MODEL_FILES = (
    "doc_segments.py",
    "gdn.py",
    "gdn_chunked.py",
    "gdn_fla.py",
    "gdn_mixer.py",
    "kda_read.py",
    "kda_read_triton.py",
    "linear_add.py",
)
THIRD_PARTY_FILES = ("fla_dhu_reads.py",)
# The bench/v1 prompt and record types the parity check reads (pure pydantic).
DATA_FILES = ("benchmarks.py", "prompt_records.py")
TEST_FILES = (
    "vllm_plugin/test_kda_served.py",
    "vllm_plugin/test_names.py",
    "vllm_plugin/test_stack.py",
    "vllm_plugin/test_step_timing.py",
    "vllm_plugin/test_w8a16.py",
)

# Dotted module paths only: the `spec_dec::` op namespace and `spec_dec_*` config keys stay.
PACKAGE_RENAMES = (
    ("spec_dec.vllm_plugin", "kestrel_vllm.plugin"),
    ("spec_dec.models", "kestrel_vllm.models"),
    ("spec_dec.third_party", "kestrel_vllm.third_party"),
    ("spec_dec.data", "kestrel_vllm.data"),
)
# Import statements only: the `vllm.spec_dec.kda_nope` logger name is not a module.
LEFTOVER = re.compile(r"^\s*(?:from|import)\s+(spec_dec(?:\.\w+)*)", re.MULTILINE)
SOURCE_FILE = "SYNCED_FROM"
PACKAGE = "kestrel_vllm"
# Synced tests may import these unshipped modules only from tests deselected in tests/conftest.py.
TEST_ONLY_IMPORTS = frozenset({"kestrel_vllm.plugin.kda_hill"})


class SyncGroup(NamedTuple):
    source: str
    dest: str
    files: tuple[str, ...]


GROUPS = (
    SyncGroup("src/spec_dec/vllm_plugin", "src/kestrel_vllm/plugin", PLUGIN_FILES),
    SyncGroup("src/spec_dec/models", "src/kestrel_vllm/models", MODEL_FILES),
    SyncGroup("src/spec_dec/third_party", "src/kestrel_vllm/third_party", THIRD_PARTY_FILES),
    SyncGroup("src/spec_dec/data", "src/kestrel_vllm/data", DATA_FILES),
    SyncGroup("tests", "tests/synced", TEST_FILES),
)


class SyncError(RuntimeError):
    pass


def rewrite_imports(text: str) -> str:
    """Point every `spec_dec.*` module path at this package; refuse any module we don't ship."""
    for old, new in PACKAGE_RENAMES:
        text = text.replace(old, new)
    leftover = LEFTOVER.search(text)
    if leftover:
        raise SyncError(f"synced code still imports {leftover.group(1)!r}; add it to the sync")
    return text


class SyncedFile(NamedTuple):
    target: Path
    text: str
    is_test: bool


def plan_group(src_root: Path, dest_root: Path, group: SyncGroup) -> list[SyncedFile]:
    planned: list[SyncedFile] = []
    for name in group.files:
        source = src_root / group.source / name
        if not source.is_file():
            raise SyncError(f"{source} is missing upstream")
        target = dest_root / group.dest / Path(name).name
        is_test = group.dest.startswith("tests")
        planned.append(SyncedFile(target, rewrite_imports(source.read_text()), is_test))
    return planned


def shipped_modules() -> frozenset[str]:
    """Dotted names of every module the package ships: synced sources and their packages."""
    names = {PACKAGE}
    for group in GROUPS:
        if not group.dest.startswith("src/"):
            continue
        package = group.dest.removeprefix("src/").replace("/", ".")
        names.add(package)
        names.update(f"{package}.{Path(f).stem}" for f in group.files)
    return frozenset(names)


def imported_modules(text: str) -> set[str]:
    """Every `kestrel_vllm.*` module a file imports, lazy imports included.

    `from <package> import x` names a submodule, since the package `__init__`s are docstrings only.
    """
    shipped_packages = {PACKAGE} | {
        g.dest.removeprefix("src/").replace("/", ".") for g in GROUPS if g.dest.startswith("src/")
    }
    found: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == PACKAGE)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] != PACKAGE:
                continue
            if node.module in shipped_packages:
                found.update(f"{node.module}.{a.name}" for a in node.names)
            else:
                found.add(node.module)
    return found


def check_closure(planned: list[SyncedFile]) -> None:
    """Refuse a sync whose code imports a `kestrel_vllm` module the package does not ship."""
    shipped = shipped_modules()
    for item in planned:
        allowed = shipped | TEST_ONLY_IMPORTS if item.is_test else shipped
        missing = sorted(imported_modules(item.text) - allowed)
        if missing:
            raise SyncError(f"{item.target.name} imports unshipped {missing}; add them to the sync")


def upstream_commit(src_root: Path) -> str:
    """The upstream HEAD, marked dirty if its synced folders have uncommitted changes."""
    head = subprocess.run(
        ["git", "-C", str(src_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    paths = [g.source for g in GROUPS]
    dirty = subprocess.run(
        ["git", "-C", str(src_root), "status", "--porcelain", "--", *paths],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return f"{head}-dirty" if dirty else head


def sync(src_root: Path, dest_root: Path) -> list[Path]:
    planned = [f for group in GROUPS for f in plan_group(src_root, dest_root, group)]
    check_closure(planned)
    for item in planned:
        item.target.parent.mkdir(parents=True, exist_ok=True)
        item.target.write_text(item.text)
    written = [item.target for item in planned]
    (dest_root / "src/kestrel_vllm" / SOURCE_FILE).write_text(upstream_commit(src_root) + "\n")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, required=True, help="training repo checkout")
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1]
    for path in sync(args.src.expanduser().resolve(), dest):
        print(path.relative_to(dest))


if __name__ == "__main__":
    main()
