"""The sync rewrites module paths, keeps op namespaces, and refuses modules it does not ship."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync", ROOT / "scripts/sync_from_specdec.py")
assert spec and spec.loader
sync = importlib.util.module_from_spec(spec)
sys.modules["sync"] = sync
spec.loader.exec_module(sync)


def test_module_paths_point_at_this_package() -> None:
    text = (
        "from spec_dec.models.gdn_mixer import GDNMixerConfig\n"
        "from spec_dec.vllm_plugin import kda_kernels\n"
        "from spec_dec.third_party.fla_dhu_reads import dhu_reads\n"
        'cls = "spec_dec.vllm_plugin.kda_nope_model.KdaNopeSpeculator"\n'
    )
    assert sync.rewrite_imports(text) == (
        "from kestrel_vllm.models.gdn_mixer import GDNMixerConfig\n"
        "from kestrel_vllm.plugin import kda_kernels\n"
        "from kestrel_vllm.third_party.fla_dhu_reads import dhu_reads\n"
        'cls = "kestrel_vllm.plugin.kda_nope_model.KdaNopeSpeculator"\n'
    )


def test_op_namespace_config_keys_and_logger_names_stay() -> None:
    text = (
        '@torch.library.custom_op("spec_dec::kda_draft", mutates_args=())\n'
        "y = torch.ops.spec_dec.kda_draft(x)\n"
        'KEY = "spec_dec_layer_kinds"\n'
        'logger = init_logger("vllm.spec_dec.kda_nope")\n'
    )
    assert sync.rewrite_imports(text) == text


@pytest.mark.parametrize(
    "line", ["from spec_dec.train.cotrain import CoDrafter", "    import spec_dec.eval.bench_tau"]
)
def test_an_unshipped_module_is_refused(line: str) -> None:
    with pytest.raises(sync.SyncError, match="spec_dec"):
        sync.rewrite_imports(line + "\n")


def test_a_missing_upstream_file_is_refused(tmp_path: Path) -> None:
    group = sync.SyncGroup("src/spec_dec/models", "out", ("nope.py",))
    with pytest.raises(sync.SyncError, match="missing upstream"):
        sync.plan_group(tmp_path, tmp_path, group)


def synced(text: str, is_test: bool = False) -> list[sync.SyncedFile]:
    return [sync.SyncedFile(Path("x.py"), sync.rewrite_imports(text), is_test)]


@pytest.mark.parametrize(
    "line",
    [
        "from spec_dec.data.long_tau import LongTauSlice",
        "from spec_dec.vllm_plugin import convert",
        "def f():\n    import spec_dec.models.official",
    ],
)
def test_an_unshipped_module_under_a_renamed_package_is_refused(line: str) -> None:
    with pytest.raises(sync.SyncError, match="unshipped"):
        sync.check_closure(synced(line + "\n"))


def test_shipped_modules_and_symbols_pass() -> None:
    sync.check_closure(
        synced(
            "from spec_dec.vllm_plugin import kda_kernels\n"
            "from spec_dec.models.gdn_mixer import GDNMixerConfig\n"
            "import spec_dec.vllm_plugin.kda_ops\n"
        )
    )


def test_test_only_imports_pass_in_tests_alone() -> None:
    line = "from spec_dec.vllm_plugin.kda_hill import harness\n"
    sync.check_closure(synced(line, is_test=True))
    with pytest.raises(sync.SyncError, match="kda_hill"):
        sync.check_closure(synced(line))


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(ROOT / "src").with_suffix("").parts).removesuffix(".__init__")


def test_synced_files_import_only_synced_modules() -> None:
    synced = {ROOT / g.dest / Path(n).name for g in sync.GROUPS for n in g.files}
    sync.check_closure(
        [sync.SyncedFile(p, p.read_text(), is_test="tests" in p.parts) for p in sorted(synced)]
    )


def test_hand_written_files_import_existing_modules() -> None:
    sources = sorted((ROOT / "src").rglob("*.py"))
    existing = {module_name(p) for p in sources}
    synced = {ROOT / g.dest / Path(n).name for g in sync.GROUPS for n in g.files}
    for path in sources:
        if path in synced:
            continue
        missing = sync.imported_modules(path.read_text()) - existing
        assert not missing, f"{path.name} imports {missing}"
