"""`register()` adds Kestrel's class and method to vLLM once, and points at real symbols."""

import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest

from kestrel_vllm import register as reg
from kestrel_vllm.plugin.names import KDA_NOPE_ARCHITECTURE, KDA_NOPE_METHOD

ROOT = Path(__file__).resolve().parents[1]


class FakeRegistry:
    def __init__(self) -> None:
        self.models: dict[str, str] = {}

    def get_supported_archs(self) -> list[str]:
        return list(self.models)

    def register_model(self, arch: str, cls: str) -> None:
        if arch in self.models:
            raise AssertionError(f"{arch} registered twice")
        self.models[arch] = cls


@pytest.fixture
def fake_vllm(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeRegistry, dict[str, str]]:
    registry = FakeRegistry()
    methods: dict[str, str] = {}

    def register_speculative_method(name: str, cls: str) -> None:
        if name in methods:
            raise AssertionError(f"{name} registered twice")
        methods[name] = cls

    vllm = ModuleType("vllm")
    vllm.ModelRegistry = registry  # type: ignore[attr-defined]
    spec = ModuleType("vllm.v1.worker.gpu.spec_decode.speculator_config")
    spec.register_speculative_method = register_speculative_method  # type: ignore[attr-defined]
    spec.registered_speculative_methods = lambda: list(methods)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, spec.__name__, spec)
    return registry, methods


def test_register_adds_the_class_and_method(fake_vllm: tuple[FakeRegistry, dict[str, str]]) -> None:
    registry, methods = fake_vllm
    reg.register()
    assert registry.models == {KDA_NOPE_ARCHITECTURE: reg.MODEL_CLASS}
    assert methods == {KDA_NOPE_METHOD: reg.CONFIG_CLASS}


def test_register_is_idempotent(fake_vllm: tuple[FakeRegistry, dict[str, str]]) -> None:
    reg.register()
    reg.register()


def defines(module_path: str, symbol: str) -> bool:
    source = ROOT / "src" / Path(*module_path.split(".")).with_suffix(".py")
    return f"class {symbol}(" in source.read_text()


def test_registered_paths_name_classes_that_exist() -> None:
    model_module, model_class = reg.MODEL_CLASS.split(":")
    config_module, _, config_class = reg.CONFIG_CLASS.rpartition(".")
    assert defines(model_module, model_class)
    assert defines(config_module, config_class)


def test_the_config_class_names_the_synced_speculator() -> None:
    text = (ROOT / "src/kestrel_vllm/plugin/kda_nope_config.py").read_text()
    assert '"kestrel_vllm.plugin.kda_nope_model.KdaNopeSpeculator"' in text
    assert defines("kestrel_vllm.plugin.kda_nope_model", "KdaNopeSpeculator")


def test_the_entry_point_targets_register() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    plugins = project["project"]["entry-points"]["vllm.general_plugins"]
    assert list(plugins.values()) == ["kestrel_vllm.register:register"]
