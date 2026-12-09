from types import SimpleNamespace

import pytest

from kestrel_vllm.models.gdn_mixer import GDNMemoryConfig, GDNMixerConfig
from kestrel_vllm.plugin.names import LAYER_KINDS_KEY, MIXER_KEY, MIXERS_KEY, NOPE_LAYERS_KEY
from kestrel_vllm.plugin.stack import ExportedStack, exported_stack


def config(**fields: object) -> SimpleNamespace:
    return SimpleNamespace(**fields)


def mixer(heads: int = 2) -> dict[str, object]:
    memory = GDNMemoryConfig(heads=heads, key_dim=4, value_dim=4)
    return GDNMixerConfig(
        hidden_size=8, num_heads=2, num_kv_heads=1, head_dim=4, memory=memory
    ).model_dump(mode="json")


def test_an_old_export_without_nope_layers_serves_every_full_layer_without_rope() -> None:
    kinds, nope, got = exported_stack(
        config(**{LAYER_KINDS_KEY: ["kda", "kda", "full"], MIXER_KEY: mixer()})
    )
    shared = GDNMixerConfig.model_validate(mixer())
    assert (kinds, nope, got) == (["kda", "kda", "full"], frozenset({2}), (shared, shared, None))


def test_a_full_only_stack_needs_no_mixer() -> None:
    fields = {LAYER_KINDS_KEY: ["full", "full"], NOPE_LAYERS_KEY: [1]}
    assert exported_stack(config(**fields)) == ExportedStack(
        ["full", "full"], frozenset({1}), (None, None)
    )


def test_per_layer_mixers_override_the_shared_one_layer_by_layer() -> None:
    fields = {
        LAYER_KINDS_KEY: ["kda", "kda", "full"],
        MIXER_KEY: mixer(1),
        MIXERS_KEY: [mixer(1), mixer(2), None],
    }
    _, _, got = exported_stack(config(**fields))
    assert [None if m is None else m.memory.heads for m in got] == [1, 2, None]


def test_per_layer_mixers_alone_serve_without_the_shared_key() -> None:
    fields = {LAYER_KINDS_KEY: ["kda", "full"], MIXERS_KEY: [mixer(2), None]}
    _, _, got = exported_stack(config(**fields))
    assert [None if m is None else m.memory.heads for m in got] == [2, None]


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({}, "lacks"),
        ({LAYER_KINDS_KEY: ["kda", "full"], NOPE_LAYERS_KEY: []}, "lacks"),
        ({LAYER_KINDS_KEY: ["kda", "kda"], MIXER_KEY: {}}, "with a full layer"),
        ({LAYER_KINDS_KEY: ["gdn", "full"]}, "with a full layer"),
        ({LAYER_KINDS_KEY: ["full", "full"], NOPE_LAYERS_KEY: [2]}, "non-full"),
        ({LAYER_KINDS_KEY: ["kda", "full"], MIXERS_KEY: [None]}, "1 entries for 2"),
        ({LAYER_KINDS_KEY: ["kda", "full"], MIXERS_KEY: [None, mixer()]}, "wrong at \\[0, 1\\]"),
    ],
)
def test_malformed_exports_are_refused(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        exported_stack(config(**fields))
