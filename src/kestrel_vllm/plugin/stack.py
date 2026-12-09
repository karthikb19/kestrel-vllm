"""Reads the drafter stack `convert.export` wrote into a draft config (no vLLM import)."""

from typing import Any, NamedTuple

from kestrel_vllm.models.gdn_mixer import GDNMixerConfig
from kestrel_vllm.plugin.names import LAYER_KINDS_KEY, MIXER_KEY, MIXERS_KEY, NOPE_LAYERS_KEY


class ExportedStack(NamedTuple):
    """The layer kinds, NoPE full layers and, per stack position, the KDA mixer config (None for
    a full layer)."""

    kinds: list[str]
    nope: frozenset[int]
    mixers: tuple[GDNMixerConfig | None, ...]


def exported_stack(config: Any) -> ExportedStack:
    """The stack `convert.export` wrote; exports without MIXERS_KEY give every KDA layer
    MIXER_KEY's config."""
    kinds = getattr(config, LAYER_KINDS_KEY, None)
    if kinds is None:
        raise ValueError(f"the draft config lacks {LAYER_KINDS_KEY!r}; re-export it")
    kinds = list(kinds)
    if not set(kinds) <= {"kda", "full"} or "full" not in kinds:
        raise ValueError(f"expected a [kda..., full...] stack with a full layer, got {kinds}")
    nope_raw = getattr(config, NOPE_LAYERS_KEY, None)
    # Exports from before per-layer NoPE served every full layer without RoPE.
    full = [i for i, kind in enumerate(kinds) if kind == "full"]
    nope = frozenset(full if nope_raw is None else (int(i) for i in nope_raw))
    if not nope <= set(full):
        raise ValueError(f"{NOPE_LAYERS_KEY} {sorted(nope)} names non-full layers of {kinds}")
    return ExportedStack(kinds, nope, layer_mixers(config, kinds))


def layer_mixers(config: Any, kinds: list[str]) -> tuple[GDNMixerConfig | None, ...]:
    """Each stack position's KDA mixer config, None for full layers."""
    if "kda" not in kinds:
        return (None,) * len(kinds)
    per_layer = getattr(config, MIXERS_KEY, None)
    if per_layer is None:
        mixer = getattr(config, MIXER_KEY, None)
        if mixer is None:
            raise ValueError(f"the draft config lacks {MIXER_KEY!r}; re-export it")
        shared = GDNMixerConfig.model_validate(mixer)
        return tuple(shared if kind == "kda" else None for kind in kinds)
    if len(per_layer) != len(kinds):
        raise ValueError(f"{MIXERS_KEY} has {len(per_layer)} entries for {len(kinds)} layers")
    mixers = tuple(None if m is None else GDNMixerConfig.model_validate(m) for m in per_layer)
    wrong = [
        i
        for i, (kind, m) in enumerate(zip(kinds, mixers, strict=True))
        if (kind == "kda") != (m is not None)
    ]
    if wrong:
        raise ValueError(
            f"{MIXERS_KEY} must hold a config exactly at the KDA layers, wrong at {wrong}"
        )
    return mixers
