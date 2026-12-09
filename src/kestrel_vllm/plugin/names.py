"""Names the exporter, the vLLM plugin and the Modal job share (no torch, no vLLM)."""

# vLLM's built-in DSpark drafter class: our A-shaped checkpoints load into it unchanged.
BUILTIN_ARCHITECTURE = "Qwen3DSparkModel"
BUILTIN_METHOD = "dspark"
# Our plugin's drafter class and speculative method, for every stack the built-in class can't run:
# KDA layers and/or NoPE full layers (names kept from when it served only `[kda..., full-NoPE]`).
KDA_NOPE_ARCHITECTURE = "KdaNopeDSparkModel"
KDA_NOPE_METHOD = "kda_nope_dspark"
# Exported config keys the plugin reads: the layer kinds and every KDA layer's mixer config.
LAYER_KINDS_KEY = "spec_dec_layer_kinds"
MIXER_KEY = "spec_dec_mixer"
# Per stack position, that layer's KDA mixer config (null for full layers); written only when the
# KDA layers' memory shapes differ, else every KDA layer uses MIXER_KEY's.
MIXERS_KEY = "spec_dec_mixers"
# Stack positions of full layers served without RoPE; absent in older exports, meaning all of them.
NOPE_LAYERS_KEY = "spec_dec_nope_layers"
# vLLM's own EAGLE-3 drafter class for a Qwen3 target, and its speculative method.
EAGLE3_ARCHITECTURE = "Eagle3Qwen3ForCausalLM"
EAGLE3_METHOD = "eagle3"
# DFlash 2 (B): A's full stack plus two-tap convs and a path selector, run by vLLM's DSpark.
DFLASH2_ARCHITECTURE = "DFlash2DSparkModel"
DFLASH2_METHOD = "dflash2_dspark"
# Exported config keys the DFlash 2 class reads: its selector and conv configs.
SELECTOR_KEY = "spec_dec_path_selector"
CONV_KEY = "spec_dec_two_tap_conv"
METHODS = {
    BUILTIN_ARCHITECTURE: BUILTIN_METHOD,
    KDA_NOPE_ARCHITECTURE: KDA_NOPE_METHOD,
    EAGLE3_ARCHITECTURE: EAGLE3_METHOD,
    DFLASH2_ARCHITECTURE: DFLASH2_METHOD,
}


def method_for(architecture: str) -> str:
    if architecture not in METHODS:
        raise ValueError(f"no speculative method for architecture {architecture!r}")
    return METHODS[architecture]
