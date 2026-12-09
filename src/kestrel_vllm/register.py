"""The vLLM general plugin: registers Kestrel's drafter class and speculative method.

vLLM calls `register()` in every process it starts (entry point group `vllm.general_plugins`), so
it must be idempotent. Imports vLLM lazily, so this module imports anywhere.
"""

from kestrel_vllm.plugin.names import KDA_NOPE_ARCHITECTURE, KDA_NOPE_METHOD

MODEL_CLASS = "kestrel_vllm.plugin.kda_nope_model:KdaNopeDSparkForCausalLM"
CONFIG_CLASS = "kestrel_vllm.plugin.kda_nope_config.KdaNopeSpeculatorConfig"


def register() -> None:
    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
        registered_speculative_methods,
    )

    if KDA_NOPE_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(KDA_NOPE_ARCHITECTURE, MODEL_CLASS)
    if KDA_NOPE_METHOD not in registered_speculative_methods():
        register_speculative_method(KDA_NOPE_METHOD, CONFIG_CLASS)
