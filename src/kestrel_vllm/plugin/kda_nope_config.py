"""The KDA + NoPE speculative method's config class (vLLM image only).

Kept apart from `kda_nope_model` because vLLM resolves method configs in its front-end process,
where config modules must not import speculators or models.
"""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

from kestrel_vllm.plugin.names import KDA_NOPE_ARCHITECTURE


class KdaNopeSpeculatorConfig(DSparkSpeculatorConfig):
    speculator_class = "kestrel_vllm.plugin.kda_nope_model.KdaNopeSpeculator"

    @classmethod
    def matches(cls, spec: Any) -> bool:
        return KDA_NOPE_ARCHITECTURE in (spec.draft_model_config.architectures or [])
