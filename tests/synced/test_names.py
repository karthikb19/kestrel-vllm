import pytest

from kestrel_vllm.plugin.names import method_for


def test_each_exported_architecture_has_its_speculative_method() -> None:
    assert method_for("Qwen3DSparkModel") == "dspark"
    assert method_for("KdaNopeDSparkModel") == "kda_nope_dspark"
    assert method_for("DFlash2DSparkModel") == "dflash2_dspark"
    with pytest.raises(ValueError, match="no speculative method"):
        method_for("SomethingElse")
