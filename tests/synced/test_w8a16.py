import pytest
import torch

from kestrel_vllm.plugin.draft_quant import fake_quant_rows_e4m3
from kestrel_vllm.plugin.w8a16 import (
    E4M3_MAX,
    Fp8Weight,
    check_matmul_inputs,
    dequantize,
    quantize_rows,
    w8a16_reference,
)


def test_the_kernel_format_is_what_the_tau_check_fake_quantized() -> None:
    weight = torch.randn(6, 32, generator=torch.Generator().manual_seed(0)).bfloat16()
    fp8 = quantize_rows(weight)
    assert fp8.data.dtype == torch.float8_e4m3fn and fp8.scale.dtype == torch.float32
    assert fp8.data.shape == weight.shape and fp8.scale.shape == (6,)
    assert torch.equal(dequantize(fp8, torch.bfloat16), fake_quant_rows_e4m3(weight))
    # Each row's max maps to E4M3's largest value.
    assert torch.equal(fp8.data.float().abs().amax(dim=-1), torch.full((6,), E4M3_MAX))


def test_e4m3_values_are_exact_in_bf16() -> None:
    codes = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    finite = codes[torch.isfinite(codes)]
    assert torch.equal(finite.bfloat16().float(), finite)


def test_the_reference_matmul_scales_rows_after_summing() -> None:
    generator = torch.Generator().manual_seed(1)
    weight = torch.randn(5, 16, generator=generator, dtype=torch.float64)
    fp8 = quantize_rows(weight)
    x = torch.randn(3, 16, generator=generator, dtype=torch.float64)
    # The reference sums in fp32, as the kernel does.
    want = x @ dequantize(fp8, torch.float64).t()
    torch.testing.assert_close(w8a16_reference(x, fp8), want, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="does not match"):
        w8a16_reference(torch.ones(3, 8), fp8)


def test_zero_rows_and_bad_shapes() -> None:
    weight = torch.zeros(2, 4)
    fp8 = quantize_rows(weight)
    assert torch.equal(dequantize(fp8, torch.float32), weight)
    with pytest.raises(ValueError, match="out, in"):
        quantize_rows(torch.ones(4))
    assert isinstance(fp8, Fp8Weight)


def test_matmul_inputs_are_checked_before_the_kernel_sees_them() -> None:
    fp8 = quantize_rows(torch.randn(6, 16))
    x = torch.randn(3, 16).bfloat16()
    check_matmul_inputs(x, fp8)
    with pytest.raises(ValueError, match="bf16 x"):
        check_matmul_inputs(x.float(), fp8)
    with pytest.raises(ValueError, match="does not match"):
        check_matmul_inputs(torch.randn(3, 8).bfloat16(), fp8)
    with pytest.raises(ValueError, match="contiguous fp32 scales"):
        check_matmul_inputs(x, Fp8Weight(fp8.data, fp8.scale.double()))
    strided = torch.zeros(12)[::2]
    with pytest.raises(ValueError, match="contiguous fp32 scales"):
        check_matmul_inputs(x, Fp8Weight(fp8.data, strided))
    with pytest.raises(ValueError, match="does not match"):
        check_matmul_inputs(x[0], fp8)
