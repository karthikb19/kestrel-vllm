import math

import pytest
import torch
from torch import nn

from kestrel_vllm.models.gdn_mixer import GDNContextMixer, GDNMemoryConfig, GDNMixerConfig
from kestrel_vllm.plugin.kda_ops import (
    low_rank_tiles,
    register_draft,
    served_draft,
    served_state_read,
)
from kestrel_vllm.plugin.kda_served import (
    FusedKda,
    check_servable,
    compile_draft,
    compile_prep,
    eager_draft,
    reference_state_read,
    warm_draft,
    warm_prep,
)

F64 = torch.float64


def random_mixer(
    gate: str = "channel", gate_kind: str = "sigmoid_low_rank", short_conv: int = 4
) -> GDNContextMixer:
    """A tiny served-shape mixer (GQA attention, dedicated memory) with every weight random."""
    memory = GDNMemoryConfig(
        heads=3,
        key_dim=8,
        value_dim=12,
        short_conv=short_conv,
        output_gate=True,
        output_gate_kind=gate_kind,
    )
    config = GDNMixerConfig(
        hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=6, memory=memory, gate=gate
    )
    torch.manual_seed(0)
    mixer = GDNContextMixer(config).to(F64)
    with torch.no_grad():
        for p in mixer.parameters():
            p.copy_(0.3 * torch.randn_like(p))
    return mixer.eval()


SHAPES = [
    ("channel", "sigmoid_low_rank", 4),
    ("head", "silu", 4),
    ("channel", "silu", 0),
]


BUILDS = [("sdpa", "linear"), ("fused", "linear"), ("fused", "triton"), ("triton", "triton")]


@pytest.mark.parametrize(("attention", "low_rank"), BUILDS)
@pytest.mark.parametrize(("gate", "gate_kind", "short_conv"), SHAPES)
def test_the_fused_draft_matches_the_mixers_mix(
    gate: str, gate_kind: str, short_conv: int, attention: str, low_rank: str
) -> None:
    mixer = random_mixer(gate, gate_kind, short_conv)
    c = mixer.config
    generator = torch.Generator().manual_seed(1)
    states = torch.randn(5, c.state_heads, c.state_value_dim, c.state_key_dim, generator=generator)
    states = states.to(F64)
    slots = torch.tensor([3, 0, 4])
    block = torch.randn(3, 1, 4, c.hidden_size, generator=generator, dtype=F64)
    anchors = torch.tensor([[7], [0], [30]])
    with torch.no_grad():
        expected = mixer.mix(block, states[slots].transpose(-1, -2)[:, None], anchors)
        fused = FusedKda(mixer, attention, low_rank)  # type: ignore[arg-type]
        out = fused.draft(block[:, 0], anchors[:, 0], states, slots, reference_state_read)
    torch.testing.assert_close(out, expected[:, 0])


@pytest.mark.parametrize("low_rank", ["linear", "triton"])
@pytest.mark.parametrize(("gate", "gate_kind", "short_conv"), SHAPES)
def test_the_fused_context_inputs_match_the_mixers(
    gate: str, gate_kind: str, short_conv: int, low_rank: str
) -> None:
    mixer = random_mixer(gate, gate_kind, short_conv)
    c = mixer.config
    generator = torch.Generator().manual_seed(2)
    context = torch.randn(2, 5, c.hidden_size, generator=generator, dtype=F64)
    channels = c.state_heads * (c.state_key_dim + c.state_value_dim)
    tails = [None]
    if short_conv:
        tails.append(torch.randn(2, short_conv - 1, channels, generator=generator, dtype=F64))
    with torch.no_grad():
        kv = mixer.memory_kv(context)
        expected = [mixer._context_inputs(context, kv, tail) for tail in tails]
        fused = FusedKda(mixer, low_rank=low_rank)  # type: ignore[arg-type]
        got = [fused.context_inputs(context, tail) for tail in tails]
    for want, have in zip(expected, got, strict=True):
        for a, b in zip(want, have[:4], strict=True):
            torch.testing.assert_close(b, a)
        torch.testing.assert_close(have.kv, kv)


def test_the_mixers_weights_become_views_of_the_fused_ones() -> None:
    mixer = random_mixer()
    context = torch.randn(1, 3, mixer.config.hidden_size, dtype=F64)
    with torch.no_grad():
        before = mixer.memory_kv(context)
        fused = FusedKda(mixer)
        after = mixer.memory_kv(context)
    torch.testing.assert_close(after, before)
    base = fused.context_weight.untyped_storage().data_ptr()
    assert mixer.mem_k_proj.weight.untyped_storage().data_ptr() == base
    assert mixer.mem_o_proj.weight.untyped_storage().data_ptr() == (
        fused.out_weight.untyped_storage().data_ptr()
    )
    assert not any(b.requires_grad for b in fused.buffers())
    assert isinstance(mixer.q_proj.weight, nn.Parameter)


def test_unservable_mixers_are_refused() -> None:
    shared = GDNContextMixer(
        GDNMixerConfig(hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=6)
    )
    with pytest.raises(ValueError, match="dedicated"):
        check_servable(shared)
    add = GDNMemoryConfig(heads=2, key_dim=8, value_dim=8, update="add")
    add_only = GDNContextMixer(
        GDNMixerConfig(hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=6, memory=add)
    )
    with pytest.raises(ValueError, match="delta-rule"):
        FusedKda(add_only)


def test_the_state_read_op_matches_the_reference_and_its_fake() -> None:
    generator = torch.Generator().manual_seed(3)
    q = torch.randn(3, 4, 2, 8, generator=generator)
    states = torch.randn(5, 2, 6, 8, generator=generator)
    slots = torch.tensor([4, 0, 2])
    torch.testing.assert_close(
        served_state_read(q, states, slots), reference_state_read(q, states, slots)
    )
    torch.library.opcheck(torch.ops.spec_dec.kda_state_read, (q, states, slots))


def test_the_served_draft_compiles_whole_with_the_read_op() -> None:
    mixer = random_mixer()
    c = mixer.config
    fused = FusedKda(mixer)
    states = torch.randn(4, c.state_heads, c.state_value_dim, c.state_key_dim, dtype=F64)

    def draft(block: torch.Tensor, anchors: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        return fused.draft(block, anchors, states, slots, served_state_read)

    compiled = torch.compile(draft, fullgraph=True, dynamic=True, backend="aot_eager")
    with torch.no_grad():
        for n in (2, 3):
            block = torch.randn(n, 4, c.hidden_size, dtype=F64)
            anchors, slots = torch.arange(n) * 5, torch.arange(n) % 4
            torch.testing.assert_close(
                compiled(block, anchors, slots), draft(block, anchors, slots)
            )
        context = torch.randn(3, 4, c.hidden_size, dtype=F64)
        prep = torch.compile(
            fused.context_inputs, fullgraph=True, dynamic=True, backend="aot_eager"
        )
        tail = torch.zeros(3, 3, c.state_heads * (c.state_key_dim + c.state_value_dim), dtype=F64)
        for a, b in zip(prep(context, tail), fused.context_inputs(context, tail), strict=True):
            torch.testing.assert_close(a, b)


def test_the_state_read_op_returns_the_states_dtype() -> None:
    generator = torch.Generator().manual_seed(2)
    q = torch.randn(2, 3, 2, 4, generator=generator)
    slots = torch.tensor([1, 0])
    for dtype in (F64, torch.bfloat16):
        states = torch.randn(3, 2, 5, 4, generator=generator).to(dtype)
        assert served_state_read(q, states, slots).dtype == dtype
        torch.library.opcheck(torch.ops.spec_dec.kda_state_read, (q, states, slots))


def test_warmed_preps_never_recompile_on_new_sizes() -> None:
    layers = [FusedKda(random_mixer()) for _ in range(3)]
    preps = [compile_prep(layer, backend="aot_eager") for layer in layers]
    for prep, layer in zip(preps, layers, strict=True):
        warm_prep(prep, layer)
    width, channels = layers[0].conv_width, layers[0].context_split[0]
    generator = torch.Generator().manual_seed(3)
    with torch.compiler.set_stance("fail_on_recompile"), torch.inference_mode():
        for n, t in ((3, 5), (1, 7), (4, 1), (1, 1)):
            context = torch.randn(n, t, layers[0].context_weight.shape[1], generator=generator)
            tail = torch.randn(n, width - 1, channels, generator=generator)
            for prep, layer in zip(preps, layers, strict=True):
                got, want = (
                    prep(context.to(F64), tail.to(F64)),
                    layer.context_inputs(context.to(F64), tail.to(F64)),
                )
                for a, b in zip(got, want, strict=True):
                    torch.testing.assert_close(a, b)
        # Eager prefill commits pass rows of persistent buffers, as `commit_varlen` slices them.
        hidden = layers[0].context_weight.shape[1]
        buffer = torch.randn(20, hidden, generator=generator).to(F64)
        tails = torch.randn(4, width - 1, channels, generator=generator).to(F64)
        rows = buffer[3:11].unsqueeze(0)
        for prep, layer in zip(preps, layers, strict=True):
            for a, b in zip(
                prep(rows, tails[2:3]), layer.context_inputs(rows, tails[2:3]), strict=True
            ):
                torch.testing.assert_close(a, b)


def registered_layer(layer_id: int, block_size: int = 7) -> tuple[FusedKda, torch.Tensor]:
    """A tiny fp32 layer registered for `spec_dec::kda_draft`, and a store of 3 slots."""
    fused = FusedKda(random_mixer()).float()
    states = torch.randn(3, fused.state_heads, fused.value_dim, fused.key_dim)
    register_draft(layer_id, eager_draft(fused, served_state_read), block_size)
    return fused, states


def test_the_flat_draft_op_matches_the_blocked_draft() -> None:
    fused, states = registered_layer(90, block_size=4)
    hidden = torch.randn(8, 16)
    positions = torch.tensor([5, 6, 7, 8, 20, 21, 22, 23])
    slots = torch.tensor([2, 1, 0, 0])
    with torch.no_grad():
        got = served_draft(hidden, positions, states, slots, 90)
        want = fused.draft(
            hidden.view(2, 4, 16), torch.tensor([5, 20]), states, slots[:2], served_state_read
        )
        torch.library.opcheck(torch.ops.spec_dec.kda_draft, (hidden, positions, states, slots, 90))
    torch.testing.assert_close(got, want.view(8, 16))


def test_the_flat_draft_op_refuses_bad_calls() -> None:
    _, states = registered_layer(91, block_size=4)
    with pytest.raises(RuntimeError, match="no registered draft"):
        served_draft(
            torch.zeros(4, 16), torch.zeros(4, dtype=torch.long), states, torch.zeros(1), 99
        )
    with pytest.raises(ValueError, match="whole blocks"):
        served_draft(
            torch.zeros(6, 16), torch.zeros(6, dtype=torch.long), states, torch.zeros(2), 91
        )
    with pytest.raises(ValueError, match="request slots"):
        served_draft(
            torch.zeros(8, 16),
            torch.zeros(8, dtype=torch.long),
            states,
            torch.zeros(1, dtype=torch.long),
            91,
        )
    with pytest.raises(ValueError, match="block_size"):
        register_draft(92, eager_draft(FusedKda(random_mixer()), served_state_read), 0)


def test_a_one_block_first_trace_keeps_the_token_count_dynamic() -> None:
    # vLLM's drafter compile: inductor, a strictly dynamic token dim, a one-request first
    # example, the KDA output added back to the residual. A block reshape in this graph pinned
    # the token count to 7 (ConstraintViolationError); behind the flat op it stays dynamic.
    _, states = registered_layer(93, block_size=7)
    slots = torch.zeros(1, dtype=torch.long)
    weight = torch.ones(16)

    def layer(hidden: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        normed = torch.nn.functional.rms_norm(hidden, (16,), weight)
        mixed = served_draft(normed, positions, states, slots, 93) + hidden
        return torch.nn.functional.rms_norm(mixed, (16,), weight) * 2 + mixed

    compiled = torch.compile(layer, fullgraph=True, backend="inductor")
    hidden, positions = torch.randn(7, 16), torch.arange(7)
    torch._dynamo.mark_dynamic(hidden, 0)
    torch._dynamo.mark_dynamic(positions, 0)
    with torch.inference_mode():
        torch.testing.assert_close(compiled(hidden, positions), layer(hidden, positions))


def test_a_warmed_compiled_draft_never_recompiles() -> None:
    fused = FusedKda(random_mixer())
    states = torch.randn(3, fused.state_heads, fused.value_dim, fused.key_dim, dtype=F64)
    draft = compile_draft(fused, served_state_read, backend="aot_eager")
    warm_draft(draft, fused, states, block_size=4)
    with torch.compiler.set_stance("fail_on_recompile"), torch.inference_mode():
        for n in (1, 3):
            block = torch.randn(n, 4, 16, dtype=F64)
            anchors, slots = torch.arange(n) * 9, torch.arange(n) % 3
            torch.testing.assert_close(
                draft(block, anchors, states, slots),
                fused.draft(block, anchors, states, slots, served_state_read),
            )


def test_the_fused_block_attention_matches_sdpa_with_grouped_heads() -> None:
    from kestrel_vllm.models.gdn_mixer import block_attention
    from kestrel_vllm.plugin.kda_served import fused_block_attention

    generator = torch.Generator().manual_seed(4)
    q = torch.randn(3, 7, 8, 16, generator=generator, dtype=F64)
    k, v = (torch.randn(3, 7, 2, 16, generator=generator, dtype=F64) for _ in "kv")
    want = block_attention(q[:, None], k[:, None], v[:, None])[:, 0]
    torch.testing.assert_close(fused_block_attention(q, k, v), want)
    low = fused_block_attention(*(x.to(torch.bfloat16) for x in (q, k, v)))
    assert low.dtype == torch.bfloat16
    torch.testing.assert_close(low.double(), want, atol=2e-2, rtol=2e-2)


def test_the_low_rank_up_op_matches_torch_and_its_fake() -> None:
    generator = torch.Generator().manual_seed(6)
    x = torch.randn(3, 5, 8, generator=generator)
    weight = torch.randn(12, 8, generator=generator)
    bias = torch.randn(12, generator=generator)
    op = torch.ops.spec_dec.kda_low_rank_up
    torch.testing.assert_close(op(x, weight, bias), x @ weight.t() + bias)
    torch.testing.assert_close(op(x, weight, None), x @ weight.t())
    torch.library.opcheck(op, (x, weight, bias))


def test_the_raw_decay_input_finishes_to_the_same_log_decays() -> None:
    from kestrel_vllm.plugin.kda_served import decay_from_raw

    fused = FusedKda(random_mixer())
    generator = torch.Generator().manual_seed(7)
    context = torch.randn(1, 6, fused.context_weight.shape[1], generator=generator, dtype=F64)
    with torch.no_grad():
        plain = fused.context_inputs(context, None)
        raw = fused.context_inputs(context, None, True)
    torch.testing.assert_close(decay_from_raw(raw.g, fused.A_log, fused.dt_bias), plain.g)
    pairs = zip(
        (raw.k, raw.v, raw.beta, raw.kv), (plain.k, plain.v, plain.beta, plain.kv), strict=True
    )
    for a, b in pairs:
        torch.testing.assert_close(a, b)


def test_low_rank_tiles_needs_blocks_and_a_contiguous_weight() -> None:
    assert low_rank_tiles(torch.empty(256, 128), 128, 64)
    assert not low_rank_tiles(torch.empty(200, 128), 128, 64)
    assert not low_rank_tiles(torch.empty(256, 100), 128, 64)
    assert not low_rank_tiles(torch.empty(128, 256).t(), 128, 64)


def test_the_harness_served_commit_tile_matches_the_kernels() -> None:
    kernels = pytest.importorskip("kestrel_vllm.plugin.kda_kernels")
    from kestrel_vllm.plugin import kda_hill

    assert (kda_hill.COMMIT_BLOCK_V, kda_hill.COMMIT_WARPS) == (
        kernels.COMMIT_BLOCK_V,
        kernels.COMMIT_WARPS,
    )


def test_draft_fused_falls_back_cleanly_off_cuda() -> None:
    mixer = random_mixer()
    fused = FusedKda(mixer, attention="triton")
    assert not fused.can_draft_fused(torch.device("cpu"))
    c = mixer.config
    states = torch.randn(4, c.state_heads, c.state_value_dim, c.state_key_dim, dtype=F64)
    block = torch.randn(2, 4, c.hidden_size, dtype=F64)
    anchors = torch.tensor([3, 11])
    slots = torch.tensor([1, 2])
    with torch.no_grad():
        got = fused.draft_fused(block, anchors, states, slots)
        want = fused.draft(block, anchors, states, slots, reference_state_read)
    torch.testing.assert_close(got, want)
    q = torch.randn(2, 4, c.num_heads, c.head_dim, dtype=F64)
    k = torch.randn(2, 4, c.num_kv_heads, c.head_dim, dtype=F64)
    v = torch.randn(2, 4, c.num_kv_heads, c.head_dim, dtype=F64)
    torch.library.opcheck(
        torch.ops.spec_dec.kda_block_attn,
        (q, k, v, fused.q_norm, fused.k_norm, anchors, fused.inv_freq, fused.eps),
    )


def test_can_draft_fused_checks_device_dtype_gate_and_tile_dimensions() -> None:
    cuda = torch.device("cuda")
    cpu = torch.device("cpu")

    def make(
        *,
        dtype: torch.dtype = torch.bfloat16,
        gate_kind: str = "sigmoid_low_rank",
        head_dim: int = 32,
        key_dim: int = 16,
        value_dim: int = 64,
    ) -> FusedKda:
        memory = GDNMemoryConfig(
            heads=2,
            key_dim=key_dim,
            value_dim=value_dim,
            short_conv=4,
            output_gate=True,
            output_gate_kind=gate_kind,  # type: ignore[arg-type]
        )
        config = GDNMixerConfig(
            hidden_size=16, num_heads=4, num_kv_heads=2, head_dim=head_dim, memory=memory
        )
        return FusedKda(GDNContextMixer(config).to(dtype), attention="triton")

    good = make()
    assert good.can_draft_fused(cuda)
    assert not good.can_draft_fused(cpu)
    assert not make(dtype=torch.float32).can_draft_fused(cuda)
    assert make(dtype=torch.float16).can_draft_fused(cuda)
    assert not make(dtype=torch.float64).can_draft_fused(cuda)
    assert not make(gate_kind="silu").can_draft_fused(cuda)
    assert not make(head_dim=48).can_draft_fused(cuda)
    assert not make(head_dim=16).can_draft_fused(cuda)
    assert not make(value_dim=32).can_draft_fused(cuda)
    for name, shape in (
        ("g_up", (3, 16)),
        ("g_up_bias", (3,)),
        ("out_norm", (3,)),
        ("read_gate", (3,)),
    ):
        broken = make()
        setattr(broken, name, torch.zeros(shape, dtype=torch.bfloat16))
        assert not broken.can_draft_fused(cuda), name


def test_a_rcp_ln2_is_computed_in_fp32_from_a_bf16_mixer() -> None:
    mixer = random_mixer().to(torch.bfloat16)
    fused = FusedKda(mixer)
    want = -mixer.A_log.float().exp() / math.log(2.0)
    assert fused.a_rcp_ln2.dtype == torch.float32
    torch.testing.assert_close(fused.a_rcp_ln2, want)


def test_kda_block_attn_handles_single_token_blocks() -> None:
    mixer = random_mixer()
    fused = FusedKda(mixer, attention="triton")
    c = mixer.config
    generator = torch.Generator().manual_seed(9)
    q = torch.randn(3, 1, c.num_heads, c.head_dim, generator=generator, dtype=F64)
    k = torch.randn(3, 1, c.num_kv_heads, c.head_dim, generator=generator, dtype=F64)
    v = torch.randn(3, 1, c.num_kv_heads, c.head_dim, generator=generator, dtype=F64)
    anchors = torch.tensor([0, 5, 19])
    got = torch.ops.spec_dec.kda_block_attn(
        q, k, v, fused.q_norm, fused.k_norm, anchors, fused.inv_freq, fused.eps
    )
    # With g=1, softmax over 1 key is identically 1.0, so each query head returns its KV head's v.
    want = v.repeat_interleave(c.num_heads // c.num_kv_heads, dim=2)
    torch.testing.assert_close(got, want)
    torch.library.opcheck(
        torch.ops.spec_dec.kda_block_attn,
        (q, k, v, fused.q_norm, fused.k_norm, anchors, fused.inv_freq, fused.eps),
    )
