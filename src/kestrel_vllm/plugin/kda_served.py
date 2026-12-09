"""The served KDA layer: our mixer's drafting math with fused projections (vLLM-free).

`FusedKda` computes exactly what `GDNContextMixer` does at drafting time (`mix` for the draft
read, `_context_inputs` for the commit), restructured for serving:

- Projections that read the same input run as one GEMM: the block side's attention q/k/v,
  memory query and output-gate input; the context side's memory k/v, beta and decay input; and
  the attention and memory output projections (one GEMM over the concatenated reads).
- The mixer's own weights become views into the fused ones, so nothing is stored twice.
- Plain ints and tensors only (no pydantic config), so `torch.compile` traces it whole.
- The state read is an argument (`StateRead`): the Triton custom op when served, a torch
  reference in tests.

See knowledge/decisions/2026-11-22-vllm-throughput-bench.md.
"""

import math
from collections.abc import Callable
from typing import Literal, NamedTuple, Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from kestrel_vllm.models.gdn_mixer import GDNContextMixer, block_attention

# q (N, R, H, Dk) read queries, states (S, H, Dv, Dk), slots (N,) -> reads (N, R, H, Dv).
StateRead = Callable[[Tensor, Tensor, Tensor], Tensor]

# "fused": inductor products/sums; "sdpa": torch flash; "triton": fused norm+RoPE+attn kernel.
BlockAttention = Literal["fused", "sdpa", "triton"]
# "triton" (served): the draft's gate up-projection via `spec_dec::kda_low_rank_up`; "linear".
LowRank = Literal["triton", "linear"]

# Dynamo's per-code-object cache: 3 layers x 4 size variants (n, T in {1, >=2}) must all fit.
PREP_RECOMPILE_LIMIT = 64
# Sizes that cover dynamo's 0/1 specializations; any larger size reuses the >= 2 variant.
WARM_SIZES = (1, 2)


class CommitInputs(NamedTuple):
    """A commit's scan inputs (N, T, H, ...) and its pre-conv memory k/v (for the conv tail)."""

    k: Tensor
    v: Tensor
    g: Tensor
    beta: Tensor
    kv: Tensor


# A layer's commit inputs from context (N, T, d) and its conv tail: `FusedKda.context_inputs`,
# or a compiled copy of it. A third argument True asks for the raw decay input (see there).
class ContextPrep(Protocol):
    def __call__(
        self, context: Tensor, tail: Tensor | None, raw_decay: bool = False
    ) -> CommitInputs: ...


# A layer's draft: block (N, g, d), anchors (N,), states (S, H, Dv, Dk), slots (N,) -> (N, g, d).
DraftFn = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def reference_state_read(q: Tensor, states: Tensor, slots: Tensor) -> Tensor:
    """`StateRead` in torch: each request's state gathered by slot, then q^T S per head.

    In the states' dtype and contiguous, like the Triton kernel's output (the custom op's fake
    promises both).
    """
    gathered = states.index_select(0, slots)
    return torch.einsum("nrhk,nhvk->nrhv", q.to(states.dtype), gathered).contiguous()


def check_servable(mixer: GDNContextMixer) -> None:
    """Raises ValueError for a mixer `FusedKda` cannot serve."""
    c = mixer.config
    if not c.attention or not mixer.dedicated:
        raise ValueError("serving needs in-block attention and a dedicated memory")
    if mixer.add_only or mixer.softmax_map:
        raise ValueError("serving needs the delta-rule memory with l2 keys")
    if mixer.read_window is not None:
        raise ValueError("a windowed memory read is not servable")
    if c.memory.successor_heads:
        raise ValueError("successor heads delay keys across commits; not servable")


def _cat_rows(linears: list[nn.Linear]) -> Tensor:
    return torch.cat([lin.weight.detach() for lin in linears], dim=0).contiguous()


def _rebind(linears: list[nn.Linear], fused: Tensor, dim: int) -> None:
    """Point each linear's weight at its slice of `fused` (along `dim`), freeing the original."""
    start = 0
    for lin in linears:
        size = lin.weight.shape[dim]
        lin.weight = nn.Parameter(fused.narrow(dim, start, size), requires_grad=False)
        start += size


def fused_block_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """`block_attention` for one block per request, accumulated in at least fp32: q (N, g, H, D),
    k and v (N, g, Hkv, D), query head i reading KV head i // (H / Hkv)."""
    n, g, heads, dim = q.shape
    kv_heads = k.shape[2]
    acc = torch.promote_types(q.dtype, torch.float32)
    qf = q.reshape(n, g, kv_heads, heads // kv_heads, dim).to(acc)
    kf, vf = k.to(acc), v.to(acc)
    # (N, gq, gk, Hkv, group): every query row against every key row of its block.
    scores = (qf[:, :, None] * kf[:, None, :, :, None]).sum(-1) * dim**-0.5
    probs = scores.softmax(dim=2)
    out = (probs[..., None] * vf[:, None, :, :, None]).sum(2)
    return out.reshape(n, g, heads, dim).to(q.dtype)


class FusedKda(nn.Module):
    """One KDA layer's drafting math over fused weights, built from a loaded mixer."""

    def __init__(
        self,
        mixer: GDNContextMixer,
        attention: BlockAttention = "fused",
        low_rank: LowRank = "triton",
    ) -> None:
        super().__init__()
        check_servable(mixer)
        if low_rank == "triton" or attention == "triton":
            # Registers our custom ops (kda_ops imports this module, so not at top).
            import kestrel_vllm.plugin.kda_ops  # noqa: F401
        self.attention = attention
        self.low_rank = low_rank
        c = mixer.config
        # For the reference scan only; the traced math reads the plain ints below.
        self.config = c
        self.heads, self.kv_heads, self.head_dim = c.num_heads, c.num_kv_heads, c.head_dim
        self.state_heads, self.key_dim = c.state_heads, c.state_key_dim
        self.value_dim = c.state_value_dim
        self.eps = c.rms_norm_eps
        self.conv_width = c.memory.short_conv
        self.channel_gate = mixer.channel_gate
        self.gate_kind = c.memory.output_gate_kind if c.memory.output_gate else "none"
        block_side = [mixer.q_proj, mixer.k_proj, mixer.v_proj, mixer.mem_q_proj]
        if self.gate_kind == "silu":
            block_side.append(mixer.mem_g_proj)
        elif self.gate_kind == "sigmoid_low_rank":
            block_side.append(mixer.mem_g_down)
        decay = [mixer.f_down] if self.channel_gate else [mixer.a_proj]
        context_side = [mixer.mem_k_proj, mixer.mem_v_proj, mixer.b_proj, *decay]
        out_side = [mixer.o_proj, mixer.mem_o_proj]
        self.block_split = [lin.out_features for lin in block_side]
        # The memory's k and v stay adjacent: one slice is the pre-conv k/v, no copy.
        kv_size = mixer.mem_k_proj.out_features + mixer.mem_v_proj.out_features
        self.context_split = [kv_size, *(lin.out_features for lin in context_side[2:])]
        self.register_buffer("block_weight", _cat_rows(block_side), persistent=False)
        self.register_buffer("context_weight", _cat_rows(context_side), persistent=False)
        out_weight = torch.cat([lin.weight.detach() for lin in out_side], dim=1).contiguous()
        self.register_buffer("out_weight", out_weight, persistent=False)
        _rebind(block_side, self.block_weight, 0)
        _rebind(context_side, self.context_weight, 0)
        _rebind(out_side, self.out_weight, 1)
        half = c.head_dim // 2
        device = self.block_weight.device
        arange = torch.arange(half, device=device, dtype=torch.float32)
        self.register_buffer("inv_freq", c.rope_theta ** (-arange / half), persistent=False)
        small = {
            "q_norm": mixer.q_norm.weight,
            "k_norm": mixer.k_norm.weight,
            "out_norm": mixer.mem_out_norm.weight,
            "read_gate": torch.sigmoid(mixer.read_gate),
            "A": -mixer.A_log.exp(),
            "a_rcp_ln2": -mixer.A_log.float().exp() / math.log(2.0),
            "A_log": mixer.A_log,
            "dt_bias": mixer.dt_bias,
        }
        if self.channel_gate:
            small["f_up"] = mixer.f_up.weight
        if self.conv_width:
            small["conv"] = mixer.mem_conv.weight
            small["conv_t"] = mixer.mem_conv.weight[:, 0].t()
        if self.gate_kind == "sigmoid_low_rank":
            small["g_up"] = mixer.mem_g_up.weight
            small["g_up_bias"] = mixer.mem_g_up.bias
        for name, tensor in small.items():
            self.register_buffer(name, tensor.detach().contiguous().clone(), persistent=False)

    def _up(self, x: Tensor, weight: Tensor, bias: Tensor | None, graphed: bool) -> Tensor:
        """A low-rank up-projection, `weight` (N, K).

        With `low_rank` "triton", only `graphed` callers (the draft: always replayed from a CUDA
        graph) use our kernel; the commit's prep keeps plain matmul (hill rounds 3 and 4).
        """
        if self.low_rank == "triton" and graphed:
            return torch.ops.spec_dec.kda_low_rank_up(x, weight, bias)
        out = x @ weight.t()
        return out if bias is None else out + bias

    def _rotate(self, x: Tensor, positions: Tensor) -> Tensor:
        """Qwen3 half-split rotary, as `gdn_mixer.rotate`. x (N, g, H, D); positions (N, g)."""
        half = x.shape[-1] // 2
        angles = positions[..., None].float() * self.inv_freq
        cos, sin = angles.cos()[..., None, :], angles.sin()[..., None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)

    def draft(
        self, block: Tensor, anchors: Tensor, states: Tensor, slots: Tensor, read: StateRead
    ) -> Tensor:
        """`GDNContextMixer.mix` for N one-block requests: block (N, g, d), anchors (N,).

        states (S, H, Dv, Dk) is the whole store; request r reads states[slots[r]].
        """
        n, g, _ = block.shape
        parts = (block @ self.block_weight.t()).split(self.block_split, dim=-1)
        if self.attention == "triton":
            attended = torch.ops.spec_dec.kda_block_attn(
                parts[0].view(n, g, self.heads, self.head_dim),
                parts[1].view(n, g, self.kv_heads, self.head_dim),
                parts[2].view(n, g, self.kv_heads, self.head_dim),
                self.q_norm,
                self.k_norm,
                anchors,
                self.inv_freq,
                self.eps,
            )
        else:
            dims = (self.head_dim,)
            q = F.rms_norm(parts[0].view(n, g, self.heads, -1), dims, self.q_norm, self.eps)
            k = F.rms_norm(parts[1].view(n, g, self.kv_heads, -1), dims, self.k_norm, self.eps)
            v = parts[2].view(n, g, self.kv_heads, self.head_dim)
            positions = anchors[:, None] + torch.arange(g, device=block.device)
            q_rot, k_rot = self._rotate(q, positions), self._rotate(k, positions)
            if self.attention == "fused":
                attended = fused_block_attention(q_rot, k_rot, v)
            else:
                attended = block_attention(q_rot[:, None], k_rot[:, None], v[:, None])[:, 0]
        mq = F.silu(parts[3]).view(n, g, self.state_heads, self.key_dim)
        mq = F.normalize(mq, dim=-1) * self.key_dim**-0.5
        memory = read(mq, states, slots)
        memory = F.rms_norm(memory, (self.value_dim,), self.out_norm, self.eps)
        if self.gate_kind == "silu":
            memory = memory * F.silu(parts[4]).view_as(memory)
        elif self.gate_kind == "sigmoid_low_rank":
            gate = torch.sigmoid(self._up(parts[4], self.g_up, self.g_up_bias, True))
            memory = memory * gate.view_as(memory)
        memory = self.read_gate[:, None] * memory
        reads = torch.cat((attended.flatten(-2), memory.flatten(-2)), dim=-1)
        return reads @ self.out_weight.t()

    def can_draft_fused(self, device: torch.device) -> bool:
        """Whether `draft_fused` supports this layer's shape on `device`."""
        return (
            device.type == "cuda"
            and self.block_weight.dtype in (torch.float16, torch.bfloat16)
            and self.gate_kind == "sigmoid_low_rank"
            and self.head_dim >= 32
            and self.head_dim & (self.head_dim - 1) == 0
            and self.heads % self.kv_heads == 0
            and self.key_dim >= 16
            and self.key_dim & (self.key_dim - 1) == 0
            and self.value_dim >= 16
            and self.value_dim & (self.value_dim - 1) == 0
            and self.g_up.shape[1] % 64 == 0
            and self.g_up.shape[0] == self.state_heads * self.value_dim
            and self.g_up_bias.shape == (self.g_up.shape[0],)
            and self.out_norm.shape == (self.value_dim,)
            and self.read_gate.shape == (self.state_heads,)
        )

    def draft_fused(self, block: Tensor, anchors: Tensor, states: Tensor, slots: Tensor) -> Tensor:
        """5-kernel CUDA draft: zero torch.cat, zero intermediate mq/gate/attended buffers."""
        if not self.can_draft_fused(block.device):
            return self.draft(block, anchors, states, slots, reference_state_read)
        from kestrel_vllm.plugin import kda_kernels

        n, g, _ = block.shape
        parts = (block @ self.block_weight.t()).split(self.block_split, dim=-1)
        attn_w = self.heads * self.head_dim
        mem_w = self.state_heads * self.value_dim
        reads = torch.empty(n, g, attn_w + mem_w, device=block.device, dtype=block.dtype)
        kda_kernels.block_attn_rope_norm(
            parts[0].view(n, g, self.heads, self.head_dim),
            parts[1].view(n, g, self.kv_heads, self.head_dim),
            parts[2].view(n, g, self.kv_heads, self.head_dim),
            self.q_norm,
            self.k_norm,
            anchors,
            self.inv_freq,
            self.eps,
            out=reads[..., :attn_w].view(n, g, self.heads, self.head_dim),
        )
        memory = kda_kernels.state_read(
            parts[3].view(n, g, self.state_heads, self.key_dim),
            states,
            slots,
            fuse_silu_norm=True,
        )
        kda_kernels.low_rank_gate_norm_into(
            parts[4],
            self.g_up,
            self.g_up_bias,
            memory,
            self.out_norm,
            self.read_gate,
            self.eps,
            reads,
            attn_w,
        )
        return reads @ self.out_weight.t()

    def context_inputs(
        self, context: Tensor, tail: Tensor | None, raw_decay: bool = False
    ) -> CommitInputs:
        """`GDNContextMixer._context_inputs` for context (N, T, d), continuing conv `tail`.

        Two serving changes, both at least as precise as the mixer: the short conv is a shifted
        sum accumulated in fp32 (as Conv1d accumulates; compiled, it fuses with its neighbours
        instead of running cuDNN's slow depthwise kernel), and the log-decays come out in at
        least fp32, which the chunked scan wants anyway. Every output is contiguous, so scans
        copy nothing.
        """
        n, t, _ = context.shape
        heads, dk, dv = self.state_heads, self.key_dim, self.value_dim
        kv, b, a = (context @ self.context_weight.t()).split(self.context_split, dim=-1)
        post = kv
        if self.conv_width:
            width = self.conv_width
            if tail is None:
                tail = kv.new_zeros(n, width - 1, kv.shape[-1])
            acc = torch.promote_types(kv.dtype, torch.float32)
            padded = torch.cat((tail.to(kv.dtype), kv), dim=1).to(acc)
            weight = self.conv[:, 0].to(acc)
            post = padded[:, :t] * weight[:, 0]
            for j in range(1, width):
                post = post + padded[:, j : j + t] * weight[:, j]
            post = post.to(kv.dtype)
        k_flat, v_flat = F.silu(post).split((heads * dk, heads * dv), dim=-1)
        k = F.normalize(k_flat.view(n, t, heads, dk), dim=-1)
        v = v_flat.reshape(n, t, heads, dv).contiguous()
        beta = torch.sigmoid(b).contiguous()
        wide = torch.promote_types(context.dtype, torch.float32)
        if self.channel_gate and raw_decay:
            # g is the raw decay input (before bias and softplus): `decay_from_raw` finishes it,
            # or vLLM's fused gate + chunk-cumsum kernel does inside the chunked commit.
            raw = self._up(a, self.f_up, None, False).unflatten(-1, (heads, dk)).contiguous()
            return CommitInputs(k, v, raw, beta, kv)
        if self.channel_gate:
            a = self._up(a, self.f_up, None, False).unflatten(-1, (heads, dk)).to(wide)
            g = self.A[:, None].to(wide) * F.softplus(a + self.dt_bias.view(heads, dk).to(wide))
        else:
            g = self.A.to(wide) * F.softplus(a.to(wide) + self.dt_bias.to(wide))
        return CommitInputs(k, v, g.contiguous(), beta, kv)


def decay_from_raw(raw: Tensor, a_log: Tensor, dt_bias: Tensor) -> Tensor:
    """The log-decays `FusedKda.context_inputs` gives from its raw decay input (N, T, H, K):
    -exp(A_log[h]) * softplus(raw + dt_bias), in at least fp32."""
    wide = torch.promote_types(raw.dtype, torch.float32)
    heads, dk = raw.shape[-2:]
    a = -a_log.exp().to(wide)[:, None]
    return a * F.softplus(raw.to(wide) + dt_bias.view(heads, dk).to(wide))


def _raise_recompile_limit() -> None:
    # Layers share one code object, so every layer's variants count against one limit.
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    setattr(config, name, max(getattr(config, name), PREP_RECOMPILE_LIMIT))


def compile_prep(layer: FusedKda, backend: str = "inductor") -> ContextPrep:
    """The layer's commit-input prep, compiled: its ~20 small ops become a few fused kernels.

    Dynamic in request and row counts, so one compile serves every captured graph size and
    every prefill chunk length; `warm_prep` pays for the few size-specialized variants up front.
    """
    _raise_recompile_limit()
    return torch.compile(layer.context_inputs, dynamic=True, fullgraph=True, backend=backend)


def eager_draft(layer: FusedKda, read: StateRead) -> DraftFn:
    """The layer's draft with `read` bound, uncompiled."""

    def draft(block: Tensor, anchors: Tensor, states: Tensor, slots: Tensor) -> Tensor:
        return layer.draft(block, anchors, states, slots, read)

    return draft


def compile_draft(layer: FusedKda, read: StateRead, backend: str = "inductor") -> DraftFn:
    """The layer's draft compiled on its own, dynamic in the request count.

    It is not part of vLLM's compiled forward (the `spec_dec::kda_draft` op hides it), because
    vLLM's graph must hold for every token count and the block reshape's floor division makes
    inductor pin the count to its first example's. Here a one-block variant is just one more
    cache entry, which `warm_draft` compiles up front.
    """
    _raise_recompile_limit()
    return torch.compile(eager_draft(layer, read), dynamic=True, fullgraph=True, backend=backend)


def warm_prep(prep: ContextPrep, layer: FusedKda) -> None:
    """Runs `prep` on tiny zero inputs over every size specialization, so serving never compiles.

    Dynamic shapes still specialize sizes 0 and 1, so (n = 1 vs >= 2) x (T = 1 vs >= 2) are
    separate variants.
    """
    weight = layer.context_weight
    width = layer.conv_width
    channels = layer.state_heads * (layer.key_dim + layer.value_dim)
    # vLLM proposes under inference mode; dynamo guards on it, so warm in the same mode.
    with torch.inference_mode():
        for n in WARM_SIZES:
            for t in WARM_SIZES:
                context = weight.new_zeros(n, t, weight.shape[1])
                tail = weight.new_zeros(n, width - 1, channels) if width else None
                prep(context, tail)
                if layer.channel_gate and n == 1:
                    # Long runs (one request) may ask for the raw decay input.
                    prep(context, tail, True)


def warm_draft(draft: DraftFn, layer: FusedKda, states: Tensor, block_size: int) -> None:
    """Runs `draft` on zero blocks of 1 and 2 requests (reading scratch slot 0), under
    inference mode as vLLM drafts, so serving never compiles it."""
    weight = layer.block_weight
    with torch.inference_mode():
        for n in WARM_SIZES:
            block = weight.new_zeros(n, block_size, weight.shape[1])
            # Separate tensors: dynamo guards on aliasing, and served anchors never alias slots.
            anchors, slots = (torch.zeros(n, dtype=torch.long, device=weight.device) for _ in "as")
            draft(block, anchors, states, slots)
