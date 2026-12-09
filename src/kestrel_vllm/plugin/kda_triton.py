"""Triton KDA commit scans (vLLM image, CUDA only).

- Up to `RECURRENT_MAX_ROWS` rows per request (decode blocks, batched eager steps), in place on
  the store, one launch for every request, CUDA-graph safe. Two kernels:
  - "ours" (the default): `kda_kernels.commit`, commit only, stopping at each request's verified
    count.
  - "fla": vLLM's fused recurrent KDA kernel, kept for A/B. It runs in varlen mode (batch 1) with
    a fixed-width index: its batch size and index stride are compile-time constants, so any
    other call shape recompiles it mid-serving.
- A single longer run (a prefill chunk): `chunk_commit`, vLLM's chunked KDA kernels up to the
  state recurrence (no output), from the slot's state, written back. It takes the raw decay
  input into vLLM's fused gate + chunk-cumsum kernel.
- The conv tail: `kda_kernels.update_tail`.

All take the store's layout (S, H, Dv, Dk) and natural-log per-channel decays, like our mixer.
See knowledge/decisions/2026-11-22-vllm-throughput-bench.md and
knowledge/research/kda-kernels/EXPERIMENTS.md.
"""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from vllm.third_party.flash_linear_attention.ops.kda import (
    chunk_gated_delta_rule_fwd_h,
    chunk_kda_scaled_dot_kkt_fwd,
    chunk_local_cumsum,
    fused_kda_gate_chunk_cumsum,
    fused_recurrent_kda_fwd,
    recompute_w_u_fwd,
    solve_tril,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.math_utils import RCP_LN2

from kestrel_vllm.models.gdn_mixer import GDNMixerConfig
from kestrel_vllm.plugin import kda_chunk, kda_kernels
from kestrel_vllm.plugin.kda_ops import UP_MIN_ROWS, low_rank_tiles
from kestrel_vllm.plugin.kda_served import FusedKda, decay_from_raw
from kestrel_vllm.plugin.kda_state import (
    RECURRENT_MAX_ROWS,
    RawDecay,
    mask_rejected,
    recurrent_store_index,
)

RecurrentKernel = Literal["ours", "fla"]

# The chunked kernel's memory grows only linearly with rows, so a prefill chunk goes in whole.
CHUNK_PIECE_ROWS = 1 << 20


def chunk_commit(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    initial: Tensor,
    raw: RawDecay | None = None,
    fast_chunk: bool = False,
) -> Tensor:
    """The final state of vLLM's chunked KDA forward, without its output: the same kernels as
    `chunk_kda_fwd` up to the state recurrence, minus the output kernel and the new-value store.
    k, g (1, T, H, K), v (1, T, H, V), beta (1, T, H), initial (1, H, V, K) -> fp32 state.
    With `raw`, g is the raw decay input and vLLM's fused gate + chunk-cumsum kernel finishes it
    (as its `chunk_kda_with_fused_gate_fwd` does). With `fast_chunk`, uses our commit-only Akk
    and final-state-only recurrence kernels."""
    if raw is not None:
        g = fused_kda_gate_chunk_cumsum(
            g, A_log=raw.a_log, g_bias=raw.dt_bias, chunk_size=FLA_CHUNK_SIZE
        )
    else:
        g = chunk_local_cumsum(g, chunk_size=FLA_CHUNK_SIZE) * RCP_LN2
    if fast_chunk and FLA_CHUNK_SIZE == 64:
        a = kda_chunk.chunk_kda_akk_fwd(k=k, gk=g, beta=beta, chunk_size=FLA_CHUNK_SIZE)
    else:
        a, _ = chunk_kda_scaled_dot_kkt_fwd(
            q=k,
            k=k,
            gk=g,
            beta=beta,
            scale=1.0,
            chunk_size=FLA_CHUNK_SIZE,
            output_dtype=torch.float32,
        )
    a = solve_tril(A=a, output_dtype=k.dtype)
    w, u, _, kg = recompute_w_u_fwd(k=k, v=v, beta=beta, A=a, gk=g)
    if fast_chunk:
        return kda_chunk.chunk_fwd_final_state(
            k=kg, w=w, u=u, gk=g, initial=initial, chunk_size=FLA_CHUNK_SIZE
        )
    _, _, final = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g,
        initial_state=initial,
        output_final_state=True,
        save_new_value=False,
        use_exp2=True,
    )
    return final


def _decay_up(a: Tensor, weight: Tensor, use_low_rank: bool) -> Tensor:
    rows = a.numel() // max(1, a.shape[-1])
    if (
        use_low_rank
        and UP_MIN_ROWS <= rows <= RECURRENT_MAX_ROWS
        and low_rank_tiles(weight, kda_kernels.UP_BLOCK_N, kda_kernels.UP_BLOCK_K)
    ):
        return kda_kernels.low_rank_up(a, weight)
    return a @ weight.t()


@dataclass(frozen=True)
class TritonScan:
    """The Triton `KdaScan`: the recurrent kernel for short runs, a commit-only chunked forward
    for long ones, and our Triton kernel for the conv tail."""

    piece_rows: int = CHUNK_PIECE_ROWS
    recurrent: RecurrentKernel = "ours"
    block_v: int = kda_kernels.COMMIT_BLOCK_V
    num_warps: int = kda_kernels.COMMIT_WARPS
    fused_prep: bool = True
    fused_decay: bool = True
    fast_chunk: bool = True
    pre_decay: bool = True
    recurrent_max_rows: int = RECURRENT_MAX_ROWS

    def __post_init__(self) -> None:
        if self.recurrent_max_rows < 1:
            raise ValueError(f"recurrent_max_rows must be >= 1, got {self.recurrent_max_rows}")
        if self.recurrent == "fla" and self.recurrent_max_rows > RECURRENT_MAX_ROWS:
            raise ValueError(
                f"fla recurrent_max_rows must be <= {RECURRENT_MAX_ROWS}, "
                f"got {self.recurrent_max_rows}"
            )

    def wants_raw_decay(self, rows: int) -> bool:
        """Chunked runs take the raw decay input into vLLM's fused gate + chunk-cumsum kernel."""
        return rows > self.recurrent_max_rows

    def update_tail(self, tail: Tensor, slots: Tensor, kv: Tensor, valid: Tensor) -> None:
        kda_kernels.update_tail(tail, slots, kv, valid)

    def uses_fused_prep(self, layer: FusedKda, has_tail: bool) -> bool:
        return (
            self.fused_prep
            and self.recurrent == "ours"
            and layer.conv_width == 4
            and has_tail
            and layer.channel_gate
        )

    def commit_block(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slots: Tensor,
        context: Tensor,
        valid: Tensor | None,
    ) -> bool:
        if not self.uses_fused_prep(layer, tail is not None):
            return False
        if context.shape[1] > self.recurrent_max_rows:
            raise ValueError(
                f"{context.shape[0]} requests of {context.shape[1]} rows: "
                f"batch at most {self.recurrent_max_rows}"
            )
        assert tail is not None
        heads, dk, dv = layer.state_heads, layer.key_dim, layer.value_dim
        kv, b, a = (context @ layer.context_weight.t()).split(layer.context_split, dim=-1)
        k, v = kda_kernels.conv_silu_norm_tail(kv, tail, slots, valid, layer.conv_t, heads, dk, dv)
        if self.pre_decay and low_rank_tiles(
            layer.f_up, kda_kernels.UP_BLOCK_N, kda_kernels.UP_BLOCK_K
        ):
            g_log2 = kda_kernels.low_rank_up(
                a, layer.f_up, layer.dt_bias, layer.a_rcp_ln2, head_k=dk
            ).unflatten(-1, (heads, dk))
            kda_kernels.commit_raw(
                states,
                slots,
                k,
                v,
                g_log2,
                b,
                layer.a_rcp_ln2,
                layer.dt_bias,
                valid,
                raw_beta=True,
                pre_decay=True,
                block_v=self.block_v,
                num_warps=self.num_warps,
            )
            return True
        raw_g = _decay_up(a, layer.f_up, self.fused_decay).unflatten(-1, (heads, dk))
        if self.fused_decay:
            kda_kernels.commit_raw(
                states,
                slots,
                k,
                v,
                raw_g,
                b,
                layer.a_rcp_ln2,
                layer.dt_bias,
                valid,
                raw_beta=True,
                pre_decay=False,
                block_v=self.block_v,
                num_warps=self.num_warps,
            )
        else:
            g = decay_from_raw(raw_g, layer.A_log, layer.dt_bias)
            kda_kernels.commit(
                states, slots, k, v, g, torch.sigmoid(b), valid, self.block_v, self.num_warps
            )
        return True

    def commit_long(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slot: int,
        slot_index: Tensor,
        rows: Tensor,
    ) -> bool:
        if not self.uses_fused_prep(layer, tail is not None):
            return False
        assert tail is not None
        if slot <= 0:
            return True
        if slot >= states.shape[0] or slot >= tail.shape[0]:
            raise ValueError(
                f"slot {slot} out of range for {states.shape[0]} state / {tail.shape[0]} tail slots"
            )
        t = rows.shape[1]
        if t <= self.recurrent_max_rows:
            return self.commit_block(layer, states, tail, slot_index, rows, None)
        heads, dk, dv = layer.state_heads, layer.key_dim, layer.value_dim
        kv, b, a = (rows @ layer.context_weight.t()).split(layer.context_split, dim=-1)
        k, v = kda_kernels.conv_silu_norm_tail(
            kv, tail, slot_index, None, layer.conv_t, heads, dk, dv
        )
        raw_g = (a @ layer.f_up.t()).unflatten(-1, (heads, dk)).contiguous()
        beta = torch.sigmoid(b).contiguous()
        initial = states[slot : slot + 1] if self.fast_chunk else states[slot : slot + 1].float()
        final = chunk_commit(
            k, v, raw_g, beta, initial, RawDecay(layer.A_log, layer.dt_bias), self.fast_chunk
        )
        states[slot].copy_(final[0].to(states.dtype))
        return True

    def commit(
        self,
        config: GDNMixerConfig,
        states: Tensor,
        slots: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        steps: Tensor | None = None,
        raw: RawDecay | None = None,
    ) -> None:
        requests, rows = k.shape[:2]
        chunked = requests == 1 and rows > self.recurrent_max_rows
        if raw is not None and not (chunked and steps is None):
            g, raw = decay_from_raw(g, raw.a_log, raw.dt_bias), None
        # Our recurrent kernel stops at each request's verified count; the others need masks.
        if self.recurrent == "fla" or chunked:
            g, beta = mask_rejected(g, beta, steps)
        k, v, g, beta = (x.contiguous() for x in (k, v, g, beta))
        if chunked:
            initial = states.index_select(0, slots)
            if not self.fast_chunk:
                initial = initial.float()
            final = chunk_commit(k, v, g if raw else g.float(), beta, initial, raw, self.fast_chunk)
            states.index_copy_(0, slots, final.to(states.dtype))
            return
        if rows > self.recurrent_max_rows:
            raise ValueError(
                f"{requests} requests of {rows} rows: batch at most {self.recurrent_max_rows}"
            )
        if self.recurrent == "ours":
            kda_kernels.commit(states, slots, k, v, g, beta, steps, self.block_v, self.num_warps)
            return
        flat = [x.reshape(1, requests * rows, *x.shape[2:]) for x in (k, v, g, beta)]
        bounds = torch.arange(requests + 1, device=k.device, dtype=torch.int32) * rows
        fused_recurrent_kda_fwd(
            q=flat[0],
            k=flat[0],
            v=flat[1],
            g=flat[2],
            beta=flat[3],
            scale=1.0,
            initial_state=states,
            inplace_final_state=True,
            cu_seqlens=bounds,
            ssm_state_indices=recurrent_store_index(slots, rows, RECURRENT_MAX_ROWS),
            # Loads each state from column rows - 1, so column 0 needs no slot (no extra store).
            num_accepted_tokens=torch.full((requests,), rows, device=k.device, dtype=torch.int32),
        )


def scan_for(device: torch.device, choice: str) -> "TritonScan | None":
    """Our Triton scan on CUDA ("triton"), vLLM's fla recurrent one ("fla"), or None: the torch
    reference ("torch", or off CUDA)."""
    if choice not in ("triton", "fla", "torch"):
        raise ValueError(f"unknown KDA scan {choice!r}; use 'triton', 'fla' or 'torch'")
    if choice == "torch" or device.type != "cuda":
        return None
    return TritonScan(recurrent="ours" if choice == "triton" else "fla")
