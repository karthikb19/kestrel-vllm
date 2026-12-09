"""KDA and NoPE drafters on vLLM's DSpark machinery (pinned vLLM 0.34.0; vLLM image only).

The drafter is any `[kda..., full...]` stack the built-in class can't run: `[kda x3, full-NoPE]`,
`[kda x3, full]` (KDA + RoPE) or `[full x4, full-NoPE]` (A-NoPE). It keeps vLLM's KV injection
for the full layers, the Markov head and FULL CUDA graphs:

- KDA layers run our own mixer's math (`GDNContextMixer`, loaded by name) through
  `kda_served.FusedKda`: fused projections, and a state read straight from the store by slot (a
  Triton custom op). They declare no KV cache. The drafter is `torch.compile`d like A's, unless
  `SPEC_DEC_KDA_COMPILE=0`.
- Full layers are vLLM's DFlash attention; the exported NoPE ones skip rotary in both the
  context-K/V write and the query forward. A stack with no KDA layers allocates no KDA runtime.
- Each step's context write also commits the verified rows into every KDA state, with vLLM's
  Triton kernels (`kda_triton`): ours for decode blocks, vLLM's chunked one for prefill chunks.
  The FULL graph's commit gathers each request's rows by its staged offset, so it holds on
  mixed prefill/decode steps; only prefill runs longer than a verify block commit eagerly,
  before the replay, from host-side lengths.
- The KDA states live in fixed per-request buffers the speculator allocates at load, before vLLM
  sizes its KV cache, so their memory comes out of the KV budget.

See knowledge/decisions/2026-11-22-vllm-throughput-bench.md.
"""

import inspect
import os
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from vllm import _custom_ops as ops
from vllm.compilation.decorators import ignore_torch_compile
from vllm.logger import init_logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.qwen2 import Qwen2MLP
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention, DFlashQwen3DecoderLayer
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM, Qwen3DSparkModel
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from kestrel_vllm.models.gdn_mixer import GDNContextMixer, GDNMixerConfig
from kestrel_vllm.plugin.cells import DRAFT_WEIGHTS_ENV, DRAFT_WEIGHTS_LOG, parse_draft_weights
from kestrel_vllm.plugin.draft_quant import quantize_draft_weights
from kestrel_vllm.plugin.kda_nope_config import KdaNopeSpeculatorConfig
from kestrel_vllm.plugin.kda_ops import register_draft, served_draft, served_state_read
from kestrel_vllm.plugin.kda_served import (
    ContextPrep,
    DraftFn,
    FusedKda,
    compile_draft,
    compile_prep,
    eager_draft,
    warm_draft,
    warm_prep,
)
from kestrel_vllm.plugin.kda_state import (
    KdaRuntime,
    check_mixer,
    long_runs,
    prepare_long_run_context,
    stage_request_slots,
)
from kestrel_vllm.plugin.kda_triton import scan_for
from kestrel_vllm.plugin.stack import exported_stack
from kestrel_vllm.plugin.step_timing import timed_propose, timing_path

# "torch" serves the commit with our mixer's own scan, for parity checks against "triton";
# "fla" serves it with vLLM's fused recurrent kernel.
SCAN_ENV = "SPEC_DEC_KDA_SCAN"
# "0" serves the drafter eagerly inside its CUDA graphs (no torch.compile), for A/B.
COMPILE_ENV = "SPEC_DEC_KDA_COMPILE"
COMPILE = os.environ.get(COMPILE_ENV, "1") != "0"
# Proposals between step-type log lines (graph-replayable decode vs eagerly pre-committed).
STEP_LOG_EVERY = 500

# Under vLLM's namespace, so its logging config (handlers, level) applies.
logger = init_logger("vllm.spec_dec.kda_nope")

MIXER_PREFIX = ".self_attn.mixer."


class NopeDFlashAttention(DFlashQwen3Attention):
    """DFlash attention without rotary on q / k (each exported NoPE full layer)."""

    def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = self.q_norm(q.view(*q.shape[:-1], -1, self.head_dim)).view(q.shape)
        k = self.k_norm(k.view(*k.shape[:-1], -1, self.head_dim)).view(k.shape)
        if self.v_scale is not None:
            v = v * self.v_scale
        output, _ = self.o_proj(self.attn(q, k, v))
        return output


class KdaAttention(nn.Module):
    """Holds the mixer under `self_attn.mixer`, the name our checkpoints use."""

    def __init__(self, mixer: GDNContextMixer) -> None:
        super().__init__()
        self.mixer = mixer


class KdaDecoderLayer(nn.Module):
    """A KDA drafter layer: norms and MLP as vLLM's DFlash layer, our mixer for attention."""

    def __init__(self, config: Any, mixer_cfg: GDNMixerConfig, prefix: str) -> None:
        super().__init__()
        mixer = GDNContextMixer(mixer_cfg)
        check_mixer(mixer)
        self.self_attn = KdaAttention(mixer)
        self.block_size = int(config.block_size)
        self.mlp = Qwen2MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Set by the model once the speculator allocates the runtime (after weights load).
        self.kda_index = -1
        self.fused: FusedKda | None = None

    def attach(self, fused: FusedKda, draft: DraftFn, states: Tensor, slots: Tensor) -> None:
        """Serve through `fused` (drafting with `draft`), reading `states` (S, H, Dv, Dk) at the
        staged `slots`.

        Buffers, not plain attributes, so the compiled forward takes them as graph inputs.
        """
        self.fused = fused
        self.register_buffer("kda_states", states, persistent=False)
        self.register_buffer("kda_slots", slots, persistent=False)
        register_draft(self.kda_index, draft, self.block_size)

    def forward(
        self, positions: Tensor, hidden_states: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if residual is not None:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        if self.fused is None:
            raise RuntimeError(
                "the KDA runtime is not allocated; the speculator's load_model must run"
            )
        # Flat rows in and out: the block reshape stays inside the op (see `kda_ops`).
        mixed = served_draft(
            hidden_states, positions, self.kda_states, self.kda_slots, self.kda_index
        )
        hidden_states, residual = self.post_attention_layernorm(mixed, residual)
        return self.mlp(hidden_states), residual


class KdaNopeDSparkModel(Qwen3DSparkModel):
    """vLLM's DSpark backbone with KDA layers and/or NoPE full layers, compiled like A's."""

    def __init__(self, *, vllm_config: Any, start_layer_id: int = 0, prefix: str = "") -> None:
        config = vllm_config.speculative_config.draft_model_config.hf_config
        kinds, nope, mixers = exported_stack(config)

        def build_layer(
            vllm_config: Any, *, config: Any, layer_idx: int, prefix: str = "", **kwargs: Any
        ) -> nn.Module:
            if kinds[layer_idx] == "kda":
                mixer_cfg = mixers[layer_idx]
                if mixer_cfg is None:
                    raise ValueError("a KDA layer needs the exported mixer config")
                return KdaDecoderLayer(config, mixer_cfg, prefix)
            layer = DFlashQwen3DecoderLayer(
                vllm_config, config=config, layer_idx=layer_idx, prefix=prefix, **kwargs
            )
            if layer_idx in nope:
                # Same weights and modules, rotary skipped in the forward.
                layer.self_attn.__class__ = NopeDFlashAttention
            return layer

        self.decoder_layer_cls = build_layer
        super().__init__(vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        self.kda_layers = [layer for layer in self.layers if isinstance(layer, KdaDecoderLayer)]
        for index, layer in enumerate(self.kda_layers):
            layer.kda_index = index
        self.kda_runtime: KdaRuntime | None = None
        # Per full layer (in KV-cache order): whether its context K gets rotary.
        self._full_rope = [i not in nope for i, kind in enumerate(kinds) if kind == "full"]

    def full_layers(self) -> list[DFlashQwen3DecoderLayer]:
        return [layer for layer in self.layers if isinstance(layer, DFlashQwen3DecoderLayer)]

    def allocate_kda_runtime(
        self, max_reqs: int, device: torch.device, dtype: torch.dtype, block_rows: int
    ) -> KdaRuntime | None:
        """Fuse each KDA layer's loaded weights; allocate the per-request KDA buffers and the
        commit inputs the speculator stages each step. None for a stack without KDA layers."""
        if not self.kda_layers:
            return None
        fused = [FusedKda(layer.self_attn.mixer) for layer in self.kda_layers]
        fmt = parse_draft_weights(os.environ.get(DRAFT_WEIGHTS_ENV))
        # Before any warm-up or graph capture, so every kernel sees the rounded weights.
        mlps = [layer.mlp for layer in self.layers] if fmt == "fp8-kda-mlp" else []
        rounded = quantize_draft_weights(fmt, fused, mlps)
        logger.info("%d weight matrices rounded; %s%s", rounded, DRAFT_WEIGHTS_LOG, fmt)
        scan = scan_for(device, os.environ.get(SCAN_ENV, "triton"))
        runtime = KdaRuntime.allocate(fused, max_reqs, device, dtype, block_rows, scan)
        needs_prep = not all(
            runtime.scan.uses_fused_prep(f, t is not None)
            for f, t in zip(fused, runtime.store.tails, strict=True)
        )
        runtime.preps = self._warmed_preps(fused) if COMPILE and needs_prep else None
        self.kda_runtime = runtime
        for layer, f, states in zip(self.kda_layers, fused, runtime.store.states, strict=True):
            if COMPILE and f.can_draft_fused(device):
                draft: DraftFn = f.draft_fused
                warm_draft(draft, f, states, layer.block_size)
            elif COMPILE:
                draft = compile_draft(f, served_state_read)
                warm_draft(draft, f, states, layer.block_size)
            else:
                draft = eager_draft(f, served_state_read)
            layer.attach(f, draft, states, runtime.slots)
        return runtime

    @staticmethod
    def _warmed_preps(fused: list[FusedKda]) -> list[ContextPrep]:
        preps = [compile_prep(f) for f in fused]
        for prep, f in zip(preps, fused, strict=True):
            warm_prep(prep, f)
        return preps

    def _build_fused_kv_buffers(self) -> None:
        """As DFlash's, over the full layers only; KDA layers keep no K/V."""
        layers_attn = [layer.self_attn for layer in self.full_layers()]
        attn0 = layers_attn[0]
        self._build_context_kv_buffers(layers_attn, attn0.qkv_proj.bias is not None)
        self._rope_head_size = attn0.rotary_emb.head_size
        self._rope_cos_sin_cache = attn0.rotary_emb.cos_sin_cache
        self._rope_is_neox = attn0.rotary_emb.is_neox_style
        self._num_attn_layers = len(layers_attn)
        self._kv_size = attn0.kv_size
        self._head_dim = attn0.head_dim
        self._num_kv_heads = attn0.num_kv_heads
        self._rms_norm_eps = attn0.q_norm.variance_epsilon
        self._attn_layers = [a.attn for a in layers_attn]
        self._full_attn = layers_attn

    def precompute_and_store_context_kv(
        self,
        context_states: Tensor,
        context_positions: Tensor,
        context_slot_mapping: Tensor | list[Tensor | None] | None = None,
    ) -> None:
        """The full layers' context K/V (rotary on RoPE layers only), then the KDA commit."""
        num_ctx = context_states.shape[0]
        layers, hd, nkv = self._num_attn_layers, self._head_dim, self._num_kv_heads
        all_k, all_v = self._project_context_kv(context_states, num_ctx, layers, nkv, hd)
        all_k_normed = self._normalize_context_k(all_k)
        self._rotate_rope_layers(all_k_normed.view(layers, num_ctx, -1), context_positions)
        if context_slot_mapping is None:
            # Dummy runs write nothing, KDA state included; drop the staged commit.
            if self.kda_runtime is not None:
                self.kda_runtime.num_reqs = 0
            return
        v_scale = getattr(self._full_attn[0], "v_scale", None)
        if v_scale is not None:
            all_v.mul_(v_scale)
        all_k_final = all_k_normed.view(layers, num_ctx, nkv, hd)
        per_layer = isinstance(context_slot_mapping, (list, tuple))
        for i in range(layers):
            slot_mapping = context_slot_mapping[i] if per_layer else context_slot_mapping
            if slot_mapping is None:
                continue
            attn = self._attn_layers[i]
            attn.impl.do_kv_cache_update(
                attn, all_k_final[i], all_v[i], attn.kv_cache, slot_mapping
            )
        # The commit gathers its rows from the speculator's whole context buffer, not this slice.
        if self.kda_runtime is not None and self.kda_runtime.enabled:
            self.kda_runtime.commit_staged(self._normalize_context_states)

    def _rotate_rope_layers(self, all_k: Tensor, positions: Tensor) -> None:
        """In-place rotary on each RoPE full layer's context K, (layers, ctx, kv); DFlash's op."""
        cos_sin_cache = self._rope_cos_sin_cache
        if cos_sin_cache.dtype != all_k.dtype:
            cos_sin_cache = cos_sin_cache.to(dtype=all_k.dtype)
        for i, rope in enumerate(self._full_rope):
            if rope:
                ops.rotary_embedding(
                    positions,
                    all_k[i],
                    None,
                    self._rope_head_size,
                    cos_sin_cache,
                    self._rope_is_neox,
                )


if not COMPILE:
    KdaNopeDSparkModel = ignore_torch_compile(KdaNopeDSparkModel)


class KdaNopeDSparkForCausalLM(Qwen3DSparkForCausalLM):
    speculator_config_class = KdaNopeSpeculatorConfig
    model_cls = KdaNopeDSparkModel

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.attn.layer_name for layer in self.model.full_layers()]

    def get_draft_attn_causal(self) -> list[bool]:
        """Aligned with get_draft_kv_cache_layer_names: the full layers only."""
        return [layer.self_attn.causal for layer in self.model.full_layers()]

    def load_weights(self, weights: Any) -> None:
        """Mixer weights load by name; everything else through DSpark's loader (q/k/v stacking)."""
        params = {n: p for n, p in self.model.named_parameters() if MIXER_PREFIX in f".{n}"}
        loaded: set[str] = set()
        rest = []
        for name, tensor in weights:
            if MIXER_PREFIX in name:
                target = params.get(name)
                if target is None or target.shape != tensor.shape:
                    raise ValueError(f"checkpoint weight {name} has no matching mixer parameter")
                with torch.no_grad():
                    target.copy_(tensor.to(target.dtype))
                loaded.add(name)
            else:
                rest.append((name, tensor))
        if missing := sorted(set(params) - loaded):
            raise ValueError(f"the checkpoint lacks mixer weights: {missing[:4]}")
        super().load_weights(rest)


_PROPOSE = inspect.signature(DSparkSpeculator.propose)


class _PendingLong(NamedTuple):
    slots: list[int]
    starts: list[int]
    lengths: list[int]


class KdaNopeSpeculator(DSparkSpeculator):
    _speculator_name = "KDA+NoPE DSpark"

    def __init__(self, vllm_config: Any, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        # Staged before every FULL replay, so the in-graph commit sees this step's rejections.
        self._num_rejected = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
        self._steps = {"steps": 0, "with_long_runs": 0}
        self._pending_long: _PendingLong | None = None

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        # Allocated before vLLM profiles memory, so the KV cache is sized around these buffers.
        runtime = self.model.model.allocate_kda_runtime(
            self.max_num_reqs, self.device, self.dtype, self.num_speculative_steps + 1
        )
        if runtime is not None:
            runtime.context = self.hidden_states

    def _precompute_context_kv(self, start: int, end: int, dummy_run: bool = False) -> None:
        # Only the step's main write (from row 0) commits; vLLM's extra eager write of rows past
        # a FULL graph's would otherwise commit the staged requests twice.
        runtime = self.model.model.kda_runtime
        if runtime is not None:
            runtime.enabled = start == 0 and not dummy_run
        try:
            super()._precompute_context_kv(start, end, dummy_run)
        finally:
            if runtime is not None:
                runtime.enabled = False

    def capture(self) -> None:
        # Capture runs (and their eager warmups) must commit into scratch slot 0 only.
        self.idx_mapping.fill_(-1)
        super().capture()

    def add_request(self, req_index: int) -> None:
        runtime = self.model.model.kda_runtime
        if runtime is not None:
            runtime.store.reset(req_index + 1)

    @torch.inference_mode()
    def propose(self, *args: Any, **kwargs: Any) -> Tensor:
        """DSpark's propose, after staging the request map and committing long runs eagerly.

        DFlash never fills `idx_mapping` itself. The FULL graph's commit gathers each request's
        rows by its staged offset, so it is right on mixed steps too, but only for requests with
        at most a verify block of rows; prefill runs longer than that commit in
        `_store_hidden_states`, reusing the already-combined target hidden states.
        """
        bound = _PROPOSE.bind(self, *args, **kwargs)
        bound.apply_defaults()
        call = bound.arguments
        batch = call["input_batch"]
        n = batch.num_reqs
        stage_request_slots(self.idx_mapping, batch.idx_mapping[:n], call["dummy_run"])
        runtime = self.model.model.kda_runtime
        self._pending_long = None
        if runtime is not None and not call["dummy_run"]:
            self._queue_long_runs(batch, runtime.block_rows)
            if call["num_speculative_tokens"] == 0:
                # DFlash's no-draft branch writes context without staging the anchor.
                self.prepare_context_anchor(n, batch.query_start_loc, call["num_rejected"])
        try:
            out = super().propose(*bound.args[1:], **bound.kwargs)
            if self._pending_long is not None:
                raise RuntimeError(
                    "pending KDA long prefill runs were not committed during propose"
                )
            return out
        finally:
            self._pending_long = None

    def _queue_long_runs(self, batch: Any, block_rows: int) -> None:
        """Record this step's prefill runs (> block_rows) from host-side lengths."""
        n = batch.num_reqs
        scheduled = batch.num_scheduled_tokens[:n]
        long = long_runs(scheduled, block_rows)
        self._count_step(bool(long), scheduled)
        if not long:
            return
        first = batch.query_start_loc_np
        slots = [int(batch.idx_mapping_np[r]) + 1 for r in long]
        starts = [int(first[r]) for r in long]
        lengths = [int(scheduled[r]) for r in long]
        self._pending_long = _PendingLong(slots, starts, lengths)

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: Tensor,
        aux_hidden_states: list[Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        """DFlash's hidden-state store, then commit pending long prefill runs from it."""
        super()._store_hidden_states(
            num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens
        )
        pending, self._pending_long = self._pending_long, None
        if pending is None:
            return
        inner = self.model.model
        runtime = inner.kda_runtime
        if runtime is None:
            return
        has_aux = bool(aux_hidden_states)
        staged = (
            min(num_tokens, num_graph_tokens)
            if (num_graph_tokens and self._aux_staging is not None and has_aux)
            else 0
        )
        normed, rel_starts = prepare_long_run_context(
            self.hidden_states,
            pending.starts,
            pending.lengths,
            inner._normalize_context_states,
            aux_staging=self._aux_staging,
            combine=self.model.combine_hidden_states,
            staged=staged,
            has_aux=has_aux,
        )
        runtime.commit_runs(normed, pending.slots, rel_starts, pending.lengths)

    def _count_step(self, with_long_runs: bool, scheduled: Any) -> None:
        self._steps["steps"] += 1
        self._steps["with_long_runs"] += int(with_long_runs)
        if self._steps["steps"] % STEP_LOG_EVERY == 0:
            logger.info(
                "KDA+NoPE steps: %d, %d with eager prefill runs; this step scheduled %s (block %d)",
                self._steps["steps"],
                self._steps["with_long_runs"],
                sorted(set(int(x) for x in scheduled))[:8],
                self.num_speculative_steps + 1,
            )

    def prepare_context_anchor(
        self, num_reqs: int, query_start_loc: Tensor, num_rejected: Tensor | None
    ) -> None:
        """Stage this step's KDA commit; runs inside the FULL graph (no host syncs)."""
        super().prepare_context_anchor(num_reqs, query_start_loc, num_rejected)
        runtime = self.model.model.kda_runtime
        if runtime is not None:
            runtime.stage(num_reqs, self.idx_mapping, query_start_loc, num_rejected)


if timing_path() is not None:
    # Outermost, so the eager prefill commits before DSpark's propose count as drafter time.
    KdaNopeSpeculator.propose = timed_propose(KdaNopeSpeculator.propose, _PROPOSE)
