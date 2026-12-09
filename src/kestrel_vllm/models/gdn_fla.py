"""Gated DeltaNet anchor reads and commits through flash-linear-attention (fla) Triton kernels.

fla's `chunk_gated_delta_rule` returns per-token outputs o_t = scale * q_t^T S_t and a final state,
but no keyframes and no per-anchor reads. Anchor reads are recast as per-token outputs: each
block query becomes a no-op "query slot" token (k = v = g = beta = 0, so the state is unchanged)
placed right after context token anchor - 1, and its output is exactly q^T S_anchor. fla's own
backward then gives every gradient. See knowledge/research/2026-10-29-gdn-fla-scan.md.

A per-channel log-decay g (B, T, H, Dk), Kimi Delta Attention, runs fla's `chunk_kda` instead of
`chunk_gated_delta_rule` with the same arguments; a slot token's g = 0 is a no-op there too. The
add-only memory (`linear_add`) passes `add_outputs` / `add_varlen_outputs` as the kernel: fla's
`chunk_simple_gla` with no decay, the same slot trick.

fla needs Linux + CUDA + Triton, so it is imported lazily and only installed in the Modal image.
"""

import importlib.util
from collections.abc import Callable
from types import ModuleType
from typing import NamedTuple

import torch
from torch import Tensor

from kestrel_vllm.models import kda_read
from kestrel_vllm.models.gdn import per_channel

# (q, k, v, g, beta) -> o with o_t = q_t^T S_t (scale 1), S_t the state after token t.
OutputKernel = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]

# As OutputKernel, with the state reset at each int32 boundary of the last argument.
VarlenKernel = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]

# As VarlenKernel, segment n starting from initial_state[n] (N, H, Dk, Dv), the last argument.
SeededVarlenKernel = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]

# Commits up to this many tokens use fla's fused recurrent kernel (one launch); longer use chunks.
RECURRENT_COMMIT_MAX = 64


class Interleave(NamedTuple):
    """Where context tokens and query slots sit in the merged sequence.

    context (B, T) and slots (B, M, S) are positions in a sequence of `length` = T + M * S.
    """

    context: Tensor
    slots: Tensor
    length: int


def fla_available() -> bool:
    """True when fla is installed and a CUDA device is present."""
    return importlib.util.find_spec("fla") is not None and torch.cuda.is_available()


def interleave_positions(
    anchors: Tensor, length: int, slots: int, *, check_anchors: bool = True
) -> Interleave:
    """Place `slots` query tokens per anchor right after context token anchor - 1.

    Anchor a with rank r (stable sort order) starts at a + r * S: a context tokens and the slots
    of r earlier anchors come before it. Context token t sits after every anchor with a <= t.
    `check_anchors=False` skips the anchor range check (a host sync) for pre-validated anchors.
    """
    if check_anchors:
        _check_anchor_range(anchors, length)
    if slots < 1:
        raise ValueError(f"slots must be >= 1, got {slots}")
    batch, num_anchors = anchors.shape
    order = anchors.argsort(dim=1, stable=True)
    rank = order.argsort(dim=1)
    sorted_anchors = anchors.gather(1, order).contiguous()
    tokens = torch.arange(length, device=anchors.device).expand(batch, -1).contiguous()
    anchors_at_or_before = torch.searchsorted(sorted_anchors, tokens, right=True)
    context = tokens + slots * anchors_at_or_before
    offsets = torch.arange(slots, device=anchors.device)
    slot_pos = (anchors + slots * rank)[..., None] + offsets
    return Interleave(context, slot_pos, length + num_anchors * slots)


class Merged(NamedTuple):
    """Context tokens and query slots merged into one sequence per row, (B, length, H, ...)."""

    q: Tensor
    k: Tensor
    v: Tensor
    g: Tensor
    beta: Tensor
    slots: Tensor
    length: int


def merge_queries(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    *,
    check_anchors: bool = True,
) -> Merged:
    """Interleave block queries (as no-op slot tokens) into the context, one sequence per row."""
    batch, num_blocks, gamma, q_heads, dk = q.shape
    length, kv_heads = k.shape[1], k.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"query heads {q_heads} must be a multiple of state heads {kv_heads}")
    groups = q_heads // kv_heads
    slots = gamma * groups
    pos = interleave_positions(anchors, length, slots, check_anchors=check_anchors)
    # Slot order within an anchor is (gamma, group), each slot carrying one query per state head.
    u = q.reshape(batch, num_blocks, gamma, kv_heads, groups, dk).transpose(3, 4)
    u = u.reshape(batch, num_blocks * slots, kv_heads, dk)
    batch_idx = torch.arange(batch, device=k.device)[:, None]
    slot_pos = pos.slots.reshape(batch, -1)
    merged_q = _place(u, (batch_idx, slot_pos), pos.length)
    mk, mv, mg, mb = (_place(x, (batch_idx, pos.context), pos.length) for x in (k, v, g, beta))
    return Merged(merged_q, mk, mv, mg, mb, slot_pos, pos.length)


def gather_reads(out: Tensor, merged: Merged, q_shape: torch.Size) -> Tensor:
    """Pick the slot outputs of a merged (B, length, H, Dv) output back into (B, M, g, Hq, Dv)."""
    batch, num_blocks, gamma, q_heads, _ = q_shape
    kv_heads, dv = out.shape[2], out.shape[3]
    batch_idx = torch.arange(batch, device=out.device)[:, None]
    read = out[batch_idx, merged.slots]
    read = read.reshape(batch, num_blocks, gamma, q_heads // kv_heads, kv_heads, dv)
    return read.transpose(3, 4).reshape(batch, num_blocks, gamma, q_heads, dv)


def read_at_anchors(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    kernel: OutputKernel | None = None,
) -> Tensor:
    """q^T S_anchor for every block query, (B, M, g, Hq, Dv), as gdn_chunked.read_at_anchors.

    q is (B, M, g, Hq, Dk), already scaled (see gdn_mixer.read_query); Hq is a multiple of the
    state heads (GQA). `kernel` defaults to fla's chunk kernel; tests pass the token loop.
    """
    m = merge_queries(q, k, v, g, beta, anchors)
    out = (kernel or _fla_chunk_outputs)(m.q, m.k, m.v, m.g, m.beta)
    return gather_reads(out, m, q.shape)


class VarlenAnchors(NamedTuple):
    """The slot-independent varlen layout of packed rows, built once per batch by `varlen_anchors`.

    bounds (S + 1,) int64 are the segment starts over the flattened B * T context tokens, with
    every row start and the end B * T. anchors_before (S + 1,) int64 counts the anchors whose
    slots precede each bound in the merged sequences: row * M plus that row's anchors a < bound.
    With S slots per anchor a bound lands at bounds + S * anchors_before (`interleaved_bounds`).
    """

    bounds: Tensor
    anchors_before: Tensor

    def to(self, device: torch.device) -> "VarlenAnchors":
        """Both tensors on `device`; to CUDA via pinned memory, so the copies don't block."""
        return VarlenAnchors(to_async(self.bounds, device), to_async(self.anchors_before, device))


def to_async(tensor: Tensor, device: torch.device) -> Tensor:
    """Copy to `device`; a pageable host-to-CUDA copy would sync the stream, a pinned one won't."""
    if device.type == "cuda" and tensor.device.type == "cpu":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def varlen_anchors(cu_seqlens: Tensor, anchors: Tensor, length: int) -> VarlenAnchors:
    """`VarlenAnchors` from token-space boundaries; checks anchors lie in [0, length].

    It syncs with the host (`unique`, the range check), so packed training builds it once per
    batch on the CPU and passes it to every drafter instead of the raw cu_seqlens.
    """
    _check_anchor_range(anchors, length)
    batch, num_anchors = anchors.shape
    rows = torch.arange(batch + 1, device=anchors.device) * length
    bounds = torch.unique(torch.cat((cu_seqlens.to(device=rows.device, dtype=rows.dtype), rows)))
    row = (bounds // length).clamp(max=batch - 1)
    local = bounds - row * length
    sorted_anchors = anchors.sort(dim=1).values[row].contiguous()
    before = torch.searchsorted(sorted_anchors, local[:, None].contiguous()).squeeze(1)
    return VarlenAnchors(bounds, row * num_anchors + before)


def interleaved_bounds(layout: VarlenAnchors, slots: int) -> Tensor:
    """int32 boundaries of the merged sequences (rows of T + M * slots); elementwise, no sync."""
    return (layout.bounds + slots * layout.anchors_before).to(torch.int32)


def interleaved_cu_seqlens(cu_seqlens: Tensor, anchors: Tensor, length: int, slots: int) -> Tensor:
    """Map token-space segment boundaries over B * length tokens to the merged sequences.

    A boundary at row-local token s moves past the s context tokens and the slots of anchors
    a < s; slots of anchors a == s read the empty state of the segment that starts at s, so they
    open that segment. Row starts and the end are added, so segments never cross rows.
    """
    return interleaved_bounds(varlen_anchors(cu_seqlens, anchors, length), slots)


def read_at_anchors_varlen(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    cu_seqlens: Tensor | VarlenAnchors,
    kernel: VarlenKernel | SeededVarlenKernel | None = None,
    initial_state: Tensor | None = None,
) -> Tensor:
    """As `read_at_anchors`, but the state restarts at every boundary in `cu_seqlens`.

    cu_seqlens (int32) are document starts over the flattened B * T context tokens, FLA's
    varlen convention; anchors (B, M) are row-global, and each must lie in its document's
    [start, end - 1]. The merged rows are flattened into one varlen sequence for fla. A
    precomputed `VarlenAnchors` (whose builder checked the anchors) skips every host sync
    here; fla's own varlen setup still syncs once. initial_state (S, H, Dk, Dv), no gradient,
    is each segment's state before its first token (zero when None), one per segment of the
    layout (its bounds include every row start); a `kernel` passed with it takes it last.
    """
    layout = (
        cu_seqlens
        if isinstance(cu_seqlens, VarlenAnchors)
        else varlen_anchors(cu_seqlens, anchors, k.shape[1])
    )
    if initial_state is not None and initial_state.shape[0] != layout.bounds.numel() - 1:
        raise ValueError(
            f"initial_state needs one state per segment ({layout.bounds.numel() - 1}), "
            f"got {initial_state.shape[0]}"
        )
    # varlen_anchors checked the anchor range (now or when the layout was built).
    m = merge_queries(q, k, v, g, beta, anchors, check_anchors=False)
    slots = q.shape[2] * (q.shape[3] // k.shape[2])
    return gather_reads(_varlen_scan(m, layout, slots, kernel, initial_state), m, q.shape)


@torch.compiler.disable
def _varlen_scan(
    m: Merged,
    layout: VarlenAnchors,
    slots: int,
    kernel: VarlenKernel | SeededVarlenKernel | None,
    initial_state: Tensor | None = None,
) -> Tensor:
    """The merged rows' per-token outputs (B, length, H, Dv) from one flattened varlen scan.

    Eager under torch.compile: fla's kernels and varlen setup (a host sync) are opaque to it, and
    the layout's lengths (one entry per document) would otherwise recompile every new row shape.
    """
    batch = m.q.shape[0]
    bounds = interleaved_bounds(layout, slots)
    flat = (x.reshape(1, batch * m.length, *x.shape[2:]) for x in (m.q, m.k, m.v, m.g, m.beta))
    if initial_state is None:
        out = (kernel or _fla_varlen_outputs)(*flat, bounds)
    else:
        out = (kernel or _fla_varlen_outputs)(*flat, bounds, initial_state)
    return out.reshape(batch, m.length, *out.shape[2:])


# fla's KDA chunk; the slot-free CPU reference reads in tiles of this many reads.
SLOT_FREE_CHUNK = 64
SLOT_FREE_CPU_TILE = 16


@torch.compiler.disable
def slot_free_read(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    cu_seqlens: Tensor | VarlenAnchors,
    initial_state: Tensor | None = None,
) -> Tensor:
    """As `read_at_anchors_varlen` for a per-channel (KDA) decay, with no query slots.

    The scan runs over the context only and every query reads its chunk's state
    (`kda_read`); on CUDA through fla + Triton, elsewhere through the float64-exact reference.
    Eager under torch.compile: the read layout syncs with the host for its chunk count.
    initial_state as in `read_at_anchors_varlen`.
    """
    if not per_channel(g, k):
        raise ValueError("slot-free reads need a per-channel (KDA) decay")
    layout = (
        cu_seqlens
        if isinstance(cu_seqlens, VarlenAnchors)
        else varlen_anchors(cu_seqlens, anchors, k.shape[1])
    )
    if k.is_cuda:
        from kestrel_vllm.models import kda_read_triton

        backend, tile, sub = kda_read_triton.backend(), kda_read_triton.BLOCK_R, kda_read_triton.SUB
    else:
        backend = kda_read.reference_backend(SLOT_FREE_CHUNK)
        tile, sub = SLOT_FREE_CPU_TILE, SLOT_FREE_CHUNK
    return kda_read.read_at_anchors_varlen(
        q, k, v, g, beta, anchors, layout.bounds, backend,
        chunk_size=SLOT_FREE_CHUNK, tile=tile, sub_chunk=sub, initial_state=initial_state,
    )  # fmt: skip


@torch.compiler.disable
def final_states_varlen(k: Tensor, v: Tensor, g: Tensor, beta: Tensor, bounds: Tensor) -> Tensor:
    """fp32 state (S, H, Dk, Dv) after each segment of k, v, g, beta (1, T, H, ...), from zero.

    bounds (S + 1,) are the segment starts plus T. One varlen chunk scan, no outputs read; the
    prefix-context head pass runs it under no_grad.
    """
    k, v, g, beta = (x.contiguous() for x in (k, v, g, beta))
    return _fla_varlen_final_states(k, v, g, beta, bounds.to(torch.int32))


def final_state(state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """State (B, H, Dk, Dv) after absorbing every token into `state`, in state's dtype."""
    if k.shape[1] == 0:
        return state
    # Split views (the dedicated memory's k/v) are not contiguous; the kernels expect them to be.
    k, v, g, beta = (x.contiguous() for x in (k, v, g, beta))
    channels = per_channel(g, k)
    # KDA commits only run in eval drafting, so they skip a second (fused recurrent) kernel path.
    if k.shape[1] <= RECURRENT_COMMIT_MAX and not channels:
        return recurrent_state(state, k, v, g, beta).to(state.dtype)
    # The output is discarded; q = k only gives the kernel a valid tensor to read.
    _, final = _chunk_kernel(channels)(
        q=k,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=1.0,
        initial_state=state.float(),
        output_final_state=True,
    )
    return final.to(state.dtype)


@torch.library.custom_op("spec_dec::gdn_recurrent_state", mutates_args=())
def recurrent_state(state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """fp32 state after a short commit, from fla's fused recurrent forward kernel.

    It calls the kernel launcher directly, skipping fla's autograd Function and input guard (the
    caller passes contiguous tensors). A custom op, so torch.compile keeps it as one opaque call.
    """
    _fla_ops()
    from fla.ops.gated_delta_rule.fused_recurrent import fused_recurrent_gated_delta_rule_fwd

    # The kernel reads h0 in any dtype and accumulates in fp32; q = k is a valid dummy query.
    _, final = fused_recurrent_gated_delta_rule_fwd(
        q=k, k=k, v=v, g=g, beta=beta, scale=1.0, initial_state=state, output_final_state=True
    )
    return final


@recurrent_state.register_fake
def _(state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    return state.new_empty(state.shape, dtype=torch.float32)


def _check_anchor_range(anchors: Tensor, length: int) -> None:
    # Out-of-range anchors would scatter slots past the merged row; this check syncs.
    if anchors.numel() and (anchors.min() < 0 or anchors.max() > length):
        raise ValueError(f"anchors must lie in [0, {length}]")


def _place(values: Tensor, index: tuple[Tensor, Tensor], length: int) -> Tensor:
    """Scatter values (B, n, ...) to positions `index` of a zero sequence (B, length, ...)."""
    zeros = values.new_zeros(values.shape[0], length, *values.shape[2:])
    return zeros.index_put(index, values)


def _fla_chunk_outputs(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    out, _ = _chunk_kernel(per_channel(g, k))(q=q, k=k, v=v, g=g, beta=beta, scale=1.0)
    return out


def _fla_varlen_outputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    cu_seqlens: Tensor,
    initial_state: Tensor | None = None,
) -> Tensor:
    # fla's varlen mode wants batch 1 and contiguous inputs; the merged views are not.
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    if initial_state is not None:
        initial_state = initial_state.float().contiguous()
    out, _ = _chunk_kernel(per_channel(g, k))(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=1.0,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens.long(),
    )
    return out


def _fla_varlen_final_states(
    k: Tensor, v: Tensor, g: Tensor, beta: Tensor, cu_seqlens: Tensor
) -> Tensor:
    # q = k only gives the kernel a valid tensor to read; the outputs are discarded.
    _, final = _chunk_kernel(per_channel(g, k))(
        q=k,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=1.0,
        output_final_state=True,
        cu_seqlens=cu_seqlens.long(),
    )
    return final


def add_outputs(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tensor:
    """`OutputKernel` of the add-only memory, S_t = S_{t-1} + k_t v_t^T: simple GLA, no decay.

    g and beta are ignored (the merged slots' zeros); a slot's k = v = 0 is a no-op here too.
    """
    del g, beta
    chunk_simple_gla = _simple_gla()
    q, k, v = (x.contiguous() for x in (q, k, v))
    out, _ = chunk_simple_gla(q=q, k=k, v=v, g=None, scale=1.0)
    return out


def add_varlen_outputs(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, cu_seqlens: Tensor
) -> Tensor:
    """`VarlenKernel` of the add-only memory, the state reset at every boundary."""
    del g, beta
    chunk_simple_gla = _simple_gla()
    q, k, v = (x.contiguous() for x in (q, k, v))
    out, _ = chunk_simple_gla(q=q, k=k, v=v, g=None, scale=1.0, cu_seqlens=cu_seqlens.long())
    return out


def _simple_gla() -> Callable[..., tuple[Tensor, Tensor | None]]:
    _fla_ops()
    from fla.ops.simple_gla import chunk_simple_gla

    return chunk_simple_gla


def _chunk_kernel(channels: bool) -> Callable[..., tuple[Tensor, Tensor | None]]:
    """fla's chunked delta-rule kernel: `chunk_kda` for a per-channel decay, else GDN's."""
    ops = _fla_ops()
    if not channels:
        return ops.chunk_gated_delta_rule
    import fla.ops.kda as kda

    return kda.chunk_kda


def _fla_ops() -> ModuleType:
    if not fla_available():
        raise RuntimeError("scan='fla' needs flash-linear-attention and a CUDA device")
    import fla.ops.gated_delta_rule as ops

    return ops
