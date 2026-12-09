"""Slot-free anchor reads of a KDA memory: read each anchor from its chunk's state.

The slot path (`gdn_fla.read_at_anchors_varlen`) puts every block query into the scan as a no-op
token, so the scan runs over T + M * slots tokens. Here the scan runs over the T context tokens
only, and each query reads the state after token p = anchor - 1 from the chunk-start state h_c of
p's chunk plus the chunk's earlier writes (knowledge/research/2026-11-20-kda-step-profile.md):

    q^T S_p = (q * exp(G_p))^T h_c + sum_{s = c0..p} (q . (k_s * exp(G_p - G_s))) v_new_s

G is the chunk-local cumulative log-decay (natural log here) and v_new_s the token's delta-rule
write, beta_s (v_s - k_s^T Diag(a_s) S_{s-1}); both come out of fla's chunked forward on GPU.

This module is pure PyTorch: the read layout, and float64 references of the chunk parts and the
read that the CPU tests check against the token loop. `kda_read_fla` runs it on fla + Triton.

With a per-segment initial state h0 (prefix context), every chunk-start state h builds on it, and
a read at its segment's start reads h0 itself (added here, outside the backends).
"""

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

import torch
from torch import Tensor

# (sorted queries, flat k, v, g, beta, layout, per-segment initial state or None) -> sorted reads.
ReadBackend = Callable[
    [Tensor, Tensor, Tensor, Tensor, Tensor, "ReadLayout", Tensor | None], Tensor
]


class ChunkParts(NamedTuple):
    """A chunked scan's pieces over flattened tokens (T, H, ...) and chunks (NT, H, Dk, Dv)."""

    # Chunk-local cumulative log-decay, natural log, inclusive of the token itself.
    G: Tensor
    # The state at the start of every chunk, before its first token.
    h: Tensor
    # Every token's delta-rule write.
    v_new: Tensor


class ReadLayout(NamedTuple):
    """Where every read sits, for reads sorted by the token p they read after.

    `order` maps sorted reads back to the flat read index (anchor * slots + slot); reads of an
    anchor at its document's start read the empty state and are left out of it.
    """

    order: Tensor
    # Flat token index p = anchor - 1 and its global chunk, per sorted read.
    pos: Tensor
    chunk: Tensor
    # Sorted reads of chunk c are rows read_offsets[c] .. read_offsets[c + 1].
    read_offsets: Tensor
    # Flat first token and one-past-last token of every chunk.
    chunk_bos: Tensor
    chunk_eos: Tensor
    # fla's per-segment chunk offsets: segment n's chunks are seq_chunks[n] .. seq_chunks[n + 1].
    seq_chunks: Tensor
    # Read tiles: up to `tile` consecutive sorted reads of one sub-chunk of one chunk.
    tile_start: Tensor
    tile_end: Tensor
    tile_chunk: Tensor
    # The sub-chunk (chunk-local token // sub_chunk) every tile's reads read after.
    tile_sub: Tensor
    # Tiles of chunk c's sub-chunk b are group_tiles[c * NS + b] .. group_tiles[c * NS + b + 1].
    group_tiles: Tensor
    num_reads: int
    # Reads per anchor: consecutive sorted reads in groups of `slots` share one pos.
    slots: int
    # The chunk and sub-chunk sizes the tables were built for (a backend must match them).
    chunk_size: int
    sub_chunk: int


def segment_chunks(bounds: Tensor, chunk_size: int) -> Tensor:
    """fla's chunk offsets (S + 1,) of segments with starts `bounds` (the last entry is the end)."""
    lengths = bounds[1:] - bounds[:-1]
    counts = torch.div(lengths + chunk_size - 1, chunk_size, rounding_mode="floor")
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


def read_layout(
    bounds: Tensor,
    anchors: Tensor,
    slots: int,
    chunk_size: int,
    tile: int,
    sub_chunk: int | None = None,
) -> ReadLayout:
    """The layout of `slots` reads per flat anchor (N,) over segments starting at `bounds`.

    bounds (S + 1,) int64 are flat segment starts with the end appended (`VarlenAnchors.bounds`),
    so a segment never crosses a row. Every anchor must lie in [start, end - 1] of its segment.
    Tiles never cross a `sub_chunk` (default: the whole chunk), which must divide `chunk_size`.
    Syncs with the host once, for the chunk and tile counts.
    """
    sub_chunk = chunk_size if sub_chunk is None else sub_chunk
    if min(slots, chunk_size, tile, sub_chunk) < 1:
        raise ValueError(
            f"slots, chunk_size, tile and sub_chunk must be >= 1, got "
            f"{slots}, {chunk_size}, {tile}, {sub_chunk}"
        )
    if chunk_size % sub_chunk:
        raise ValueError(f"sub_chunk {sub_chunk} must divide chunk_size {chunk_size}")
    if bounds.dim() != 1 or bounds.numel() < 2:
        raise ValueError(f"bounds must be (S + 1,) with S >= 1, got shape {tuple(bounds.shape)}")
    bounds = bounds.long()
    anchors = anchors.long()
    seq_chunks = segment_chunks(bounds, chunk_size)
    seg = torch.searchsorted(bounds, anchors, right=True) - 1
    if anchors.numel() and (bool((seg < 0).any()) or bool((anchors >= bounds[-1]).any())):
        raise ValueError("every anchor must lie inside [bounds[0], bounds[-1])")
    # An anchor at its segment's start reads the empty prefix: no read.
    has_prefix = anchors > bounds[seg]
    pos = anchors - 1
    chunk = seq_chunks[seg] + torch.div(pos - bounds[seg], chunk_size, rounding_mode="floor")
    kept = torch.nonzero(has_prefix).squeeze(1)
    by_pos = kept[pos[kept].argsort(stable=True)]
    offsets = torch.arange(slots, device=anchors.device)
    order = (by_pos[:, None] * slots + offsets).reshape(-1)
    read_pos = pos[by_pos].repeat_interleave(slots)
    read_chunk = chunk[by_pos].repeat_interleave(slots)
    num_chunks = int(seq_chunks[-1])
    read_offsets = torch.searchsorted(
        read_chunk, torch.arange(num_chunks + 1, device=anchors.device)
    )
    chunk_bos, chunk_eos = _chunk_bounds(bounds, seq_chunks, num_chunks, chunk_size)
    per_chunk = chunk_size // sub_chunk
    local = torch.div(read_pos - chunk_bos[read_chunk], sub_chunk, rounding_mode="floor")
    groups = torch.searchsorted(
        read_chunk * per_chunk + local,
        torch.arange(num_chunks * per_chunk + 1, device=anchors.device),
    )
    tile_start, tile_end, tile_group, group_tiles = _tiles(groups, tile)
    return ReadLayout(
        order=order,
        pos=read_pos,
        chunk=read_chunk,
        read_offsets=read_offsets,
        chunk_bos=chunk_bos,
        chunk_eos=chunk_eos,
        seq_chunks=seq_chunks,
        tile_start=tile_start,
        tile_end=tile_end,
        tile_chunk=torch.div(tile_group, per_chunk, rounding_mode="floor"),
        tile_sub=tile_group % per_chunk,
        group_tiles=group_tiles,
        num_reads=anchors.numel() * slots,
        slots=slots,
        chunk_size=chunk_size,
        sub_chunk=sub_chunk,
    )


def _chunk_bounds(
    bounds: Tensor, seq_chunks: Tensor, num_chunks: int, chunk_size: int
) -> tuple[Tensor, Tensor]:
    chunks = torch.arange(num_chunks, device=bounds.device)
    seg = torch.searchsorted(seq_chunks, chunks, right=True) - 1
    bos = bounds[seg] + chunk_size * (chunks - seq_chunks[seg])
    return bos, torch.minimum(bos + chunk_size, bounds[seg + 1])


def _tiles(group_offsets: Tensor, tile: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(start, end, group) per tile of the reads grouped by `group_offsets`, and tile offsets."""
    counts = group_offsets[1:] - group_offsets[:-1]
    per_group = torch.div(counts + tile - 1, tile, rounding_mode="floor")
    group = torch.repeat_interleave(torch.arange(counts.numel(), device=counts.device), per_group)
    tile_offsets = torch.cat((per_group.new_zeros(1), per_group.cumsum(0)))
    index = torch.arange(group.numel(), device=counts.device) - tile_offsets[group]
    start = group_offsets[group] + tile * index
    end = torch.minimum(start + tile, group_offsets[group + 1])
    return start, end, group, tile_offsets


def flat_reads(q: Tensor, state_heads: int) -> Tensor:
    """Block queries (B, M, g, Hq, Dk) as reads (B * M * g * groups, H, Dk), slot = (g, group).

    The slot order matches `gdn_fla.merge_queries`; query head hq reads state head hq // groups.
    """
    batch, blocks, gamma, q_heads, dk = q.shape
    if q_heads % state_heads:
        raise ValueError(f"query heads {q_heads} must be a multiple of state heads {state_heads}")
    groups = q_heads // state_heads
    u = q.reshape(batch, blocks, gamma, state_heads, groups, dk).transpose(3, 4)
    return u.reshape(batch * blocks * gamma * groups, state_heads, dk)


def block_reads(reads: Tensor, q_shape: torch.Size) -> Tensor:
    """Reads (R, H, Dv) back to the block layout (B, M, g, Hq, Dv); inverse of `flat_reads`."""
    batch, blocks, gamma, q_heads, _ = q_shape
    state_heads, dv = reads.shape[1], reads.shape[2]
    groups = q_heads // state_heads
    out = reads.reshape(batch, blocks, gamma, groups, state_heads, dv).transpose(3, 4)
    return out.reshape(batch, blocks, gamma, q_heads, dv)


def scatter_reads(sorted_reads: Tensor, layout: ReadLayout) -> Tensor:
    """Sorted reads (R', H, Dv) to the flat read order (R, H, Dv), zeros for empty prefixes."""
    out = sorted_reads.new_zeros(layout.num_reads, *sorted_reads.shape[1:])
    return out.index_copy(0, layout.order, sorted_reads)


def decay_grad_at_reads(qr: Tensor, dqr: Tensor, pos: Tensor, slots: int, length: int) -> Tensor:
    """Sum over reads of qr * dqr at each read's token: fp32 (length, H, K), deterministic.

    Sorted reads come in groups of `slots` consecutive rows sharing one pos (`read_layout`), so
    each group is summed first and only anchors are scattered; anchors are unique per document.
    """
    if qr.shape != dqr.shape or qr.shape[0] != pos.numel() or qr.shape[0] % slots:
        raise ValueError("qr, dqr and pos must hold whole groups of `slots` reads")
    per_read = qr.float() * dqr.float()
    per_anchor = per_read.reshape(-1, slots, *per_read.shape[1:]).sum(1)
    out = per_read.new_zeros(length, *per_read.shape[1:])
    return out.index_add_(0, pos[::slots], per_anchor)


def chunk_parts_reference(
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    bounds: Tensor,
    chunk_size: int,
    initial_state: Tensor | None = None,
) -> ChunkParts:
    """`ChunkParts` from the token loop over flat tokens (T, H, ...), the state reset per segment.

    g is the per-channel log-decay (T, H, Dk). Segment n starts from initial_state[n] (S, H, Dk,
    Dv), or zero when None. A slow, exact reference for the CPU tests.
    """
    heads, dk = k.shape[1:]
    dv = v.shape[-1]
    h: list[Tensor] = []
    v_new: list[Tensor] = []
    G: list[Tensor] = []
    for n, (bos, eos) in enumerate(pairwise(bounds.long().tolist())):
        state = k.new_zeros(heads, dk, dv) if initial_state is None else initial_state[n].to(k)
        for t in range(bos, eos):
            if (t - bos) % chunk_size == 0:
                h.append(state)
                G.append(g[t])
            else:
                G.append(G[-1] + g[t])
            decayed = state * g[t].exp()[..., None]
            predicted = torch.einsum("hk,hkv->hv", k[t], decayed)
            v_new.append(beta[t][:, None] * (v[t] - predicted))
            state = decayed + k[t][..., :, None] * v_new[-1][..., None, :]
    empty_h = k.new_zeros(0, heads, dk, dv)
    return ChunkParts(
        torch.stack(G) if G else torch.zeros_like(g),
        torch.stack(h) if h else empty_h,
        torch.stack(v_new) if v_new else torch.zeros_like(v),
    )


def reads_reference(qr: Tensor, k: Tensor, parts: ChunkParts, layout: ReadLayout) -> Tensor:
    """Sorted reads (R', H, Dv) of queries qr (R', H, Dk) from `parts`; differentiable.

    Gathers each read's whole chunk, (R', C, H, Dk): a CPU / test path, not for real sizes.
    """
    G, h, v_new = parts
    if layout.pos.numel() == 0:
        return v_new.new_zeros(0, *v_new.shape[1:])
    width = int((layout.chunk_eos - layout.chunk_bos).max())
    bos = layout.chunk_bos[layout.chunk]
    s = bos[:, None] + torch.arange(width, device=bos.device)
    live = (s <= layout.pos[:, None]).to(qr.dtype)
    s = torch.minimum(s, layout.pos[:, None])
    gp = G[layout.pos]
    inter = torch.einsum("rhk,rhkv->rhv", qr * gp.exp(), h[layout.chunk])
    weight = (gp[:, None] - G[s]).exp() * k[s]
    scores = torch.einsum("rhk,rshk->rsh", qr, weight) * live[..., None]
    return inter + torch.einsum("rsh,rshv->rhv", scores, v_new[s])


def reference_backend(chunk_size: int) -> ReadBackend:
    """The float64-exact CPU backend: token-loop chunk parts, then `reads_reference`."""

    def run(
        qr: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        layout: ReadLayout,
        initial_state: Tensor | None = None,
    ) -> Tensor:
        bounds = _bounds_from_layout(layout)
        parts = chunk_parts_reference(k, v, g, beta, bounds, chunk_size, initial_state)
        return reads_reference(qr, k, parts, layout)

    return run


def _bounds_from_layout(layout: ReadLayout) -> Tensor:
    """Segment starts plus the end, recovered from the chunk table."""
    first = layout.chunk_bos[layout.seq_chunks[:-1]]
    return torch.cat((first, layout.chunk_eos[-1:]))


def read_at_anchors_varlen(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    anchors: Tensor,
    bounds: Tensor,
    backend: ReadBackend,
    *,
    chunk_size: int,
    tile: int,
    sub_chunk: int | None = None,
    initial_state: Tensor | None = None,
) -> Tensor:
    """As `gdn_fla.read_at_anchors_varlen` for a per-channel decay, without query slots.

    q (B, M, g, Hq, Dk) already scaled; k, v, g, beta (B, T, H, ...); anchors (B, M) row-local;
    bounds (S + 1,) the flat segment starts plus the end (`VarlenAnchors.bounds`).
    initial_state (S, H, Dk, Dv), no gradient, is each segment's state before its first token
    (zero when None).
    """
    batch, length, heads = k.shape[:3]
    if anchors.numel() and (bool((anchors < 0).any()) or bool((anchors >= length).any())):
        raise ValueError(f"anchors must lie in [0, {length}) of their row, got one outside it")
    if initial_state is not None and initial_state.shape[0] != bounds.numel() - 1:
        raise ValueError(
            f"initial_state needs one state per segment ({bounds.numel() - 1}), "
            f"got {initial_state.shape[0]}"
        )
    flat = [x.reshape(batch * length, *x.shape[2:]) for x in (k, v, g, beta)]
    rows = torch.arange(batch, device=anchors.device)[:, None] * length
    slots = q.shape[2] * (q.shape[3] // heads)
    flat_anchors = (anchors + rows).reshape(-1)
    layout = read_layout(bounds, flat_anchors, slots, chunk_size, tile, sub_chunk)
    all_reads = flat_reads(q, heads)
    qr = all_reads.index_select(0, layout.order)
    reads = scatter_reads(backend(qr, *flat, layout, initial_state), layout)
    if initial_state is not None:
        reads = with_start_reads(reads, all_reads, flat_anchors, bounds, slots, initial_state)
    return block_reads(reads, q.shape)


def start_reads_by_segment(queries: Tensor, segments: Tensor, initial_state: Tensor) -> Tensor:
    """q^T h0 per read, (R, H, Dv): read r uses initial_state[segments[r]], in the state's dtype.

    One matmul per distinct segment, so no (R, H, Dk, Dv) gather of states is ever made.
    """
    q = queries.to(initial_state.dtype)
    # Sorted once by segment, so each segment is one contiguous matmul and one scatter undoes it.
    order = torch.argsort(segments, stable=True)
    ids, counts = torch.unique_consecutive(segments.index_select(0, order), return_counts=True)
    parts = [
        torch.einsum("rhk,hkv->rhv", q.index_select(0, rows), initial_state[n])
        for n, rows in zip(ids.tolist(), order.split(counts.tolist()), strict=True)
    ]
    grouped = torch.cat(parts) if parts else q.new_zeros(0, q.shape[1], initial_state.shape[-1])
    return grouped.new_empty(grouped.shape).index_copy(0, order, grouped)


def with_start_reads(
    reads: Tensor,
    queries: Tensor,
    anchors: Tensor,
    bounds: Tensor,
    slots: int,
    initial_state: Tensor,
) -> Tensor:
    """`reads` (R, H, Dv) with every read at its segment's start set to q^T h0 of that segment.

    queries (R, H, Dk) in flat read order; anchors (N,) flat with R = N * slots; bounds (S + 1,)
    and initial_state (S, H, Dk, Dv) as `read_at_anchors_varlen`. The layout leaves those reads
    out (zero), so they are written here; syncs once for their count.
    """
    bounds = bounds.long()
    seg = torch.searchsorted(bounds, anchors.long(), right=True) - 1
    at_start = torch.nonzero(anchors == bounds[seg]).squeeze(1)
    index = (at_start[:, None] * slots + torch.arange(slots, device=anchors.device)).reshape(-1)
    start_reads = start_reads_by_segment(
        queries.index_select(0, index), seg[at_start].repeat_interleave(slots), initial_state
    )
    return reads.index_copy(0, index, start_reads.to(reads.dtype))
