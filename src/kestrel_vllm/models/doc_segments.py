"""Document layout of packed rows: several documents back to back in one (B, T) row.

Documents are contiguous runs of equal `doc_ids` within a row; a padding tail is just one more
run. Row-global positions index the row; per-document positions restart at each document start.
Layers that cannot reset their state inside a row (the chunked and token-loop GDN scans) regroup
the row into one padded sequence per document with `regroup` and scatter results back.

A document may start with a head: no-loss prefix context (`DocPacking.head_mask`), with no kept
anchor inside it. GDN layers absorb the head into a per-document prefix state without gradient
and scan only the windows from there; `prefix_layout` splits the rows for that
(knowledge/decisions/2026-11-28-prefix-context-training.md).
"""

from typing import NamedTuple

import torch
from torch import Tensor

from kestrel_vllm.models.gdn_fla import VarlenAnchors


class DocPacking(NamedTuple):
    """What a GDN layer needs to read a packed row.

    anchors (B, M) are row-global block anchors; doc_starts (B, T) is each token's row-global
    document start; cu_seqlens (int32) are the document starts over the flattened B * T tokens
    plus the end (FLA's varlen convention), used only by the fla scan. varlen, when given, is
    the same layout precomputed per batch (`gdn_fla.varlen_anchors`), so the fla scan skips its
    host syncs and ignores cu_seqlens. head_mask (B, T) bool, when given, is True on every
    document's head tokens, a run at the start of the document; None means no heads.
    """

    anchors: Tensor
    doc_starts: Tensor
    cu_seqlens: Tensor
    varlen: VarlenAnchors | None = None
    head_mask: Tensor | None = None


class PrefixLayout(NamedTuple):
    """Packed rows split into each document's head and window, both flattened to one sequence.

    Token indices are into the flattened B * T row tokens. Every document (padding included)
    keeps at least one window token, so window segment n is the batch's document n in row order;
    only documents with a head have a head segment, and `head_segment` names its document.
    Starts (1, N) are each compact token's segment start, as `DocPacking.doc_starts`; bounds are
    the segment starts plus the end (int64, `VarlenAnchors.bounds`'s convention). anchors (1,
    B * M) are the row anchors in the compact window, an anchor inside a head moved to its
    window's first token (it reads the prefix state; only dropped anchors fall there).
    """

    window_tokens: Tensor
    window_starts: Tensor
    window_bounds: Tensor
    head_tokens: Tensor
    head_starts: Tensor
    head_bounds: Tensor
    head_segment: Tensor
    anchors: Tensor
    num_segments: int


class DocRegroup(NamedTuple):
    """Index maps between packed rows and one padded sequence per document (segment).

    Tokens go to (token_segment, token_local) of a (S, max_len) grid; anchors go to
    (anchor_segment, anchor_slot) of a (S, max_anchors) grid, with document-local anchors.
    """

    token_segment: Tensor
    token_local: Tensor
    anchor_segment: Tensor
    anchor_slot: Tensor
    anchor_local: Tensor
    num_segments: int
    max_len: int
    max_anchors: int


def document_starts(doc_ids: Tensor) -> Tensor:
    """Row-global start of each token's document, (B, T), from contiguous runs of doc_ids."""
    batch, length = doc_ids.shape
    if length == 0:
        return doc_ids.new_zeros(batch, 0, dtype=torch.long)
    is_start = torch.ones_like(doc_ids, dtype=torch.bool)
    is_start[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    pos = torch.arange(length, device=doc_ids.device).expand(batch, -1)
    return torch.where(is_start, pos, torch.zeros_like(pos)).cummax(dim=1).values


def document_ends(doc_starts: Tensor) -> Tensor:
    """Row-global exclusive end of each token's document, (B, T)."""
    batch, length = doc_starts.shape
    pos = torch.arange(length, device=doc_starts.device).expand(batch, -1)
    # A token's end is the next start after it, found from the right with cummin.
    next_start = torch.full_like(doc_starts, length)
    next_start[:, :-1] = torch.where(
        doc_starts[:, 1:] == pos[:, 1:], pos[:, 1:], torch.full_like(pos[:, 1:], length)
    )
    return next_start.flip(1).cummin(dim=1).values.flip(1)


def cu_seqlens_from_doc_ids(doc_ids: Tensor) -> Tensor:
    """FLA varlen boundaries (int32) over the flattened rows: every document start, then B * T."""
    batch, length = doc_ids.shape
    starts = document_starts(doc_ids)
    is_start = (starts == torch.arange(length, device=doc_ids.device)).flatten()
    bounds = torch.nonzero(is_start).squeeze(1)
    end = torch.tensor([batch * length], device=doc_ids.device)
    return torch.cat((bounds, end)).to(torch.int32)


def doc_regroup(doc_starts: Tensor, anchors: Tensor) -> DocRegroup:
    """Index maps for `regroup`; anchors must lie in [0, T). Syncs with the host to size grids."""
    batch, length = doc_starts.shape
    device = doc_starts.device
    pos = torch.arange(length, device=device).expand(batch, -1)
    is_start = (doc_starts == pos).flatten()
    token_segment = is_start.long().cumsum(0) - 1
    num_segments = int(is_start.sum())
    seg_begin = torch.nonzero(is_start).squeeze(1)
    seg_len = torch.diff(seg_begin, append=seg_begin.new_tensor([batch * length]))
    row_offset = torch.arange(batch, device=device)[:, None] * length
    anchor_segment = token_segment[(row_offset + anchors).flatten()]
    anchor_local = (anchors - doc_starts.gather(1, anchors)).flatten()
    counts = torch.bincount(anchor_segment, minlength=num_segments)
    order = torch.argsort(anchor_segment, stable=True)
    first = counts.cumsum(0) - counts
    sorted_slot = torch.arange(order.numel(), device=device) - first[anchor_segment[order]]
    anchor_slot = torch.empty_like(sorted_slot).scatter_(0, order, sorted_slot)
    return DocRegroup(
        token_segment=token_segment,
        token_local=(pos - doc_starts).flatten(),
        anchor_segment=anchor_segment,
        anchor_slot=anchor_slot,
        anchor_local=anchor_local,
        num_segments=num_segments,
        max_len=int(seg_len.max()) if num_segments else 0,
        max_anchors=int(counts.max()) if anchor_segment.numel() else 0,
    )


def regroup_tokens(x: Tensor, layout: DocRegroup) -> Tensor:
    """(B, T, ...) row tokens to (S, max_len, ...) per-document sequences, zero-padded."""
    grid = x.new_zeros(layout.num_segments, layout.max_len, *x.shape[2:])
    return grid.index_put((layout.token_segment, layout.token_local), x.flatten(0, 1))


def regroup_blocks(x: Tensor, layout: DocRegroup) -> Tensor:
    """(B, M, ...) per-anchor values to (S, max_anchors, ...), zero for empty slots."""
    grid = x.new_zeros(layout.num_segments, layout.max_anchors, *x.shape[2:])
    return grid.index_put((layout.anchor_segment, layout.anchor_slot), x.flatten(0, 1))


def ungroup_blocks(grid: Tensor, layout: DocRegroup, batch: int) -> Tensor:
    """(S, max_anchors, ...) back to (B, M, ...) in the original anchor order."""
    picked = grid[layout.anchor_segment, layout.anchor_slot]
    return picked.view(batch, -1, *grid.shape[2:])


def local_anchors(layout: DocRegroup) -> Tensor:
    """Document-local anchors on the (S, max_anchors) grid; empty slots read the empty prefix."""
    grid = layout.anchor_local.new_zeros(layout.num_segments, layout.max_anchors)
    return grid.index_put((layout.anchor_segment, layout.anchor_slot), layout.anchor_local)


def has_head(packing: DocPacking) -> bool:
    """True when `packing` marks at least one head token; syncs only when a head_mask is given."""
    return packing.head_mask is not None and bool(packing.head_mask.any())


def prefix_layout(packing: DocPacking) -> PrefixLayout:
    """The head / window split of packed rows with a head_mask; syncs with the host.

    Raises ValueError unless every head is a run at its document's start and every document
    keeps a token after its head.
    """
    if packing.head_mask is None:
        raise ValueError("prefix_layout needs a DocPacking with a head_mask")
    doc_starts, anchors = packing.doc_starts, packing.anchors
    if packing.head_mask.shape != doc_starts.shape:
        raise ValueError(
            f"head_mask must be (B, T) = {tuple(doc_starts.shape)}, "
            f"got {tuple(packing.head_mask.shape)}"
        )
    batch, length = doc_starts.shape
    device = doc_starts.device
    pos = torch.arange(length, device=device)
    is_start = (doc_starts == pos).flatten()
    head = packing.head_mask.flatten().bool()
    after_head = torch.cat((head.new_zeros(1), head[:-1]))
    if bool((head & ~is_start & ~after_head).any()):
        raise ValueError("every head must be a run of tokens at the start of its document")
    segment = is_start.long().cumsum(0) - 1
    num_segments = int(is_start.sum())
    seg_len = torch.bincount(segment, minlength=num_segments)
    head_len = torch.bincount(segment[head], minlength=num_segments)
    if bool((head_len >= seg_len).any()):
        raise ValueError("every document needs at least one token after its head")
    window_tokens = torch.nonzero(~head).squeeze(1)
    head_tokens = torch.nonzero(head).squeeze(1)
    zero = seg_len.new_zeros(1)
    window_bounds = torch.cat((zero, (seg_len - head_len).cumsum(0)))
    has = head_len > 0
    head_bounds = torch.cat((zero, head_len[has].cumsum(0)))
    head_rank = has.long().cumsum(0) - 1
    seg_begin = torch.nonzero(is_start).squeeze(1)
    window_begin = seg_begin + head_len
    flat = (anchors + torch.arange(batch, device=device)[:, None] * length).flatten()
    anchor_seg = segment[flat]
    first = window_begin[anchor_seg]
    compact = window_bounds[anchor_seg] + (torch.maximum(flat, first) - first)
    return PrefixLayout(
        window_tokens=window_tokens,
        window_starts=window_bounds[segment[window_tokens]][None],
        window_bounds=window_bounds,
        head_tokens=head_tokens,
        head_starts=head_bounds[head_rank[segment[head_tokens]]][None],
        head_bounds=head_bounds,
        head_segment=torch.nonzero(has).squeeze(1),
        anchors=compact[None],
        num_segments=num_segments,
    )


def compact_tokens(x: Tensor, tokens: Tensor) -> Tensor:
    """(B, T, ...) row tokens at flat indices `tokens` (N,), as one sequence (1, N, ...)."""
    return x.flatten(0, 1).index_select(0, tokens)[None]
