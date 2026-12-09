"""Per-request KDA state for a drafter served by vLLM: allocation, commit and read.

Each request owns one slot (slot = vLLM's persistent request index + 1; slot 0 is never
written, so padded rows can point at it). A slot holds every KDA layer's recurrent state, in
vLLM's KDA layout (heads x value x key, the transpose of our mixer's), and short-conv tail.
Only verified tokens enter a state:

- `commit_uniform` commits N requests' blocks of T rows, of which the first `valid[r]` are
  verified. Scans get `valid` as each request's step count and leave rejected rows out (our
  Triton kernel stops early; the others mask them to no-ops), and the conv tail moves to the
  last valid row, so shapes are static and the decode step can be captured in a CUDA graph.
- `commit_varlen` commits one long run (a prefill chunk) per request, eagerly; `commit_runs`
  first batches two or more short runs into one padded `commit_uniform`.

The projections and conv are the served layer's (`kda_served.FusedKda`, our mixer's math on
fused weights); the scan is a `KdaScan` backend: `TorchScan` (our mixer's scan, any device) or
`kda_triton.TritonScan` (Triton kernels, CUDA only).
See knowledge/decisions/2026-11-22-vllm-throughput-bench.md.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from kestrel_vllm.models.gdn_mixer import GDNContextMixer, GDNMixerConfig, next_tail, scan_commit
from kestrel_vllm.plugin.kda_served import ContextPrep, FusedKda, decay_from_raw

# Rows per sequence the recurrent kernel takes: one launch, so short prefills skip the chunked
# kernel's many; a fixed index width keeps the kernel to one compiled copy.
RECURRENT_MAX_ROWS = 512
# Rows per torch commit call: the chunked KDA scan's per-channel decay costs ~2 MiB a row at our
# served shape, so an 8k-row prefill in one call needs 16 GiB.
COMMIT_PIECE_ROWS = 256
# Two or more prefill runs up to this long commit together, padded (the recurrent kernel's max).
BATCH_RUN_ROWS = 512
# Cap on runs x longest rows in one padded commit, bounding the gather's memory.
BATCH_PAD_ROWS = 8192
# Rows per piece when the commit prep runs uncompiled (its temporaries don't fuse).
EAGER_PIECE_ROWS = 2048


class RawDecay(NamedTuple):
    """Marks a commit's g as the raw decay input; the log-decays are `decay_from_raw(g, ...)`."""

    a_log: Tensor
    dt_bias: Tensor


class KdaScan(Protocol):
    """Absorbs N requests' inputs k, g (N, T, H, Dk), v (N, T, H, Dv), beta (N, T, H) into
    states[slots] in place; states are (S, H, Dv, Dk). Slot 0 may be skipped or scribbled on.

    Rows at or past `steps[r]` (when given) are rejected drafts: a scan must leave them out,
    by masking them to no-ops or by stopping early. `update_tail` moves each request's conv
    tail past its first `valid[r]` new pre-conv rows `kv` (N, T, C), in place.
    """

    piece_rows: int

    def update_tail(self, tail: Tensor, slots: Tensor, kv: Tensor, valid: Tensor) -> None: ...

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
    ) -> None: ...

    def wants_raw_decay(self, rows: int) -> bool:
        """Whether a one-request run of `rows` rows should bring its raw decay (`RawDecay`)."""
        ...

    def uses_fused_prep(self, layer: FusedKda, has_tail: bool) -> bool:
        """Whether `commit_block` / `commit_long` fuse commit prep (no compiled `ContextPrep`)."""
        ...

    def commit_block(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slots: Tensor,
        context: Tensor,
        valid: Tensor | None,
    ) -> bool:
        """Optional fused block commit (prep + scan + tail); False uses the generic path."""
        ...

    def commit_long(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slot: int,
        slot_index: Tensor,
        rows: Tensor,
    ) -> bool:
        """Optional fused one-request commit (any length); returns False to use the generic path."""
        ...


def mask_rejected(g: Tensor, beta: Tensor, steps: Tensor | None) -> tuple[Tensor, Tensor]:
    """g and beta with each request's rows at or past steps[r] made no-ops (log-decay 0, beta 0)."""
    if steps is None:
        return g, beta
    keep = torch.arange(beta.shape[1], device=beta.device) < steps[:, None]
    beta = beta * keep.view(*keep.shape, *([1] * (beta.dim() - 2)))
    g = g * keep.view(*keep.shape, *([1] * (g.dim() - 2)))
    return g, beta


def torch_update_tail(tail: Tensor, slots: Tensor, kv: Tensor, valid: Tensor) -> None:
    """`KdaScan.update_tail` in torch: the last `width` pre-conv rows up to each request's last
    valid row, gathered from its old tail followed by its new rows."""
    old_tail = tail.index_select(0, slots)
    stream = torch.cat((old_tail, kv.to(old_tail.dtype)), dim=1)
    index = valid[:, None] + torch.arange(old_tail.shape[1], device=kv.device)
    tail.index_copy_(0, slots, stream.gather(1, index[..., None].expand(-1, -1, stream.shape[-1])))


@dataclass(frozen=True)
class TorchScan:
    """Our mixer's own scan (the reference), on transposed copies of the slots' states."""

    piece_rows: int = COMMIT_PIECE_ROWS

    def update_tail(self, tail: Tensor, slots: Tensor, kv: Tensor, valid: Tensor) -> None:
        torch_update_tail(tail, slots, kv, valid)

    def wants_raw_decay(self, rows: int) -> bool:
        return False

    def uses_fused_prep(self, layer: FusedKda, has_tail: bool) -> bool:
        return False

    def commit_block(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slots: Tensor,
        context: Tensor,
        valid: Tensor | None,
    ) -> bool:
        return False

    def commit_long(
        self,
        layer: FusedKda,
        states: Tensor,
        tail: Tensor | None,
        slot: int,
        slot_index: Tensor,
        rows: Tensor,
    ) -> bool:
        return False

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
        if raw is not None:
            g = decay_from_raw(g, raw.a_log, raw.dt_bias)
        g, beta = mask_rejected(g, beta, steps)
        # The layer's log-decays come in at least fp32; run the reference scan at that width.
        wide = torch.promote_types(k.dtype, g.dtype)
        state = states.index_select(0, slots).transpose(-1, -2).to(wide)
        new = scan_commit(config, state, k.to(wide), v.to(wide), g, beta.to(wide))
        states.index_copy_(0, slots, new.transpose(-1, -2).to(states.dtype))


def recurrent_store_index(slots: Tensor, rows: int, width: int | None = None) -> Tensor:
    """(N, width) state indices for vLLM's in-place fused recurrent KDA kernel; width >= rows.

    Run in its spec-decode mode with every sequence's accepted count set to `rows`, the kernel
    loads a sequence's state from column rows - 1 and stores the state after token t to column
    t, skipping 0. So only column rows - 1 holds the slot: one load, one store after the last
    token. The kernel compiles a copy per row stride, so a fixed `width` keeps it to one.
    """
    width = rows if width is None else width
    if not 1 <= rows <= width:
        raise ValueError(f"need 1 <= rows <= width, got rows {rows}, width {width}")
    index = torch.zeros(slots.shape[0], width, dtype=torch.long, device=slots.device)
    index[:, rows - 1] = slots
    return index


@dataclass
class KdaStateStore:
    """Static per-slot buffers for every KDA layer; slot 0 is a scratch slot."""

    states: list[Tensor]
    tails: list[Tensor | None]
    slot_ids: Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))

    @classmethod
    def allocate(
        cls, layers: Sequence[FusedKda], slots: int, device: torch.device, dtype: torch.dtype
    ) -> "KdaStateStore":
        if slots < 1:
            raise ValueError(f"need at least one request slot, got {slots}")
        states = [
            torch.zeros(
                slots + 1,
                f.state_heads,
                f.value_dim,
                f.key_dim,
                device=device,
                dtype=dtype,
            )
            for f in layers
        ]
        tails = [
            torch.zeros(
                slots + 1,
                f.conv_width - 1,
                f.state_heads * (f.key_dim + f.value_dim),
                device=device,
                dtype=dtype,
            )
            if f.conv_width
            else None
            for f in layers
        ]
        slot_ids = torch.arange(slots + 1, dtype=torch.long, device=device)
        return cls(states, tails, slot_ids)

    @property
    def bytes_per_slot(self) -> int:
        tensors = [*self.states, *(t for t in self.tails if t is not None)]
        return sum(t[0].numel() * t.element_size() for t in tensors)

    def reset(self, slot: int) -> None:
        """Forget a slot's context (a new request takes it)."""
        for buffer in (*self.states, *(t for t in self.tails if t is not None)):
            buffer[slot].zero_()


def check_mixer(mixer: GDNContextMixer) -> None:
    """Raises ValueError for a mixer the masked commit cannot reproduce."""
    c = mixer.config
    if mixer.add_only:
        raise ValueError("an add-only memory has no beta, so rejected rows cannot be masked")
    if c.memory.successor_heads:
        raise ValueError("successor heads delay keys across commits; not supported")
    if c.scan == "fla":
        raise ValueError("scan 'fla' needs fla-core; serve with scan 'chunked' or 'recurrent'")


def commit_uniform(
    layer: FusedKda,
    states: Tensor,
    tail: Tensor | None,
    slots: Tensor,
    context: Tensor,
    valid: Tensor,
    scan: KdaScan,
    prep: ContextPrep | None = None,
) -> None:
    """Commit context (N, T, d) into `slots` (N,) of one layer's buffers, valid[r] rows each.

    In place and shape-static: states (S, H, Dv, Dk), tail (S, width, channels) or None.
    `prep` defaults to the layer's own (uncompiled) `context_inputs`.
    """
    rows = context.shape[0]
    if slots.shape != (rows,) or valid.shape != (rows,):
        raise ValueError(f"{rows} context rows need {rows} slots and valid counts")
    if scan.commit_block(layer, states, tail, slots, context, valid):
        return
    old_tail = tail.index_select(0, slots) if tail is not None else None
    k, v, g, beta, kv = (prep or layer.context_inputs)(context, old_tail)
    scan.commit(layer.config, states, slots, k, v, g, beta, valid)
    if tail is not None:
        scan.update_tail(tail, slots, kv, valid)


def commit_varlen(
    layer: FusedKda,
    states: Tensor,
    tail: Tensor | None,
    slots: Sequence[int],
    context: Tensor,
    starts: Sequence[int],
    lengths: Sequence[int],
    scan: KdaScan,
    prep: ContextPrep | None = None,
    slot_ids: Tensor | None = None,
) -> None:
    """Commit each request's rows context[starts[r] : starts[r] + lengths[r]] into slots[r].

    Eager (host-side lengths), one request at a time: for runs too long to batch, like prefill
    chunks. A zero length commits nothing. Runs go `scan.piece_rows` at a time, which is exact
    (each piece starts from the state and conv tail the last one left) and bounds memory.
    """
    if not len(slots) == len(starts) == len(lengths):
        raise ValueError("slots, starts and lengths must have one entry per request")
    if scan.piece_rows < 1:
        raise ValueError(f"piece_rows must be positive, got {scan.piece_rows}")
    # Uncompiled, the prep's fp32 conv temporaries are ~64 KiB a row at our served shape.
    piece_rows = scan.piece_rows if prep is not None else min(scan.piece_rows, EAGER_PIECE_ROWS)
    for slot, start, length in zip(slots, starts, lengths, strict=True):
        if length <= 0:
            continue
        if slot_ids is not None and 0 <= slot < slot_ids.shape[0]:
            index = slot_ids[slot : slot + 1]
        else:
            index = torch.tensor([slot], device=context.device)
        end = start + length
        next_start = start
        for piece in range(start, end, scan.piece_rows):
            piece_end = min(piece + scan.piece_rows, end)
            if not scan.commit_long(
                layer, states, tail, slot, index, context[piece:piece_end].unsqueeze(0)
            ):
                break
            next_start = piece_end
        if next_start == end:
            continue
        for piece in range(next_start, end, piece_rows):
            # unsqueeze, not context[None, ...]: a buffer-wide batch stride recompiles the prep.
            rows = context[piece : min(piece + piece_rows, end)].unsqueeze(0)
            old_tail = tail[slot : slot + 1] if tail is not None else None
            raw = layer.channel_gate and scan.wants_raw_decay(rows.shape[1])
            k, v, g, beta, kv = (prep or layer.context_inputs)(rows, old_tail, raw)
            decay = RawDecay(layer.A_log, layer.dt_bias) if raw else None
            scan.commit(layer.config, states, index, k, v, g, beta, raw=decay)
            new_tail = next_tail(old_tail, kv)
            if tail is not None and new_tail is not None:
                tail[slot].copy_(new_tail[0])


class PaddedRuns(NamedTuple):
    """Runs gathered into one shape-static block commit: rows (N, longest, d), valid (N,)."""

    slots: Tensor
    rows: Tensor
    valid: Tensor


def pad_runs(
    context: Tensor, slots: Sequence[int], starts: Sequence[int], lengths: Sequence[int]
) -> PaddedRuns:
    """Each run's rows context[starts[r] : starts[r] + lengths[r]], padded to the longest.

    Padding repeats in-range rows; commits leave rows past valid[r] out, and the causal conv
    never lets a later row change an earlier one.
    """
    longest = max(lengths)
    index = torch.tensor(starts)[:, None] + torch.arange(longest)
    index = index.clamp(max=context.shape[0] - 1).to(context.device, non_blocking=True)
    to_device = {"device": context.device}
    return PaddedRuns(
        torch.tensor(list(slots), **to_device),
        context[index],
        torch.tensor(list(lengths), **to_device),
    )


def commit_runs(
    layer: FusedKda,
    states: Tensor,
    tail: Tensor | None,
    slots: Sequence[int],
    context: Tensor,
    starts: Sequence[int],
    lengths: Sequence[int],
    scan: KdaScan,
    prep: ContextPrep | None = None,
    batch_rows: int = 0,
    padded: Sequence[PaddedRuns] | None = None,
    pad_rows: int = BATCH_PAD_ROWS,
    slot_ids: Tensor | None = None,
) -> None:
    """Commit runs (prefill chunks) eagerly. Runs of 1..batch_rows rows go together through
    padded `commit_uniform` calls, one per group of `batch_groups` (`padded`, if given, is each
    group's `pad_runs`); the rest, and lone-run groups, one at a time through `commit_varlen`.
    batch_rows 0 commits every run on its own."""
    groups = batch_groups(lengths, batch_rows, pad_rows)
    single = [g[0] for g in groups if len(g) == 1]
    grouped = [g for g in groups if len(g) > 1]
    in_groups = {r for g in grouped for r in g}
    rest = [r for r in range(len(lengths)) if r not in in_groups]
    if padded is not None and len(padded) != len(grouped):
        raise ValueError(f"{len(grouped)} groups need {len(grouped)} padded batches")
    for i, group in enumerate(grouped):
        block = padded[i] if padded is not None else None
        if block is None:
            block = pad_runs(context, *(_pick(x, group) for x in (slots, starts, lengths)))
        commit_uniform(layer, states, tail, block.slots, block.rows, block.valid, scan, prep)
    rest = sorted({*rest, *single})
    if rest:
        rest_slots, rest_starts, rest_lengths = (_pick(x, rest) for x in (slots, starts, lengths))
        commit_varlen(
            layer,
            states,
            tail,
            rest_slots,
            context,
            rest_starts,
            rest_lengths,
            scan,
            prep,
            slot_ids,
        )


def batched_runs(lengths: Sequence[int], batch_rows: int) -> list[int]:
    """The runs that commit together: those of 1..batch_rows rows, when there are at least two
    (a lone run is cheaper on its own than padded, hill round 5)."""
    short = [r for r, n in enumerate(lengths) if 0 < int(n) <= batch_rows]
    return short if len(short) >= 2 else []


def batch_groups(
    lengths: Sequence[int], batch_rows: int, pad_rows: int = BATCH_PAD_ROWS
) -> list[list[int]]:
    """`batched_runs` split into consecutive groups of runs x longest <= pad_rows each.

    A group of one is a lone run, committed on its own. A run longer than pad_rows alone still
    forms its own group.
    """
    groups: list[list[int]] = []
    longest = 0
    for r in batched_runs(lengths, batch_rows):
        n = int(lengths[r])
        if groups and max(longest, n) * (len(groups[-1]) + 1) <= pad_rows:
            groups[-1].append(r)
            longest = max(longest, n)
        else:
            groups.append([r])
            longest = n
    return groups


def _pick(values: Sequence[int], index: Sequence[int]) -> list[int]:
    return [int(values[i]) for i in index]


def valid_counts(rows_per_request: Tensor, num_rejected: Tensor) -> Tensor:
    """Verified rows per request: its context rows minus the rejected drafts at their end."""
    return (rows_per_request - num_rejected).clamp(min=0)


def stage_request_slots(buffer: Tensor, idx_mapping: Tensor, dummy_run: bool) -> None:
    """Fill the speculator's persistent request map: live rows get their index, the rest -1."""
    rows = idx_mapping.shape[0]
    if dummy_run:
        buffer.fill_(-1)
        return
    buffer[:rows].copy_(idx_mapping)
    buffer[rows:].fill_(-1)


def long_runs(scheduled: Sequence[int], block_rows: int) -> list[int]:
    """Requests whose rows this step exceed a verify block: prefill runs, committed eagerly."""
    return [r for r, n in enumerate(scheduled) if int(n) > block_rows]


def prepare_long_run_context(
    hidden_states: Tensor,
    starts: Sequence[int],
    lengths: Sequence[int],
    normalize: Callable[[Tensor], Tensor],
    *,
    aux_staging: Tensor | None = None,
    combine: Callable[[Tensor], Tensor] | None = None,
    staged: int = 0,
    has_aux: bool = False,
) -> tuple[Tensor, list[int]]:
    """Combine any staged aux overlap into `hidden_states` and normalize the long-run slices.

    Returns `(normed, rel_starts)` covering each run `[starts[r], starts[r] + lengths[r])`:
    dense spans normalize `[min_s:max_e]` in one pass; sparse spans pack the slices first.
    """
    if not starts or len(starts) != len(lengths):
        raise ValueError("starts and lengths must be non-empty and match in length")
    if staged > 0 and has_aux and aux_staging is not None:
        if combine is None:
            raise ValueError("combine is required when staged aux hidden states are present")
        # Rows >= staged are already combined in `hidden_states`; combine only the overlap.
        early = [(s, s + length) for s, length in zip(starts, lengths, strict=True) if s < staged]
        if early:
            lo = min(s for s, _ in early)
            hi = min(staged, max(e for _, e in early))
            hidden_states[lo:hi].copy_(combine(aux_staging[lo:hi]))
    min_s = min(starts)
    max_e = max(s + length for s, length in zip(starts, lengths, strict=True))
    if len(starts) == 1 or max_e - min_s <= 2 * sum(lengths):
        normed = normalize(hidden_states[min_s:max_e])
        return normed, [s - min_s for s in starts]
    packed = torch.cat(
        [hidden_states[s : s + length] for s, length in zip(starts, lengths, strict=True)],
        dim=0,
    )
    normed = normalize(packed)
    rel_starts: list[int] = []
    offset = 0
    for length in lengths:
        rel_starts.append(offset)
        offset += length
    return normed, rel_starts


@dataclass
class KdaRuntime:
    """The KDA store plus one step's commit inputs, staged by the speculator, read by the model.

    Each step commits in two parts. Requests with at most `block_rows` context rows (decode
    blocks, short prefill tails) are gathered from the speculator's persistent context buffer at
    their staged start offsets: shape-static and sync-free, so it runs inside the FULL CUDA graph
    whatever the step's mix of prefill and decode rows. Longer runs (prefill chunks) are masked
    out there and committed eagerly beforehand from host-side lengths (`commit_runs`).

    A plain object (not an nn.Module), so layers can hold it without making a module cycle.
    """

    store: KdaStateStore
    layers: list[FusedKda]
    slots: Tensor
    valid: Tensor
    starts: Tensor
    # A decode request's context rows (gamma + 1): the gathered commit's fixed width.
    block_rows: int
    scan: KdaScan = field(default_factory=TorchScan)
    # The speculator's persistent (max_tokens, d) context buffer, before normalization.
    context: Tensor | None = None
    # Set only around the step's main context write, not vLLM's extra eager writes.
    enabled: bool = False
    num_reqs: int = 0
    # Per layer, the commits' input prep (a compiled copy); None runs each layer's own.
    preps: list[ContextPrep] | None = None
    # Two or more prefill runs of at most this many rows commit together, padded (0: never).
    batch_rows: int = BATCH_RUN_ROWS
    # Cap on runs x longest rows in one padded group.
    pad_rows: int = BATCH_PAD_ROWS
    # Flat (max_reqs * block_rows,) gather indices filled by `stage` on CUDA.
    gather_idx: Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    _staged_gather: bool = False

    @classmethod
    def allocate(
        cls,
        layers: Sequence[FusedKda],
        max_reqs: int,
        device: torch.device,
        dtype: torch.dtype,
        block_rows: int,
        scan: KdaScan | None = None,
    ) -> "KdaRuntime":
        if block_rows < 1:
            raise ValueError(f"block_rows must be positive, got {block_rows}")
        store = KdaStateStore.allocate(layers, max_reqs, device, dtype)
        rows = torch.zeros(max_reqs, dtype=torch.long, device=device)
        gather_idx = torch.zeros(max_reqs * block_rows, dtype=torch.long, device=device)
        return cls(
            store,
            list(layers),
            rows,
            rows.clone(),
            rows.clone(),
            block_rows,
            scan or TorchScan(),
            gather_idx=gather_idx,
        )

    def stage(
        self,
        num_reqs: int,
        request_index: Tensor,
        query_start_loc: Tensor,
        num_rejected: Tensor | None,
    ) -> None:
        """Each row's slot (request index + 1, or scratch 0 for -1), first row and verified count.

        Rows of requests with more than `block_rows` rows get no verified count here; they are
        committed eagerly. No host syncs, so it can run inside a CUDA graph.
        """
        if (
            request_index.is_cuda
            and self.context is not None
            and self.gather_idx.shape[0] >= self.slots.shape[0] * self.block_rows
        ):
            from kestrel_vllm.plugin import kda_kernels

            kda_kernels.stage_kda(
                request_index,
                query_start_loc,
                num_rejected,
                self.slots,
                self.valid,
                self.starts,
                self.gather_idx,
                num_reqs,
                self.block_rows,
                max(0, self.context.shape[0] - 1),
            )
            self._staged_gather = True
            self.num_reqs = num_reqs
            return
        rows = query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
        rejected = (
            num_rejected[:num_reqs].to(rows.dtype)
            if num_rejected is not None
            else torch.zeros_like(rows)
        )
        slots = (request_index[:num_reqs] + 1).clamp(min=0)
        keep = (slots > 0) & (rows <= self.block_rows)
        self.slots.zero_()
        self.valid.zero_()
        self.starts.zero_()
        self.slots[:num_reqs].copy_(slots)
        self.valid[:num_reqs].copy_(valid_counts(rows, rejected) * keep)
        self.starts[:num_reqs].copy_(query_start_loc[:num_reqs])
        self._staged_gather = False
        self.num_reqs = num_reqs

    def commit_staged(self, normalize: Callable[[Tensor], Tensor]) -> None:
        """Commit the staged requests' verified rows, gathered from the context buffer.

        Shape-static (staged requests x `block_rows`) and sync-free. A staging is used once.
        """
        n, self.num_reqs = self.num_reqs, 0
        if n == 0:
            return
        if self.context is None:
            raise RuntimeError("the KDA runtime has no context buffer to gather from")
        if self._staged_gather:
            index = self.gather_idx[: n * self.block_rows]
        else:
            offsets = torch.arange(self.block_rows, device=self.starts.device)
            # Rows past a request's verified ones are masked, so reading past its end is harmless.
            index = (
                (self.starts[:n, None] + offsets).clamp(max=self.context.shape[0] - 1).reshape(-1)
            )
        rows = normalize(self.context.index_select(0, index))
        self._commit_blocks(self.slots[:n], rows.view(n, self.block_rows, -1), self.valid[:n])

    def commit_runs(
        self,
        context: Tensor,
        slots: Sequence[int],
        starts: Sequence[int],
        lengths: Sequence[int],
    ) -> None:
        """Commit long runs eagerly: context[starts[r] : starts[r] + lengths[r]] into slots[r].

        Runs of at most `batch_rows` rows commit together in capped groups (each gathered once
        for every layer)."""
        groups = [g for g in batch_groups(lengths, self.batch_rows, self.pad_rows) if len(g) > 1]
        padded = [
            pad_runs(context, *(_pick(x, group) for x in (slots, starts, lengths)))
            for group in groups
        ]
        for i, layer in enumerate(self.layers):
            commit_runs(
                layer,
                self.store.states[i],
                self.store.tails[i],
                slots,
                context,
                starts,
                lengths,
                self.scan,
                self.preps[i] if self.preps is not None else None,
                self.batch_rows,
                padded,
                self.pad_rows,
                self.store.slot_ids,
            )

    def _commit_blocks(self, slots: Tensor, grid: Tensor, valid: Tensor) -> None:
        for i, layer in enumerate(self.layers):
            commit_uniform(
                layer,
                self.store.states[i],
                self.store.tails[i],
                slots,
                grid,
                valid,
                self.scan,
                self.preps[i] if self.preps is not None else None,
            )
