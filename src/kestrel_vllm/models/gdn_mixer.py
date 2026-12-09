"""GDN context mixer: in-block softmax attention plus a gated read of a GDN context state.

It replaces the context half of DSpark's KV injection: instead of attending to every context token,
each block query reads a fixed-size GDN state holding the target features of tokens 0..anchor-1.
With `gate="channel"` the state forgets per key channel instead of per head: Kimi Delta Attention
(KDA), see knowledge/research/kda-vs-gdn.md. With `memory.update="add"` the state is RAttention's
add-only memory (`linear_add`), and `read_offset` reads it at max(anchor - offset, doc start), so it
holds only tokens older than an "swamem" layer's window (2026-11-20-swa-and-old-token-memory ADR).

Packed rows whose documents start with a head (no-loss prefix context, `DocPacking.head_mask`)
absorb each head into a prefix state without gradient and scan only the windows from it
(`prefix_read`; 2026-11-28-prefix-context-training ADR).
"""

from typing import Literal, NamedTuple

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import Tensor, nn
from torch.autograd.function import once_differentiable

from kestrel_vllm.models import doc_segments, gdn_chunked, gdn_fla, linear_add
from kestrel_vllm.models.doc_segments import DocPacking, PrefixLayout
from kestrel_vllm.models.gdn import (
    gdn_chunk_states,
    gdn_step,
    read_at_anchors,
    read_window_at_anchors,
    states_at_anchors,
)

ReadMode = Literal["query_replay", "materialize"]
# FLA's chunked and fused gated-delta kernels cap the key head dim.
FLA_MAX_KEY_DIM = 256
ScanMode = Literal["chunked", "recurrent", "fla"]
# "silu": FLA GDN's full-rank silu gate. "sigmoid_low_rank": Kimi Linear's (fla KDA's g_proj).
OutputGateKind = Literal["silu", "sigmoid_low_rank"]
# "head": GDN's one forget rate per head and token. "channel": KDA's one per key channel and token.
GateKind = Literal["head", "channel"]
# "delta": GDN's gated delta rule. "add": RAttention's S += k^T v, with no forget gate or beta.
MemoryUpdate = Literal["delta", "add"]
# "l2": unit-norm keys and queries (GDN). "softmax": phi(x) = softmax over the key_dim channels.
FeatureMap = Literal["l2", "softmax"]


class RotaryTables(NamedTuple):
    """Precomputed rotary cos/sin for block positions, each (B, M, gamma, head_dim)."""

    cos: Tensor
    sin: Tensor


class GDNMemoryConfig(BaseModel):
    """FLA-style upgrades for the GDN memory; the default is the original shared-projection memory.

    Any non-default field gives the memory its own q/k/v/output projections (so its state size is
    independent of attention's) with FLA's SiLU on q/k/v and FLA's RMSNorm on the read.
    See knowledge/research/gdn-memory.md.
    """

    model_config = ConfigDict(frozen=True)

    # State heads; None keeps num_kv_heads. Any explicit value, even attention's, means dedicated.
    heads: int | None = Field(default=None, gt=0)
    key_dim: int | None = Field(default=None, gt=0)
    value_dim: int | None = Field(default=None, gt=0)
    # Causal depthwise convolution over context tokens on k and v (FLA uses 4); 0 is off.
    short_conv: int = Field(default=0, ge=0)
    # FLA's output gate on the normed read: RMSNorm(read) * gate(block).
    output_gate: bool = False
    # silu(g_proj(x)), or Kimi Linear's sigmoid(g_up(g_down(x))) with rank = the value head dim.
    output_gate_kind: OutputGateKind = "silu"
    # The first heads write (k_t, v_{t+1}): "context like t -> what came next" (induction memory).
    successor_heads: int = Field(default=0, ge=0)
    update: MemoryUpdate = "delta"
    # Softmax slots = key_dim: the key (and query) projection rows are the learned prototypes.
    feature_map: FeatureMap = "l2"

    @property
    def dedicated(self) -> bool:
        # Any field set explicitly, even to attention's shape, switches to dedicated projections.
        return self != GDNMemoryConfig()

    @model_validator(mode="after")
    def _gate_kind_needs_a_gate(self) -> "GDNMemoryConfig":
        if self.output_gate_kind != "silu" and not self.output_gate:
            raise ValueError(f"output_gate_kind {self.output_gate_kind!r} needs output_gate=True")
        return self

    @model_validator(mode="after")
    def _conv_needs_history(self) -> "GDNMemoryConfig":
        if self.short_conv == 1:
            raise ValueError("short_conv 1 sees no earlier token; use 0 (off) or >= 2")
        return self

    @model_validator(mode="after")
    def _memory_kind_fits(self) -> "GDNMemoryConfig":
        if self.feature_map == "softmax" and self.update != "add":
            raise ValueError("feature_map 'softmax' needs update 'add' (delta wants l2 keys)")
        if self.update == "add" and self.successor_heads:
            raise ValueError("update 'add' does not support successor_heads")
        return self

    @model_validator(mode="after")
    def _successor_heads_fit_explicit_heads(self) -> "GDNMemoryConfig":
        # Also checked here, so launch settings fail locally rather than in a GPU container.
        if self.heads is not None and self.successor_heads > self.heads:
            raise ValueError(
                f"successor_heads must lie in [0, {self.heads}] (the memory's heads), "
                f"got {self.successor_heads}"
            )
        return self


class SuccessorCarry(NamedTuple):
    """The last committed token's successor-head key (B, Hs, Dk), g and beta (B, Hs).

    Its pair needs the next token's value, so drafting holds it until that token is verified.
    """

    k: Tensor
    g: Tensor
    beta: Tensor


class MemoryState(NamedTuple):
    """Drafting-time memory: the GDN state and, with a short conv, the last pre-conv k/v inputs."""

    state: Tensor
    # (B, short_conv - 1, k channels + v channels) of the latest committed tokens, or None.
    conv_tail: Tensor | None
    # None without successor heads.
    successor: SuccessorCarry | None = None


class GDNMixerConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    hidden_size: int = Field(gt=0)
    num_heads: int = Field(gt=0)
    num_kv_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    chunk_size: int = Field(default=64, gt=0)
    rope_theta: float = Field(default=1_000_000.0, gt=0)
    rms_norm_eps: float = Field(default=1e-6, gt=0)
    # query_replay never builds per-anchor states; materialize is the simpler reference path.
    read_mode: ReadMode = "query_replay"
    # Recompute the keyframe scan and the anchor replay in backward instead of storing them.
    checkpoint: bool = False
    # chunked is the fast WY-form scan; recurrent is the token-loop reference both must match;
    # fla runs flash-linear-attention's Triton kernels (CUDA only; read_mode, checkpoint unused).
    scan: ScanMode = "chunked"
    # Read anchors from chunk states, not query slots (kda_read); fla + KDA gate only.
    slot_free_reads: bool = False
    memory: GDNMemoryConfig = GDNMemoryConfig()
    gate: GateKind = "head"
    # Read the prefix state at max(anchor - read_offset, doc_start): only tokens older than that.
    read_offset: int = Field(default=0, ge=0)
    # False: memory only, no in-block attention (an "swamem" layer's window attention is its own).
    attention: bool = True

    @property
    def state_heads(self) -> int:
        return self.memory.heads or self.num_kv_heads

    @property
    def state_key_dim(self) -> int:
        return self.memory.key_dim or self.head_dim

    @property
    def state_value_dim(self) -> int:
        return self.memory.value_dim or self.head_dim

    @model_validator(mode="after")
    def _heads_divide(self) -> "GDNMixerConfig":
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        return self

    @model_validator(mode="after")
    def _successor_heads_fit(self) -> "GDNMixerConfig":
        if self.memory.successor_heads > self.state_heads:
            raise ValueError(
                f"successor_heads must lie in [0, {self.state_heads}] (the memory's heads), "
                f"got {self.memory.successor_heads}"
            )
        return self

    @model_validator(mode="after")
    def _channel_gate_has_no_successor_heads(self) -> "GDNMixerConfig":
        # The successor carry holds one g per head; screen 4 refuted successor writes anyway.
        if self.gate == "channel" and self.memory.successor_heads:
            raise ValueError("a per-channel (KDA) gate does not support successor_heads")
        return self

    @model_validator(mode="after")
    def _memory_only_is_dedicated(self) -> "GDNMixerConfig":
        # Without attention there are no attention queries for a shared memory to read with.
        if not self.attention and not self.memory.dedicated:
            raise ValueError("a memory-only mixer (attention=False) needs a dedicated memory")
        if self.memory.update == "add" and self.gate == "channel":
            raise ValueError("update 'add' has no forget gate, so it takes no channel gate")
        return self

    @model_validator(mode="after")
    def _slot_free_reads_need_fla_kda(self) -> "GDNMixerConfig":
        if self.slot_free_reads and (
            self.scan != "fla" or self.gate != "channel" or self.memory.update == "add"
        ):
            raise ValueError("slot_free_reads needs scan 'fla' and a KDA (channel-gate) memory")
        return self

    @model_validator(mode="after")
    def _fla_key_dim_limit(self) -> "GDNMixerConfig":
        if self.scan == "fla" and self.state_key_dim > FLA_MAX_KEY_DIM:
            raise ValueError(
                f"fla's gated-delta kernels support key_dim <= {FLA_MAX_KEY_DIM}, "
                f"got {self.state_key_dim}; use a smaller key_dim or another scan"
            )
        return self


class GDNContextMixer(nn.Module):
    """Shapes: context (B, N, d); block (B, M, gamma, d); anchors (B, M) in [0, N]."""

    def __init__(self, config: GDNMixerConfig) -> None:
        super().__init__()
        self.config = config
        c = config
        # Read once: `memory.dedicated` builds a pydantic model, which torch.compile cannot trace.
        self.dedicated = c.memory.dedicated
        self.add_only = c.memory.update == "add"
        self.softmax_map = c.memory.feature_map == "softmax"
        if c.attention:
            q_dim, kv_dim = c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim
            self.q_proj = nn.Linear(c.hidden_size, q_dim, bias=False)
            self.k_proj = nn.Linear(c.hidden_size, kv_dim, bias=False)
            self.v_proj = nn.Linear(c.hidden_size, kv_dim, bias=False)
            self.o_proj = nn.Linear(q_dim, c.hidden_size, bias=False)
            self.q_norm = nn.RMSNorm(c.head_dim, eps=c.rms_norm_eps)
            self.k_norm = nn.RMSNorm(c.head_dim, eps=c.rms_norm_eps)
        heads, dk, dv = c.state_heads, c.state_key_dim, c.state_value_dim
        self.channel_gate = c.gate == "channel"
        # The add-only memory has no forget gate and no beta, so none of their weights exist.
        if not self.add_only:
            if self.channel_gate:
                # KDA's low-rank decay input (fla's f_proj), rank = the value head dim as in fla.
                self.f_down = nn.Linear(c.hidden_size, dv, bias=False)
                self.f_up = nn.Linear(dv, heads * dk, bias=False)
            else:
                self.a_proj = nn.Linear(c.hidden_size, heads, bias=False)
            self.b_proj = nn.Linear(c.hidden_size, heads, bias=False)
            # Decay as in Gated DeltaNet / Qwen3-Next: g = -exp(A_log) * softplus(a + dt_bias).
            # KDA keeps A_log per head and gives dt_bias one entry per key channel, as fla does.
            self.A_log = nn.Parameter(torch.log(torch.linspace(1.0, 16.0, heads)))
            self.dt_bias = nn.Parameter(torch.zeros(heads * dk if self.channel_gate else heads))
        # Zero logit starts the context read at half weight so both paths train from step one.
        self.read_gate = nn.Parameter(torch.zeros(heads if c.memory.dedicated else c.num_heads))
        if c.memory.dedicated:
            self.mem_q_proj = nn.Linear(c.hidden_size, heads * dk, bias=False)
            self.mem_k_proj = nn.Linear(c.hidden_size, heads * dk, bias=False)
            self.mem_v_proj = nn.Linear(c.hidden_size, heads * dv, bias=False)
            self.mem_o_proj = nn.Linear(heads * dv, c.hidden_size, bias=False)
            # FLA always norms the read (o_norm); the output gate only adds the gating.
            self.mem_out_norm = nn.RMSNorm(dv, eps=c.rms_norm_eps)
        if c.memory.short_conv:
            channels = heads * (dk + dv)
            self.mem_conv = nn.Conv1d(
                channels, channels, c.memory.short_conv, groups=channels, bias=False
            )
        if c.memory.output_gate and c.memory.output_gate_kind == "silu":
            self.mem_g_proj = nn.Linear(c.hidden_size, heads * dv, bias=False)
        elif c.memory.output_gate:
            self.mem_g_down = nn.Linear(c.hidden_size, dv, bias=False)
            self.mem_g_up = nn.Linear(dv, heads * dv, bias=True)
            # As fla's _init_weights: a zero bias starts every gate at sigmoid(0) = 0.5.
            nn.init.zeros_(self.mem_g_up.bias)
        # Eval-only receptive-field restriction (why-D-fails probe 1c); None reads every token.
        self.read_window: int | None = None

    def forward(
        self, block: Tensor, context: Tensor, anchors: Tensor, rope: RotaryTables | None = None
    ) -> Tensor:
        """Training path: every block reads the prefix state of its own (read) anchor."""
        k, v, g, beta = self.context_inputs(context)
        q_attn, attended = self.attend_block(block, anchors, rope)
        q = self.memory_queries(block, q_attn)
        read = self.anchor_read(q, k, v, g, beta, self.read_anchors(anchors))
        return self.combine(block, attended, read)

    def memory_only(self, block: Tensor, context: Tensor, anchors: Tensor) -> Tensor:
        """A memory-only mixer's training output (B, M, g, d): its gated read, no attention."""
        k, v, g, beta = self.context_inputs(context)
        q = self.memory_queries(block, None)
        read = self.anchor_read(q, k, v, g, beta, self.read_anchors(anchors))
        return self.memory_output(block, read)

    def read_anchors(self, anchors: Tensor, anchor_doc_starts: Tensor | None = None) -> Tensor:
        """The prefix lengths the memory reads for blocks at `anchors` (B, M); see read_offset."""
        offset = self.config.read_offset
        if not offset:
            return anchors
        floor = torch.zeros_like(anchors) if anchor_doc_starts is None else anchor_doc_starts
        return memory_read_anchors(anchors, floor, offset)

    def anchor_read(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        anchors: Tensor,
        initial_state: Tensor | None = None,
    ) -> Tensor:
        """The read (B, M, g, H, Dv) of the prefix states of length `anchors`, with the scan.

        initial_state (B, H, Dk, Dv), no gradient, is the state before token 0 (zero when None):
        the chunked and recurrent scans take it; packed fla rows take it through `prefix_read`.
        """
        c = self.config
        if initial_state is not None and (
            self.add_only or self.read_window is not None or c.scan == "fla"
        ):
            raise ValueError(
                "an initial state needs the delta-rule memory, no read window, and the chunked "
                "or recurrent scan here (packed fla rows take it through prefix_read)"
            )
        if self.add_only:
            return self._add_read(q, k, v, g, beta, anchors)
        if self.read_window is not None:
            return self._window_read(q, k, v, g, beta, anchors)
        if c.scan == "chunked":
            return self._chunked_read(q, k, v, g, beta, anchors, initial_state)
        if c.scan == "fla":
            return gdn_fla.read_at_anchors(read_query(q), k, v, g, beta, anchors)
        keyframes = gdn_chunk_states(
            k, v, g, beta, c.chunk_size, checkpoint=c.checkpoint, initial_state=initial_state
        )
        if c.read_mode == "materialize":
            states = states_at_anchors(keyframes, k, v, g, beta, anchors, c.chunk_size)
            return state_read(q, states)
        return read_at_anchors(
            read_query(q),
            keyframes,
            k,
            v,
            g,
            beta,
            anchors,
            c.chunk_size,
            checkpoint=c.checkpoint,
        )

    def _add_read(
        self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, anchors: Tensor
    ) -> Tensor:
        """`anchor_read` of the add-only memory; g and beta are its zeros (fla's slot layout)."""
        c = self.config
        u = self.read_queries(q)
        if self.read_window is not None:
            wide = (x.float() for x in (u, k, v))
            read = linear_add.windowed_read_at_anchors(
                *wide, anchors, self.read_window, c.chunk_size
            )
            return read.to(v.dtype)
        if c.scan == "fla":
            return gdn_fla.read_at_anchors(u, k, v, g, beta, anchors, kernel=gdn_fla.add_outputs)
        if c.scan == "recurrent":
            return linear_add.read_at_anchors_recurrent(u, k, v, anchors)
        return linear_add.read_at_anchors(u, k, v, anchors, c.chunk_size, checkpoint=c.checkpoint)

    def packed_forward(
        self, block: Tensor, context: Tensor, packing: DocPacking, rope: RotaryTables
    ) -> Tensor:
        """Training path for packed rows: each block reads its own document's prefix state.

        The fla scan resets its state at `packing.cu_seqlens`; the other scans regroup the row
        into one padded sequence per document and run the unpacked path on that. The regroup grid
        is (documents x longest document) over the whole batch, so it is a CPU / reference path:
        a 16k row of one long and many short documents costs many times the packed scan.
        Documents with a head read from their prefix state (`prefix_read`).
        """
        if doc_segments.has_head(packing):
            q_attn, attended = self.attend_block(block, packing.anchors, rope)
            read = self.prefix_read(self.memory_queries(block, q_attn), context, packing)
            return self.combine(block, attended, read)
        # A read window takes the regroup path, whose unpacked forward applies it.
        if self.config.scan == "fla" and self.read_window is None:
            k, v, g, beta = self.packed_context_inputs(context, packing.doc_starts)
            q_attn, attended = self.attend_block(block, packing.anchors, rope)
            read = self._packed_fla_read(self.memory_queries(block, q_attn), k, v, g, beta, packing)
            return self.combine(block, attended, read)
        layout = doc_segments.doc_regroup(packing.doc_starts, packing.anchors)
        grouped_rope = RotaryTables(
            *(doc_segments.regroup_blocks(t, layout) for t in (rope.cos, rope.sin))
        )
        out = self(
            doc_segments.regroup_blocks(block, layout),
            doc_segments.regroup_tokens(context, layout),
            doc_segments.local_anchors(layout),
            grouped_rope,
        )
        return doc_segments.ungroup_blocks(out, layout, block.shape[0])

    def packed_memory_only(self, block: Tensor, context: Tensor, packing: DocPacking) -> Tensor:
        """`memory_only` over packed rows: each block reads its own document's older tokens."""
        if doc_segments.has_head(packing):
            q = self.memory_queries(block, None)
            return self.memory_output(block, self.prefix_read(q, context, packing))
        if self.config.scan == "fla" and self.read_window is None:
            k, v, g, beta = self.packed_context_inputs(context, packing.doc_starts)
            q = self.memory_queries(block, None)
            return self.memory_output(block, self._packed_fla_read(q, k, v, g, beta, packing))
        layout = doc_segments.doc_regroup(packing.doc_starts, packing.anchors)
        out = self.memory_only(
            doc_segments.regroup_blocks(block, layout),
            doc_segments.regroup_tokens(context, layout),
            doc_segments.local_anchors(layout),
        )
        return doc_segments.ungroup_blocks(out, layout, block.shape[0])

    def _packed_fla_read(
        self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, packing: DocPacking
    ) -> Tensor:
        """The fla varlen read of packed rows at their (shifted) read anchors."""
        anchors = packing.anchors
        if self.config.read_offset:
            # A shifted anchor stays in its document, so the varlen layout of the anchors holds.
            anchors = self.read_anchors(anchors, packing.doc_starts.gather(1, anchors))
        bounds = packing.cu_seqlens if packing.varlen is None else packing.varlen
        if self.config.slot_free_reads:
            return gdn_fla.slot_free_read(read_query(q), k, v, g, beta, anchors, bounds)
        if self.add_only:
            kernel = gdn_fla.add_varlen_outputs
            u = self.read_queries(q)
            return gdn_fla.read_at_anchors_varlen(u, k, v, g, beta, anchors, bounds, kernel)
        return gdn_fla.read_at_anchors_varlen(read_query(q), k, v, g, beta, anchors, bounds)

    @torch.compiler.disable
    def prefix_read(self, q: Tensor, context: Tensor, packing: DocPacking) -> Tensor:
        """The read (B, M, g, Hq, Dv) of packed rows whose documents may start with a head.

        Each head goes into its document's prefix state under no_grad (`prefix_states`); the
        windows, compacted into one sequence, scan and read from that state with their short
        conv continuing from the head, as drafting's `commit` then `mix` would. Every read equals
        the read of one scan over head + window; no parameter gets gradient from head tokens.
        Eager under torch.compile: the layout syncs with the host.
        """
        self.check_prefix_support()
        layout = doc_segments.prefix_layout(packing)
        prefix = self.prefix_states(context, layout)
        window = doc_segments.compact_tokens(context, layout.window_tokens)
        k, v, g, beta = self.window_inputs(window, layout.window_starts, prefix.conv_tail)
        flat_q = q.reshape(1, -1, *q.shape[2:])
        read = self._seeded_read(flat_q, k, v, g, beta, layout, prefix.state)
        return read.view(*q.shape[:-1], read.shape[-1])

    def check_prefix_support(self) -> None:
        """Refuse memories that have no prefix-state path (ValueError)."""
        c = self.config
        if self.add_only:
            raise ValueError(
                "prefix context (a document head) needs the delta-rule memory, not 'add'"
            )
        if c.memory.successor_heads:
            raise ValueError("prefix context (a document head) does not support successor_heads")
        if self.read_window is not None or c.read_offset:
            raise ValueError(
                "prefix context (a document head) does not support read_window or read_offset: "
                "their reads would need head tokens the window scan never sees"
            )

    @torch.no_grad()
    def prefix_states(self, context: Tensor, layout: PrefixLayout) -> MemoryState:
        """Each document's memory after its head, (S, ...) per `layout` segment, without gradient.

        context is the packed rows (B, T, d). The state is the scan over the head from zero; the
        conv tail is the head's last short_conv - 1 pre-conv k/v, left-padded with zeros, as
        `commit` keeps it. A document without a head (and the padding) gets zeros for both.
        """
        c = self.config
        head = doc_segments.compact_tokens(context, layout.head_tokens)
        kv = self.memory_kv(head) if self.dedicated else None
        post = kv
        if kv is not None and c.memory.short_conv:
            post = segmented_short_conv(kv, self.mem_conv.weight, layout.head_starts)
        k, v, g, beta = self._project_context(head, post)
        head_states = self._head_states(k, v, g, beta, layout)
        state = head_states.new_zeros(layout.num_segments, *head_states.shape[1:])
        state[layout.head_segment] = head_states
        tail = None
        if kv is not None and c.memory.short_conv:
            tail = conv_tails(kv, layout, c.memory.short_conv - 1)
        return MemoryState(state, tail)

    def _head_states(
        self, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, layout: PrefixLayout
    ) -> Tensor:
        """The state (Sh, H, Dk, Dv) after every head segment of compact heads (1, Nh, H, ...)."""
        c = self.config
        if c.scan == "fla":
            return gdn_fla.final_states_varlen(k, v, g, beta, layout.head_bounds)
        # Zero-padded tail tokens (k = v = g = beta = 0) leave the state unchanged.
        grid = doc_segments.doc_regroup(layout.head_starts, layout.head_starts.new_zeros(1, 0))
        grouped = [doc_segments.regroup_tokens(x, grid) for x in (k, v, g, beta)]
        zero = k.new_zeros(grid.num_segments, c.state_heads, c.state_key_dim, c.state_value_dim)
        return scan_commit(c, zero, *grouped)

    def window_inputs(
        self, window: Tensor, starts: Tensor, conv_tail: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """`packed_context_inputs` of windows (1, N, d) whose short conv continues from conv_tail.

        starts (1, N) are each token's window start; conv_tail (S, short_conv - 1, C) holds every
        window's preceding pre-conv k/v (`prefix_states`), unused without a short conv.
        """
        if self.dedicated and self.config.memory.short_conv:
            kv = segmented_short_conv(
                self.memory_kv(window), self.mem_conv.weight, starts, conv_tail
            )
            return self._project_context(window, kv)
        return self._unshifted_inputs(window, None)

    def _seeded_read(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        layout: PrefixLayout,
        state: Tensor,
    ) -> Tensor:
        """Reads (1, B * M, g, Hq, Dv) of compact windows, segment n starting from state[n]."""
        c = self.config
        if c.scan == "fla":
            varlen = gdn_fla.varlen_anchors(layout.window_bounds, layout.anchors, k.shape[1])
            qr = read_query(q)
            if c.slot_free_reads:
                return gdn_fla.slot_free_read(
                    qr, k, v, g, beta, layout.anchors, varlen, initial_state=state
                )
            return gdn_fla.read_at_anchors_varlen(
                qr, k, v, g, beta, layout.anchors, varlen, initial_state=state
            )
        grid = doc_segments.doc_regroup(layout.window_starts, layout.anchors)
        if grid.num_segments != layout.num_segments:
            raise ValueError("every document needs at least one token after its head")
        grouped = (doc_segments.regroup_tokens(x, grid) for x in (k, v, g, beta))
        read = self.anchor_read(
            doc_segments.regroup_blocks(q, grid),
            *grouped,
            doc_segments.local_anchors(grid),
            initial_state=state,
        )
        return doc_segments.ungroup_blocks(read, grid, 1)

    def packed_context_inputs(
        self, context: Tensor, doc_starts: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """`context_inputs` over a packed row; the short conv and successor pairs stay in a doc."""
        c = self.config
        if self.dedicated and c.memory.short_conv:
            kv = segmented_short_conv(self.memory_kv(context), self.mem_conv.weight, doc_starts)
            k, v, g, beta = self._project_context(context, kv)
        else:
            k, v, g, beta = self._unshifted_inputs(context, None)
        k, g, beta = successor_delay(k, g, beta, c.memory.successor_heads, None, doc_starts)
        return k, v, g, beta

    def _window_read(
        self, q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, anchors: Tensor
    ) -> Tensor:
        """The read of a state holding only the last `read_window` tokens, computed in fp32."""
        assert self.read_window is not None
        wide = (x.float() for x in (read_query(q), k, v, g, beta))
        read = read_window_at_anchors(*wide, anchors, self.read_window)
        return read.to(v.dtype)

    def _chunked_read(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        anchors: Tensor,
        initial_state: Tensor | None = None,
    ) -> Tensor:
        c = self.config
        if c.read_mode == "materialize":
            states = gdn_chunked.states_at_anchors(
                k,
                v,
                g,
                beta,
                anchors,
                c.chunk_size,
                checkpoint=c.checkpoint,
                initial_state=initial_state,
            )
            return state_read(q, states)
        return gdn_chunked.read_at_anchors(
            read_query(q),
            k,
            v,
            g,
            beta,
            anchors,
            c.chunk_size,
            checkpoint=c.checkpoint,
            initial_state=initial_state,
        )

    def context_inputs(
        self, context: Tensor, conv_tail: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project context features to GDN keys, values, log-decay g and write strength beta.

        `conv_tail` holds the pre-conv k/v of the tokens just before `context` (drafting); training
        passes None, which left-pads with zeros exactly like an empty drafting tail. Successor
        heads come out delayed (`successor_delay`), with an empty carry before token 0.
        """
        k, v, g, beta = self._unshifted_inputs(context, conv_tail)
        k, g, beta = successor_delay(k, g, beta, self.config.memory.successor_heads, None, None)
        return k, v, g, beta

    def _unshifted_inputs(
        self, context: Tensor, conv_tail: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        kv = self.memory_kv(context) if self.dedicated else None
        return self._context_inputs(context, kv, conv_tail)

    def memory_kv(self, context: Tensor) -> Tensor:
        """Pre-conv k/v of the dedicated memory, (B, T, H * (Dk + Dv))."""
        return torch.cat((self.mem_k_proj(context), self.mem_v_proj(context)), dim=-1)

    def _context_inputs(
        self, context: Tensor, kv: Tensor | None, conv_tail: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if kv is not None and self.config.memory.short_conv:
            kv = self.short_conv(kv, conv_tail)
        return self._project_context(context, kv)

    def _project_context(
        self, context: Tensor, kv: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """k, v, g, beta from the context and the dedicated memory's post-conv k/v (or None)."""
        c = self.config
        heads, dk, dv = c.state_heads, c.state_key_dim, c.state_value_dim
        if kv is not None and self.softmax_map:
            k_pre, v_pre = kv.split((heads * dk, heads * dv), dim=-1)
            k = k_pre.view(*context.shape[:2], heads, dk).softmax(dim=-1)
            v_flat = F.silu(v_pre)
        else:
            if kv is not None:
                # FLA applies SiLU to k and v (after the conv when there is one).
                k_flat, v_flat = F.silu(kv).split((heads * dk, heads * dv), dim=-1)
            else:
                k_flat, v_flat = self.k_proj(context), self.v_proj(context)
            k = F.normalize(k_flat.view(*context.shape[:2], heads, dk), dim=-1)
        v = v_flat.view(*context.shape[:2], heads, dv)
        if self.add_only:
            # No decay or beta: zeros keep the (k, v, g, beta) layout the read paths share.
            zeros = k.new_zeros(*context.shape[:2], heads)
            return k, v, zeros, zeros
        beta = torch.sigmoid(self.b_proj(context))
        return k, v, self.log_decay(context), beta

    def log_decay(self, context: Tensor) -> Tensor:
        """-exp(A_log) * softplus(a + dt_bias): (B, T, H) per head, (B, T, H, Dk) per channel."""
        if not self.channel_gate:
            return -self.A_log.exp() * F.softplus(self.a_proj(context) + self.dt_bias)
        c = self.config
        shape = (c.state_heads, c.state_key_dim)
        a = self.f_up(self.f_down(context)).unflatten(-1, shape)
        return -self.A_log.exp()[:, None] * F.softplus(a + self.dt_bias.view(shape))

    def decay_linears(self) -> tuple[nn.Linear, ...]:
        """The linears that turn a context token into its decay input a (FLOP counting)."""
        if self.add_only:
            return ()
        return (self.f_down, self.f_up) if self.channel_gate else (self.a_proj,)

    def gate_linears(self) -> tuple[nn.Linear, ...]:
        """The decay and beta linears, run once per context token; none for the add-only memory."""
        return () if self.add_only else (*self.decay_linears(), self.b_proj)

    def short_conv(self, x: Tensor, tail: Tensor | None) -> Tensor:
        """Causal depthwise conv over tokens of x (B, T, C), continuing from `tail` when given."""
        width = self.config.memory.short_conv - 1
        if tail is None:
            tail = x.new_zeros(x.shape[0], width, x.shape[-1])
        padded = torch.cat((tail.to(x.dtype), x), dim=1).transpose(1, 2)
        return self.mem_conv(padded).transpose(1, 2)

    def commit(self, memory: MemoryState, verified_context: Tensor) -> MemoryState:
        """Inference path: absorb newly verified tokens' features (B, T, d) into the memory."""
        c = self.config
        if verified_context.shape[1] == 0:
            return memory
        # Computed once: it feeds both the conv and the next conv tail.
        kv = self.memory_kv(verified_context) if self.dedicated else None
        k, v, g, beta = self._context_inputs(verified_context, kv, memory.conv_tail)
        return commit_inputs(c, memory, k, v, g, beta, kv)

    def empty_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> MemoryState:
        c = self.config
        # An add-only state is an unbounded running sum: bf16 re-rounding every commit drifts.
        state_dtype = torch.promote_types(dtype, torch.float32) if self.add_only else dtype
        state = torch.zeros(
            batch,
            c.state_heads,
            c.state_key_dim,
            c.state_value_dim,
            device=device,
            dtype=state_dtype,
        )
        tail = None
        if c.memory.short_conv:
            channels = c.state_heads * (c.state_key_dim + c.state_value_dim)
            tail = torch.zeros(batch, c.memory.short_conv - 1, channels, device=device, dtype=dtype)
        carry = None
        if heads := c.memory.successor_heads:
            # Zero beta writes nothing: the same no-op the training path pads token 0 with.
            carry = SuccessorCarry(
                torch.zeros(batch, heads, c.state_key_dim, device=device, dtype=dtype),
                torch.zeros(batch, heads, device=device, dtype=dtype),
                torch.zeros(batch, heads, device=device, dtype=dtype),
            )
        return MemoryState(state, tail, carry)

    def mix(
        self, block: Tensor, states: Tensor, anchors: Tensor, rope: RotaryTables | None = None
    ) -> Tensor:
        """Block attention plus gated state read. states is (B, M, H, Dk, Dv)."""
        q_attn, attended = self.attend_block(block, anchors, rope)
        read = self.read_states(self.memory_queries(block, q_attn), states)
        return self.combine(block, attended, read)

    def memory_from_states(self, block: Tensor, states: Tensor) -> Tensor:
        """A memory-only mixer's drafting output (B, M, g, d) from states (B, M, H, Dk, Dv)."""
        return self.memory_output(block, self.read_states(self.memory_queries(block, None), states))

    def read_states(self, q: Tensor, states: Tensor) -> Tensor:
        """q^T S with the memory's read queries; states (B, M, H, Dk, Dv), GQA-shared."""
        if not self.softmax_map:
            return state_read(q, states)
        groups = q.shape[-2] // states.shape[2]
        states = states.repeat_interleave(groups, dim=2)
        # The add-only state is an unbounded sum, so read it in fp32 as the training scans do.
        read = torch.einsum("bmghk,bmhkv->bmghv", q.float(), states.float())
        return read.to(q.dtype)

    def read_queries(self, q: Tensor) -> Tensor:
        """`memory_queries` as the state read uses them: phi(q) itself, or `read_query`."""
        return q if self.softmax_map else read_query(q)

    def memory_queries(self, block: Tensor, q_attn: Tensor | None) -> Tensor:
        """Read queries (B, M, g, Hq, Dk): attention's own queries, or the memory's projection.

        With the softmax feature map they are phi(q) = softmax over the key channels.
        """
        c = self.config
        if not self.dedicated:
            if q_attn is None:
                raise ValueError("a shared memory reads with attention's queries; pass q_attn")
            return q_attn
        q = self.mem_q_proj(block)
        if self.softmax_map:
            return q.view(*block.shape[:3], c.state_heads, c.state_key_dim).softmax(dim=-1)
        q = F.silu(q)
        return q.view(*block.shape[:3], c.state_heads, c.state_key_dim)

    def attend_block(
        self, block: Tensor, anchors: Tensor, rope: RotaryTables | None
    ) -> tuple[Tensor, Tensor]:
        """Returns the pre-rotary queries (B, M, g, H, D) and in-block attention output."""
        c = self.config
        batch, num_blocks, gamma, _ = block.shape
        q = self.q_norm(self.q_proj(block).view(batch, num_blocks, gamma, c.num_heads, c.head_dim))
        k = self.k_norm(
            self.k_proj(block).view(batch, num_blocks, gamma, c.num_kv_heads, c.head_dim)
        )
        v = self.v_proj(block).view(batch, num_blocks, gamma, c.num_kv_heads, c.head_dim)
        if rope is None:
            positions = anchors[..., None] + torch.arange(gamma, device=block.device)
            q_rot, k_rot = (rotate(x, positions, c.rope_theta) for x in (q, k))
        else:
            q_rot, k_rot = (apply_rotary(x, rope) for x in (q, k))
        return q, block_attention(q_rot, k_rot, v)

    def combine(self, block: Tensor, attended: Tensor, read: Tensor) -> Tensor:
        """Add the gated memory read to in-block attention; read is (B, M, g, H, Dv)."""
        if not self.dedicated:
            mixed = attended + torch.sigmoid(self.read_gate)[:, None] * read
            return self.o_proj(mixed.flatten(-2))
        return self.o_proj(attended.flatten(-2)) + self.memory_output(block, read)

    def memory_output(self, block: Tensor, read: Tensor) -> Tensor:
        """The dedicated memory's share of the output (B, M, g, d): normed, gated, projected."""
        read = self.mem_out_norm(read)
        if self.config.memory.output_gate:
            read = read * self.output_gate(block).view_as(read)
        read = torch.sigmoid(self.read_gate)[:, None] * read
        return self.mem_o_proj(read.flatten(-2))

    def output_gate(self, block: Tensor) -> Tensor:
        """The dedicated memory's output gate on block tokens, (..., heads * Dv)."""
        if self.config.memory.output_gate_kind == "silu":
            return F.silu(self.mem_g_proj(block))
        return torch.sigmoid(self.mem_g_up(self.mem_g_down(block)))

    def output_gate_linears(self) -> tuple[nn.Linear, ...]:
        """The linears of the output gate, empty without one (FLOP counting)."""
        m = self.config.memory
        if not m.output_gate:
            return ()
        return (
            (self.mem_g_proj,) if m.output_gate_kind == "silu" else (self.mem_g_down, self.mem_g_up)
        )


def memory_read_anchors(anchors: Tensor, doc_starts: Tensor, offset: int) -> Tensor:
    """Prefix lengths the memory reads: only tokens older than the window, max(a - offset, start).

    anchors and doc_starts (each block's document start) are (B, M); offset >= 0 (the config's).
    """
    return torch.maximum(anchors - offset, doc_starts)


def segmented_short_conv(
    x: Tensor, weight: Tensor, doc_starts: Tensor, tails: Tensor | None = None
) -> Tensor:
    """Causal depthwise conv over x (B, T, C) that sees no token before the token's document start.

    weight is the Conv1d's (C, 1, width); it matches `short_conv` with a zero tail per document,
    or with tails[n] (S, width - 1, C) for the n-th document over the flattened rows when given
    (constants: they get no gradient). Accumulates in fp32 in place, a tap at a time, and saves
    only its inputs, so forward and backward each hold about two (B, T, C) fp32 tensors.
    """
    return _SegmentedConv.apply(x, weight, doc_starts, tails)


class _Edges(NamedTuple):
    """The tokens (b, t) whose conv window reaches before their document start, with tail rows."""

    b: Tensor
    t: Tensor
    local: Tensor
    segment: Tensor


def _conv_edges(doc_starts: Tensor, width: int) -> _Edges:
    """Edge tokens of `doc_starts` (B, T); syncs with the host (the prefix path is eager)."""
    pos = torch.arange(doc_starts.shape[1], device=doc_starts.device)
    local = pos - doc_starts
    starts = (doc_starts == pos).flatten().long()
    segment = (starts.cumsum(0) - 1).view_as(doc_starts)
    b, t = torch.nonzero(local < width - 1, as_tuple=True)
    return _Edges(b, t, local[b, t], segment[b, t])


def _tail_rows(tails: Tensor, edges: _Edges, shift: int, width: int) -> Tensor:
    """Each edge token's input `shift` back: its tail row there, or 0 inside its document."""
    rows = tails[edges.segment, (width - 1 - shift + edges.local).clamp(0, width - 2)]
    return torch.where((edges.local < shift)[:, None], rows, 0.0)


class _SegmentedConv(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        x: Tensor,
        weight: Tensor,
        doc_starts: Tensor,
        tails: Tensor | None,
    ) -> Tensor:
        if tails is not None and tails.requires_grad:
            raise ValueError("segmented_short_conv tails are constants: detach them first")
        acc = torch.promote_types(x.dtype, torch.float32)
        wf = weight[:, 0].to(acc)
        width = wf.shape[-1]
        pos = torch.arange(x.shape[1], device=x.device)
        # Same taps and order as the reference sum: last tap, then shifts 1.., then the tails.
        # x.to() is x itself when already fp32, so the first product must be out of place.
        out = x.to(acc) * wf[:, width - 1]
        for shift in range(1, width):
            same_doc = (pos[shift:] - shift >= doc_starts[:, shift:])[..., None]
            term = (x[:, :-shift].to(acc) * same_doc).mul_(wf[:, width - 1 - shift])
            out[:, shift:].add_(term)
        if tails is not None:
            edges = _conv_edges(doc_starts, width)
            tails_acc = tails.to(acc)
            tail_sum = out.new_zeros(edges.b.shape[0], out.shape[-1])
            for shift in range(1, width):
                rows = _tail_rows(tails_acc, edges, shift, width)
                tail_sum = tail_sum + rows * wf[:, width - 1 - shift]
            out[edges.b, edges.t] = out[edges.b, edges.t] + tail_sum
        ctx.save_for_backward(x, weight, doc_starts, tails)
        return out.to(x.dtype)

    @staticmethod
    @once_differentiable
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None, None]:
        x, weight, doc_starts, tails = ctx.saved_tensors  # type: ignore[attr-defined]
        acc = torch.promote_types(x.dtype, torch.float32)
        wf = weight[:, 0].to(acc)
        width = wf.shape[-1]
        pos = torch.arange(x.shape[1], device=x.device)
        g = grad.to(acc)
        grad_w = wf.new_zeros(wf.shape)
        grad_x = None
        if ctx.needs_input_grad[0]:  # type: ignore[attr-defined]
            grad_x = g * wf[:, width - 1]
        if ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
            grad_w[:, width - 1] = (g * x.to(acc)).sum((0, 1))
        for shift in range(1, width):
            same_doc = (pos[shift:] - shift >= doc_starts[:, shift:])[..., None]
            masked = g[:, shift:] * same_doc
            if grad_x is not None:
                grad_x[:, :-shift].add_(masked * wf[:, width - 1 - shift])
            if ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
                grad_w[:, width - 1 - shift] = (masked * x[:, :-shift].to(acc)).sum((0, 1))
        if tails is not None and ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
            edges = _conv_edges(doc_starts, width)
            g_edge = g[edges.b, edges.t]
            tails_acc = tails.to(acc)
            for shift in range(1, width):
                rows = _tail_rows(tails_acc, edges, shift, width)
                grad_w[:, width - 1 - shift] += (g_edge * rows).sum(0)
        grad_weight = grad_w.to(weight.dtype)[:, None] if ctx.needs_input_grad[1] else None  # type: ignore[attr-defined]
        return (None if grad_x is None else grad_x.to(x.dtype)), grad_weight, None, None


def conv_tails(kv: Tensor, layout: PrefixLayout, width: int) -> Tensor:
    """Each document's last `width` pre-conv head rows (S, width, C) of compact heads kv (1, N, C).

    Left-padded with zeros when a head is shorter; zeros for documents without a head.
    """
    begins, ends = layout.head_bounds[:-1], layout.head_bounds[1:]
    index = ends[:, None] - width + torch.arange(width, device=kv.device)
    rows = kv[0, index.clamp(min=0)]
    rows = torch.where((index >= begins[:, None])[..., None], rows, 0.0)
    tails = kv.new_zeros(layout.num_segments, width, kv.shape[-1])
    tails[layout.head_segment] = rows
    return tails


def scan_commit(
    config: GDNMixerConfig, state: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor
) -> Tensor:
    """The state after absorbing tokens (B, T, H, ...) with the config's scan."""
    if config.memory.update == "add":
        return linear_add.final_state(state, k, v)
    if config.scan == "chunked":
        return gdn_chunked.final_state(state, k, v, g, beta, config.chunk_size)
    if config.scan == "fla":
        return gdn_fla.final_state(state, k, v, g, beta)
    for t in range(k.shape[1]):
        state = gdn_step(state, k[:, t], v[:, t], g[:, t], beta[:, t])
    return state


def successor_delay(
    k: Tensor,
    g: Tensor,
    beta: Tensor,
    heads: int,
    carry: SuccessorCarry | None,
    doc_starts: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Delay the first `heads` heads' k, g, beta (B, T, H, ...) by one token.

    Token t then writes (k_{t-1}, v_t): the pair "k_t -> v_{t+1}" sits at t + 1, so a block at
    anchor a (which absorbs tokens < a) sees pairs up to (k_{a-2}, v_{a-1}) and never v_a.
    Token 0 takes `carry` (zeros when None: beta 0 writes nothing). With `doc_starts` (B, T),
    every document's first token takes zeros too, so no pair crosses documents.
    """
    if heads == 0:
        return k, g, beta
    if carry is None:
        first = [x[:, 0, :heads].new_zeros(x[:, 0, :heads].shape) for x in (k, g, beta)]
    else:
        first = [c.to(x.dtype) for c, x in zip(carry, (k, g, beta), strict=True)]
    starts = None
    if doc_starts is not None:
        starts = doc_starts == torch.arange(k.shape[1], device=k.device)
    out = []
    for x, head0 in zip((k, g, beta), first, strict=True):
        delayed = torch.cat((head0[:, None], x[:, :-1, :heads]), dim=1)
        if starts is not None:
            mask = starts.view(*starts.shape, *([1] * (delayed.dim() - 2)))
            delayed = delayed.masked_fill(mask, 0.0)
        out.append(torch.cat((delayed, x[:, :, heads:]), dim=2))
    return out[0], out[1], out[2]


def next_carry(
    carry: SuccessorCarry | None, k: Tensor, g: Tensor, beta: Tensor
) -> SuccessorCarry | None:
    """The successor heads' undelayed k, g, beta of the last of T >= 1 new tokens, held back."""
    if carry is None:
        return None
    heads = carry.k.shape[1]
    return SuccessorCarry(
        k[:, -1, :heads].to(carry.k.dtype),
        g[:, -1, :heads].to(carry.g.dtype),
        beta[:, -1, :heads].to(carry.beta.dtype),
    )


def commit_inputs(
    config: GDNMixerConfig,
    memory: MemoryState,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    kv: Tensor | None,
) -> MemoryState:
    """Absorb T >= 1 new tokens' undelayed inputs; `kv` is their pre-conv k/v (or None)."""
    heads = config.memory.successor_heads
    if (heads > 0) != (memory.successor is not None):
        raise ValueError(
            f"memory has {'no' if memory.successor is None else 'a'} successor carry but the "
            f"config has {heads} successor heads; build it with GDNContextMixer.empty_state"
        )
    dk, dg, db = successor_delay(k, g, beta, heads, memory.successor, None)
    state = scan_commit(config, memory.state, dk, v, dg, db)
    carry = next_carry(memory.successor, k, g, beta)
    return MemoryState(state, next_tail(memory.conv_tail, kv), carry)


def copy_memory_(dst: MemoryState, src: MemoryState) -> None:
    """Copy `src` into `dst`'s buffers in place (captured CUDA graphs keep reading dst's)."""
    if (dst.successor is None) != (src.successor is None):
        raise ValueError("cannot copy memory between states with and without a successor carry")
    dst.state.copy_(src.state)
    if dst.conv_tail is not None and src.conv_tail is not None:
        dst.conv_tail.copy_(src.conv_tail)
    if dst.successor is not None and src.successor is not None:
        for d, s in zip(dst.successor, src.successor, strict=True):
            d.copy_(s)


def zero_memory_(memory: MemoryState) -> None:
    """Forget every committed token, in place."""
    memory.state.zero_()
    if memory.conv_tail is not None:
        memory.conv_tail.zero_()
    if memory.successor is not None:
        for x in memory.successor:
            x.zero_()


def next_tail(tail: Tensor | None, kv: Tensor | None) -> Tensor | None:
    """The last short_conv - 1 pre-conv k/v rows after appending `kv` (B, T, C) to `tail`."""
    if tail is None or kv is None:
        return tail
    # Only the last rows can survive; concatenating a whole prefill chunk would copy it all.
    width = tail.shape[1]
    return torch.cat((tail, kv[:, -width:].to(tail.dtype)), dim=1)[:, -width:]


def block_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Bidirectional in-block softmax attention. q (B, M, g, H, D); k, v (B, M, g, Hkv, D)."""
    batch, num_blocks = q.shape[:2]
    # 4-D (B * M, H, g, D) views: a 5-D input or repeated K/V sends SDPA to its fp32 math path.
    heads_first = (x.transpose(-2, -3).flatten(0, 1) for x in (q, k, v))
    out = F.scaled_dot_product_attention(*heads_first, enable_gqa=q.shape[-2] != k.shape[-2])
    return out.unflatten(0, (batch, num_blocks)).transpose(-2, -3)


def read_query(q: Tensor) -> Tensor:
    """State reads use unit-norm queries scaled by 1/sqrt(Dk), without rotary."""
    return F.normalize(q, dim=-1) * q.shape[-1] ** -0.5


def state_read(q: Tensor, states: Tensor) -> Tensor:
    """q^T S per query head, GQA-shared across the group."""
    groups = q.shape[-2] // states.shape[2]
    states = states.repeat_interleave(groups, dim=2)
    return torch.einsum("bmghk,bmhkv->bmghv", read_query(q), states)


def apply_rotary(x: Tensor, rope: RotaryTables) -> Tensor:
    """Rotary from precomputed tables (Qwen3 rotate_half layout). x (B, M, g, H, D)."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    cos, sin = rope.cos[..., None, :], rope.sin[..., None, :]
    return (x * cos + rotated * sin).to(x.dtype)


def rotate(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    """Rotary embedding (half-split layout, as in Qwen3). x (B, M, g, H, D); positions (B, M, g)."""
    half = x.shape[-1] // 2
    inv_freq = theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = positions[..., None].float() * inv_freq
    cos, sin = angles.cos()[..., None, :], angles.sin()[..., None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)
