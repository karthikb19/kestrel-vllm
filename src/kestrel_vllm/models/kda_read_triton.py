"""Slot-free KDA anchor reads on GPU: fla's chunked scan over the context, Triton reads on top.

Forward: fla's chunk-local cumsum, intra-chunk WY solve and state pass over the T context tokens
give the chunk-start states h and writes v_new (`kda_read` has the maths); `_reads_fwd` reads
every anchor query from them. Backward: `_reads_bwd_dq` / `_reads_bwd_dv` / `_reads_bwd_dk` give
the reads' own gradients; the vendored dhu (`third_party.fla_dhu_reads`) walks the state
gradient back with the reads added, and fla's WY / intra backward kernels finish dk, dv, dg,
dbeta. A read at p of sub-chunk b sees earlier sub-chunks through the factored decay
exp2(G_p - G_ref) * exp2(G_ref - G_s), with ref = the first token of b (both factors <= 1), as
tensor-core dots; its own sub-chunk (s in [ref, p]) is summed exactly, pair by pair. Padding rows
of a tile read at a real token of its sub-chunk with q = 0, so no factor overflows. A per-segment
initial state (prefix context) enters fla's state pass only, in forward and in the backward
recompute; it takes no gradient, so the vendored dhu needs no dh0.
Needs CUDA, Triton and fla-core 0.6.0 (imported at module load: import lazily).
"""

import torch
import triton
import triton.language as tl
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused
from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra, chunk_kda_fwd_intra
from fla.ops.kda.wy_fast import recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from torch import Tensor

from kestrel_vllm.models.kda_read import ReadBackend, ReadLayout, decay_grad_at_reads
from kestrel_vllm.third_party.fla_dhu_reads import dhu_reads

# fla's KDA kernels run 64-token chunks; reads tile 16-token sub-chunks of them.
CHUNK = 64
SUB = 16
SUBS = CHUNK // SUB
# Reads per tile, key channels per step.
BLOCK_R = 16
BLOCK_K = 32


@triton.jit
def _reads_fwd(
    qr, G, k, v_new, h, out, pos, tile_start, tile_end, tile_chunk, tile_sub, chunk_bos,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BR: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    r0 = tl.load(tile_start + i_t)
    r1 = tl.load(tile_end + i_t)
    c = tl.load(tile_chunk + i_t)
    b = tl.load(tile_sub + i_t)
    bos = tl.load(chunk_bos + c)
    t_ref = bos + b * BS
    o_r = r0 + tl.arange(0, BR)
    m_r = o_r < r1
    p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), t_ref)
    o_v = tl.arange(0, BV)
    m_v = o_v < V
    acc = tl.zeros([BR, BV], dtype=tl.float32)
    for i_k in range(0, tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_rk = m_r[:, None] & m_k[None, :]
        b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
        b_gp = tl.load(G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
        b_qg = (b_q.to(tl.float32) * tl.exp2(b_gp)).to(h.dtype.element_ty)
        p_h = h + ((c * H + i_h) * K + o_k[:, None]) * V + o_v[None, :]
        acc += tl.dot(b_qg, tl.load(p_h, mask=m_k[:, None] & m_v[None, :], other=0.0))
    for sb in range(0, b):
        t_s = bos + sb * BS + tl.arange(0, BS)
        b_a = tl.zeros([BR, BS], dtype=tl.float32)
        for i_k in range(0, tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
            b_gp = tl.load(
                G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
            )
            b_gr = tl.load(G + (t_ref * H + i_h) * K + o_k, mask=m_k, other=0.0)
            b_k = tl.load(
                k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
            )
            b_gs = tl.load(
                G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
            )
            b_qf = (b_q.to(tl.float32) * tl.exp2(b_gp - b_gr[None, :])).to(k.dtype.element_ty)
            b_kf = (b_k.to(tl.float32) * tl.exp2(b_gr[None, :] - b_gs)).to(k.dtype.element_ty)
            b_a += tl.dot(b_qf, tl.trans(b_kf))
        b_v = tl.load(
            v_new + (t_s[:, None] * H + i_h) * V + o_v[None, :], mask=m_v[None, :], other=0.0
        )
        acc += tl.dot(b_a.to(b_v.dtype), b_v)
    o_s = b * BS + tl.arange(0, BS)
    t_s = bos + o_s
    live = m_r[:, None] & (t_s[None, :] <= p[:, None])
    m_s = t_s <= tl.max(p)
    b_a = tl.zeros([BR, BS], dtype=tl.float32)
    for i_k in range(0, tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_rk = m_r[:, None] & m_k[None, :]
        m_sk = m_s[:, None] & m_k[None, :]
        b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
        b_gp = tl.load(G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
        b_k = tl.load(k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
        b_gs = tl.load(G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
        diff = tl.where(live[:, :, None], b_gp[:, None, :] - b_gs[None, :, :], float("-inf"))
        prod = b_q.to(tl.float32)[:, None, :] * b_k.to(tl.float32)[None, :, :]
        b_a += tl.sum(prod * tl.exp2(diff), axis=2)
    b_v = tl.load(
        v_new + (t_s[:, None] * H + i_h) * V + o_v[None, :],
        mask=m_s[:, None] & m_v[None, :],
        other=0.0,
    )
    acc += tl.dot(b_a.to(b_v.dtype), b_v)
    tl.store(
        out + (o_r[:, None] * H + i_h) * V + o_v[None, :],
        acc.to(out.dtype.element_ty),
        mask=m_r[:, None] & m_v[None, :],
    )


@triton.jit
def _reads_bwd_dq(
    G, k, v_new, h, dout, dq, pos, tile_start, tile_end, tile_chunk, tile_sub, chunk_bos,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BR: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    i_t, i_h, i_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    r0 = tl.load(tile_start + i_t)
    r1 = tl.load(tile_end + i_t)
    c = tl.load(tile_chunk + i_t)
    b = tl.load(tile_sub + i_t)
    bos = tl.load(chunk_bos + c)
    t_ref = bos + b * BS
    o_r = r0 + tl.arange(0, BR)
    m_r = o_r < r1
    p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), t_ref)
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_rk = m_r[:, None] & m_k[None, :]
    o_v = tl.arange(0, BV)
    m_v = o_v < V
    b_do = tl.load(
        dout + (o_r[:, None] * H + i_h) * V + o_v[None, :],
        mask=m_r[:, None] & m_v[None, :],
        other=0.0,
    )
    p_ht = h + ((c * H + i_h) * K + o_k[None, :]) * V + o_v[:, None]
    b_ht = tl.load(p_ht, mask=m_v[:, None] & m_k[None, :], other=0.0)
    b_gp = tl.load(G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
    b_gr = tl.load(G + (t_ref * H + i_h) * K + o_k, mask=m_k, other=0.0)
    b_dq = tl.dot(b_do.to(b_ht.dtype), b_ht) * tl.exp2(b_gp)
    b_off = tl.zeros([BR, BK], dtype=tl.float32)
    for sb in range(0, b):
        t_s = bos + sb * BS + tl.arange(0, BS)
        b_vt = tl.load(
            v_new + (t_s[None, :] * H + i_h) * V + o_v[:, None], mask=m_v[:, None], other=0.0
        )
        b_da = tl.dot(b_do.to(b_vt.dtype), b_vt)
        b_k = tl.load(k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
        b_gs = tl.load(
            G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
        )
        b_kf = (b_k.to(tl.float32) * tl.exp2(b_gr[None, :] - b_gs)).to(k.dtype.element_ty)
        b_off += tl.dot(b_da.to(k.dtype.element_ty), b_kf)
    b_dq += b_off * tl.exp2(b_gp - b_gr[None, :])
    o_s = b * BS + tl.arange(0, BS)
    t_s = bos + o_s
    live = m_r[:, None] & (t_s[None, :] <= p[:, None])
    m_s = t_s <= tl.max(p)
    b_vt = tl.load(
        v_new + (t_s[None, :] * H + i_h) * V + o_v[:, None],
        mask=m_v[:, None] & m_s[None, :],
        other=0.0,
    )
    b_da = tl.where(live, tl.dot(b_do.to(b_vt.dtype), b_vt), 0.0)
    m_sk = m_s[:, None] & m_k[None, :]
    b_k = tl.load(k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
    b_gs = tl.load(G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
    diff = tl.where(live[:, :, None], b_gp[:, None, :] - b_gs[None, :, :], float("-inf"))
    b_dq += tl.sum(b_da[:, :, None] * b_k.to(tl.float32)[None, :, :] * tl.exp2(diff), axis=1)
    tl.store(dq + (o_r[:, None] * H + i_h) * K + o_k[None, :], b_dq, mask=m_rk)


@triton.jit
def _reads_bwd_dv(
    qr, G, k, dout, dv, pos, tile_start, tile_end, tile_sub, group_tiles, chunk_bos, chunk_eos,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NS: tl.constexpr,
    BR: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    i_cs, i_h = tl.program_id(0), tl.program_id(1)
    c, sb = i_cs // NS, i_cs % NS
    bos = tl.load(chunk_bos + c)
    eos = tl.load(chunk_eos + c)
    t_s = bos + sb * BS + tl.arange(0, BS)
    m_s = t_s < eos
    o_v = tl.arange(0, BV)
    m_v = o_v < V
    g0 = tl.load(group_tiles + c * NS + sb)
    g1 = tl.load(group_tiles + c * NS + sb + 1)
    g2 = tl.load(group_tiles + c * NS + NS)
    acc = tl.zeros([BS, BV], dtype=tl.float32)
    for it in range(g0, g1):
        r0 = tl.load(tile_start + it)
        r1 = tl.load(tile_end + it)
        o_r = r0 + tl.arange(0, BR)
        m_r = o_r < r1
        p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), bos)
        live = m_r[:, None] & m_s[None, :] & (t_s[None, :] <= p[:, None])
        b_a = tl.zeros([BR, BS], dtype=tl.float32)
        for i_k in range(0, tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            m_sk = m_s[:, None] & m_k[None, :]
            b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
            b_gp = tl.load(
                G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
            )
            b_k = tl.load(k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
            b_gs = tl.load(G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
            diff = tl.where(live[:, :, None], b_gp[:, None, :] - b_gs[None, :, :], float("-inf"))
            prod = b_q.to(tl.float32)[:, None, :] * b_k.to(tl.float32)[None, :, :]
            b_a += tl.sum(prod * tl.exp2(diff), axis=2)
        b_do = tl.load(
            dout + (o_r[:, None] * H + i_h) * V + o_v[None, :],
            mask=m_r[:, None] & m_v[None, :],
            other=0.0,
        )
        acc += tl.dot(tl.trans(b_a).to(b_do.dtype), b_do)
    for it in range(g1, g2):
        r0 = tl.load(tile_start + it)
        r1 = tl.load(tile_end + it)
        t_ref = bos + tl.load(tile_sub + it) * BS
        o_r = r0 + tl.arange(0, BR)
        m_r = o_r < r1
        p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), t_ref)
        b_a = tl.zeros([BR, BS], dtype=tl.float32)
        for i_k in range(0, tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_rk = m_r[:, None] & m_k[None, :]
            m_sk = m_s[:, None] & m_k[None, :]
            b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
            b_gp = tl.load(
                G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0
            )
            b_gr = tl.load(G + (t_ref * H + i_h) * K + o_k, mask=m_k, other=0.0)
            b_k = tl.load(k + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
            b_gs = tl.load(G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
            b_qf = (b_q.to(tl.float32) * tl.exp2(b_gp - b_gr[None, :])).to(k.dtype.element_ty)
            b_kf = (b_k.to(tl.float32) * tl.exp2(b_gr[None, :] - b_gs)).to(k.dtype.element_ty)
            b_a += tl.dot(b_qf, tl.trans(b_kf))
        b_do = tl.load(
            dout + (o_r[:, None] * H + i_h) * V + o_v[None, :],
            mask=m_r[:, None] & m_v[None, :],
            other=0.0,
        )
        acc += tl.dot(tl.trans(b_a).to(b_do.dtype), b_do)
    tl.store(
        dv + (t_s[:, None] * H + i_h) * V + o_v[None, :], acc, mask=m_s[:, None] & m_v[None, :]
    )


@triton.jit
def _reads_bwd_dk(
    qr, G, v_new, dout, dk, pos, tile_start, tile_end, tile_sub, group_tiles, chunk_bos, chunk_eos,
    H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, NS: tl.constexpr,
    BR: tl.constexpr, BS: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
):  # fmt: skip
    i_cs, i_h, i_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    c, sb = i_cs // NS, i_cs % NS
    bos = tl.load(chunk_bos + c)
    eos = tl.load(chunk_eos + c)
    t_s = bos + sb * BS + tl.arange(0, BS)
    m_s = t_s < eos
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_sk = m_s[:, None] & m_k[None, :]
    o_v = tl.arange(0, BV)
    m_v = o_v < V
    b_gs = tl.load(G + (t_s[:, None] * H + i_h) * K + o_k[None, :], mask=m_sk, other=0.0)
    b_vt = tl.load(
        v_new + (t_s[None, :] * H + i_h) * V + o_v[:, None],
        mask=m_v[:, None] & m_s[None, :],
        other=0.0,
    )
    g0 = tl.load(group_tiles + c * NS + sb)
    g1 = tl.load(group_tiles + c * NS + sb + 1)
    g2 = tl.load(group_tiles + c * NS + NS)
    acc = tl.zeros([BS, BK], dtype=tl.float32)
    for it in range(g0, g1):
        r0 = tl.load(tile_start + it)
        r1 = tl.load(tile_end + it)
        o_r = r0 + tl.arange(0, BR)
        m_r = o_r < r1
        p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), bos)
        live = m_r[:, None] & m_s[None, :] & (t_s[None, :] <= p[:, None])
        b_do = tl.load(
            dout + (o_r[:, None] * H + i_h) * V + o_v[None, :],
            mask=m_r[:, None] & m_v[None, :],
            other=0.0,
        )
        b_da = tl.where(live, tl.dot(b_do.to(b_vt.dtype), b_vt), 0.0)
        m_rk = m_r[:, None] & m_k[None, :]
        b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
        b_gp = tl.load(G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
        diff = tl.where(live[:, :, None], b_gp[:, None, :] - b_gs[None, :, :], float("-inf"))
        acc += tl.sum(b_da[:, :, None] * b_q.to(tl.float32)[:, None, :] * tl.exp2(diff), axis=0)
    for it in range(g1, g2):
        r0 = tl.load(tile_start + it)
        r1 = tl.load(tile_end + it)
        t_ref = bos + tl.load(tile_sub + it) * BS
        o_r = r0 + tl.arange(0, BR)
        m_r = o_r < r1
        p = tl.where(m_r, tl.load(pos + o_r, mask=m_r, other=0), t_ref)
        b_do = tl.load(
            dout + (o_r[:, None] * H + i_h) * V + o_v[None, :],
            mask=m_r[:, None] & m_v[None, :],
            other=0.0,
        )
        b_da = tl.where(m_r[:, None] & m_s[None, :], tl.dot(b_do.to(b_vt.dtype), b_vt), 0.0)
        m_rk = m_r[:, None] & m_k[None, :]
        b_q = tl.load(qr + (o_r[:, None] * H + i_h) * K + o_k[None, :], mask=m_rk, other=0.0)
        b_gp = tl.load(G + (p[:, None] * H + i_h) * K + o_k[None, :], mask=m_k[None, :], other=0.0)
        b_gr = tl.load(G + (t_ref * H + i_h) * K + o_k, mask=m_k, other=0.0)
        b_qf = (b_q.to(tl.float32) * tl.exp2(b_gp - b_gr[None, :])).to(qr.dtype.element_ty)
        part = tl.dot(tl.trans(b_da).to(qr.dtype.element_ty), b_qf)
        acc += part * tl.exp2(b_gr[None, :] - b_gs)
    tl.store(dk + (t_s[:, None] * H + i_h) * K + o_k[None, :], acc, mask=m_sk)


class SlotFreeReads(torch.autograd.Function):
    """Sorted reads (R', H, Dv) of a KDA memory over flat tokens, without query slots."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        qr: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        layout: ReadLayout,
        bounds: Tensor,
        initial_state: Tensor | None,
    ) -> Tensor:
        _value_block(v.shape[-1])
        h0 = None if initial_state is None else initial_state.float().contiguous()
        k4, v4, g4, b3 = (x.unsqueeze(0).contiguous() for x in (k, v, g, beta))
        qr = qr.contiguous()
        chunk_indices = prepare_chunk_indices(bounds, CHUNK)
        G = chunk_local_cumsum(
            g4, chunk_size=CHUNK, scale=RCP_LN2, cu_seqlens=bounds, chunk_indices=chunk_indices
        )
        # No context outputs are read, so fla's q-side (Aqk) work gets k as a stand-in.
        w, u, _, kg, _, Akk = chunk_kda_fwd_intra(
            q=k4, k=k4, v=v4, gk=G, beta=b3, scale=1.0, cu_seqlens=bounds,
            chunk_size=CHUNK, chunk_indices=chunk_indices,
        )  # fmt: skip
        h, v_new = _states(kg, w, u, G, bounds, chunk_indices, layout, h0)
        out = qr.new_empty(qr.shape[0], qr.shape[1], v.shape[-1])
        _launch_fwd(qr, G[0], k4[0], v_new[0], h[0], out, layout)
        ctx.save_for_backward(qr, k4, v4, b3, G, Akk, bounds, chunk_indices)
        ctx.layout = layout  # type: ignore[attr-defined]
        ctx.h0 = h0  # type: ignore[attr-defined]
        ctx.g_dtype = g.dtype  # type: ignore[attr-defined]
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, dout: Tensor
    ) -> tuple[Tensor | None, ...]:
        qr, k4, v4, b3, G, Akk, bounds, chunk_indices = ctx.saved_tensors  # type: ignore[attr-defined]
        layout: ReadLayout = ctx.layout  # type: ignore[attr-defined]
        dout = dout.contiguous().to(qr.dtype)
        w, u, _, kg = recompute_w_u_fwd(
            k=k4, v=v4, beta=b3, A=Akk, gk=G, cu_seqlens=bounds, chunk_indices=chunk_indices
        )
        h0: Tensor | None = ctx.h0  # type: ignore[attr-defined]
        h, v_new = _states(kg, w, u, G, bounds, chunk_indices, layout, h0)
        k, gt = k4[0], G[0]
        dqr, dv_reads, dk_reads = _launch_bwd(qr, gt, k, v_new[0], h[0], dout, layout)
        dh, dv_new = dhu_reads(
            kg, w, G, dv_reads.to(v4.dtype).unsqueeze(0), qr, layout.pos, dout,
            layout.read_offsets, bounds, layout.seq_chunks, h.shape[1], CHUNK,
        )  # fmt: skip
        dq0, dk, dv, db, dg, dAkk = chunk_kda_bwd_wy_dqkg_fused(
            q=k4, k=k4, v=v4, v_new=v_new, g=G, beta=b3, A=Akk, h=h, do=torch.zeros_like(v4),
            dh=dh, dv=dv_new, scale=1.0, cu_seqlens=bounds, chunk_size=CHUNK,
            chunk_indices=chunk_indices, chunk_offsets=layout.seq_chunks,
        )  # fmt: skip
        _, dk, db, dg = chunk_kda_bwd_intra(
            q=k4, k=k4, g=G, beta=b3, dAqk=torch.zeros_like(Akk, dtype=torch.float32),
            dAkk=dAkk, dq=dq0, dk=dk, db=db, dg=dg, cu_seqlens=bounds,
            chunk_indices=chunk_indices, chunk_size=CHUNK,
        )  # fmt: skip
        dk = dk[0] + dk_reads
        # The reads' decay gradient, natural-log units like fla's pre-cumsum dg.
        dg_reads = -k.float() * dk_reads
        dg_reads += decay_grad_at_reads(qr, dqr, layout.pos, layout.slots, k.shape[0])
        dg = chunk_local_cumsum(
            dg + dg_reads.unsqueeze(0), chunk_size=CHUNK, reverse=True, cu_seqlens=bounds,
            chunk_indices=chunk_indices,
        )  # fmt: skip
        return (
            dqr.to(qr.dtype),
            dk.to(k4.dtype),
            dv[0].to(v4.dtype),
            dg[0].to(ctx.g_dtype),  # type: ignore[attr-defined]
            db[0].to(b3.dtype),
            None,
            None,
            None,
        )


def _states(
    kg: Tensor, w: Tensor, u: Tensor, G: Tensor, bounds: Tensor, chunk_indices: Tensor,
    layout: ReadLayout, initial_state: Tensor | None = None,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=kg, w=w, u=u, gk=G, initial_state=initial_state, output_final_state=False,
        chunk_size=CHUNK, cu_seqlens=bounds, chunk_indices=chunk_indices,
        chunk_offsets=layout.seq_chunks,
    )  # fmt: skip
    return h, v_new


def _value_block(dv: int) -> int:
    if dv > 256:
        raise ValueError(f"value dim {dv} is above the read kernels' 256")
    return max(16, triton.next_power_of_2(dv))


def _launch_fwd(
    qr: Tensor, G: Tensor, k: Tensor, v_new: Tensor, h: Tensor, out: Tensor, layout: ReadLayout
) -> None:
    heads, dk, dv = k.shape[1], k.shape[2], v_new.shape[2]
    tiles = layout.tile_start.numel()
    if tiles == 0:
        return
    _reads_fwd[(tiles, heads)](
        qr, G, k, v_new, h, out, layout.pos, layout.tile_start, layout.tile_end,
        layout.tile_chunk, layout.tile_sub, layout.chunk_bos,
        H=heads, K=dk, V=dv, BR=BLOCK_R, BS=SUB, BK=BLOCK_K, BV=_value_block(dv), num_warps=4,
    )  # fmt: skip


def _launch_bwd(
    qr: Tensor, G: Tensor, k: Tensor, v_new: Tensor, h: Tensor, dout: Tensor, layout: ReadLayout
) -> tuple[Tensor, Tensor, Tensor]:
    heads, dk, dv = k.shape[1], k.shape[2], v_new.shape[2]
    tiles = layout.tile_start.numel()
    if tiles == 0:
        zeros = (torch.zeros(x.shape, dtype=torch.float32, device=x.device) for x in (qr, v_new, k))
        return tuple(zeros)  # type: ignore[return-value]
    # Every read is in a tile and every token in a chunk, so the kernels write all of these.
    dqr = torch.empty(qr.shape, dtype=torch.float32, device=qr.device)
    dv_reads = torch.empty(v_new.shape, dtype=torch.float32, device=qr.device)
    dk_reads = torch.empty(k.shape, dtype=torch.float32, device=qr.device)
    bv = _value_block(dv)
    nk = triton.cdiv(dk, BLOCK_K)
    _reads_bwd_dq[(tiles, heads, nk)](
        G, k, v_new, h, dout, dqr, layout.pos, layout.tile_start, layout.tile_end,
        layout.tile_chunk, layout.tile_sub, layout.chunk_bos,
        H=heads, K=dk, V=dv, BR=BLOCK_R, BS=SUB, BK=BLOCK_K, BV=bv, num_warps=4,
    )  # fmt: skip
    sub_chunks = layout.chunk_bos.numel() * SUBS
    _reads_bwd_dv[(sub_chunks, heads)](
        qr, G, k, dout, dv_reads, layout.pos, layout.tile_start, layout.tile_end, layout.tile_sub,
        layout.group_tiles, layout.chunk_bos, layout.chunk_eos,
        H=heads, K=dk, V=dv, NS=SUBS, BR=BLOCK_R, BS=SUB, BK=BLOCK_K, BV=bv, num_warps=4,
    )  # fmt: skip
    _reads_bwd_dk[(sub_chunks, heads, nk)](
        qr, G, v_new, dout, dk_reads, layout.pos, layout.tile_start, layout.tile_end,
        layout.tile_sub, layout.group_tiles, layout.chunk_bos, layout.chunk_eos,
        H=heads, K=dk, V=dv, NS=SUBS, BR=BLOCK_R, BS=SUB, BK=BLOCK_K, BV=bv, num_warps=4,
    )  # fmt: skip
    return dqr, dv_reads, dk_reads


def reads_forward(
    qr: Tensor, G: Tensor, k: Tensor, v_new: Tensor, h: Tensor, layout: ReadLayout
) -> Tensor:
    """The forward read kernel alone (G in log2 units), for kernel-level GPU tests."""
    out = qr.new_empty(qr.shape[0], qr.shape[1], v_new.shape[-1])
    _launch_fwd(qr.contiguous(), G, k, v_new, h, out, layout)
    return out


def reads_backward(
    qr: Tensor, G: Tensor, k: Tensor, v_new: Tensor, h: Tensor, dout: Tensor, layout: ReadLayout
) -> tuple[Tensor, Tensor, Tensor]:
    """The reads' own (dq, dv_new, dk) kernels alone, for kernel-level GPU tests."""
    return _launch_bwd(qr.contiguous(), G, k, v_new, h, dout.contiguous(), layout)


def backend() -> ReadBackend:
    """The GPU `ReadBackend` for `kda_read.read_at_anchors_varlen` (chunk size 64)."""

    def run(
        qr: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        layout: ReadLayout,
        initial_state: Tensor | None = None,
    ) -> Tensor:
        if (layout.chunk_size, layout.sub_chunk) != (CHUNK, SUB):
            raise ValueError(
                f"the GPU reads need a layout of chunk {CHUNK} / sub-chunk {SUB}, got "
                f"{layout.chunk_size} / {layout.sub_chunk}"
            )
        first = layout.chunk_bos[layout.seq_chunks[:-1]]
        bounds = torch.cat((first, layout.chunk_eos[-1:]))
        out = SlotFreeReads.apply(qr, k, v, g, beta, layout, bounds, initial_state)
        return out  # type: ignore[no-any-return]

    return run
