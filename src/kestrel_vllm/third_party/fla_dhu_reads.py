# Derived from flash-linear-attention 0.6.0, fla/ops/common/chunk_delta_h.py
# (`chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64`).
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li. MIT license:
# https://github.com/fla-org/flash-linear-attention/blob/main/LICENSE
"""fla's backward state recurrence (dhu) for KDA, plus the gradient of slot-free anchor reads.

Changes from fla: per-channel decay only, no h0 / final-state gradient, key-first state layout,
and no context outputs (fla's q / do term is zero here). Added: while walking chunk c backwards,
dh_start(c) also gains sum_r (q_r * exp2(G_p_r))^T dread_r over the anchor reads of chunk c
(`kestrel_vllm.models.kda_read`; G_p read from gk), so their gradient flows through the scan like an
output's would.
"""

import torch
import triton
import triton.language as tl
from fla.ops.utils.op import exp2


@triton.jit(do_not_specialize=["T"])
def dhu_reads_kernel(
    k,
    w,
    gk,
    dv,
    dh,
    dv2,
    rq,
    rpos,
    rdo,
    read_offsets,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, pid // NV
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int64)

    b_dh1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_dh2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_dh3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_dh4 = tl.zeros([64, BV], dtype=tl.float32)

    k += (bos * H + i_h) * K
    w += (bos * H + i_h) * K
    gk += (bos * H + i_h) * K
    dv += (bos * H + i_h) * V
    dv2 += (bos * H + i_h) * V
    dh += (boh * H + i_h) * K * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        # Stored before this chunk's terms: the gradient of the state at the end of chunk i_t.
        p_dh = dh + i_t_int64 * H * K * V + o_k1[:, None] * V + o_v[None, :]
        tl.store(p_dh, b_dh1.to(dh.dtype.element_ty), mask=m_k1[:, None] & m_v[None, :])
        if K > 64:
            p_dh = dh + i_t_int64 * H * K * V + o_k2[:, None] * V + o_v[None, :]
            tl.store(p_dh, b_dh2.to(dh.dtype.element_ty), mask=m_k2[:, None] & m_v[None, :])
        if K > 128:
            p_dh = dh + i_t_int64 * H * K * V + o_k3[:, None] * V + o_v[None, :]
            tl.store(p_dh, b_dh3.to(dh.dtype.element_ty), mask=m_k3[:, None] & m_v[None, :])
        if K > 192:
            p_dh = dh + i_t_int64 * H * K * V + o_k4[:, None] * V + o_v[None, :]
            tl.store(p_dh, b_dh4.to(dh.dtype.element_ty), mask=m_k4[:, None] & m_v[None, :])

        last_idx = tl.minimum((i_t_int64 + 1) * BT, T) - 1
        p_k = k + o_t[:, None] * (H * K) + o_k1[None, :]
        b_k = tl.load(p_k, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_gk_last1 = tl.load(gk + last_idx * H * K + o_k1, mask=m_k1, other=0.0).to(tl.float32)
        b_dv = tl.dot(b_k, b_dh1.to(b_k.dtype))
        if K > 64:
            p_k = k + o_t[:, None] * (H * K) + o_k2[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_gk_last2 = tl.load(gk + last_idx * H * K + o_k2, mask=m_k2, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh2.to(b_k.dtype), b_dv)
        if K > 128:
            p_k = k + o_t[:, None] * (H * K) + o_k3[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_gk_last3 = tl.load(gk + last_idx * H * K + o_k3, mask=m_k3, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh3.to(b_k.dtype), b_dv)
        if K > 192:
            p_k = k + o_t[:, None] * (H * K) + o_k4[None, :]
            b_k = tl.load(p_k, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_gk_last4 = tl.load(gk + last_idx * H * K + o_k4, mask=m_k4, other=0.0).to(tl.float32)
            b_dv = tl.dot(b_k, b_dh4.to(b_k.dtype), b_dv)

        p_dv = dv + o_t[:, None] * (H * V) + o_v[None, :]
        p_dv2 = dv2 + o_t[:, None] * (H * V) + o_v[None, :]
        b_dv += tl.load(p_dv, mask=m_t[:, None] & m_v[None, :], other=0.0)
        tl.store(p_dv2, b_dv.to(dv2.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        # The anchor reads of this chunk (global chunk boh + i_t).
        r0 = tl.load(read_offsets + boh + i_t_int64)
        r1 = tl.load(read_offsets + boh + i_t_int64 + 1)

        p_w = w + o_k1[:, None] + o_t[None, :] * (H * K)
        b_w = tl.load(p_w, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_dh1 *= exp2(b_gk_last1[:, None])
        b_dh1 -= tl.dot(b_w, b_dv.to(b_w.dtype))
        for rr in range(r0, r1, BR):
            o_r = rr + tl.arange(0, BR)
            m_r = o_r < r1
            b_do = tl.load(
                rdo + (o_r[:, None] * H + i_h) * V + o_v[None, :],
                mask=m_r[:, None] & m_v[None, :],
                other=0.0,
            )
            b_p = tl.where(m_r, tl.load(rpos + o_r, mask=m_r, other=0), bos)
            b_q = tl.load(
                rq + (o_r[None, :] * H + i_h) * K + o_k1[:, None],
                mask=m_k1[:, None] & m_r[None, :],
                other=0.0,
            )
            p_gp = gk + (b_p[None, :] - bos) * (H * K) + o_k1[:, None]
            b_gp = tl.load(p_gp, mask=m_k1[:, None], other=0.0)
            b_q = (b_q.to(tl.float32) * exp2(b_gp)).to(rdo.dtype.element_ty)
            b_dh1 += tl.dot(b_q, b_do.to(b_q.dtype))
        if K > 64:
            p_w = w + o_k2[:, None] + o_t[None, :] * (H * K)
            b_w = tl.load(p_w, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_dh2 *= exp2(b_gk_last2[:, None])
            b_dh2 -= tl.dot(b_w, b_dv.to(b_w.dtype))
            for rr in range(r0, r1, BR):
                o_r = rr + tl.arange(0, BR)
                m_r = o_r < r1
                b_do = tl.load(
                    rdo + (o_r[:, None] * H + i_h) * V + o_v[None, :],
                    mask=m_r[:, None] & m_v[None, :],
                    other=0.0,
                )
                b_p = tl.where(m_r, tl.load(rpos + o_r, mask=m_r, other=0), bos)
                b_q = tl.load(
                    rq + (o_r[None, :] * H + i_h) * K + o_k2[:, None],
                    mask=m_k2[:, None] & m_r[None, :],
                    other=0.0,
                )
                p_gp = gk + (b_p[None, :] - bos) * (H * K) + o_k2[:, None]
                b_gp = tl.load(p_gp, mask=m_k2[:, None], other=0.0)
                b_q = (b_q.to(tl.float32) * exp2(b_gp)).to(rdo.dtype.element_ty)
                b_dh2 += tl.dot(b_q, b_do.to(b_q.dtype))
        if K > 128:
            p_w = w + o_k3[:, None] + o_t[None, :] * (H * K)
            b_w = tl.load(p_w, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_dh3 *= exp2(b_gk_last3[:, None])
            b_dh3 -= tl.dot(b_w, b_dv.to(b_w.dtype))
            for rr in range(r0, r1, BR):
                o_r = rr + tl.arange(0, BR)
                m_r = o_r < r1
                b_do = tl.load(
                    rdo + (o_r[:, None] * H + i_h) * V + o_v[None, :],
                    mask=m_r[:, None] & m_v[None, :],
                    other=0.0,
                )
                b_p = tl.where(m_r, tl.load(rpos + o_r, mask=m_r, other=0), bos)
                b_q = tl.load(
                    rq + (o_r[None, :] * H + i_h) * K + o_k3[:, None],
                    mask=m_k3[:, None] & m_r[None, :],
                    other=0.0,
                )
                p_gp = gk + (b_p[None, :] - bos) * (H * K) + o_k3[:, None]
                b_gp = tl.load(p_gp, mask=m_k3[:, None], other=0.0)
                b_q = (b_q.to(tl.float32) * exp2(b_gp)).to(rdo.dtype.element_ty)
                b_dh3 += tl.dot(b_q, b_do.to(b_q.dtype))
        if K > 192:
            p_w = w + o_k4[:, None] + o_t[None, :] * (H * K)
            b_w = tl.load(p_w, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_dh4 *= exp2(b_gk_last4[:, None])
            b_dh4 -= tl.dot(b_w, b_dv.to(b_w.dtype))
            for rr in range(r0, r1, BR):
                o_r = rr + tl.arange(0, BR)
                m_r = o_r < r1
                b_do = tl.load(
                    rdo + (o_r[:, None] * H + i_h) * V + o_v[None, :],
                    mask=m_r[:, None] & m_v[None, :],
                    other=0.0,
                )
                b_p = tl.where(m_r, tl.load(rpos + o_r, mask=m_r, other=0), bos)
                b_q = tl.load(
                    rq + (o_r[None, :] * H + i_h) * K + o_k4[:, None],
                    mask=m_k4[:, None] & m_r[None, :],
                    other=0.0,
                )
                p_gp = gk + (b_p[None, :] - bos) * (H * K) + o_k4[:, None]
                b_gp = tl.load(p_gp, mask=m_k4[:, None], other=0.0)
                b_q = (b_q.to(tl.float32) * exp2(b_gp)).to(rdo.dtype.element_ty)
                b_dh4 += tl.dot(b_q, b_do.to(b_q.dtype))


def dhu_reads(
    k: torch.Tensor,
    w: torch.Tensor,
    gk: torch.Tensor,
    dv: torch.Tensor,
    rq: torch.Tensor,
    rpos: torch.Tensor,
    rdo: torch.Tensor,
    read_offsets: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    num_chunks: int,
    chunk_size: int = 64,
    block_v: int = 32,
    block_reads: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(dh (1, NT, H, K, V), dv2): fla's dhu for kg / w / gk (1, T, H, K) and dv (1, T, H, V).

    rq (R, H, K) are the reads' queries at flat tokens rpos (R,), rdo (R, H, V) their output
    gradients, sorted by chunk with chunk c's reads at read_offsets[c] .. read_offsets[c + 1].
    """
    _, length, heads, dk = k.shape
    dv_dim = dv.shape[-1]
    if dk > 256:
        raise ValueError(f"key dim {dk} is above fla's 256")
    segments = cu_seqlens.numel() - 1
    dh = k.new_empty(1, num_chunks, heads, dk, dv_dim)
    dv2 = torch.empty_like(dv)
    grid = (triton.cdiv(dv_dim, block_v) * segments * heads,)
    dhu_reads_kernel[grid](
        k,
        w,
        gk,
        dv,
        dh,
        dv2,
        rq,
        rpos,
        rdo,
        read_offsets,
        cu_seqlens,
        chunk_offsets,
        length,
        H=heads,
        K=dk,
        V=dv_dim,
        BT=chunk_size,
        BV=block_v,
        BR=block_reads,
        num_warps=4,
        num_stages=2,
    )
    return dh, dv2
