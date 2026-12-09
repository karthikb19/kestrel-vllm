"""Commit-only chunked KDA Triton kernels (vLLM image, CUDA only).

Replaces two wasteful pieces of vLLM's vendored fla `chunk_kda_fwd`:
- `chunk_kda_akk_fwd`: computes only strictly lower-triangular `Akk` (needed by `solve_tril`),
  skipping the unused `Aqk` matrix and launching only the 6 lower-triangular sub-block pairs
  (instead of 16 pairs with 10 early returns).
- `chunk_fwd_final_state`: runs the chunked delta-rule recurrence keeping the state in registers
  and storing only the final state, skipping the 512 MB/layer intermediate `h` tensor.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit(do_not_specialize=["T"])
def _akk_inter_kernel(
    k,
    g,
    beta,
    A,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    pair = tl.program_id(1)
    i_bh = tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    # Map pair 0..5 -> strictly lower (i_i, i_j) for NC = 4: (1,0),(2,0),(2,1),(3,0),(3,1),(3,2).
    i_i = tl.where(pair == 0, 1, tl.where(pair < 3, 2, 3))
    i_j = tl.where(pair == 0, 0, tl.where(pair < 3, pair - 1, pair - 3))
    if i_t * BT + i_i * BC >= T:
        return
    bos = i_b.to(tl.int64) * T
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    A += (bos * H + i_h) * BT

    o_i = i_t * BT + i_i * BC + tl.arange(0, BC)
    o_j = i_t * BT + i_j * BC + tl.arange(0, BC)
    m_i = o_i < T
    m_j = o_j < T
    b_b = tl.load(beta + (bos + o_i) * H + i_h, mask=m_i, other=0.0)

    b_A = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_ki = m_i[:, None] & m_k[None, :]
        m_kj = m_k[:, None] & m_j[None, :]
        b_gn = tl.load(g + (i_t * BT + i_i * BC) * H * K + o_k, mask=m_k, other=0.0)
        b_g = tl.load(g + o_i[:, None] * (H * K) + o_k[None, :], mask=m_ki, other=0.0)
        b_k = tl.load(k + o_i[:, None] * (H * K) + o_k[None, :], mask=m_ki, other=0.0) * tl.exp2(
            b_g - b_gn[None, :]
        )
        b_gk = tl.load(g + o_k[:, None] + o_j[None, :] * (H * K), mask=m_kj, other=0.0)
        b_kt = tl.load(k + o_k[:, None] + o_j[None, :] * (H * K), mask=m_kj, other=0.0)
        b_ktg = b_kt * tl.exp2(b_gn[:, None] - b_gk)
        b_A += tl.dot(b_k, b_ktg)

    b_A *= b_b[:, None]
    o_jA = i_j * BC + tl.arange(0, BC)
    m_A = m_i[:, None] & (o_jA[None, :] < BT)
    tl.store(A + o_i[:, None] * (H * BT) + o_jA[None, :], b_A.to(A.dtype.element_ty), mask=m_A)


@triton.jit(do_not_specialize=["T"])
def _akk_intra_kernel(
    k,
    g,
    beta,
    A,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_i = tl.program_id(1)
    i_bh = tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if i_t * BT + i_i * BC >= T:
        return
    bos = i_b.to(tl.int64) * T
    o_i = tl.arange(0, BC)
    o_k = tl.arange(0, BK)
    m_k = o_k < K
    o_c = i_t * BT + i_i * BC + o_i
    m_A = o_c < T
    o_A = (bos + o_c) * H * BT + i_h * BT + i_i * BC

    m_qk = m_A[:, None] & m_k[None, :]
    base = (bos * H + i_h) * K
    b_k = tl.load(k + base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_g = tl.load(g + base + o_c[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_b = tl.load(beta + (bos + o_c) * H + i_h, mask=m_A, other=0.0)
    b_k = b_k * b_b[:, None]

    p_kt = k + base + (i_t * BT + i_i * BC) * H * K + o_k
    p_gk = g + base + (i_t * BT + i_i * BC) * H * K + o_k
    for j in range(0, tl.minimum(BC, T - i_t * BT - i_i * BC)):
        b_kt = tl.load(p_kt, mask=m_k, other=0.0).to(tl.float32)
        b_gk = tl.load(p_gk, mask=m_k, other=0.0).to(tl.float32)
        b_ktg = b_kt[None, :] * tl.exp2(b_g - b_gk[None, :])
        b_A = tl.where(o_i > j, tl.sum(b_k * b_ktg, axis=1), 0.0)
        tl.store(A + o_A + j, b_A.to(A.dtype.element_ty), mask=m_A)
        p_kt += H * K
        p_gk += H * K


@triton.jit(do_not_specialize=["T"])
def _final_state_kernel(
    k,
    v,
    w,
    gk,
    h0,
    ht,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = i_n.to(tl.int64) * T
    NT = tl.cdiv(T, BT)

    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * H + i_h).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    h0 += i_nh.to(tl.int64) * V * K
    ht += i_nh.to(tl.int64) * V * K
    stride_v = H * V
    stride_k = H * K

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    o_k3 = 128 + o_k1
    o_k4 = 192 + o_k1
    m_k1, m_k2, m_k3, m_k4 = o_k1 < K, o_k2 < K, o_k3 < K, o_k4 < K

    b_h1 = tl.load(
        h0 + o_v[:, None] * K + o_k1[None, :], mask=m_v[:, None] & m_k1[None, :], other=0.0
    ).to(tl.float32)
    if K > 64:
        b_h2 = tl.load(
            h0 + o_v[:, None] * K + o_k2[None, :], mask=m_v[:, None] & m_k2[None, :], other=0.0
        ).to(tl.float32)
    if K > 128:
        b_h3 = tl.load(
            h0 + o_v[:, None] * K + o_k3[None, :], mask=m_v[:, None] & m_k3[None, :], other=0.0
        ).to(tl.float32)
    if K > 192:
        b_h4 = tl.load(
            h0 + o_v[:, None] * K + o_k4[None, :], mask=m_v[:, None] & m_k4[None, :], other=0.0
        ).to(tl.float32)

    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T

        b_w = tl.load(
            w + o_t[:, None] * stride_k + o_k1[None, :],
            mask=m_t[:, None] & m_k1[None, :],
            other=0.0,
        )
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            b_w = tl.load(
                w + o_t[:, None] * stride_k + o_k2[None, :],
                mask=m_t[:, None] & m_k2[None, :],
                other=0.0,
            )
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            b_w = tl.load(
                w + o_t[:, None] * stride_k + o_k3[None, :],
                mask=m_t[:, None] & m_k3[None, :],
                other=0.0,
            )
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            b_w = tl.load(
                w + o_t[:, None] * stride_k + o_k4[None, :],
                mask=m_t[:, None] & m_k4[None, :],
                other=0.0,
            )
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))

        b_v = (
            tl.load(
                v + o_t[:, None] * stride_v + o_v[None, :],
                mask=m_t[:, None] & m_v[None, :],
                other=0.0,
            )
            - b_v
        )

        last_idx = tl.minimum((i_t.to(tl.int64) + 1) * BT, T) - 1
        g_base = gk + (bos + last_idx) * H * K + i_h * K
        b_h1 *= tl.exp2(tl.load(g_base + o_k1, mask=m_k1, other=0.0))[None, :]
        if K > 64:
            b_h2 *= tl.exp2(tl.load(g_base + o_k2, mask=m_k2, other=0.0))[None, :]
        if K > 128:
            b_h3 *= tl.exp2(tl.load(g_base + o_k3, mask=m_k3, other=0.0))[None, :]
        if K > 192:
            b_h4 *= tl.exp2(tl.load(g_base + o_k4, mask=m_k4, other=0.0))[None, :]

        b_v = b_v.to(k.dtype.element_ty)
        b_k = tl.load(
            k + o_k1[:, None] + o_t[None, :] * stride_k,
            mask=m_k1[:, None] & m_t[None, :],
            other=0.0,
        )
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            b_k = tl.load(
                k + o_k2[:, None] + o_t[None, :] * stride_k,
                mask=m_k2[:, None] & m_t[None, :],
                other=0.0,
            )
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            b_k = tl.load(
                k + o_k3[:, None] + o_t[None, :] * stride_k,
                mask=m_k3[:, None] & m_t[None, :],
                other=0.0,
            )
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            b_k = tl.load(
                k + o_k4[:, None] + o_t[None, :] * stride_k,
                mask=m_k4[:, None] & m_t[None, :],
                other=0.0,
            )
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    tl.store(
        ht + o_v[:, None] * K + o_k1[None, :],
        b_h1.to(ht.dtype.element_ty),
        mask=m_v[:, None] & m_k1[None, :],
    )
    if K > 64:
        tl.store(
            ht + o_v[:, None] * K + o_k2[None, :],
            b_h2.to(ht.dtype.element_ty),
            mask=m_v[:, None] & m_k2[None, :],
        )
    if K > 128:
        tl.store(
            ht + o_v[:, None] * K + o_k3[None, :],
            b_h3.to(ht.dtype.element_ty),
            mask=m_v[:, None] & m_k3[None, :],
        )
    if K > 192:
        tl.store(
            ht + o_v[:, None] * K + o_k4[None, :],
            b_h4.to(ht.dtype.element_ty),
            mask=m_v[:, None] & m_k4[None, :],
        )


def chunk_kda_akk_fwd(
    k: Tensor,
    gk: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Commit-only strictly lower-triangular Akk (B, T, H, BT); requires chunk_size == 64."""
    B, T, H, K = k.shape
    if chunk_size != 64 or K > 256:
        raise ValueError(
            f"chunk_kda_akk_fwd expects chunk_size=64 and K<=256, got {chunk_size}, {K}"
        )
    BT, BC = 64, 16
    A = torch.zeros(B, T, H, BT, device=k.device, dtype=output_dtype)
    if B == 0 or T == 0:
        return A
    k, gk, beta = k.contiguous(), gk.contiguous(), beta.contiguous()
    NT = triton.cdiv(T, BT)
    BK = max(triton.next_power_of_2(K), 16)
    _akk_inter_kernel[(NT, 6, B * H)](
        k, gk, beta, A, T, H=H, K=K, BT=BT, BC=BC, BK=64, num_warps=4, num_stages=3
    )
    _akk_intra_kernel[(NT, 4, B * H)](k, gk, beta, A, T, H=H, K=K, BT=BT, BC=BC, BK=BK, num_warps=4)
    return A


def chunk_fwd_final_state(
    k: Tensor, w: Tensor, u: Tensor, gk: Tensor, initial: Tensor, chunk_size: int = 64
) -> Tensor:
    """Commit-only chunked delta-rule final state (B, H, V, K) fp32; skips intermediate h."""
    B, T, H, K = k.shape
    V = u.shape[-1]
    if K > 256:
        raise ValueError(f"chunk_fwd_final_state expects K<=256, got {K}")
    if chunk_size < 16 or (chunk_size & (chunk_size - 1)) != 0:
        raise ValueError(
            f"chunk_fwd_final_state expects power-of-two chunk_size>=16, got {chunk_size}"
        )
    if B == 0 or T == 0:
        return initial.float().clone()
    k, w, u, gk, initial = (x.contiguous() for x in (k, w, u, gk, initial))
    is_fp32 = k.dtype == torch.float32
    BV = 32 if (is_fp32 or V < 64) else 64
    stages = 1 if is_fp32 else 3
    final = k.new_empty(B, H, V, K, dtype=torch.float32)
    _final_state_kernel[(triton.cdiv(V, BV), B * H)](
        k,
        u,
        w,
        gk,
        initial,
        final,
        T,
        H=H,
        K=K,
        V=V,
        BT=chunk_size,
        BV=BV,
        num_warps=4,
        num_stages=stages,
    )
    return final
