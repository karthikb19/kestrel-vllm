"""Our Triton kernels for the served KDA state (CUDA only; needs triton).

- `state_read`: each request's read queries against its state, loaded straight from the store
  by slot. Replaces a gather of every request's state (a full copy) plus an einsum.
- `commit`: the gated delta rule (KDA's per-channel decay, or GDN's per-head) absorbing each
  request's first `steps[r]` rows into its slot, in place. Commit only: no query, no output, one
  state load and one store per tile, and rejected rows are skipped rather than masked.

Both grid over (value tiles, requests x heads) and keep a [BV, K] state tile in registers; the
tile width and warp count are tuned for our 256-wide keys (`kda_profile.sweep_commit`). Request
counts and row counts are not specialized on, so serving never recompiles them.
See knowledge/decisions/2026-11-22-vllm-throughput-bench.md.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

# Commit tile: value rows per program and warps (H100 hill climb 2026-12-02, E5).
COMMIT_BLOCK_V = 8
COMMIT_WARPS = 1
READ_BLOCK_V = 64
READ_WARPS = 4
# Channels per program and warps for the conv-tail update (3 rows of 16,384 channels a request).
TAIL_BLOCK_C = 1024
TAIL_WARPS = 4
# Low-rank up-projection tiles: rows, output columns, reduction step (K = 256 in four steps).
UP_BLOCK_N = 128
UP_BLOCK_K = 64
UP_WARPS = 4
# Time tile for the fused conv + silu + norm (+ tail) kernel: <= 64 rows updates tail in place.
CONV_BLOCK_T = 64
CONV_WARPS = 4
# Warps for the fused Q/K norm + RoPE + GQA block-attention kernel.
BLOCK_ATTN_WARPS = 4
# tl.dot needs at least 16 rows.
MIN_DOT_ROWS = 16


@triton.jit(do_not_specialize=["rows"])
def _state_read_kernel(
    q,
    states,
    slots,
    out,
    rows,
    stride_qn,
    stride_qr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BR: tl.constexpr,
    BV: tl.constexpr,
    PRECISION: tl.constexpr,
    FUSE_SILU_NORM: tl.constexpr,
    SCALE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    n, h = i_nh // H, i_nh % H
    slot = tl.load(slots + n).to(tl.int64)
    o_r = tl.arange(0, BR)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_r = o_r < rows
    mask_v = o_v < V
    p_q = (
        q
        + n.to(tl.int64) * stride_qn
        + o_r.to(tl.int64)[:, None] * stride_qr
        + h * K
        + o_k[None, :]
    )
    if FUSE_SILU_NORM:
        b_qf = tl.load(p_q, mask=mask_r[:, None], other=0.0).to(tl.float32)
        b_qf = b_qf * tl.sigmoid(b_qf)
        inv = tl.rsqrt(tl.maximum(tl.sum(b_qf * b_qf, axis=1), 1e-24))[:, None]
        b_q = (b_qf * inv * SCALE).to(states.dtype.element_ty)
    else:
        b_q = tl.load(p_q, mask=mask_r[:, None], other=0.0)
    p_s = states + ((slot * H + h) * V + o_v[:, None]) * K + o_k[None, :]
    b_s = tl.load(p_s, mask=mask_v[:, None], other=0.0, eviction_policy="evict_first")
    b_o = tl.dot(b_q, tl.trans(b_s), input_precision=PRECISION)
    q_rows = (n.to(tl.int64) * rows + o_r) * H + h
    p_o = out + q_rows[:, None] * V + o_v[None, :]
    tl.store(p_o, b_o.to(out.dtype.element_ty), mask=mask_r[:, None] & mask_v[None, :])


@triton.jit(do_not_specialize=["rows"])
def _commit_kernel(
    states,
    slots,
    steps,
    k,
    v,
    g,
    beta,
    rows,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    CHANNEL_GATE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    n, h = i_nh // H, i_nh % H
    slot = tl.load(slots + n).to(tl.int64)
    if slot <= 0:
        return
    count = tl.minimum(tl.load(steps + n).to(tl.int32), rows)
    if count <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    p_s = states + ((slot * H + h) * V + o_v[:, None]) * K + o_k[None, :]
    b_h = tl.load(p_s, mask=mask_v[:, None], other=0.0).to(tl.float32)
    first = n.to(tl.int64) * rows
    for t in range(0, count):
        row = (first + t) * H + h
        b_k = tl.load(k + row * K + o_k).to(tl.float32)
        if CHANNEL_GATE:
            b_h *= tl.exp(tl.load(g + row * K + o_k).to(tl.float32))[None, :]
        else:
            b_h *= tl.exp(tl.load(g + row).to(tl.float32))
        b_v = tl.load(v + row * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
        b_v = (b_v - tl.sum(b_h * b_k[None, :], axis=1)) * tl.load(beta + row).to(tl.float32)
        b_h += b_v[:, None] * b_k[None, :]
    tl.store(p_s, b_h.to(p_s.dtype.element_ty), mask=mask_v[:, None])


@triton.jit(do_not_specialize=["rows"])
def _tail_kernel(
    tail,
    slots,
    kv,
    valid,
    rows,
    stride_kv_n,
    stride_kv_t,
    C: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
    BC: tl.constexpr,
):
    i_c, n = tl.program_id(0), tl.program_id(1)
    slot = tl.load(slots + n).to(tl.int64)
    if slot <= 0:
        return
    count = tl.minimum(tl.maximum(tl.load(valid + n).to(tl.int32), 0), rows)
    if count <= 0:
        return
    o_r = tl.arange(0, WP)
    o_c = i_c * BC + tl.arange(0, BC)
    mask = (o_r < W)[:, None] & (o_c < C)[None, :]
    # Row j of the new tail is row count + j of [old tail, new rows]: all loads precede the store.
    idx = count + o_r
    p_tail = tail + slot * W * C
    from_old = (idx < W)[:, None]
    old = tl.load(p_tail + idx[:, None] * C + o_c[None, :], mask=mask & from_old, other=0.0)
    p_kv = kv + n.to(tl.int64) * stride_kv_n + (idx - W).to(tl.int64)[:, None] * stride_kv_t
    new = tl.load(p_kv + o_c[None, :], mask=mask & ~from_old, other=0.0)
    out = tl.where(from_old, old, new.to(old.dtype))
    tl.store(p_tail + o_r[:, None] * C + o_c[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _up_kernel(
    x,
    w,
    bias,
    a_rcp_ln2,
    out,
    rows,
    stride_x,
    N: tl.constexpr,
    K: tl.constexpr,
    HEAD_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FUSE_DECAY: tl.constexpr,
    PRECISION: tl.constexpr,
):
    i_n, i_m = tl.program_id(0), tl.program_id(1)
    o_m = i_m * BM + tl.arange(0, BM)
    o_n = i_n * BN + tl.arange(0, BN)
    mask_m = o_m < rows
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        o_k = k0 + tl.arange(0, BK)
        b_x = tl.load(x + o_m.to(tl.int64)[:, None] * stride_x + o_k[None, :], mask=mask_m[:, None])
        b_w = tl.load(w + o_n[:, None] * K + o_k[None, :])
        acc += tl.dot(b_x, tl.trans(b_w), input_precision=PRECISION)
    if HAS_BIAS:
        acc += tl.load(bias + o_n).to(tl.float32)[None, :]
    if FUSE_DECAY:
        sp = tl.where(acc > 20.0, acc, tl.log(1.0 + tl.exp(acc)))
        a_val = tl.load(a_rcp_ln2 + (o_n // HEAD_K)).to(tl.float32)[None, :]
        acc = a_val * sp
    p_o = out + o_m.to(tl.int64)[:, None] * N + o_n[None, :]
    tl.store(p_o, acc.to(out.dtype.element_ty), mask=mask_m[:, None])


@triton.jit(do_not_specialize=["rows"])
def _gate_norm_into_kernel(
    x,
    w,
    bias,
    mem,
    out_norm,
    read_gate,
    out,
    rows,
    stride_x,
    stride_out,
    out_col_off,
    eps,
    H: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PRECISION: tl.constexpr,
):
    h, i_m = tl.program_id(0), tl.program_id(1)
    o_m = i_m * BM + tl.arange(0, BM)
    mask_m = o_m < rows
    o_v = tl.arange(0, V)
    o_n = h * V + o_v
    acc = tl.zeros([BM, V], dtype=tl.float32)
    for k0 in range(0, K, BK):
        o_k = k0 + tl.arange(0, BK)
        b_x = tl.load(
            x + o_m.to(tl.int64)[:, None] * stride_x + o_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        b_w = tl.load(w + o_n[:, None] * K + o_k[None, :])
        acc += tl.dot(b_x, tl.trans(b_w), input_precision=PRECISION)
    acc += tl.load(bias + o_n).to(tl.float32)[None, :]
    gate = tl.sigmoid(acc)
    b_mem = tl.load(
        mem + o_m.to(tl.int64)[:, None] * (H * V) + o_n[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(b_mem * b_mem, axis=1) / V + eps)[:, None]
    nw = tl.load(out_norm + o_v).to(tl.float32)[None, :]
    rg = tl.load(read_gate + h).to(tl.float32)
    res = (b_mem * rstd * nw) * gate * rg
    p_o = out + o_m.to(tl.int64)[:, None] * stride_out + (out_col_off + o_n)[None, :]
    tl.store(p_o, res.to(out.dtype.element_ty), mask=mask_m[:, None])


@triton.jit(do_not_specialize=["rows"])
def _commit_raw_kernel(
    states,
    slots,
    steps,
    k,
    v,
    raw_g,
    raw_b,
    a_rcp_ln2,
    dt_bias,
    rows,
    stride_b_n,
    stride_b_t,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    CHANNEL_GATE: tl.constexpr,
    RAW_BETA: tl.constexpr,
    PRE_DECAY: tl.constexpr,
    HAS_STEPS: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    n, h = i_nh // H, i_nh % H
    slot = tl.load(slots + n).to(tl.int64)
    if slot <= 0:
        return
    count = tl.minimum(tl.load(steps + n).to(tl.int32), rows) if HAS_STEPS else rows
    if count <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V
    if not PRE_DECAY:
        b_a = tl.load(a_rcp_ln2 + h).to(tl.float32)
        if CHANNEL_GATE:
            b_dt = tl.load(dt_bias + h * K + o_k).to(tl.float32)
        else:
            b_dt = tl.load(dt_bias + h).to(tl.float32)
    p_s = states + ((slot * H + h) * V + o_v[:, None]) * K + o_k[None, :]
    b_h = tl.load(p_s, mask=mask_v[:, None], other=0.0, eviction_policy="evict_first").to(
        tl.float32
    )
    first = n.to(tl.int64) * rows
    b_base = raw_b + n.to(tl.int64) * stride_b_n + h
    for t in range(0, count):
        row = (first + t) * H + h
        b_k = tl.load(k + row * K + o_k).to(tl.float32)
        if PRE_DECAY:
            b_h *= tl.exp2(tl.load(raw_g + row * K + o_k).to(tl.float32))[None, :]
        elif CHANNEL_GATE:
            x = tl.load(raw_g + row * K + o_k).to(tl.float32) + b_dt
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
            b_h *= tl.exp2(b_a * sp)[None, :]
        else:
            x = tl.load(raw_g + row).to(tl.float32) + b_dt
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
            b_h *= tl.exp2(b_a * sp)
        b_v = tl.load(v + row * V + o_v, mask=mask_v, other=0.0).to(tl.float32)
        b_val = tl.load(b_base + t.to(tl.int64) * stride_b_t).to(tl.float32)
        if RAW_BETA:
            b_val = tl.sigmoid(b_val)
        b_v = (b_v - tl.sum(b_h * b_k[None, :], axis=1)) * b_val
        b_h += b_v[:, None] * b_k[None, :]
    tl.store(p_s, b_h.to(p_s.dtype.element_ty), mask=mask_v[:, None], eviction_policy="evict_first")


@triton.jit(do_not_specialize=["rows"])
def _conv_silu_norm_tail_kernel(
    kv,
    tail,
    slots,
    valid,
    conv_t,
    k_out,
    v_out,
    rows,
    stride_kv_n,
    stride_kv_t,
    H: tl.constexpr,
    Dk: tl.constexpr,
    Dv: tl.constexpr,
    C: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    UPDATE_TAIL: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    i_t = tl.program_id(0)
    h = tl.program_id(1)
    i_n2 = tl.program_id(2)
    n = i_n2 // 2
    is_k = (i_n2 % 2) == 0
    slot = tl.load(slots + n).to(tl.int64)
    if slot <= 0:
        return
    t0 = i_t * BT
    if t0 >= rows:
        return
    o_d = tl.arange(0, BD)
    if is_k:
        c_off = h * Dk
        mask_d = o_d < Dk
    else:
        c_off = H * Dk + h * Dv
        mask_d = o_d < Dv

    w0 = tl.load(conv_t + 0 * C + c_off + o_d, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(conv_t + 1 * C + c_off + o_d, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(conv_t + 2 * C + c_off + o_d, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(conv_t + 3 * C + c_off + o_d, mask=mask_d, other=0.0).to(tl.float32)

    p_kv = kv + n.to(tl.int64) * stride_kv_n + c_off + o_d
    p_tail = tail + slot * (3 * C) + c_off + o_d
    if i_t == 0:
        x0 = tl.load(p_tail + 0 * C, mask=mask_d, other=0.0).to(tl.float32)
        x1 = tl.load(p_tail + 1 * C, mask=mask_d, other=0.0).to(tl.float32)
        x2 = tl.load(p_tail + 2 * C, mask=mask_d, other=0.0).to(tl.float32)
    else:
        x0 = tl.load(p_kv + (t0 - 3).to(tl.int64) * stride_kv_t, mask=mask_d, other=0.0).to(
            tl.float32
        )
        x1 = tl.load(p_kv + (t0 - 2).to(tl.int64) * stride_kv_t, mask=mask_d, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(p_kv + (t0 - 1).to(tl.int64) * stride_kv_t, mask=mask_d, other=0.0).to(
            tl.float32
        )

    steps = tl.minimum(BT, rows - t0)
    for dt in range(0, steps):
        t = (t0 + dt).to(tl.int64)
        x3 = tl.load(p_kv + t * stride_kv_t, mask=mask_d, other=0.0).to(tl.float32)
        y = (x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3).to(kv.dtype.element_ty).to(tl.float32)
        s = y * tl.sigmoid(y)
        out_row = (n.to(tl.int64) * rows + t) * H + h
        if is_k:
            s = tl.where(mask_d, s, 0.0)
            inv = tl.rsqrt(tl.maximum(tl.sum(s * s, axis=0), 1e-24))
            tl.store(k_out + out_row * Dk + o_d, (s * inv).to(k_out.dtype.element_ty), mask=mask_d)
        else:
            tl.store(v_out + out_row * Dv + o_d, s.to(v_out.dtype.element_ty), mask=mask_d)
        x0, x1, x2 = x1, x2, x3

    if UPDATE_TAIL:
        count = (
            tl.minimum(tl.maximum(tl.load(valid + n).to(tl.int32), 0), rows) if HAS_VALID else rows
        )
        if count > 0:
            # Load all three updated tail rows before writing in place.
            idx0, idx1, idx2 = count, count + 1, count + 2
            nt0 = tl.where(
                idx0 < 3,
                tl.load(p_tail + tl.minimum(idx0, 2) * C, mask=mask_d & (idx0 < 3), other=0.0),
                tl.load(
                    p_kv + tl.maximum(idx0 - 3, 0).to(tl.int64) * stride_kv_t,
                    mask=mask_d & (idx0 >= 3),
                    other=0.0,
                ).to(tail.dtype.element_ty),
            )
            nt1 = tl.where(
                idx1 < 3,
                tl.load(p_tail + tl.minimum(idx1, 2) * C, mask=mask_d & (idx1 < 3), other=0.0),
                tl.load(
                    p_kv + tl.maximum(idx1 - 3, 0).to(tl.int64) * stride_kv_t,
                    mask=mask_d & (idx1 >= 3),
                    other=0.0,
                ).to(tail.dtype.element_ty),
            )
            nt2 = tl.load(p_kv + (idx2 - 3).to(tl.int64) * stride_kv_t, mask=mask_d, other=0.0).to(
                tail.dtype.element_ty
            )
            tl.store(p_tail + 0 * C, nt0, mask=mask_d)
            tl.store(p_tail + 1 * C, nt1, mask=mask_d)
            tl.store(p_tail + 2 * C, nt2, mask=mask_d)


@triton.jit
def _block_attn_kernel(
    q,
    k,
    v,
    q_norm,
    k_norm,
    anchors,
    inv_freq,
    out,
    stride_qn,
    stride_qt,
    stride_kn,
    stride_kt,
    stride_vn,
    stride_vt,
    stride_on,
    stride_ot,
    stride_a,
    eps,
    scale,
    G: tl.constexpr,
    Hkv: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BG: tl.constexpr,
    BM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // Hkv
    hkv = pid % Hkv
    anchor = tl.load(anchors + n.to(tl.int64) * stride_a).to(tl.int64)

    o_g = tl.arange(0, BG)
    m_g = o_g < G
    o_half = tl.arange(0, HALF)
    o_d = tl.arange(0, D)

    inv_f = tl.load(inv_freq + o_half).to(tl.float32)
    angles_k = (anchor + o_g).to(tl.float32)[:, None] * inv_f[None, :]
    cos_k = tl.cos(angles_k)
    sin_k = tl.sin(angles_k)

    p_k_base = k + n.to(tl.int64) * stride_kn + o_g.to(tl.int64)[:, None] * stride_kt + hkv * D
    k1 = tl.load(p_k_base + o_half[None, :], mask=m_g[:, None], other=0.0).to(tl.float32)
    k2 = tl.load(p_k_base + HALF + o_half[None, :], mask=m_g[:, None], other=0.0).to(tl.float32)
    k_rstd = tl.rsqrt(tl.sum(k1 * k1 + k2 * k2, axis=1) / D + eps)[:, None]
    kw1 = tl.load(k_norm + o_half).to(tl.float32)[None, :]
    kw2 = tl.load(k_norm + HALF + o_half).to(tl.float32)[None, :]
    kn1 = k1 * k_rstd * kw1
    kn2 = k2 * k_rstd * kw2
    kr1 = (kn1 * cos_k - kn2 * sin_k).to(q.dtype.element_ty)
    kr2 = (kn2 * cos_k + kn1 * sin_k).to(q.dtype.element_ty)

    o_m = tl.arange(0, BM)
    m_grp = o_m // G
    m_t = o_m % G
    m_valid = o_m < (GROUP * G)
    q_h = hkv * GROUP + m_grp
    p_q_base = (
        q + n.to(tl.int64) * stride_qn + m_t.to(tl.int64)[:, None] * stride_qt + q_h[:, None] * D
    )
    q1 = tl.load(p_q_base + o_half[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
    q2 = tl.load(p_q_base + HALF + o_half[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
    q_rstd = tl.rsqrt(tl.sum(q1 * q1 + q2 * q2, axis=1) / D + eps)[:, None]
    qw1 = tl.load(q_norm + o_half).to(tl.float32)[None, :]
    qw2 = tl.load(q_norm + HALF + o_half).to(tl.float32)[None, :]
    qn1 = q1 * q_rstd * qw1
    qn2 = q2 * q_rstd * qw2
    angles_q = (anchor + m_t).to(tl.float32)[:, None] * inv_f[None, :]
    cos_q = tl.cos(angles_q)
    sin_q = tl.sin(angles_q)
    qr1 = (qn1 * cos_q - qn2 * sin_q).to(q.dtype.element_ty)
    qr2 = (qn2 * cos_q + qn1 * sin_q).to(q.dtype.element_ty)

    scores = (
        tl.dot(qr1, tl.trans(kr1), input_precision=PRECISION)
        + tl.dot(qr2, tl.trans(kr2), input_precision=PRECISION)
    ) * scale
    scores = tl.where(m_g[None, :], scores, float("-inf"))
    m_max = tl.max(scores, axis=1)[:, None]
    p = tl.where(m_g[None, :], tl.exp(scores - m_max), 0.0)
    p = (p / tl.sum(p, axis=1)[:, None]).to(v.dtype.element_ty)

    p_v = (
        v
        + n.to(tl.int64) * stride_vn
        + o_g.to(tl.int64)[:, None] * stride_vt
        + hkv * D
        + o_d[None, :]
    )
    b_v = tl.load(p_v, mask=m_g[:, None], other=0.0)
    b_o = tl.dot(p, b_v, input_precision=PRECISION)

    p_o = (
        out
        + n.to(tl.int64) * stride_on
        + m_t.to(tl.int64)[:, None] * stride_ot
        + q_h[:, None] * D
        + o_d[None, :]
    )
    tl.store(p_o, b_o.to(out.dtype.element_ty), mask=m_valid[:, None])


@triton.jit(do_not_specialize=["num_reqs", "max_ctx_idx"])
def _stage_kda_kernel(
    request_index,
    query_start_loc,
    num_rejected,
    slots_out,
    valid_out,
    starts_out,
    gather_idx_out,
    num_reqs,
    max_reqs,
    max_ctx_idx,
    BLOCK_ROWS: tl.constexpr,
    MAX_REQS_P2: tl.constexpr,
    HAS_REJECTED: tl.constexpr,
):
    o_r = tl.arange(0, MAX_REQS_P2)
    in_batch = o_r < num_reqs
    in_buf = o_r < max_reqs
    q0 = tl.load(query_start_loc + o_r, mask=in_batch, other=0).to(tl.int64)
    q1 = tl.load(query_start_loc + o_r + 1, mask=in_batch, other=0).to(tl.int64)
    rows = q1 - q0
    if HAS_REJECTED:
        rej = tl.load(num_rejected + o_r, mask=in_batch, other=0).to(tl.int64)
    else:
        rej = tl.zeros([MAX_REQS_P2], dtype=tl.int64)
    req_idx = tl.load(request_index + o_r, mask=in_batch, other=-1).to(tl.int64)
    slot = tl.where(in_batch, tl.maximum(req_idx + 1, 0), 0)
    keep = in_batch & (slot > 0) & (rows <= BLOCK_ROWS)
    val = tl.where(keep, tl.maximum(rows - rej, 0), 0)
    tl.store(slots_out + o_r, slot, mask=in_buf)
    tl.store(valid_out + o_r, val, mask=in_buf)
    tl.store(starts_out + o_r, tl.where(in_batch, q0, 0), mask=in_buf)
    for j in tl.static_range(0, BLOCK_ROWS):
        idx = tl.minimum(tl.where(in_batch, q0 + j, 0), max_ctx_idx)
        tl.store(gather_idx_out + o_r.to(tl.int64) * BLOCK_ROWS + j, idx, mask=in_buf)


def _check_key_dim(key_dim: int) -> None:
    if key_dim < MIN_DOT_ROWS or key_dim & (key_dim - 1):
        raise ValueError(f"the KDA kernels need a power-of-two key dim >= 16, got {key_dim}")


def _check_store(states: Tensor) -> None:
    if not states.is_contiguous():
        raise ValueError("the KDA kernels index the state store as contiguous (S, H, V, K)")


def state_read(
    q: Tensor,
    states: Tensor,
    slots: Tensor,
    block_v: int = READ_BLOCK_V,
    num_warps: int = READ_WARPS,
    fuse_silu_norm: bool = False,
) -> Tensor:
    """q (N, R, H, K) @ states[slots] (N, H, V, K)^T -> (N, R, H, V), in the states' dtype."""
    n, rows, heads, key_dim = q.shape
    value_dim = states.shape[2]
    _check_key_dim(key_dim)
    if states.shape[1] != heads or states.shape[3] != key_dim:
        raise ValueError(f"queries {tuple(q.shape)} do not match states {tuple(states.shape)}")
    _check_store(states)
    if slots.shape != (n,):
        raise ValueError(f"slots {tuple(slots.shape)} do not match {n} requests")
    if q.stride(-1) != 1 or q.stride(2) != key_dim:
        q = q.contiguous()
    if not fuse_silu_norm and q.dtype != states.dtype:
        q = q.to(states.dtype)
    out = torch.empty(n, rows, heads, value_dim, device=q.device, dtype=states.dtype)
    if n == 0 or rows == 0:
        return out
    slots = slots.contiguous()
    precision = "ieee" if states.dtype == torch.float32 else "tf32"
    grid = (triton.cdiv(value_dim, block_v), n * heads)
    _state_read_kernel[grid](
        q,
        states,
        slots,
        out,
        rows,
        q.stride(0),
        q.stride(1),
        H=heads,
        K=key_dim,
        V=value_dim,
        BR=max(MIN_DOT_ROWS, triton.next_power_of_2(rows)),
        BV=block_v,
        PRECISION=precision,
        FUSE_SILU_NORM=fuse_silu_norm,
        SCALE=key_dim**-0.5,
        num_warps=num_warps,
    )
    return out


def commit(
    states: Tensor,
    slots: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    steps: Tensor | None = None,
    block_v: int = COMMIT_BLOCK_V,
    num_warps: int = COMMIT_WARPS,
) -> None:
    """Absorb rows [0, steps[r]) of k, g (N, T, H, K | -), v (N, T, H, V), beta (N, T, H)
    into states[slots[r]] (S, H, V, K) in place. Slots <= 0 are skipped; steps None is all T."""
    n, rows, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    _check_key_dim(key_dim)
    _check_store(states)
    if slots.shape != (n,):
        raise ValueError(f"slots {tuple(slots.shape)} do not match {n} requests")
    if steps is not None and steps.shape != (n,):
        raise ValueError(f"steps {tuple(steps.shape)} do not match {n} requests")
    if n == 0 or rows == 0:
        return
    if steps is None:
        # int64 like decode's `valid`, so Triton does not compile a second pointer-dtype variant.
        steps = torch.full((n,), rows, device=k.device, dtype=torch.long)
    slots, steps = slots.contiguous(), steps.contiguous()
    k, v, g, beta = (x.contiguous() for x in (k, v, g, beta))
    grid = (triton.cdiv(value_dim, block_v), n * heads)
    _commit_kernel[grid](
        states,
        slots,
        steps,
        k,
        v,
        g,
        beta,
        rows,
        H=heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        CHANNEL_GATE=g.dim() == 4,
        num_warps=num_warps,
    )


def update_tail(
    tail: Tensor, slots: Tensor, kv: Tensor, valid: Tensor, block_c: int = TAIL_BLOCK_C
) -> None:
    """Each request's conv tail (S, W, C) moved past its first valid[r] new pre-conv rows
    kv (N, T, C), in place: one launch, no gathers or copies. Slots <= 0 are skipped."""
    n, rows, channels = kv.shape
    width = tail.shape[1]
    if tail.shape[2] != channels or not tail.is_contiguous():
        raise ValueError(f"tail {tuple(tail.shape)} must be contiguous with {channels} channels")
    if slots.shape != (n,) or valid.shape != (n,):
        raise ValueError(f"slots and valid must have one entry per {n} requests")
    if n == 0 or rows == 0 or width == 0:
        return
    slots, valid = slots.contiguous(), valid.contiguous()
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    grid = (triton.cdiv(channels, block_c), n)
    _tail_kernel[grid](
        tail,
        slots,
        kv,
        valid,
        rows,
        kv.stride(0),
        kv.stride(1),
        C=channels,
        W=width,
        WP=triton.next_power_of_2(width),
        BC=block_c,
        num_warps=TAIL_WARPS,
    )


def low_rank_up(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    a_rcp_ln2: Tensor | None = None,
    head_k: int = 256,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """x (..., K) @ weight (N, K)^T (+ bias) -> (..., N), optionally fused with log2 decay."""
    *lead, k = x.shape
    n = weight.shape[0]
    if weight.shape[1] != k or n % UP_BLOCK_N or k % UP_BLOCK_K:
        raise ValueError(f"weight {tuple(weight.shape)} does not tile against K = {k}")
    if not weight.is_contiguous():
        raise ValueError("the up-projection weight must be contiguous (N, K)")
    if a_rcp_ln2 is not None and (
        head_k < 1 or n % head_k != 0 or a_rcp_ln2.shape != (n // head_k,)
    ):
        raise ValueError(
            f"a_rcp_ln2 {tuple(a_rcp_ln2.shape)} does not match N = {n} with head_k = {head_k}"
        )
    flat = x.reshape(-1, k)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    rows = flat.shape[0]
    out = torch.empty(rows, n, device=x.device, dtype=out_dtype or x.dtype)
    if rows == 0:
        return out.view(*lead, n)
    if bias is not None:
        bias = bias.contiguous()
    if a_rcp_ln2 is not None:
        a_rcp_ln2 = a_rcp_ln2.contiguous()
    block_m = min(64, max(MIN_DOT_ROWS, triton.next_power_of_2(rows)))
    precision = "ieee" if flat.dtype == torch.float32 else "tf32"
    grid = (n // UP_BLOCK_N, triton.cdiv(rows, block_m))
    _up_kernel[grid](
        flat,
        weight,
        bias if bias is not None else weight,
        a_rcp_ln2 if a_rcp_ln2 is not None else weight,
        out,
        rows,
        flat.stride(0),
        N=n,
        K=k,
        HEAD_K=head_k,
        BM=block_m,
        BN=UP_BLOCK_N,
        BK=UP_BLOCK_K,
        HAS_BIAS=bias is not None,
        FUSE_DECAY=a_rcp_ln2 is not None,
        PRECISION=precision,
        num_warps=UP_WARPS,
    )
    return out.view(*lead, n)


def low_rank_gate_norm_into(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    memory: Tensor,
    out_norm: Tensor,
    read_gate: Tensor,
    eps: float,
    out: Tensor,
    out_col_off: int,
) -> None:
    """Fused low-rank gate up-proj + sigmoid + RMSNorm(memory) * read_gate -> out[:, col_off:]."""
    k = x.shape[-1]
    n, g, heads, value_dim = memory.shape
    rows = n * g
    if value_dim < MIN_DOT_ROWS or value_dim & (value_dim - 1):
        raise ValueError(
            f"low_rank_gate_norm_into expects power-of-two V>={MIN_DOT_ROWS}, got {value_dim}"
        )
    if k % UP_BLOCK_K != 0:
        raise ValueError(f"low_rank_gate_norm_into expects K % {UP_BLOCK_K} == 0, got {k}")
    if not weight.is_contiguous() or weight.shape != (heads * value_dim, k):
        raise ValueError(
            f"weight {tuple(weight.shape)} must be contiguous ({heads * value_dim}, {k})"
        )
    if out_col_off < 0 or out_col_off + heads * value_dim > out.shape[-1]:
        raise ValueError(
            f"out slice [{out_col_off}:{out_col_off + heads * value_dim}] exceeds {out.shape[-1]}"
        )
    flat_out = out.view(rows, out.shape[-1])
    if flat_out.stride(-1) != 1:
        raise ValueError("out must be contiguous in its last dimension")
    if rows == 0:
        return
    flat = x.reshape(rows, k)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    bias = bias.contiguous()
    out_norm = out_norm.contiguous()
    read_gate = read_gate.contiguous()
    mem = memory.contiguous()
    block_m = 32 if rows >= 32 else MIN_DOT_ROWS
    precision = "ieee" if flat.dtype == torch.float32 else "tf32"
    grid = (heads, triton.cdiv(rows, block_m))
    _gate_norm_into_kernel[grid](
        flat,
        weight,
        bias,
        mem,
        out_norm,
        read_gate,
        flat_out,
        rows,
        flat.stride(0),
        flat_out.stride(0),
        out_col_off,
        eps,
        H=heads,
        V=value_dim,
        K=k,
        BM=block_m,
        BK=UP_BLOCK_K,
        PRECISION=precision,
        num_warps=UP_WARPS,
    )


def commit_raw(
    states: Tensor,
    slots: Tensor,
    k: Tensor,
    v: Tensor,
    raw_g: Tensor,
    raw_b: Tensor,
    a_rcp_ln2: Tensor,
    dt_bias: Tensor,
    steps: Tensor | None = None,
    raw_beta: bool = True,
    pre_decay: bool = False,
    block_v: int = COMMIT_BLOCK_V,
    num_warps: int = COMMIT_WARPS,
) -> None:
    """`commit` with fused dt_bias + softplus + exp2 decay (or precomputed log2 decay)."""
    n, rows, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    _check_key_dim(key_dim)
    _check_store(states)
    if slots.shape != (n,):
        raise ValueError(f"slots {tuple(slots.shape)} do not match {n} requests")
    if steps is not None and steps.shape != (n,):
        raise ValueError(f"steps {tuple(steps.shape)} do not match {n} requests")
    if pre_decay and raw_g.dim() != 4:
        raise ValueError(
            f"pre_decay requires 4D channel-gate raw_g, got shape {tuple(raw_g.shape)}"
        )
    if n == 0 or rows == 0:
        return
    slots = slots.contiguous()
    if steps is not None:
        steps = steps.contiguous()
    a_rcp_ln2 = a_rcp_ln2.contiguous()
    dt_bias = dt_bias.contiguous()
    k, v, raw_g = (x.contiguous() for x in (k, v, raw_g))
    if raw_b.stride(-1) != 1:
        raw_b = raw_b.contiguous()
    grid = (triton.cdiv(value_dim, block_v), n * heads)
    _commit_raw_kernel[grid](
        states,
        slots,
        steps if steps is not None else slots,
        k,
        v,
        raw_g,
        raw_b,
        a_rcp_ln2,
        dt_bias,
        rows,
        raw_b.stride(0),
        raw_b.stride(1),
        H=heads,
        K=key_dim,
        V=value_dim,
        BV=block_v,
        CHANNEL_GATE=raw_g.dim() == 4,
        RAW_BETA=raw_beta,
        PRE_DECAY=pre_decay,
        HAS_STEPS=steps is not None,
        num_warps=num_warps,
    )


def conv_silu_norm_tail(
    kv: Tensor,
    tail: Tensor,
    slots: Tensor,
    valid: Tensor | None,
    conv_t: Tensor,
    heads: int,
    key_dim: int,
    value_dim: int,
) -> tuple[Tensor, Tensor]:
    """Fused width-4 causal conv + SiLU + K L2-norm + in-place tail update (race-free for all T).

    kv (N, T, C), C = H*(Dk+Dv), tail (S, 3, C), conv_t (4, C) -> k (N, T, H, Dk), v (N, T, H, Dv).
    Requests with slots <= 0 are skipped and their output rows in k, v are left unwritten.
    """
    n, rows, channels = kv.shape
    expected_channels = heads * (key_dim + value_dim)
    if channels != expected_channels:
        raise ValueError(f"kv channels {channels} != heads * (Dk + Dv) = {expected_channels}")
    if slots.shape != (n,):
        raise ValueError(f"slots {tuple(slots.shape)} do not match {n} requests")
    if valid is not None and valid.shape != (n,):
        raise ValueError(f"valid {tuple(valid.shape)} do not match {n} requests")
    if tail.shape[1] != 3 or tail.shape[2] != channels or not tail.is_contiguous():
        raise ValueError(f"tail {tuple(tail.shape)} must be contiguous (S, 3, {channels})")
    if conv_t.shape != (4, channels) or not conv_t.is_contiguous():
        raise ValueError(f"conv_t {tuple(conv_t.shape)} must be contiguous (4, {channels})")
    if kv.stride(-1) != 1:
        kv = kv.contiguous()
    k_out = torch.empty(n, rows, heads, key_dim, device=kv.device, dtype=kv.dtype)
    v_out = torch.empty(n, rows, heads, value_dim, device=kv.device, dtype=kv.dtype)
    if n == 0 or rows == 0:
        return k_out, v_out
    slots = slots.contiguous()
    if valid is not None:
        valid = valid.contiguous()
    num_t = triton.cdiv(rows, CONV_BLOCK_T)
    inline_tail = num_t == 1
    bd = triton.next_power_of_2(max(key_dim, value_dim))
    grid = (num_t, heads, 2 * n)
    _conv_silu_norm_tail_kernel[grid](
        kv,
        tail,
        slots,
        valid if valid is not None else slots,
        conv_t,
        k_out,
        v_out,
        rows,
        kv.stride(0),
        kv.stride(1),
        H=heads,
        Dk=key_dim,
        Dv=value_dim,
        C=channels,
        BT=CONV_BLOCK_T,
        BD=bd,
        UPDATE_TAIL=inline_tail,
        HAS_VALID=valid is not None,
        num_warps=CONV_WARPS,
    )
    if not inline_tail:
        if valid is None:
            valid = torch.full((n,), rows, device=kv.device, dtype=torch.long)
        update_tail(tail, slots, kv, valid)
    return k_out, v_out


def block_attn_rope_norm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    anchors: Tensor,
    inv_freq: Tensor,
    eps: float,
    out: Tensor | None = None,
) -> Tensor:
    """Fused Q/K RMSNorm + half-split RoPE + GQA in-block attention: (N, g, H, D)."""
    n, g, heads, dim = q.shape
    kv_heads = k.shape[2]
    if dim < 32 or dim & (dim - 1) or heads % kv_heads != 0:
        raise ValueError(f"block_attn_rope_norm expects pow2 D>=32 and H%Hkv==0, got {q.shape}")
    if anchors.shape != (n,):
        raise ValueError(f"anchors {tuple(anchors.shape)} do not match {n} requests")
    group = heads // kv_heads
    if q.stride(-1) != 1 or q.stride(2) != dim:
        q = q.contiguous()
    if k.stride(-1) != 1 or k.stride(2) != dim:
        k = k.contiguous()
    if v.stride(-1) != 1 or v.stride(2) != dim:
        v = v.contiguous()
    if out is None:
        out = torch.empty(n, g, heads, dim, device=q.device, dtype=q.dtype)
    elif out.shape != (n, g, heads, dim) or out.stride(-1) != 1 or out.stride(2) != dim:
        raise ValueError(
            f"out {tuple(out.shape)} with strides {out.stride()} must be "
            f"({n}, {g}, {heads}, {dim}) with head/dim contiguous"
        )
    if n == 0 or g == 0:
        return out
    q_norm = q_norm.contiguous()
    k_norm = k_norm.contiguous()
    inv_freq = inv_freq.contiguous()
    bg = max(MIN_DOT_ROWS, triton.next_power_of_2(g))
    bm = max(MIN_DOT_ROWS, triton.next_power_of_2(group * g))
    precision = "ieee" if q.dtype == torch.float32 else "tf32"
    _block_attn_kernel[(n * kv_heads,)](
        q,
        k,
        v,
        q_norm,
        k_norm,
        anchors,
        inv_freq,
        out,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        out.stride(0),
        out.stride(1),
        anchors.stride(0),
        eps,
        dim**-0.5,
        G=g,
        Hkv=kv_heads,
        GROUP=group,
        D=dim,
        HALF=dim // 2,
        BG=bg,
        BM=bm,
        PRECISION=precision,
        num_warps=BLOCK_ATTN_WARPS,
    )
    return out


def stage_kda(
    request_index: Tensor,
    query_start_loc: Tensor,
    num_rejected: Tensor | None,
    slots_out: Tensor,
    valid_out: Tensor,
    starts_out: Tensor,
    gather_idx_out: Tensor,
    num_reqs: int,
    block_rows: int,
    max_ctx_idx: int,
) -> None:
    """Single-kernel KDA staging + gather-index build inside the FULL CUDA graph."""
    max_reqs = slots_out.shape[0]
    if not 0 <= num_reqs <= max_reqs:
        raise ValueError(f"num_reqs {num_reqs} out of range for max_reqs {max_reqs}")
    if gather_idx_out.shape[0] < max_reqs * block_rows:
        raise ValueError(
            f"gather_idx_out length {gather_idx_out.shape[0]} < {max_reqs * block_rows}"
        )
    for name, buf in (("valid_out", valid_out), ("starts_out", starts_out)):
        if buf.numel() < max_reqs:
            raise ValueError(f"{name} length {buf.numel()} < max_reqs {max_reqs}")
    if request_index.numel() < num_reqs:
        raise ValueError(f"request_index length {request_index.numel()} < num_reqs {num_reqs}")
    if query_start_loc.numel() < num_reqs + 1:
        raise ValueError(
            f"query_start_loc length {query_start_loc.numel()} < num_reqs + 1 = {num_reqs + 1}"
        )
    if num_rejected is not None and num_rejected.numel() < num_reqs:
        raise ValueError(f"num_rejected length {num_rejected.numel()} < num_reqs {num_reqs}")
    for name, buf in (
        ("slots_out", slots_out),
        ("valid_out", valid_out),
        ("starts_out", starts_out),
        ("gather_idx_out", gather_idx_out),
    ):
        if not buf.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    request_index = request_index.contiguous()
    query_start_loc = query_start_loc.contiguous()
    if num_rejected is not None:
        num_rejected = num_rejected.contiguous()
    p2 = max(16, triton.next_power_of_2(max_reqs))
    _stage_kda_kernel[(1,)](
        request_index,
        query_start_loc,
        num_rejected if num_rejected is not None else slots_out,
        slots_out,
        valid_out,
        starts_out,
        gather_idx_out,
        num_reqs,
        max_reqs,
        max_ctx_idx,
        BLOCK_ROWS=block_rows,
        MAX_REQS_P2=p2,
        HAS_REJECTED=num_rejected is not None,
        num_warps=4 if p2 >= 256 else 1,
    )
