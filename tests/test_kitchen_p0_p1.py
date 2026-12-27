"""Parity tests for P0 (S<=16 decode, tree_merge, SLOT=8/16 deferred) and P1 (group_norm_stats3d)."""
import pytest
import torch
from omni_xpu_kernel import kitchen

pytestmark = pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")


def _attn_ref(q, k, v, lengths, causal=True):
    b, h, s, d = q.shape
    groups = h // k.shape[1]
    lengths = lengths.long().clamp(0, k.shape[2])
    valid = torch.arange(k.shape[2], device=q.device)[None, :] < lengths[:, None]
    kf = k.float().masked_fill(~valid[:, None, :, None], 0).repeat_interleave(groups, 1)
    vf = v.float().masked_fill(~valid[:, None, :, None], 0).repeat_interleave(groups, 1)
    scores = q.float() @ kf.transpose(-1, -2) * (d ** -0.5)
    limit = lengths[:, None, None, None]
    if causal:
        limit = limit - s + 1 + torch.arange(s, device=q.device)[None, None, :, None]
    scores.masked_fill_(torch.arange(k.shape[2], device=q.device) >= limit, -torch.inf)
    lse = scores.logsumexp(-1)
    p = torch.exp(scores - lse.masked_fill(torch.isneginf(lse), 0)[..., None])
    out = (p @ vf).transpose(1, 2).reshape(b, s, h * d).to(q.dtype)
    return out, lse


def _tree_merge_ref(out, lse, q, k, v, mask):
    batch, heads, rows, head_dim = q.shape
    groups = heads // k.shape[1]
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)
    scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * (head_dim ** -0.5)
    allowed = (mask.view(rows, 1) >> torch.arange(rows, device=q.device)) & 1
    scores.masked_fill_(allowed == 0, float("-inf"))
    m = torch.maximum(lse, scores.amax(-1))
    w_flash = torch.where(torch.isneginf(lse), torch.zeros_like(lse), torch.exp(lse - m))
    w = torch.where(torch.isneginf(scores), torch.zeros_like(scores), torch.exp(scores - m.unsqueeze(-1)))
    denom = w_flash + w.sum(-1)
    acc = out.view(batch, rows, heads, head_dim).transpose(1, 2).float() * w_flash.unsqueeze(-1)
    acc = acc + torch.matmul(w, vf)
    safe = torch.where(denom.unsqueeze(-1) > 0, acc / denom.unsqueeze(-1).clamp(min=1e-30), torch.zeros_like(acc))
    return safe.transpose(1, 2).reshape(batch, rows, heads * head_dim).to(q.dtype)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("seq", [1, 4, 8, 12, 16])
def test_decode_attention_and_tree_merge_up_to_16(dim, seq):
    torch.manual_seed(2026 + dim + seq)
    q = torch.randn(2, 6, seq, dim, device="xpu", dtype=torch.bfloat16)
    pk = torch.randn(2, 2, 193, dim, device="xpu", dtype=q.dtype)
    pv = torch.randn_like(pk)
    k = torch.randn(2, 2, seq, dim, device="xpu", dtype=q.dtype)
    v = torch.randn_like(k)
    lens = torch.tensor([0, 193], device="xpu", dtype=torch.int32)

    out, lse = kitchen.decode_attention(q, pk, pv, lens, False)
    exp_out, exp_lse = _attn_ref(q, pk, pv, lens, False)
    torch.testing.assert_close(out, exp_out, rtol=0.01, atol=0.002)
    torch.testing.assert_close(lse, exp_lse, rtol=1e-5, atol=1e-5)

    # Branching tree mask: row 0 root, rows 1..seq-1 each attend root + parent + self
    masks = []
    for r in range(seq):
        if r == 0:
            masks.append(1)
        elif r % 2 == 1:
            masks.append((1 << 0) | (1 << r))
        else:
            parent = r - 1
            masks.append(masks[parent] | (1 << r))
    mask = torch.tensor(masks, device="xpu", dtype=torch.int32)
    expected = _tree_merge_ref(out, lse, q, k, v, mask)
    merged = torch.empty_like(out)
    kitchen.decode_tree_merge(out, lse, q, k, v, mask, merged)
    torch.testing.assert_close(merged, expected, rtol=0.01, atol=0.003)

    # Verify in-place aliasing merged == out
    out_alias = out.clone()
    kitchen.decode_tree_merge(out_alias, lse, q, k, v, mask, out_alias)
    torch.testing.assert_close(out_alias, expected, rtol=0.01, atol=0.003)


def test_deferred_legacy_slot8_ctl2():
    from comfy_kitchen import gated_delta as gd

    torch.manual_seed(301)
    b, s, hk, hv, d, hd, ks = 1, 5, 2, 4, 128, 256, 4
    kd = hk * d
    c = 2 * kd + hv * d
    slot = 8
    dtype = torch.bfloat16
    dev = "xpu"

    conv_w = torch.randn(c, ks, device=dev, dtype=dtype) * 0.1
    conv_b = torch.randn(c, device=dev, dtype=dtype) * 0.05
    w_a = torch.randn(hv, hd, device=dev, dtype=dtype) * 0.05
    w_b = torch.randn(hv, hd, device=dev, dtype=dtype) * 0.05
    dt_bias = torch.randn(hv, device=dev, dtype=torch.float32) * 0.1
    g_decay = -torch.rand(hv, device=dev, dtype=torch.float32) * 0.5
    nw = torch.randn(d, device=dev, dtype=dtype) * 0.5 + 1.0
    scale = d ** -0.5

    conv_state_n = torch.randn(b, c, ks - 1, device=dev, dtype=dtype) * 0.1
    conv_state_r = conv_state_n.clone()
    state_n = torch.randn(b, hv, d, d, device=dev, dtype=torch.float32) * 0.05
    state_r = state_n.clone()

    qkv_n = torch.zeros(2, b, c, slot, device=dev, dtype=dtype)
    proj_n = torch.zeros(2, b, slot, c, device=dev, dtype=dtype)
    gates_n = torch.zeros(2, b, slot, hv, 2, device=dev, dtype=torch.float32)
    sums_n = torch.zeros(2, b, slot, hk, 2, device=dev, dtype=torch.float32)
    qkv_r, proj_r, gates_r, sums_r = qkv_n.clone(), proj_n.clone(), gates_n.clone(), sums_n.clone()

    # Step 1 (parity=0, pending=0) -> Step 2 (parity=1, pending=3)
    for step, (pending, parity) in enumerate([(0, 0), (3, 1)]):
        proj = torch.randn(b, s, c, device=dev, dtype=dtype) * 0.2
        x = torch.randn(b, s, hd, device=dev, dtype=dtype) * 0.2
        z = torch.randn(b, s, hv * d, device=dev, dtype=dtype) * 0.2
        ctl2 = torch.tensor([pending, parity], device=dev, dtype=torch.int32)
        # Reference uses SLOT_MAX=16 in comfy_kitchen 0.2.45; build matching slot-8 reference inline
        slot_ref = list(range(slot))
        parent_ref = [i - 1 for i in range(slot)]
        prog_ref = [i | 32 for i in range(slot)]
        kitchen.deltanet_conv_deferred(proj, conv_state_n, conv_w, conv_b, proj_n, qkv_n, ctl2)
        out_n = kitchen.gated_delta_decode_deferred(
            x, w_a, w_b, dt_bias, g_decay, state_n, kd, hk, scale,
            z, nw, 1e-6, qkv_n, gates_n, sums_n, ctl2,
        )

        # Manual legacy slot-8 chain reference
        prev_p = 1 - parity
        prev_rows = proj_r[prev_p, :, :slot].transpose(1, 2)
        combined = torch.cat([conv_state_r, prev_rows], dim=2)
        conv_state_r.copy_(combined[:, :, pending:pending + (ks - 1)])
        win = torch.cat([conv_state_r, proj.transpose(1, 2)], dim=2).float()
        conv_outs = []
        for t in range(s):
            acc = conv_b.float().view(1, c, 1)
            for dd in range(ks):
                acc = acc + win[:, :, ks - 1 + t - dd:ks + t - dd] * conv_w[:, ks - 1 - dd].float().view(1, c, 1)
            y = acc.to(dtype).float()
            conv_outs.append((y / (1.0 + torch.exp(-y))).to(dtype))
        cur_conv = torch.cat(conv_outs, dim=2)
        qkv_r[parity, :, :, :s] = cur_conv
        qkv_r[parity, :, :, s:] = 0
        proj_r[parity, :, :s] = proj
        proj_r[parity, :, s:] = 0
        torch.testing.assert_close(conv_state_n, conv_state_r, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(qkv_n[parity], qkv_r[parity], rtol=0.01, atol=0.002)

        beta = torch.nn.functional.linear(x, w_b).sigmoid().float()
        aa = torch.nn.functional.linear(x, w_a).float() + dt_bias
        decay = torch.exp(g_decay * torch.nn.functional.softplus(aa))
        cq = cur_conv[:, :kd].reshape(b, hk, d, s).float()
        ck = cur_conv[:, kd:2 * kd].reshape(b, hk, d, s).float()
        cv = cur_conv[:, 2 * kd:].reshape(b, hv, d, s).float()
        qss = cq.square().sum(2)
        kss = ck.square().sum(2)
        gates_r[parity, :, :s, :, 0] = decay
        gates_r[parity, :, :s, :, 1] = beta
        sums_r[parity, :, :s, :, 0] = qss.transpose(1, 2)
        sums_r[parity, :, :s, :, 1] = kss.transpose(1, 2)
        g = hv // hk
        st = state_r
        for t in range(pending):
            pq = qkv_r[prev_p, :, :kd, t].reshape(b, hk, d).float()
            pk = qkv_r[prev_p, :, kd:2 * kd, t].reshape(b, hk, d).float()
            pv = qkv_r[prev_p, :, 2 * kd:, t].reshape(b, hv, d).float()
            kn = (pk / sums_r[prev_p, :, t, :, 1].sqrt().clamp(min=1e-12).unsqueeze(-1)).repeat_interleave(g, 1)
            dec = gates_r[prev_p, :, t, :, 0]
            bet = gates_r[prev_p, :, t, :, 1]
            sgs = st * dec[:, :, None, None]
            kvm = torch.einsum("bhk,bhkv->bhv", kn, sgs)
            st = sgs + kn[:, :, :, None] * ((pv - kvm) * bet[:, :, None])[:, :, None, :]
        state_r.copy_(st)
        outs = []
        for t in range(s):
            qn = (cq[:, :, :, t] / qss[:, :, t].sqrt().clamp(min=1e-12).unsqueeze(-1) * scale).repeat_interleave(g, 1)
            kn = (ck[:, :, :, t] / kss[:, :, t].sqrt().clamp(min=1e-12).unsqueeze(-1)).repeat_interleave(g, 1)
            sgs = st * decay[:, t, :, None, None]
            kvm = torch.einsum("bhk,bhkv->bhv", kn, sgs)
            st = sgs + kn[:, :, :, None] * ((cv[:, :, :, t] - kvm) * beta[:, t, :, None])[:, :, None, :]
            outs.append(torch.einsum("bhk,bhkv->bhv", qn, st))
        oc = torch.stack(outs, dim=1).to(dtype).float()
        rstd = torch.rsqrt(oc.square().mean(-1, keepdim=True) + 1e-6)
        out_r = (oc * rstd * nw.float()).to(dtype) * torch.nn.functional.silu(z.view(b, s, hv, d))
        torch.testing.assert_close(state_n, state_r, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_n, out_r, rtol=0.02, atol=0.005)


def test_deferred_slot16_tree_vs_comfy_kitchen_torch():
    from comfy_kitchen import gated_delta as gd

    torch.manual_seed(401)
    b, s, hk, hv, d, hd, ks = 1, 10, 2, 4, 128, 256, 4
    kd = hk * d
    c = 2 * kd + hv * d
    slot = gd.SLOT_MAX
    assert slot == 16
    dtype = torch.bfloat16
    dev = "xpu"

    conv_w = torch.randn(c, ks, device=dev, dtype=dtype) * 0.1
    conv_b = torch.randn(c, device=dev, dtype=dtype) * 0.05
    w_a = torch.randn(hv, hd, device=dev, dtype=dtype) * 0.05
    w_b = torch.randn(hv, hd, device=dev, dtype=dtype) * 0.05
    dt_bias = torch.randn(hv, device=dev, dtype=torch.float32) * 0.1
    g_decay = -torch.rand(hv, device=dev, dtype=torch.float32) * 0.5
    nw = torch.randn(d, device=dev, dtype=dtype) * 0.5 + 1.0
    scale = d ** -0.5

    conv_state_n = torch.randn(b, c, ks - 1, device=dev, dtype=dtype) * 0.1
    conv_state_r = conv_state_n.clone()
    state_n = torch.randn(b, hv, d, d, device=dev, dtype=torch.float32) * 0.05
    state_r = state_n.clone()

    qkv_n, proj_n, gates_n, sums_n = gd.deferred_buffers(b, c, hv, hk, dtype, dev)
    qkv_n.zero_(); proj_n.zero_(); gates_n.zero_(); sums_n.zero_()
    qkv_r, proj_r, gates_r, sums_r = qkv_n.clone(), proj_n.clone(), gates_n.clone(), sums_n.clone()

    # Tree with trunk 0->1->2->3 and side leaves 4(p=0),5(p=1),6(p=2),7(p=2),8(p=3),9(p=3)
    parent = [-1, 0, 1, 2, 0, 1, 2, 2, 3, 3] + [-1] * (slot - s)
    # Depth-first program: commit trunk rows (bit 5 = 32), do NOT commit leaves!
    prog = [0 | 32, 4, 1 | 32, 5, 2 | 32, 6, 7, 3 | 32, 8, 9] + [0] * (slot - s)
    # Step 2 commits accepted slots [0, 1, 5] (including non-contiguous leaf 5!)
    step_cfgs = [
        (0, 0, list(range(slot))),
        (3, 1, [0, 1, 5] + [0] * (slot - 3)),
    ]
    for pending, parity, slots in step_cfgs:
        proj = torch.randn(b, s, c, device=dev, dtype=dtype) * 0.2
        x = torch.randn(b, s, hd, device=dev, dtype=dtype) * 0.2
        z = torch.randn(b, s, hv * d, device=dev, dtype=dtype) * 0.2
        ctl = torch.tensor([pending, parity] + slots + parent + prog, device=dev, dtype=torch.int32)
        kitchen.deltanet_conv_deferred(proj, conv_state_n, conv_w, conv_b, proj_n, qkv_n, ctl)
        out_n = kitchen.gated_delta_decode_deferred(
            x, w_a, w_b, dt_bias, g_decay, state_n, kd, hk, scale,
            z, nw, 1e-6, qkv_n, gates_n, sums_n, ctl,
        )
        gd._conv_deferred_torch(proj, conv_state_r, conv_w, conv_b, proj_r, qkv_r, ctl)
        out_r = gd._decode_deferred_torch(
            x, w_a, w_b, dt_bias, g_decay, state_r, kd, hk, scale,
            z, nw, 1e-6, qkv_r, gates_r, sums_r, ctl,
        )
        torch.testing.assert_close(conv_state_n, conv_state_r, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(qkv_n[parity], qkv_r[parity], rtol=0.01, atol=0.002)
        torch.testing.assert_close(state_n, state_r, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(out_n, out_r, rtol=0.02, atol=0.005)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("zero_pad", [False, True])
def test_group_norm_stats3d_and_strip_pad3d(dtype, zero_pad):
    from comfy_kitchen.backends.eager import group_norm_pad3d as eager_gn

    torch.manual_seed(501)
    x = torch.randn(2, 32, 3, 12, 10, device="xpu", dtype=dtype)
    w = torch.randn(32, device="xpu", dtype=dtype)
    b = torch.randn(32, device="xpu", dtype=dtype)
    pad = [1, 1, 1, 1, 1]
    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (0.01, 0.005)

    stats_n = kitchen.group_norm_stats3d(x, 8, 1e-5)
    stats_r = eager_gn.group_norm_stats3d(x, 8, 1e-5)
    torch.testing.assert_close(stats_n, stats_r, rtol=1e-4, atol=1e-4)

    strip = x[:, :, :, 2:7, :]
    out_n = kitchen.group_norm_silu_pad3d(strip, w, b, 8, 1e-5, pad, True, zero_pad, stats_n)
    out_r = eager_gn.group_norm_silu_pad3d(strip, w, b, 8, 1e-5, pad, True, zero_pad, stats_r)
    torch.testing.assert_close(out_n, out_r, rtol=rtol, atol=atol)

    out_buf = torch.empty_like(out_n)
    kitchen.group_norm_silu_pad3d_out(strip, w, b, 8, 1e-5, pad, True, zero_pad, out_buf, stats_n)
    torch.testing.assert_close(out_buf, out_r, rtol=rtol, atol=atol)
