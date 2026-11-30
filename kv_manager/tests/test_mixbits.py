"""CPU tests for the MixKVQ study (experiments/gate/mixbits.py).

- uniform maps reproduce the gate's uniform rows exactly (values and bytes)
- MixKVQ byte accounting: bf16 channels (raw values, no scale) plus their tier-map indices
- percentile tiers hit 2.3 / 2.7 average key bits; beff = 2 is uniform int2
- Kush's key allocator at 2.3 and 2.7 bits: exact per-head budget, 0-6 bits, RoPE pairs share bits
- the value allocator stays within its budget including the per-token tag, with the 1-bit floor
- squared attention matches a brute-force causal softmax
"""

import math

import pytest
import torch

from experiments.gate import mixbits as mb
from experiments.gate.fakequant import fake_quant, roundtrip
from kvm.quant import block_bytes

KVH, D = 2, 128


def _kv(P, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = (torch.randn(KVH, P, D, generator=g) * torch.linspace(0.2, 4, D)).to(torch.bfloat16)
    v = torch.randn(KVH, P, D, generator=g).to(torch.bfloat16)
    return k, v


@pytest.mark.parametrize("bits", [0, 1, 2, 3, 4, 5, 6])
def test_fake_quant_bits_matches_fake_quant(bits):
    k, v = _kv(64)
    kb = k.reshape(KVH, 4, 16, D)
    if bits == 0:   # fake_quant has no 0-bit mode; ours stores the group midpoint
        out = mb.fake_quant_bits(kb, torch.zeros(KVH, 4, 1, D), -2)
        mid = ((kb.float().amin(-2, keepdim=True) + kb.float().amax(-2, keepdim=True)) / 2).half().float()
        assert torch.equal(out, mid.expand_as(out))
        return
    assert torch.equal(mb.fake_quant_bits(kb, torch.full((KVH, 4, 1, D), bits), -2), fake_quant(kb, bits, -2))
    assert torch.equal(mb.fake_quant_bits(v, torch.full((KVH, 64, 1), bits), -1), fake_quant(v, bits, -1))


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_uniform_map_reproduces_gate_rows(bits):
    """compress_layer with a uniform map == run_gate's uniform row (roundtrip of whole blocks, then the middle
    mask), bit for bit, including kvm.quant's packed path for 2 and 4 bits."""
    for P in (16 * 30 + 7, 16 * 41):                 # with and without a partial tail block
        k, v = _kv(P, seed=P)
        lo, hi = mb.middle(P)
        n = hi - lo
        k2, v2 = mb.compress_layer(k, v, lo, hi, torch.full((KVH, n // 16, D), bits), torch.full((KVH, n), bits))
        # run_gate.evaluate: tok_bits 16 outside the middle blocks, roundtrip(K16, b, B, kind) inside
        nb = P // 16
        n_recent = min(nb - 1, math.ceil(64 / 16))
        mask = torch.zeros(P, dtype=torch.bool)
        mask[16:(nb - n_recent) * 16] = True
        kg = torch.where(mask[None, :, None], roundtrip(k, bits, 16, "key"), k)
        vg = torch.where(mask[None, :, None], roundtrip(v, bits, 16, "value"), v)
        assert torch.equal(k2, kg) and torch.equal(v2, vg)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_uniform_bytes_equal_block_bytes(bits):
    n_blocks = 10
    kb = mb.key_bytes(torch.full((KVH, n_blocks, D), bits))
    vb = mb.value_bytes(torch.full((KVH, n_blocks * 16), bits), D, tagged=False)
    assert kb["key_raw"] == 0 and vb["value_tag"] == 0
    total = kb["key_codes"] + kb["key_meta"] + vb["value_codes"] + vb["value_meta"]
    assert total == n_blocks * block_bytes(bits, 16, KVH, D)


def test_mixkvq_bytes_count_bf16_channels_and_indices():
    """A tier map with known bf16 / int4 / int2 counts: bf16 entries store 16 tokens x 2 bytes and no scale;
    the map costs 2 bits per channel per (head, 128-token block)."""
    n_mid = 256                                       # two tier blocks, 16 sixteen-token blocks
    tiers = torch.full((KVH, 2, D), 2)
    tiers[0, 0, :3] = 16                              # 3 bf16 channels in head 0, tier block 0
    tiers[1, 1, 5:15] = 4                             # 10 int4 channels in head 1, tier block 1
    blk = mb.expand_tiers(tiers, n_mid)
    assert blk.shape == (KVH, 16, D)
    kb = mb.key_bytes(blk)
    n16, n4 = 3 * 8, 10 * 8                           # each tier block covers 8 sixteen-token blocks
    n2 = KVH * 16 * D - n16 - n4
    assert kb["key_raw"] == n16 * 16 * 2
    assert kb["key_meta"] == (n4 + n2) * 4
    assert kb["key_codes"] == (n4 * 4 + n2 * 2) * 16 // 8
    assert mb.mixkvq_map_bytes(KVH, 2, D) == KVH * 2 * D * 2 / 8
    # quantized values: bf16 channels unchanged, others quantized
    k, _ = _kv(n_mid, seed=3)
    out = mb.quant_keys(k, blk)
    assert torch.equal(out[0, :128, :3], k[0, :128, :3])
    assert not torch.equal(out[0, 128:, :3], k[0, 128:, :3])


@pytest.mark.parametrize("beff", [2.3, 2.7])
def test_mixkvq_tiers_hit_target_bits(beff):
    g = torch.Generator().manual_seed(1)
    L, T = 4, 9
    I = torch.rand(L, KVH, D, generator=g)
    S = torch.rand(L, KVH, T, D, generator=g)
    tok = mb.tier_tokens(T * 128 - 48)                 # last tier block partial
    tiers, got = mb.mixkvq_tiers(I, S, tok, beff)
    assert set(tiers.unique().tolist()) == {2, 4, 16}
    assert abs(got - beff) < 0.01
    w = tok[None, None, :, None].expand_as(tiers).double()
    assert abs(float((tiers.double() * w).sum() / w.sum()) - got) < 1e-9
    # half of the extra bits on bf16 channels, half on int4 (within one tier block's tokens)
    extra16 = float((w * (tiers == 16)).sum()) * 14 / float(w.sum())
    extra4 = float((w * (tiers == 4)).sum()) * 2 / float(w.sum())
    assert abs(extra16 - (beff - 2) / 2) < 0.01 and abs(extra4 - (beff - 2) / 2) < 0.01
    # the highest-salience entries get bf16
    A = (I[:, :, None, :] * S).reshape(-1)
    assert tiers.reshape(-1)[A.argmax()] == 16 and tiers.reshape(-1)[A.argmin()] == 2


def test_mixkvq_tiers_at_two_bits_is_uniform_int2():
    S = torch.rand(2, KVH, 3, D)
    tiers, got = mb.mixkvq_tiers(torch.rand(2, KVH, D), S, mb.tier_tokens(384), 2.0)
    assert (tiers == 2).all() and got == 2.0


@pytest.mark.parametrize("beff", [2.3, 2.7])
def test_kush_allocator_budget(beff):
    g = torch.Generator().manual_seed(2)
    L = 3
    err = torch.rand(L, KVH, D, mb.KMAX + 1, generator=g).sort(dim=-1, descending=True).values
    w = torch.rand(L, KVH, D, generator=g) ** 3
    bits = mb.kush_allocate(err, w, beff)
    budget = round(D // 2 * beff)
    assert bits.shape == (L, KVH, D)
    assert (bits[..., : D // 2].sum(-1) == budget).all()
    assert torch.equal(bits[..., : D // 2], bits[..., D // 2:])
    assert bits.min() >= 0 and bits.max() <= mb.KMAX
    assert abs(bits.float().mean(-1) - budget / (D // 2)).max() < 1e-6
    assert abs(budget / (D // 2) - beff) <= 0.5 / (D // 2)


@pytest.mark.parametrize("avg", [2.0, 3.0])
def test_value_allocator_budget_tag_and_floor(avg):
    _, v = _kv(400, seed=4)
    verr = mb.value_error_table(v)
    w = torch.rand(KVH, 400) ** 6
    bits = mb.allocate_values(verr, w, avg, D, min_bits=1)
    assert (bits.sum(-1) <= 400 * (avg - mb.TAG_BITS / D)).all()
    assert bits.min() >= 1 and bits.max() <= mb.VMAX
    vb = mb.value_bytes(bits, D, tagged=True)
    uni = mb.value_bytes(torch.full((KVH, 400), int(avg)), D, tagged=False)
    assert vb["value_codes"] + vb["value_tag"] <= uni["value_codes"] and vb["value_meta"] == uni["value_meta"]


def test_sq_attention_matches_brute_force():
    g = torch.Generator().manual_seed(5)
    hq, kvh, nk, d = 4, 2, 50, 16
    q = torch.randn(hq, 12, d, generator=g)
    k = torch.randn(kvh, nk, d, generator=g)
    pos = torch.arange(nk - 12, nk)
    got = mb.sq_attention(q, k, pos, n_hist=30, chunk=5)
    kk = k.repeat_interleave(hq // kvh, dim=0)
    sc = (q @ kk.transpose(1, 2)) / math.sqrt(d)
    sc = sc.masked_fill(torch.arange(nk)[None, None, :] > pos[None, :, None], float("-inf"))
    ref = sc.softmax(-1).pow(2).sum(1)[:, :30].reshape(kvh, hq // kvh, 30).sum(1)
    assert torch.allclose(got, ref, atol=1e-5)
    c = mb.window_counts(10, 4)
    assert c.tolist() == [4, 4, 4, 4, 4, 4, 4, 3, 2, 1]


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_reciprocal_path_is_multiply_by_rounded_reciprocal(bits):
    """recip=True (the CUDA default) computes the scale as (max - min) * RN(1 / levels), which is what CUDA does
    for kvm.quant's `(max - min) / levels` with a Python int."""
    k, _ = _kv(64, seed=7)
    kb = k.reshape(KVH, 4, 16, D).float()
    mn, mx = kb.amin(-2, keepdim=True), kb.amax(-2, keepdim=True)
    lv = (1 << bits) - 1
    scale = ((mx - mn) * (torch.tensor(1.0) / lv)).clamp(min=1e-5).half().float()
    zero = mn.half().float()
    ref = ((kb - zero) / scale).round().clamp(0, lv) * scale + zero
    assert torch.equal(mb.fake_quant_bits(kb, torch.full((KVH, 4, 1, D), bits), -2, recip=True), ref)


def test_matches_gate_on_cpu():
    k, v = _kv(16 * 50 + 3, seed=8)
    lo, hi = mb.middle(k.shape[1])
    assert mb.matches_gate(k, v, lo, hi) == {2: True, 3: True, 4: True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (run on the GPU node; run_mixbits also checks "
                                                         "every pause's real KV)")
def test_matches_kvm_quant_on_cuda():
    """On CUDA, uniform maps through mixbits equal run_gate's rows (kvm.quant for 2/4 bits, fakequant for 3)."""
    for seed in range(3):
        k, v = _kv(16 * 300 + 9, seed=seed)
        k, v = k.cuda(), v.cuda()
        lo, hi = mb.middle(k.shape[1])
        assert mb.matches_gate(k, v, lo, hi) == {2: True, 3: True, 4: True}


def test_middle_matches_run_gate():
    for P in (100, 8014, 33844):
        lo, hi = mb.middle(P)
        nb = P // 16
        n_recent = min(nb - 1, math.ceil(64 / 16))
        assert (lo, hi) == (16, (nb - n_recent) * 16)
