"""Mixed-precision KV compression for the MixKVQ study: quantizers, bit allocators, byte accounting.

Everything here is pure tensor code (CPU-testable); run_mixbits.py drives it on the gate's pauses.

Layout: one layer's keys or values are (kv_heads, tokens, head_dim), post-RoPE as stored in the cache.
Only the "middle" of the history is compressed: block 0 (16 tokens), the recent window (the last
ceil(64 / 16) blocks) and the partial tail block stay bf16, exactly as in run_gate.

Quantizer (fake_quant_bits): the arithmetic of fakequant.fake_quant (= kvm.quant for 2 and 4 bits), with a bit
width per reduction group instead of one per tensor:
  keys    per channel over 16-token blocks (min/max over the block's tokens), as in the gate;
  values  per token over head_dim.
  16 bits = kept bf16, 0 bits = the group's (min + max) / 2 as fp16, 1 bit = SpeCache's quantizer (as our int1).

Key allocators (bits per channel):
  MixKVQ (arXiv 2512.19206, Sec. 4.2): salience A = I * S per channel, with I = mean |query| after RoPE over the
    history (the running accumulator of App. D.2, read at quantization time = the pause) summed over the query
    heads sharing the KV head (App. D), and S = the channel's range over a 128-token block (their residual length
    R; S = range / (2^B - 1), the constant cancels in a ranking). Three tiers, bf16 / int4 / int2, set by GLOBAL
    percentiles (over every layer, KV head, 128-token block and channel) so the token-weighted average key code
    bits hit the target (2.3 or 2.7), instead of the paper's thresholds (1.44, 0.79), which were tuned on GSM8K
    for R1-Distill models. The paper does not give the split between tiers; we spend half of the bits above int2
    on bf16 channels and half on int4 channels.
  error-only: the same with A = S (the paper's Table 6 ablation).
  Kush's allocator (Experiments/5, cells 13 and 15): per (layer, KV head) dynamic programme over RoPE channel
    pairs (i, i + d/2), 0-6 bits, exactly round(d/2 * avg) bits per head, minimising
    sum(measured rounding error at b bits x query energy), query energy = sum of q^2 (pair sums are the same
    before and after RoPE). One map per pause for the whole middle.

Value allocator (Kush's allocate_values): bits per token 1-6 (floor 1), per (layer, KV head), minimising
sum(measured rounding error x importance) within n * (avg - TAG_BITS / head_dim) bits, so the 3-bit tag per
token and head is paid out of the value budget. Importance = squared attention a token received (past: from the
last W history queries, divided by how many of them could see it; oracle: from the tool output + target).

Bytes (per layer, K + V; summed over layers by the caller):
  pins         bf16, 4 bytes per token per head and channel (K + V)
  key codes    bits x 16 tokens / 8 per (head, 16-token block, channel) below 16 bits
  key meta     fp16 scale + zero (4 bytes) per (head, 16-token block, channel) below 16 bits (0 bits counted too)
  key raw      16 tokens x 2 bytes per bf16 (head, block, channel)
  key map      MixKVQ: 2 bits per channel per (head, 128-token block) (covers the bf16 indices and the int4/int2
               split); Kush: 3 bits per channel pair per head (one map per pause)
  value codes  bits x head_dim / 8 per (head, token); value meta 4 bytes per (head, token)
  value tag    TAG_BITS / 8 per (head, token) when value bits vary per token
For uniform maps the codes + meta equal kvm.quant.block_bytes exactly (tests/test_mixbits.py).
"""

import math

import torch

BLOCK = 16          # quantization group along tokens for keys (the gate's block size)
TIER_BLOCK = 128    # MixKVQ's residual length R: one tier decision per channel per 128 tokens
TAG_BITS = 3        # per-token value bit tag (values 0-6 fit in 3 bits)
KMAX = 6            # Kush's allocator: most bits per key channel
VMAX = 6            # most bits per value token
WEIGHT_FLOOR = 1e-3  # Kush: every token keeps this share of the mean importance
BF16 = 16


# ---------------------------------------------------------------- geometry
def middle(P: int, block: int = BLOCK, recent: int = 64) -> tuple[int, int]:
    """Token range [lo, hi) that is compressed: run_gate's middle blocks (block 0, the recent window and the
    partial tail block stay bf16). hi == lo when there is nothing to compress."""
    nb = P // block
    n_recent = min(nb - 1, math.ceil(recent / block))
    lo, hi = block, max(block, (nb - n_recent) * block)
    return lo, hi


def tier_tokens(n: int, tier: int = TIER_BLOCK) -> torch.Tensor:
    """Token count of each 128-token tier block over n middle tokens (last one partial)."""
    nt = math.ceil(n / tier)
    t = torch.full((nt,), tier, dtype=torch.long)
    if nt:
        t[-1] = n - tier * (nt - 1)
    return t


# ---------------------------------------------------------------- quantizers
def fake_quant_bits(x: torch.Tensor, bits: torch.Tensor, reduce_dim: int, recip: bool | None = None) -> torch.Tensor:
    """fakequant.fake_quant with a bit width per reduction group (`bits` broadcasts to the min/max shape).
    16 = unchanged, 0 = midpoint, 1 = SpeCache's quantizer, >= 2 = KIVI min/max. Returns float32.

    The scale is (max - min) / levels. kvm.quant and fakequant divide by a Python int, which CUDA computes as a
    multiplication by the reciprocal (rounded to float32) and the CPU as a true division; the two can give fp16
    scales 1 ulp apart. To match them bit for bit on either device, `recip` (default: x is on CUDA) multiplies by
    1 / levels instead of dividing."""
    xf = x.float()
    mn = xf.amin(dim=reduce_dim, keepdim=True)
    mx = xf.amax(dim=reduce_dim, keepdim=True)
    b = bits.to(device=xf.device, dtype=torch.float32).expand_as(mn)
    one = b == 1
    lv = torch.where(one, torch.ones_like(b), (torch.exp2(b.clamp(max=15)) - 1).clamp(min=1))
    rng = mx - mn
    recip = xf.is_cuda if recip is None else recip
    div = rng * (1.0 / lv) if recip else rng / lv
    scale = torch.where(one, rng / 2, div).clamp(min=1e-5).half().float()
    zero = torch.where(one, (3 * mn + mx) / 4, mn).half().float()
    q = torch.minimum(((xf - zero) / scale).round().clamp(min=0), lv)
    out = q * scale + zero
    out = torch.where(b == 0, ((mn + mx) / 2).half().float(), out)
    return torch.where(b >= BF16, xf, out)


def quant_keys(k: torch.Tensor, bits_blk: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """k: (kvh, n, d) with n a multiple of `block`; bits_blk: (kvh, n // block, d). Per-channel groups of `block`
    tokens. Returns k's dtype."""
    h, n, d = k.shape
    kb = k.reshape(h, n // block, block, d)
    out = fake_quant_bits(kb, bits_blk[:, :, None, :], reduce_dim=-2)
    return out.reshape(h, n, d).to(k.dtype)


def quant_values(v: torch.Tensor, bits_tok: torch.Tensor) -> torch.Tensor:
    """v: (kvh, n, d); bits_tok: (kvh, n). Per-token groups over head_dim. Returns v's dtype."""
    return fake_quant_bits(v, bits_tok[..., None], reduce_dim=-1).to(v.dtype)


def gate_uniform_layer(k, v, bits: int, lo: int, hi: int):
    """run_gate's uniform row for one layer (kvm.quant for 2/4 bits, fakequant otherwise): roundtrip every full
    16-token block, keep tokens outside [lo, hi) unchanged. The reference compress_layer must match."""
    from experiments.gate.fakequant import roundtrip
    mask = torch.zeros(k.shape[-2], dtype=torch.bool, device=k.device)
    mask[lo:hi] = True
    m = mask[None, :, None]
    return (torch.where(m, roundtrip(k, bits, BLOCK, "key"), k), torch.where(m, roundtrip(v, bits, BLOCK, "value"), v))


def matches_gate(k, v, lo, hi, bits=(2, 3, 4)) -> dict:
    """{bits: True if compress_layer with a uniform map equals run_gate's uniform row bit for bit} for one layer."""
    n = hi - lo
    out = {}
    for b in bits:
        kb = torch.full((k.shape[0], n // BLOCK, k.shape[-1]), b, device=k.device)
        vb = torch.full((k.shape[0], n), b, device=k.device)
        k1, v1 = compress_layer(k, v, lo, hi, kb, vb)
        k2, v2 = gate_uniform_layer(k, v, b, lo, hi)
        out[b] = bool(torch.equal(k1, k2) and torch.equal(v1, v2))
    return out


def compress_layer(k, v, lo, hi, kbits_blk, vbits_tok):
    """Copy of one layer's (k, v) (kvh, P, d) with tokens [lo, hi) quantized by the given maps.
    kbits_blk: (kvh, (hi - lo) // BLOCK, d); vbits_tok: (kvh, hi - lo)."""
    if hi <= lo:
        return k, v
    k2, v2 = k.clone(), v.clone()
    k2[:, lo:hi] = quant_keys(k[:, lo:hi], kbits_blk)
    v2[:, lo:hi] = quant_values(v[:, lo:hi], vbits_tok)
    return k2, v2


# ---------------------------------------------------------------- statistics
def tier_ranges(k_mid: torch.Tensor, tier: int = TIER_BLOCK) -> torch.Tensor:
    """(kvh, n, d) -> (kvh, n_tier_blocks, d): each channel's max - min over each 128-token block."""
    h, n, d = k_mid.shape
    full = (n // tier) * tier
    parts = []
    if full:
        kb = k_mid[:, :full].float().reshape(h, full // tier, tier, d)
        parts.append(kb.amax(dim=2) - kb.amin(dim=2))
    if n > full:
        kt = k_mid[:, full:].float()
        parts.append((kt.amax(dim=1) - kt.amin(dim=1))[:, None])
    return torch.cat(parts, dim=1)


def key_error_table(k_mid: torch.Tensor, max_bits: int = KMAX) -> torch.Tensor:
    """(kvh, n, d) -> (kvh, d, max_bits + 1): mean squared rounding error per channel at 0..max_bits bits
    (16-token per-channel groups, the quantizer used for the row)."""
    h, n, d = k_mid.shape
    kf = k_mid.float()
    out = torch.zeros(h, d, max_bits + 1, device=k_mid.device)
    for b in range(max_bits + 1):
        bb = torch.full((h, n // BLOCK, d), b, device=k_mid.device)
        out[:, :, b] = (quant_keys(k_mid, bb).float() - kf).pow(2).mean(dim=1)
    return out


def value_error_table(v_mid: torch.Tensor, max_bits: int = VMAX) -> torch.Tensor:
    """(kvh, n, d) -> (kvh, n, max_bits + 1): mean squared rounding error per token at 0..max_bits bits."""
    h, n, d = v_mid.shape
    vf = v_mid.float()
    out = torch.zeros(h, n, max_bits + 1, device=v_mid.device)
    for b in range(max_bits + 1):
        bb = torch.full((h, n), b, device=v_mid.device)
        out[:, :, b] = (quant_values(v_mid, bb).float() - vf).pow(2).mean(dim=-1)
    return out


def sq_attention(q: torch.Tensor, k: torch.Tensor, q_pos: torch.Tensor, n_hist: int,
                 chunk: int = 128) -> torch.Tensor:
    """Squared attention received by the first n_hist keys, summed over queries and over the query heads that
    share a KV head (Kush's importance). q: (Hq, nq, d) post-RoPE at absolute positions q_pos (nq,);
    k: (kvh, nk, d) post-RoPE at positions 0..nk-1; causal. Returns (kvh, n_hist) float32."""
    hq, nq, d = q.shape
    kvh, nk, _ = k.shape
    g = hq // kvh
    kf = k.float()
    out = torch.zeros(kvh, n_hist, device=k.device)
    key_pos = torch.arange(nk, device=k.device)
    for s in range(0, nq, chunk):
        qc = q[:, s:s + chunk].float().reshape(kvh, g, -1, d)
        sc = torch.einsum("hgqd,hkd->hgqk", qc, kf) * d ** -0.5
        sc.masked_fill_(key_pos[None, :] > q_pos[s:s + chunk, None].to(k.device), float("-inf"))
        a = sc.softmax(dim=-1)
        out += a[..., :n_hist].pow(2).sum(dim=(1, 2))
        del sc, a
    return out


def window_counts(P: int, W: int, device=None) -> torch.Tensor:
    """How many of the last W history queries (positions P - W .. P - 1) can see each of the P tokens."""
    j = torch.arange(P, device=device)
    return torch.where(j < P - W, torch.full_like(j, W), P - j).float()


# ---------------------------------------------------------------- allocators
def mixkvq_tiers(I: torch.Tensor | None, S: torch.Tensor, tok: torch.Tensor, beff: float):
    """Global percentile tiers. I: (L, kvh, d) mean |q| or None (error-only); S: (L, kvh, T, d) ranges;
    tok: (T,) tokens per tier block. Returns (tiers (L, kvh, T, d) in {16, 4, 2}, achieved average code bits).
    Half of the code bits above int2 go to bf16 channels (14 extra bits each), half to int4 channels (2 extra)."""
    A = S if I is None else I[:, :, None, :] * S
    w = tok.to(device=A.device, dtype=torch.float64)[None, None, :, None].expand_as(A).reshape(-1)
    order = A.reshape(-1).double().argsort(descending=True, stable=True)
    cw = w[order].cumsum(0)
    total = float(w.sum())
    extra = (beff - 2.0) * total
    n16 = int(torch.searchsorted(cw, torch.tensor(extra / 2 / 14, dtype=torch.float64, device=cw.device),
                                 right=True))
    got16 = float(cw[n16 - 1]) if n16 else 0.0
    t4 = (extra - 14 * got16) / 2
    n4 = int(torch.searchsorted(cw, torch.tensor(got16 + t4, dtype=torch.float64, device=cw.device), right=True))
    flat = torch.full((A.numel(),), 2, dtype=torch.long, device=A.device)
    flat[order[:n16]] = 16
    flat[order[n16:max(n16, n4)]] = 4
    tiers = flat.view(A.shape)
    achieved = float((tiers.double().reshape(-1) * w).sum() / total)
    return tiers, achieved


def expand_tiers(tiers_l: torch.Tensor, n_mid: int) -> torch.Tensor:
    """(kvh, T, d) tier map of one layer -> (kvh, n_mid // BLOCK, d) per 16-token block."""
    nb = n_mid // BLOCK
    idx = torch.arange(nb, device=tiers_l.device) // (TIER_BLOCK // BLOCK)
    return tiers_l[:, idx]


def kush_allocate(err: torch.Tensor, weight: torch.Tensor | None, avg_bits: float,
                  min_bits: int = 0, max_bits: int = KMAX) -> torch.Tensor:
    """Kush's key allocator (Experiments/5 cell 13), budget round(d/2 * avg_bits) bits per head.
    err: (L, kvh, d, max_bits + 1); weight: (L, kvh, d) or None. Returns (L, kvh, d) bits."""
    d = err.shape[2]
    P = d // 2
    cost = (err[:, :, :P] + err[:, :, P:]).double()
    if weight is not None:
        cost = cost * (weight[:, :, :P] + weight[:, :, P:]).double()[..., None]
    cost = cost / cost.amax(dim=(2, 3), keepdim=True).clamp(min=1e-300)
    L, H, _, C = cost.shape
    budget = int(round(P * avg_bits))
    assert P * min_bits <= budget <= P * max_bits
    INF = 1e18
    best = torch.full((L, H, budget + 1), INF, dtype=torch.float64, device=cost.device)
    best[..., 0] = 0
    choice = torch.zeros((P, L, H, budget + 1), dtype=torch.long, device=cost.device)
    for p in range(P):
        new = torch.full_like(best, INF)
        arg = torch.zeros_like(choice[0])
        for c in range(min_bits, min(C, budget + 1)):
            cand = torch.full_like(best, INF)
            cand[..., c:] = best[..., :budget + 1 - c] + cost[:, :, p, c][..., None]
            better = cand < new
            new = torch.where(better, cand, new)
            arg = torch.where(better, torch.full_like(arg, c), arg)
        best = new
        choice[p] = arg
    left = torch.full((L, H), budget, dtype=torch.long, device=cost.device)
    bits = torch.zeros((L, H, P), dtype=torch.long, device=cost.device)
    for p in reversed(range(P)):
        c = choice[p].gather(-1, left[..., None]).squeeze(-1)
        bits[:, :, p] = c
        left = left - c
    assert (left == 0).all() and (bits.sum(-1) == budget).all()
    return torch.cat([bits, bits], dim=-1)


def allocate_values(verr: torch.Tensor, weight: torch.Tensor | None, avg_bits: float, head_dim: int,
                    min_bits: int = 1) -> torch.Tensor:
    """Kush's value allocator (Experiments/5 cell 15) for one layer. verr: (kvh, n, C); weight: (kvh, n).
    Returns (kvh, n) bits in [min_bits, C - 1] with sum <= n * (avg_bits - TAG_BITS / head_dim) per head."""
    cost = verr.double()
    n = cost.shape[1]
    if weight is not None:
        w = weight.double()
        w = w + WEIGHT_FLOOR * w.mean(dim=-1, keepdim=True)
        cost = cost * w[..., None]
    cost = cost / cost.sum(dim=(1, 2), keepdim=True).clamp(min=1e-300) * n
    levels = torch.arange(cost.shape[2], dtype=torch.float64, device=cost.device)
    budget = n * (avg_bits - TAG_BITS / head_dim)
    if min_bits > 0:
        cost = cost.clone()
        cost[..., :min_bits] = float("inf")

    def pick(log_price):
        price = (10.0 ** log_price)[..., None, None]
        return (cost + price * levels).argmin(dim=-1)

    low = torch.full(cost.shape[:1], -15.0, dtype=torch.float64, device=cost.device)
    high = torch.full(cost.shape[:1], 8.0, dtype=torch.float64, device=cost.device)
    for _ in range(36):
        mid = (low + high) / 2
        ok = pick(mid).sum(-1) <= budget
        high = torch.where(ok, mid, high)
        low = torch.where(ok, low, mid)
    bits = pick(high)
    assert (bits.sum(-1) <= budget).all()
    return bits


# ---------------------------------------------------------------- bytes
def key_bytes(bits_blk: torch.Tensor, block: int = BLOCK) -> dict:
    """Bytes of one layer's compressed keys. bits_blk: (kvh, n_blocks, d) with values 0..6 or 16."""
    q = bits_blk < BF16
    return {"key_codes": int((bits_blk * q).sum()) * block // 8,
            "key_meta": int(q.sum()) * 4,
            "key_raw": int((~q).sum()) * block * 2}


def value_bytes(bits_tok: torch.Tensor, head_dim: int, tagged: bool) -> dict:
    """Bytes of one layer's compressed values. bits_tok: (kvh, n)."""
    out = {"value_codes": int(bits_tok.sum()) * head_dim // 8, "value_meta": bits_tok.numel() * 4}
    out["value_tag"] = bits_tok.numel() * TAG_BITS / 8 if tagged else 0.0
    return out


def mixkvq_map_bytes(kvh: int, n_tier: int, head_dim: int) -> float:
    """MixKVQ tier map of one layer: 2 bits per channel per (head, 128-token block)."""
    return kvh * n_tier * head_dim * 2 / 8


def kush_map_bytes(kvh: int, head_dim: int) -> float:
    """Kush's bit map of one layer: 3 bits per channel pair per head, one map per pause."""
    return kvh * (head_dim // 2) * 3 / 8


def pin_bytes(P: int, lo: int, hi: int, kvh: int, head_dim: int) -> int:
    """bf16 bytes of one layer's uncompressed tokens (K + V)."""
    return (P - (hi - lo)) * kvh * head_dim * 2 * 2


def bf16_bytes(P: int, kvh: int, head_dim: int) -> int:
    return P * kvh * head_dim * 2 * 2
