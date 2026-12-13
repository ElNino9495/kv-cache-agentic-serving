"""MixKVQ study: query-aware mixed-precision KV reload on the gate's 31 pauses (Llama-3.1-8B).

For each pause (history, tool output, next agent message) of results/gate/samples.csv:
  1. Prefill the history in bf16 while recording, per layer, the queries after RoPE: |q| and q^2 sums per channel
     over every history query (MixKVQ's I and Kush's query energy) and the last --past-window queries themselves.
  2. Past attention: squared attention each history token received from those last W queries, divided by how many
     of them could see it (timed: this is the one statistic computed at pause time rather than online).
  3. bf16 reference: rebuild the cache, prefill the tool output in bf16 and teacher-force the target (sdpa), recording
     the tool-output and target queries for the oracle (squared attention they give each history token).
  4. Every row below: compress the middle of the history (block 0, the last 64 tokens and the partial tail block stay
     bf16, as in run_gate), prefill the tool output in bf16 on top, teacher-force the same target, and compare with
     the reference: dNLL (mean NLL - reference), KL(reference || row) per target token averaged, top-1 agreement.

Rows (fixed before the run; mixbits.py has the exact algorithms):
  uniform_bf16           control: lossless reload, dNLL must be exactly 0
  noise_ctrl             the bf16 reference recomputed with eager attention (equal in exact arithmetic)
  uniform_int{2,3,4}     every middle token at b bits (keys per channel, values per token), as in the gate
  mixkvq_k2.3, _k2.7     MixKVQ keys (A = I x S, global percentile tiers bf16/int4/int2 at 2.3 / 2.7 average key
                         bits), values uniform int2 (as in the paper)
  erronly_k2.3, _k2.7    the same tiers from S alone (the paper's error-only ablation)
  kushdp_k2.3, _k2.7     Kush's key allocator (0-6 bits per channel pair from query energy x rounding error),
                         values uniform int2
  mixkvq_k2.3_vpast      mixkvq_k2.3 keys + per-token value bits from past attention (1-6 bits, 1-bit floor,
                         3-bit tag paid from the int2 value budget)
  mixkvq_k2.3_voracle    the same with the oracle attention (bits from the real future; offline only)

Row set "split" (--rows split; R5): uniform rows + mixkvq_k2.3 rerun in the same job, and the best-case value bits
split by the source of the attention (MixKVQ@2.3 keys, 1-6 value bits, 1-bit floor, same byte budget):
  mixkvq_k2.3_vtool      (a) bits from the tool-output queries' attention only. The cache stays EXACT during the
                         pause; the tool output is prefilled on it, its queries' attention picks the value bits, then
                         the history is compressed and the reply runs on compressed history + the exact tool-output
                         KV. Timed as after_tool_ms = attention collection + allocation + quantization (delays the
                         first reply token; nothing is offloaded during the pause).
  mixkvq_k2.3_vtarget    (b) bits from the target queries only (the future; offline only), old mode
  mixkvq_k2.3_voracle    (a) + (b) attention combined, old mode (as in the first job)
  mixkvq_k2.3_v2_exactpf diagnostic, in no rule: (a)'s mode with uniform int2 values, to separate the effect of the
                         exact tool-output prefill from the effect of the value bits
"Old mode" = the tool output is prefilled on the compressed history, as in every other row.

Row set "guess" (--rows guess; R6-R8): Kush's guesser (Experiments/5) ported to the 8B, which guesses for itself.
During the pause, starting from the exact bf16 history cache, it writes N_GUESS = 4 guesses of GUESS_LEN = 32
tokens (top-p 0.95): 2 start with the tool header (imagine the tool output), 2 with the assistant header (imagine the
next message); it never sees the real tool output. The guesses run one after another on the shared history (each
appends to its own copy; the history is never repeated 4x). Squared attention from the 32 sampled tokens' queries over
the history (summed over guesses) is the guess signal. All rows: MixKVQ@2.3 keys, 1-6 value bits, 1-bit floor, the
same byte budget; every row is rerun in this job, all in old mode.
  mixkvq_k2.3_vpast          past attention (as in the first job)
  mixkvq_k2.3_vguess         guesser attention only
  mixkvq_k2.3_vpastguess     Kush's final method: share(past) + share(guess), share = per (layer, KV head) over the
                             middle tokens
  mixkvq_k2.3_vpastguess_s1  the same with guesser seed 1 (diagnostic, in no rule: how much sampling moves it)
  mixkvq_k2.3_voracle        best case: tool-output + target attention (offline only)
Bit agreement with the best case (share of middle tokens with the same value bits, mean |bit difference|) goes to
samples.csv with the 1-bit floor on both sides and, as in Kush's table, without it (0-6 bits on both sides).
Guess texts go to guesses.jsonl.
Every pause first checks that uniform maps through mixbits equal run_gate's uniform rows bit for bit on that
pause's KV (kvm.quant for 2/4 bits, fakequant for 3) and stops the job otherwise.

Timing (per pause, per row; CUDA only, plain PyTorch, no packed formats or custom kernels, so upper bounds):
  past_attn_ms   past attention from the last W queries (vpast / vpastguess rows)
  guess_ms       the guesser: 4 x 32-token generation on the exact cache + its squared attention (guess rows)
  alloc_ms       the row's bit allocation (tier search / dynamic programme / value bisection, incl. error tables)
  quant_ms       quantize + dequantize the middle of every layer and write the reload cache (unfused)
  offload_ms     device -> pinned host copy of the row's compressed bytes
  reload_ms      pinned host -> device copy of the same bytes (after the pause; on the critical path regardless)
  pack_int2_ms   kvm.quant packing of the middle at int2 (uniform_int2 row only, a reference for real packing)
  pause_work_ms  past_attn + guess + alloc + quant + offload: the work that has to finish inside the tool pause
Each pause's recorded tool-call duration (pause_s) comes from the recording's timestamps (see summary.md); all 719
recorded pauses go to pauses_all.csv.

Outputs (--out-dir, default results/gate_mixkvq/<model>-<real|self-T0.7>): metrics.csv (pause x row), samples.csv,
pauses_all.csv; summary.md from summarize_mixbits.

    cd 08_Bit_Allocation_8B
    python -m experiments.gate.run_mixbits --estimate-memory                   # peak-memory estimate, no weights
    python -m experiments.gate.run_mixbits --tiny --max-samples 1 --device cpu  # CPU smoke (random 2-layer model)
    CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_mixbits              # real targets
    CUDA_VISIBLE_DEVICES=0 python -m experiments.gate.run_mixbits --target-source self   # run 4's T=0.7 targets
    python -m experiments.gate.summarize_mixbits --dir results/gate_mixkvq/llama-3.1-8b-instruct-real
"""

import argparse
import csv
import json
import math
import time
import zlib
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.llama import modeling_llama as ml

from experiments.gate import data
from experiments.gate import mixbits as mb
from experiments.gate.run_gate import _append, load_model, model_slug, read_pauses
from kvm.quant import KEY_REDUCE_DIM, VALUE_REDUCE_DIM, quantize

ROOT = Path(__file__).resolve().parents[2]
SELF_TARGETS = ROOT / "results" / "gate_fetch" / "llama-3.1-8b-instruct-base1-pf128-self-T0.7" / "self_targets.jsonl"
KEY_BITS = (2.3, 2.7)
UNIFORM = ["uniform_bf16", "noise_ctrl", "uniform_int2", "uniform_int3", "uniform_int4"]
ROW_SETS = {
    # first MixKVQ job (R1-R4)
    "study": (UNIFORM + [f"{a}_k{b}" for a in ("mixkvq", "erronly", "kushdp") for b in KEY_BITS]
              + ["mixkvq_k2.3_vpast", "mixkvq_k2.3_voracle"]),
    # split job (R5): the best-case value bits split by the source of the attention
    "split": UNIFORM + ["mixkvq_k2.3", "mixkvq_k2.3_vtool", "mixkvq_k2.3_vtarget", "mixkvq_k2.3_voracle",
                        "mixkvq_k2.3_v2_exactpf"],
    # guess job (R6-R8): Kush's guesser on the 8B vs past attention and the best case
    "guess": UNIFORM + ["mixkvq_k2.3", "mixkvq_k2.3_vpast", "mixkvq_k2.3_vguess", "mixkvq_k2.3_vpastguess",
                        "mixkvq_k2.3_vpastguess_s1", "mixkvq_k2.3_voracle"],
}
PAST_ROWS = ("mixkvq_k2.3_vpast", "mixkvq_k2.3_vpastguess", "mixkvq_k2.3_vpastguess_s1")
GUESS_SEED = {"mixkvq_k2.3_vguess": 0, "mixkvq_k2.3_vpastguess": 0, "mixkvq_k2.3_vpastguess_s1": 1}
N_GUESS, GUESS_LEN, TOP_P = 4, 32, 0.95     # Kush's Experiments/5 settings
TOOL_HEADER = "<|start_header_id|>ipython<|end_header_id|>\n\n"   # data.LLAMA3's tool role

# rows compressed after the tool output is prefilled on the exact cache (the cache stays exact during the pause)
AFTER_TOOL = ("mixkvq_k2.3_vtool", "mixkvq_k2.3_v2_exactpf")
CHUNK = 2048            # prefill chunk (sdpa), as run_gate
EAGER_CHUNK = 256       # noise_ctrl prefill chunk (eager materialises attention)
MOVE_CHUNK = 256 << 20  # bytes per copy in the offload / reload timing


# ---------------------------------------------------------------- recordings
def recorded_pauses(instances, raw_dir: Path = data.DATA_DIR / "raw") -> dict:
    """{(instance_id, turn): seconds}: tool message timestamp - preceding assistant message timestamp, paired the
    way data.conversation pairs them (turn k = the k-th assistant -> tool pair)."""
    out = {}
    for inst in instances:
        path = raw_dir / f"{inst}.traj.json"
        if not path.exists():
            data.prepare(inst)
        msgs = json.loads(path.read_text(encoding="utf-8"))["messages"]
        k, pending = 0, None
        for m in msgs:
            if m.get("role") == "assistant":
                pending = (m.get("extra") or {}).get("timestamp")
            elif m.get("role") == "tool" and isinstance(m.get("content"), str) and pending is not None:
                k += 1
                ts = (m.get("extra") or {}).get("timestamp")
                out[(inst, k)] = (ts - pending) if ts is not None else float("nan")
                pending = None
    return out


def load_self_targets(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[(r["instance_id"], int(r["turn"]))] = r
    return out


# ---------------------------------------------------------------- model helpers
def tiny_model(tok, device):
    """Random 2-layer Llama with the real tokenizer's vocabulary, for CPU smoke runs."""
    import transformers
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=65536,
                                   rope_theta=500000.0)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()


class QCapture:
    """Records queries after RoPE for every layer: per-channel |q| and q^2 sums (grouped by KV head) and the queries
    at absolute positions >= keep_from. Positions start at `start` and advance with each forward."""

    def __init__(self, model, start: int, keep_from: int, stats: bool):
        cfg = model.config
        self.layers = model.model.layers
        self.L, self.hq, self.kvh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.hq
        dev = next(model.parameters()).device
        self.pos, self.keep_from, self.stats = [start] * self.L, keep_from, stats
        self.kept = [[] for _ in range(self.L)]
        self.absq = torch.zeros(self.L, self.kvh, self.d, device=dev) if stats else None
        self.q2 = torch.zeros(self.L, self.kvh, self.d, device=dev) if stats else None
        self.count = 0
        self.pe = [None] * self.L
        self.handles = []

    def _pre(self, i):
        def hook(module, args, kwargs):
            self.pe[i] = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
        return hook

    def _q(self, i):
        def hook(module, inp, out):
            b, n, _ = out.shape
            q = out.view(b, n, self.hq, self.d).transpose(1, 2)
            cos, sin = self.pe[i]
            q = ml.apply_rotary_pos_emb(q, q, cos, sin)[0][0]          # (hq, n, d)
            if self.stats:
                qf = q.float().reshape(self.kvh, self.hq // self.kvh, n, self.d)
                self.absq[i] += qf.abs().sum(dim=(1, 2))
                self.q2[i] += qf.pow(2).sum(dim=(1, 2))
                if i == 0:
                    self.count += n
            keep = max(0, self.keep_from - self.pos[i])
            if keep < n:
                self.kept[i].append(q[:, keep:].clone())
            self.pos[i] += n
        return hook

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._pre(i), with_kwargs=True))
            self.handles.append(layer.self_attn.q_proj.register_forward_hook(self._q(i)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def queries(self, i):
        return torch.cat(self.kept[i], dim=1) if self.kept[i] else None


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timed(device, fn):
    sync(device)
    t0 = time.perf_counter()
    out = fn()
    sync(device)
    return out, (time.perf_counter() - t0) * 1000


def prefill(model, ids, cache=None, chunk=CHUNK):
    last = None
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        last = out.logits[:, -1].float()
    return cache, last


def make_cache(layers):
    cache = DynamicCache()
    for i, (k, v) in enumerate(layers):
        cache.update(k, v, i)
    return cache


def sample_top_p(logits, p, gen):
    """Kush's sampler: keep the smallest set of tokens whose probability reaches p, sample from it. (1, V) -> (1, 1)."""
    probs = torch.softmax(logits.float(), dim=-1)
    sp, order = probs.sort(dim=-1, descending=True)
    sp[sp.cumsum(dim=-1) - sp > p] = 0
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen)
    return order.gather(-1, pick)


def guess_seed(instance_id, turn_no, seed):
    return (seed * 1000003 + zlib.crc32(f"{instance_id}:{turn_no}".encode())) % (2 ** 63)


def guess_attention(model, K16, V16, prompts, seed, dev, n_tok=GUESS_LEN, top_p=TOP_P):
    """Kush's guesser: for each prompt (1, m), starting from the exact history cache (K16 / V16, not modified),
    sample n_tok tokens and record the squared attention their queries give each history token. Returns
    ((L, kvh, P) summed over prompts, generation ms, attention ms, [sampled token ids per prompt])."""
    L, P = len(K16), K16[0].shape[2]
    gen = torch.Generator(device=dev).manual_seed(seed)
    total, gen_ms, att_ms, toks = None, 0.0, 0.0, []
    for prompt in prompts:
        m = prompt.shape[1]

        def generate():
            with QCapture(model, start=P, keep_from=P + m, stats=False) as cap:
                cache = make_cache((K16[i], V16[i]) for i in range(L))
                out = model(input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache, lg = out.past_key_values, out.logits[:, -1]
                words = []
                for _ in range(n_tok):
                    w = sample_top_p(lg, top_p, gen)
                    words.append(w)
                    out = model(input_ids=w, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache, lg = out.past_key_values, out.logits[:, -1]
            return cache, cap, words
        (cache, cap, words), ms = timed(dev, generate)
        gen_ms += ms
        pos = torch.arange(P + m, P + m + n_tok, device=dev)
        a, ms = timed(dev, lambda: torch.stack(
            [mb.sq_attention(cap.queries(i), cache.layers[i].keys[0], pos, P) for i in range(L)]))
        att_ms += ms
        total = a if total is None else total + a
        toks.append(torch.cat(words, dim=1)[0].tolist())
        del cache, cap
    return total, gen_ms, att_ms, toks


def share(w):
    """Each (layer, KV head)'s weights as shares of their sum over the tokens (Kush's `share`)."""
    return w / w.sum(dim=-1, keepdim=True).clamp(min=1e-30)


def turn(model, cache, fresh, tgt, chunk=CHUNK):
    """Prefill the tool output on top of `cache`, teacher-force the target. Returns (log-probs (T, V), cache)."""
    cache, last = prefill(model, fresh, cache, chunk)
    out = model(input_ids=tgt, past_key_values=cache, use_cache=True)
    logits = torch.cat([last, out.logits[0, :-1].float()])
    return torch.log_softmax(logits, dim=-1), out.past_key_values


class Mover:
    """Times device <-> pinned-host copies of n bytes (chunked through one pinned buffer and one device buffer)."""

    def __init__(self, device, sources):
        self.ok = torch.device(device).type == "cuda"
        if self.ok:
            self.device = device
            self.host = torch.empty(MOVE_CHUNK, dtype=torch.uint8, pin_memory=True)
            self.dev = torch.empty(MOVE_CHUNK, dtype=torch.uint8, device=device)
            self.src = [t.reshape(-1).view(torch.uint8) for t in sources]

    def _chunks(self, nbytes):
        left = int(nbytes)
        while left > 0:
            for s in self.src:
                for off in range(0, s.numel(), MOVE_CHUNK):
                    n = min(MOVE_CHUNK, s.numel() - off, left)
                    yield s[off:off + n], n
                    left -= n
                    if left <= 0:
                        return

    def offload(self, nbytes):
        if not self.ok:
            return float("nan")
        _, ms = timed(self.device, lambda: [self.host[:n].copy_(c, non_blocking=True) for c, n in self._chunks(nbytes)])
        return ms

    def reload(self, nbytes):
        if not self.ok:
            return float("nan")
        _, ms = timed(self.device, lambda: [self.dev[:n].copy_(self.host[:n], non_blocking=True)
                                            for _, n in self._chunks(nbytes)])
        return ms


# ---------------------------------------------------------------- memory estimate
def estimate_peak(n_params, L, hq, kvh, d, vocab, P, F, T, W):
    """Bytes at the peak of one pause (weights, bf16 history, captured queries, one reload cache, temporaries)."""
    kv = lambda n: L * kvh * n * d * 2 * 2
    weights = n_params * 2
    qwin = L * hq * min(W, P) * d * 2
    qft = L * hq * (F + T) * d * 2
    attn_tmp = 3 * kvh * (hq // kvh) * 128 * (P + F + T) * 4                    # sq_attention chunk
    eager_tmp = 2 * hq * max(EAGER_CHUNK, T) * (P + F + T) * 4                  # noise_ctrl
    quant_tmp = 8 * kvh * P * d * 4                                              # fake_quant_bits temporaries
    tables = L * kvh * P * (mb.VMAX + 1) * 4 + L * kvh * P * 8                   # value error table + value maps
    logits = 3 * T * vocab * 4
    acts = CHUNK * (4096 * 2 * 6 + 14336 * 2 * 3)                                # one prefill chunk (8B shapes)
    phase_ref = kv(P + F + T) + qft + attn_tmp
    phase_rows = kv(P + F + T) + max(quant_tmp, eager_tmp) + logits + MOVE_CHUNK
    return weights + kv(P) + qwin + tables + max(phase_ref, phase_rows) + acts + (1 << 30)


# ---------------------------------------------------------------- one pause
@torch.no_grad()
def run_pause(model, s, args, dev, mover_host):
    cfg = model.config
    L, hq, kvh = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // hq
    ROWS = ROW_SETS[args.rows]
    hist = torch.tensor([s["hist_ids"]], device=dev)
    fresh = torch.tensor([s["fresh_ids"]], device=dev)
    tgt = torch.tensor([s["target_ids"]], device=dev)
    P, F, T = hist.shape[1], fresh.shape[1], tgt.shape[1]
    lo, hi = mb.middle(P, recent=args.recent)
    n_mid = hi - lo
    need_past = any(r in PAST_ROWS for r in ROWS)
    seeds = sorted({GUESS_SEED[r] for r in ROWS if r in GUESS_SEED})
    need_kush = any(r.startswith("kushdp") for r in ROWS)
    W = min(args.past_window, P) if need_past else 0
    info = {}

    # 1. history prefill with query capture
    with QCapture(model, start=0, keep_from=P - W, stats=True) as cap:
        cache, _ = prefill(model, hist)
    K16 = [layer.keys for layer in cache.layers]
    V16 = [layer.values for layer in cache.layers]
    del cache
    I = cap.absq / max(cap.count, 1)
    q2 = cap.q2

    # uniform maps through mixbits must equal run_gate's uniform rows (kvm.quant / fakequant) on this pause's KV
    for i in range(L):
        ok = mb.matches_gate(K16[i][0], V16[i][0], lo, hi)
        if not all(ok.values()):
            raise SystemExit(f"{s['instance_id']} t{s['turn']} layer {i}: uniform maps differ from run_gate's rows "
                             f"{ok}; mixbits no longer matches kvm.quant / fakequant")
    info["kvm_match"] = True

    # 2. past attention (timed; study rows only)
    past = None
    info["past_attn_ms"] = float("nan")
    if need_past:
        pos_w = torch.arange(P - W, P, device=dev)
        cnt = mb.window_counts(P, W, device=dev)

        def past_fn():
            return torch.stack([mb.sq_attention(cap.queries(i), K16[i][0], pos_w, P) / cnt for i in range(L)])
        past, info["past_attn_ms"] = timed(dev, past_fn)
    del cap

    # 2b. the guesser (guess rows): runs during the pause on the exact history cache
    guess = {}
    for sd in seeds:
        g, gms, ams, toks = guess_attention(model, K16, V16, args.guess_prompts,
                                            guess_seed(s["instance_id"], s["turn"], sd), dev)
        guess[sd] = g
        info[f"guess_gen_ms_s{sd}"], info[f"guess_attn_ms_s{sd}"] = gms, ams
        info.setdefault("guess_tokens", {})[sd] = toks

    # 3. bf16 reference (tool output prefilled on the exact cache) + its queries' attention, split by source
    with QCapture(model, start=P, keep_from=P, stats=False) as capo:
        ref_lp, ref_cache = turn(model, make_cache((K16[i], V16[i]) for i in range(L)), fresh, tgt)
    Qo = [capo.queries(i) for i in range(L)]
    refK = [ref_cache.layers[i].keys[0] for i in range(L)]
    pos_tool = torch.arange(P, P + F, device=dev)
    pos_tgt = torch.arange(P + F, P + F + T, device=dev)
    tool_att, info["tool_attn_ms"] = timed(dev, lambda: torch.stack(
        [mb.sq_attention(Qo[i][:, :F], refK[i], pos_tool, P) for i in range(L)]))
    tgt_att = torch.stack([mb.sq_attention(Qo[i][:, F:], refK[i], pos_tgt, P) for i in range(L)])
    oracle = tool_att + tgt_att
    # tool-output KV from the exact prefill (rows compressed after the tool returns keep it)
    toolkv = ([(ref_cache.layers[i].keys[:, :, P:P + F].clone(), ref_cache.layers[i].values[:, :, P:P + F].clone())
               for i in range(L)] if any(r in AFTER_TOOL for r in ROWS) else None)
    del ref_cache, capo, Qo, refK
    tgt_ids = tgt[0, :, None]
    ref_nll = -ref_lp.gather(1, tgt_ids).squeeze(1)
    ref_top = ref_lp.argmax(-1)
    ref_p = ref_lp.exp()

    def score(lp):
        nll = -lp.gather(1, tgt_ids).squeeze(1)
        return {"delta_nll": (nll.mean() - ref_nll.mean()).item(),
                "kl": (ref_p * (ref_lp - lp)).sum(-1).mean().item(),
                "top1_agree": (lp.argmax(-1) == ref_top).float().mean().item()}

    # 4. allocations (timed)
    kmid = [K16[i][0][:, lo:hi] for i in range(L)]
    vmid = [V16[i][0][:, lo:hi] for i in range(L)]
    tok = mb.tier_tokens(n_mid).to(dev)
    n_tier = tok.numel()
    S, s_ms = timed(dev, lambda: torch.stack([mb.tier_ranges(kmid[i]) for i in range(L)]))
    tiers, alloc_ms, kbits_got = {}, {}, {}
    for b in KEY_BITS:
        (tiers[f"mixkvq_k{b}"], kbits_got[f"mixkvq_k{b}"]), ms = timed(dev, lambda: mb.mixkvq_tiers(I, S, tok, b))
        alloc_ms[f"mixkvq_k{b}"] = s_ms + ms
        (tiers[f"erronly_k{b}"], kbits_got[f"erronly_k{b}"]), ms = timed(dev, lambda: mb.mixkvq_tiers(None, S, tok, b))
        alloc_ms[f"erronly_k{b}"] = s_ms + ms
    kush = {}
    info["kerr_ms"] = float("nan")
    if need_kush:
        kerr, info["kerr_ms"] = timed(dev, lambda: torch.stack([mb.key_error_table(kmid[i]) for i in range(L)]))
        for b in KEY_BITS:
            kush[b], ms = timed(dev, lambda: mb.kush_allocate(kerr, q2, b))
            alloc_ms[f"kushdp_k{b}"] = info["kerr_ms"] + ms
            kbits_got[f"kushdp_k{b}"] = kush[b].float().mean().item()
        del kerr
    verr, verr_ms = timed(dev, lambda: [mb.value_error_table(vmid[i]) for i in range(L)])
    weights = {"mixkvq_k2.3_vpast": past, "mixkvq_k2.3_voracle": oracle, "mixkvq_k2.3_vtool": tool_att,
               "mixkvq_k2.3_vtarget": tgt_att}

    def past_plus_guess(g):
        w = torch.zeros_like(g)
        w[..., lo:hi] = share(past[..., lo:hi]) + share(g[..., lo:hi])
        return w
    for row, sd in GUESS_SEED.items():
        if row in ROWS:
            weights[row] = guess[sd] if row == "mixkvq_k2.3_vguess" else past_plus_guess(guess[sd])
    vbits = {}
    for name, wsrc in weights.items():
        if name not in ROWS:
            continue
        vbits[name], ms = timed(dev, lambda: [mb.allocate_values(verr[i], wsrc[i][:, lo:hi], 2.0, d) for i in range(L)])
        alloc_ms[name] = alloc_ms["mixkvq_k2.3"] + verr_ms + ms
    for name in [r for r in ROWS if r.startswith("mixkvq_k2.3_")]:
        tiers[name], kbits_got[name] = tiers["mixkvq_k2.3"], kbits_got["mixkvq_k2.3"]
        alloc_ms.setdefault(name, alloc_ms["mixkvq_k2.3"])
    # bit agreement with the best case (guess job): with the 1-bit floor on both sides, and without (Kush's table)
    if seeds and "mixkvq_k2.3_voracle" in vbits:
        srcs = [r for r in ("mixkvq_k2.3_vpast", "mixkvq_k2.3_vguess", "mixkvq_k2.3_vpastguess") if r in vbits]
        nof = {r: [mb.allocate_values(verr[i], weights[r][i][:, lo:hi], 2.0, d, min_bits=0) for i in range(L)]
               for r in srcs + ["mixkvq_k2.3_voracle"]}
        for tag, mp in (("floor", vbits), ("nofloor", nof)):
            ref = mp["mixkvq_k2.3_voracle"]
            for r in srcs:
                diff = torch.stack([(mp[r][i].float() - ref[i].float()).abs() for i in range(L)])
                short = r.replace("mixkvq_k2.3_", "")
                info[f"agree_{tag}_{short}"] = float((diff == 0).float().mean())
                info[f"bitsoff_{tag}_{short}"] = float(diff.mean())
        del nof
    del verr
    info.update(s_ms=s_ms, verr_ms=verr_ms)

    # per-row maps and bytes
    nb = n_mid // mb.BLOCK
    full = lambda b, shape: torch.full(shape, b, dtype=torch.uint8, device=dev)

    def maps(row):
        if row.startswith("uniform_int"):
            b = int(row[-1])
            return (lambda i: full(b, (kvh, nb, d))), (lambda i: full(b, (kvh, n_mid))), 0.0, False
        if row.startswith("kushdp"):
            kb = kush[float(row.split("_k")[1])]
            return ((lambda i: kb[i][:, None, :].expand(kvh, nb, d)), (lambda i: full(2, (kvh, n_mid))),
                    mb.kush_map_bytes(kvh, d), False)
        tmap = tiers[row]
        vfn = (lambda i: vbits[row][i]) if row in vbits else (lambda i: full(2, (kvh, n_mid)))
        return (lambda i: mb.expand_tiers(tmap[i], n_mid)), vfn, mb.mixkvq_map_bytes(kvh, n_tier, d), row in vbits

    bf16_total = mb.bf16_bytes(P, kvh, d) * L
    pins = mb.pin_bytes(P, lo, hi, kvh, d) * L

    rows = []
    base = {"instance_id": s["instance_id"], "turn": s["turn"], "hist_len": P, "fresh_len": F, "target_len": T,
            "n_mid": n_mid, "pause_s": s["pause_s"], "target_source": args.target_source}
    for row in ROWS:
        r = {**base, "row": row, "past_attn_ms": 0.0, "guess_ms": 0.0, "alloc_ms": 0.0, "pack_int2_ms": float("nan"),
             "after_tool_ms": float("nan"), "mode": "after_tool" if row in AFTER_TOOL else "pause"}
        if row in ("uniform_bf16", "noise_ctrl"):
            if row == "noise_ctrl":
                model.set_attn_implementation("eager")
            cache, ms = timed(dev, lambda: make_cache((K16[i], V16[i]) for i in range(L)))
            lp, _ = turn(model, cache, fresh, tgt, EAGER_CHUNK if row == "noise_ctrl" else CHUNK)
            model.set_attn_implementation("sdpa")
            nbytes, kbits, vb = bf16_total, 16.0, 16.0
        else:
            kfn, vfn, map_b, tagged = maps(row)
            if row in AFTER_TOOL:
                # the cache stayed exact during the pause; the tool output was prefilled on it (the reference prefill),
                # then the history is compressed and the target runs on compressed history + exact tool-output KV
                cache, ms = timed(dev, lambda: make_cache(
                    tuple(torch.cat([t[None], tk], dim=2)
                          for t, tk in zip(mb.compress_layer(K16[i][0], V16[i][0], lo, hi, kfn(i), vfn(i)), toolkv[i]))
                    for i in range(L)))
                out = model(input_ids=tgt, past_key_values=cache, use_cache=True)
                lp = torch.cat([ref_lp[:1], torch.log_softmax(out.logits[0, :-1].float(), dim=-1)])
                del out
            else:
                cache, ms = timed(dev, lambda: make_cache(
                    tuple(t[None] for t in mb.compress_layer(K16[i][0], V16[i][0], lo, hi, kfn(i), vfn(i)))
                    for i in range(L)))
                lp, _ = turn(model, cache, fresh, tgt)
            nbytes, kb_sum, vb_sum = pins, 0, 0
            for i in range(L):
                kmap, vmap = kfn(i), vfn(i)
                kbd, vbd = mb.key_bytes(kmap), mb.value_bytes(vmap, d, tagged)
                nbytes += sum(kbd.values()) + sum(vbd.values()) + map_b
                kb_sum += float(kmap.float().mean())
                vb_sum += float(vmap.float().mean())
            kbits, vb = kb_sum / L, vb_sum / L
            r["alloc_ms"] = alloc_ms.get(row, 0.0)
            if row in PAST_ROWS:
                r["past_attn_ms"] = info["past_attn_ms"]
            if row in GUESS_SEED:
                sd = GUESS_SEED[row]
                r["guess_ms"] = info[f"guess_gen_ms_s{sd}"] + info[f"guess_attn_ms_s{sd}"]
            if row == "uniform_int2" and torch.device(dev).type == "cuda":
                def pack():
                    for i in range(L):
                        kb = kmid[i].reshape(kvh, nb, mb.BLOCK, d)
                        quantize(kb, 2, KEY_REDUCE_DIM)
                        quantize(vmid[i], 2, VALUE_REDUCE_DIM)
                _, r["pack_int2_ms"] = timed(dev, pack)
        del cache
        r.update(score(lp))
        del lp
        r.update(bytes=nbytes, bytes_frac=nbytes / bf16_total, key_bits=kbits, value_bits=vb,
                 key_bits_target=kbits_got.get(row, float("nan")), quant_ms=ms)
        if row in AFTER_TOOL:
            # no offload: the cache stays on the GPU during the pause; this work delays the first reply token
            r.update(offload_ms=float("nan"), reload_ms=float("nan"), pause_work_ms=float("nan"))
            r["after_tool_ms"] = (info["tool_attn_ms"] if row == "mixkvq_k2.3_vtool" else 0.0) + r["alloc_ms"] + ms
        else:
            compressed = nbytes - (pins if row not in ("uniform_bf16", "noise_ctrl") else 0)
            r.update(offload_ms=mover_host.offload(compressed) if mover_host else float("nan"),
                     reload_ms=mover_host.reload(compressed) if mover_host else float("nan"))
            if row in ("mixkvq_k2.3_voracle", "mixkvq_k2.3_vtarget"):
                r["past_attn_ms"] = float("nan")   # future attention: not realizable, not timed
            r["pause_work_ms"] = r["past_attn_ms"] + r["guess_ms"] + r["alloc_ms"] + r["quant_ms"] + r["offload_ms"]
        rows.append(r)
    info.update(ref_nll=ref_nll.mean().item(), hist_len=P, fresh_len=F, target_len=T, n_mid=n_mid, W=W)
    del K16, V16, kmid, vmid, toolkv, guess
    return rows, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--instances", nargs="*", default=data.INSTANCES)
    p.add_argument("--samples-from", default=str(ROOT / "results" / "gate" / "samples.csv"))
    p.add_argument("--max-target-tokens", type=int, default=256)
    p.add_argument("--target-source", choices=["real", "self"], default="real")
    p.add_argument("--self-targets", default=str(SELF_TARGETS), help="self_targets.jsonl (run 4, T=0.7)")
    p.add_argument("--rows", choices=sorted(ROW_SETS), default="study",
                   help="study: the first MixKVQ job (R1-R4); split: best-case value bits split by source (R5); "
                        "guess: Kush's guesser on the 8B (R6-R8)")
    p.add_argument("--past-window", type=int, default=4096, help="history queries used for past attention")
    p.add_argument("--recent", type=int, default=64)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tiny", action="store_true", help="random 2-layer model with the real tokenizer (CPU smoke)")
    p.add_argument("--estimate-memory", action="store_true", help="print the peak estimate per pause and exit")
    args = p.parse_args()

    tag = "real" if args.target_source == "real" else "self-T0.7"
    suffix = "" if args.rows == "study" else f"-{args.rows}"
    out_dir = Path(args.out_dir or ROOT / "results" / "gate_mixkvq" / f"{model_slug(args.target)}-{tag}{suffix}")
    tok = AutoTokenizer.from_pretrained(args.target)
    past_w = args.past_window if any(r in PAST_ROWS for r in ROW_SETS[args.rows]) else 0
    pauses = read_pauses(Path(args.samples_from))
    instances = [i for i in args.instances if i in pauses]
    selft = load_self_targets(Path(args.self_targets)) if args.target_source == "self" else {}
    rec = recorded_pauses(instances)

    samples = []
    for inst in instances:
        for s in data.make_samples(tok, data.load(inst), [], args.max_target_tokens, turns=pauses[inst]):
            if args.target_source == "self":
                s["target_ids"] = list(selft[(inst, s["turn"])]["target_ids"])
            s["pause_s"] = rec.get((inst, s["turn"]), float("nan"))
            samples.append(s)

    if args.estimate_memory:
        cfg = AutoConfig.from_pretrained(args.target)
        with torch.device("meta"):
            n_params = sum(t.numel() for t in AutoModelForCausalLM.from_config(cfg).parameters())
        hq, kvh = cfg.num_attention_heads, cfg.num_key_value_heads
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // hq
        est = [(estimate_peak(n_params, cfg.num_hidden_layers, hq, kvh, d, cfg.vocab_size, len(s["hist_ids"]),
                              len(s["fresh_ids"]), len(s["target_ids"]),
                              past_w), s)
               for s in samples]
        for e, s in est:
            print(f"{s['instance_id']} t{s['turn']}: history {len(s['hist_ids'])}, tool output {len(s['fresh_ids'])}, "
                  f"target {len(s['target_ids'])} -> {e / 2 ** 30:.1f} GiB")
        e, s = max(est, key=lambda x: x[0])
        print(f"max estimated peak {e / 2 ** 30:.1f} GiB ({s['instance_id']} t{s['turn']}); A40 usable ~44.3 GiB "
              f"(measured at sympy t72: 32.5 GiB vs 28.7 estimated in the first MixKVQ job, 32.9 vs 27.7 in the split job: "
              f"add ~4-5 GiB)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path, samples_path = out_dir / "metrics.csv", out_dir / "samples.csv"
    done = set()
    if args.resume and samples_path.exists():
        with open(samples_path) as f:
            done = {(r["instance_id"], int(r["turn"])) for r in csv.DictReader(f)}
    else:
        metrics_path.unlink(missing_ok=True)
        samples_path.unlink(missing_ok=True)
        (out_dir / "guesses.jsonl").unlink(missing_ok=True)
    with open(out_dir / "pauses_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "turn", "pause_s"])
        for (inst, t), v in sorted(recorded_pauses(data.INSTANCES).items()):
            w.writerow([inst, t, v])

    dev = args.device
    if args.tiny:
        model = tiny_model(tok, dev)
    else:
        _, model = load_model(args.target, dev)
    cfg = model.config
    print(f"{args.target}{' (tiny random)' if args.tiny else ''}: {cfg.num_hidden_layers} layers, "
          f"{cfg.num_key_value_heads} KV heads; targets {args.target_source}; {len(samples)} pauses -> {out_dir}",
          flush=True)
    # warm-up (CUDA kernels, allocator) so the first pause's timings are not start-up costs
    with torch.no_grad():
        x = torch.randn(2, 64, 128, device=dev, dtype=torch.bfloat16)
        mb.quant_keys(x, torch.full((2, 4, 128), 2, device=dev))
        mb.value_error_table(x)
        mb.sq_attention(x.repeat(2, 1, 1), x, torch.arange(64, device=dev), 64)
    # guesser prompts (Kush: half imagine the tool output, half the next message; tool ones first)
    enc = lambda t: torch.tensor([tok.encode(t, add_special_tokens=False)], device=dev)
    n_tool = N_GUESS - N_GUESS // 2
    args.guess_prompts = [enc(TOOL_HEADER)] * n_tool + [enc(data.LLAMA3.gen_header)] * (N_GUESS // 2)
    mover_ok = torch.device(dev).type == "cuda"
    n = 0
    for s in samples:
        if args.max_samples and n >= args.max_samples:
            break
        if (s["instance_id"], s["turn"]) in done:
            continue
        n += 1
        if mover_ok:
            torch.cuda.reset_peak_memory_stats(dev)
        print(f"\n{s['instance_id']} turn {s['turn']}: history {len(s['hist_ids'])}, tool output "
              f"{len(s['fresh_ids'])}, target {len(s['target_ids'])}, recorded pause {s['pause_s']:.3f} s", flush=True)
        t0 = time.time()
        mover = None
        if mover_ok:
            # sources for the copy timing: the bf16 history of this pause is rebuilt inside run_pause, so time copies
            # from a scratch tensor of the same dtype living for the pause
            scratch = torch.empty(MOVE_CHUNK // 2, dtype=torch.bfloat16, device=dev)
            mover = Mover(dev, [scratch])
        rows, info = run_pause(model, s, args, dev, mover)
        del mover
        gtok = info.pop("guess_tokens", None)
        if gtok:
            with open(out_dir / "guesses.jsonl", "a") as f:
                for sd, toks in gtok.items():
                    f.write(json.dumps({"instance_id": s["instance_id"], "turn": s["turn"], "seed": sd,
                                        "guesses": [tok.decode(t) for t in toks]}) + "\n")
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if mover_ok else float("nan")
        _append(metrics_path, rows)
        _append(samples_path, [{"instance_id": s["instance_id"], "turn": s["turn"], "pause_s": s["pause_s"],
                                "target_source": args.target_source, "model": args.target + (" (tiny)" if args.tiny else ""),
                                "peak_gib": peak, "seconds": time.time() - t0, **info}])
        by = {r["row"]: r for r in rows}
        print(f"  ref NLL {info['ref_nll']:.3f}; " + " | ".join(
            f"{k} {by[k]['delta_nll']:+.4f} @ {by[k]['bytes_frac']:.3f}" for k in by
            if k not in ("uniform_bf16", "noise_ctrl")), flush=True)
        extra = (f"; after-tool work vtool {by['mixkvq_k2.3_vtool']['after_tool_ms']:.0f} ms"
                 if "mixkvq_k2.3_vtool" in by else "")
        if "mixkvq_k2.3_vpastguess" in by:
            extra += (f"; guesser {by['mixkvq_k2.3_vpastguess']['guess_ms']:.0f} ms, bit agreement with best case "
                      f"(floor) past {info['agree_floor_vpast']:.2f} guess {info['agree_floor_vguess']:.2f} "
                      f"past+guess {info['agree_floor_vpastguess']:.2f}")
        print(f"  noise_ctrl {by['noise_ctrl']['delta_nll']:+.4f}, bf16 control {by['uniform_bf16']['delta_nll']:+.4f}; "
              f"pause work mixkvq_k2.3 {by['mixkvq_k2.3']['pause_work_ms']:.0f} ms vs recorded pause "
              f"{s['pause_s'] * 1000:.0f} ms{extra}; kvm.quant match {info['kvm_match']}; peak {peak:.1f} GiB; "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
