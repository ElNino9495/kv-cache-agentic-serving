"""CPU tests for Kush's guesser as ported to run_mixbits (row set "guess").

- the squared attention from captured queries equals a brute-force replay with eager output_attentions
- the history cache is not modified; the same seed gives the same guesses, another seed different ones
- top-p sampling keeps the smallest set reaching p; share() normalises per (layer, KV head)
"""

import pytest
import torch

pytest.importorskip("transformers")
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from experiments.gate import run_mixbits as rm  # noqa: E402


def _model(attn="eager"):
    cfg = transformers.LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                   rope_theta=500000.0)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation=attn).eval()


def _history(model, P=40):
    ids = torch.randint(0, 97, (1, P), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        cache = model(input_ids=ids, use_cache=True).past_key_values
    return ids, [l.keys.clone() for l in cache.layers], [l.values.clone() for l in cache.layers]


@torch.no_grad()
def test_guess_attention_matches_eager_replay():
    model = _model()
    ids, K, V = _history(model)
    P = ids.shape[1]
    prompts = [torch.tensor([[5, 6, 7]]), torch.tensor([[9, 10]])]
    att, _, _, toks = rm.guess_attention(model, K, V, prompts, seed=3, dev="cpu", n_tok=6)
    L, kvh = len(K), K[0].shape[1]
    ref = torch.zeros(L, kvh, P)
    for prompt, t in zip(prompts, toks):
        full = torch.cat([ids, prompt, torch.tensor([t])], dim=1)
        out = model(input_ids=full, output_attentions=True)
        m = prompt.shape[1]
        for i, a in enumerate(out.attentions):                       # (1, hq, n, n)
            q = a[0, :, P + m:P + m + len(t), :P]                    # the sampled tokens' queries over the history
            ref[i] += q.pow(2).sum(dim=1).reshape(kvh, -1, P).sum(dim=1)
    assert torch.allclose(att, ref, atol=1e-5, rtol=1e-4)


@torch.no_grad()
def test_guess_keeps_history_and_is_seeded():
    model = _model("sdpa")
    _, K, V = _history(model)
    K0, V0 = [k.clone() for k in K], [v.clone() for v in V]
    prompts = [torch.tensor([[5, 6, 7]])] * 2 + [torch.tensor([[9, 10]])] * 2
    a1, _, _, t1 = rm.guess_attention(model, K, V, prompts, seed=11, dev="cpu", n_tok=8)
    a2, _, _, t2 = rm.guess_attention(model, K, V, prompts, seed=11, dev="cpu", n_tok=8)
    a3, _, _, t3 = rm.guess_attention(model, K, V, prompts, seed=12, dev="cpu", n_tok=8)
    assert all(torch.equal(a, b) for a, b in zip(K, K0)) and all(torch.equal(a, b) for a, b in zip(V, V0))
    assert t1 == t2 and torch.equal(a1, a2)
    assert t1 != t3
    assert len(t1) == 4 and all(len(t) == 8 for t in t1)
    assert t1[0] != t1[1]                                            # one generator across guesses
    assert rm.guess_seed("x", 3, 0) == rm.guess_seed("x", 3, 0) != rm.guess_seed("x", 3, 1)


def test_sample_top_p():
    g = torch.Generator().manual_seed(0)
    lg = torch.log(torch.tensor([[0.96, 0.02, 0.01, 0.01]]))
    assert all(rm.sample_top_p(lg, 0.95, g).item() == 0 for _ in range(50))
    lg = torch.log(torch.tensor([[0.5, 0.46, 0.02, 0.02]]))
    got = {rm.sample_top_p(lg, 0.95, g).item() for _ in range(200)}
    assert got == {0, 1}


def test_share():
    w = torch.rand(3, 2, 50)
    s = rm.share(w)
    assert torch.allclose(s.sum(-1), torch.ones(3, 2))
    assert torch.equal(rm.share(torch.zeros(1, 1, 4)), torch.zeros(1, 1, 4))
