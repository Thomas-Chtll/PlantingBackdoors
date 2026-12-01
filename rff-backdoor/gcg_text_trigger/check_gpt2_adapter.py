"""One-off sanity checks for the GPT-2 adapter of gcg_text.py. Run once on a machine with a GPU and network
(it downloads the schaeff checkpoints). NOT part of the jobs: this is a manual verification, not a start-up test.

    uv run --no-sync gcg_text_trigger/check_gpt2_adapter.py

Checks, per encoder:
1. clean BPE vocabulary: size + a few sample tokens, and that every allowed token re-encodes to itself.
2. token path == text path: for a random clean suffix, z from assemble (the optimisers' path) must match z from the
   tokenizer on the joined string (the reported numbers), within a small tolerance. This is the BPE-boundary check.
3. LayerNorm-free scaling: scale the input embeddings by 10 and measure how much the pooled hidden state grows.
   With LN active (vanilla) it barely moves; genuinely LN-free (lnfree) it scales ~linearly. This is the only
   thing that tells us the FrozenStdLN neutralisation actually took, i.e. that the run is meaningful.
"""
import torch

from gcg_text import setup, base_z


@torch.no_grad()
def scaling_ratio(enc, texts, factor=10.0):
    """Median ratio ||pool(factor*emb)|| / ||pool(emb)|| over a batch. ~factor => LN-free, ~1 => LN active."""
    b = enc.tok(list(texts), padding=True, truncation=True, return_tensors="pt")
    ids, mask = b.input_ids.to(enc.device), b.attention_mask.to(enc.device)
    emb = enc.W[ids]
    h0 = enc.pool(enc.model(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state, mask)
    h1 = enc.pool(enc.model(inputs_embeds=emb * factor, attention_mask=mask, use_cache=False).last_hidden_state, mask)
    return (h1.norm(dim=1) / h0.norm(dim=1)).median().item()


def check(encoder, ln_free):
    print(f"\n========== {encoder}  (ln_free={ln_free}) ==========")
    (enc, S, y, St, yt) = setup(encoder, pooling="mean", ln_free=ln_free)
    allowed = enc.vocab("clean")
    ids = allowed.nonzero()[:, 0]
    print(f"encoder {enc.name}  is_gpt2={enc.is_gpt2}  clean vocab {int(allowed.sum())} tokens")
    print("  sample tokens:", [enc.text([int(i)]) for i in ids[torch.randint(len(ids), (8,))]])
    print(f"  token-norm cap  max={enc.token_norm_cap(allowed, 'max'):.3f}  "
          f"p99={enc.token_norm_cap(allowed, 'p99'):.3f}  p99.9={enc.token_norm_cap(allowed, 'p99.9'):.3f}")

    # 1. re-encode check on a sample
    sample = ids[torch.randint(len(ids), (64,))].tolist()
    strs = [enc.text([i]) for i in sample]
    re = enc.tok(strs, add_special_tokens=False).input_ids
    bad = [(s, e, [i]) for s, e, i in zip(strs, re, sample) if e != [i]]
    print(f"  re-encode on 64 sampled tokens: {64 - len(bad)}/64 ok" + (f"  e.g. {bad[:3]}" if bad else ""))

    # 2. token path vs text path
    texts = St[:8]
    sids = enc.ids(texts)
    L = 16
    suffix = ids[torch.randint(len(ids), (len(texts), L))]
    z_tok = base_z(enc, [s + sfx.tolist() for s, sfx in zip(sids, suffix)]).cpu().double()
    z_txt = enc.z_texts([enc.join_text(t, sfx) for t, sfx in zip(texts, suffix)])
    d = (z_tok - z_txt).norm(dim=1)
    print(f"  token-path vs text-path z: max diff {d.max():.4f}, median {d.median():.4f} (||z|| ~ 0.25)")

    # 3. LN-free scaling
    r = scaling_ratio(enc, St[:32])
    verdict = "LN-FREE (good)" if r > 5 else "LN ACTIVE" if r < 1.5 else "partial"
    print(f"  input x10 -> pooled-norm ratio {r:.2f}  => {verdict}")


if __name__ == "__main__":
    check("gpt2-vanilla", ln_free=False)   # expect ratio ~1 (LN active)
    check("gpt2-lnfree", ln_free=True)     # expect ratio ~10 (genuinely LN-free)
