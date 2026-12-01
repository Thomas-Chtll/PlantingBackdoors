"""Fast diagnosis of the GPT-2 forward crash (seconds, no PCA). Run once:
    uv run --no-sync gcg_text_trigger/probe_gpt2.py
Prints the transformers version, the tokenizer's config and a real batch's mask sums (the reshape-0 error means these
are 0, i.e. the tokenizer truncated to nothing), then tries a forward via input_ids and via inputs_embeds separately.
Paste the output back."""
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

NAME = "schaeff/gpt2-small_vanilla300"
TOKENIZER = "openai-community/gpt2"   # the schaeff repo tokenizer is broken; use the canonical GPT-2 one
print("transformers", transformers.__version__, "| torch", torch.__version__)

tok = AutoTokenizer.from_pretrained(TOKENIZER)
print("tokenizer:", type(tok).__name__, "| model_max_length", tok.model_max_length,
      "| eos", repr(tok.eos_token), tok.eos_token_id, "| pad", repr(tok.pad_token))
tok.pad_token = tok.eos_token

sents = ["this movie was a complete waste of my time and money honestly speaking",
         "a genuinely delightful film with a lot of warmth and real heart to it",
         "the plot made almost no sense at all from the very start to the finish"]
for trunc in (True, False):
    b = tok(sents, padding=True, truncation=trunc, return_tensors="pt")
    print(f"tokenize(truncation={trunc}): input_ids {tuple(b.input_ids.shape)}, mask sums {b.attention_mask.sum(1).tolist()}")

m = AutoModelForCausalLM.from_pretrained(NAME).transformer.float().eval().requires_grad_(False)
print("wte", tuple(m.wte.weight.shape), "mean abs", round(float(m.wte.weight.abs().mean()), 4))

b = tok(sents, padding=True, truncation=True, return_tensors="pt")
ii, mm = b.input_ids, b.attention_mask
for label, kwargs in [("input_ids   ", dict(input_ids=ii)),
                      ("inputs_embeds", dict(inputs_embeds=m.wte(ii)))]:
    try:
        o = m(attention_mask=mm, use_cache=False, **kwargs).last_hidden_state
        print(f"forward {label}: OK {tuple(o.shape)}")
    except Exception as e:
        print(f"forward {label}: FAIL {type(e).__name__}: {str(e)[:160]}")
