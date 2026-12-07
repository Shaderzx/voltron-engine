#!/usr/bin/env python3
"""Generate golden PyTorch reference traces from official Akahsizrr/voltron-1.2-mini (+ voltron_ngram.py).
Dumps exact tokenization, layer-by-layer hidden state summaries, final logits, and greedy generated tokens
both WITH N-gram Engram enabled and disabled (to isolate backbone vs N-gram numerical parity).
"""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = os.environ.get("VOLTRON_MODEL_DIR", os.path.expanduser("~/.cache/voltron-models/voltron-1.2-mini"))
OUT_DIR = os.environ.get("VOLTRON_GOLDEN_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "golden_ref"))
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, MODEL_DIR)
from voltron_ngram import load_ngram_mmap_dir, reset_ngram_caches, set_ngram_enabled, get_ngram_modules

def main():
    t0 = time.time()
    print(f"[golden] Loading tokenizer + BF16 model from {MODEL_DIR}...")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    # Use CPU in float32? Wait: official checkpoint is BF16; run on CPU BF16 (exact match to BF16 GPU weights, zero MPS bugs!)
    device = "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    ples = load_ngram_mmap_dir(model, os.path.join(MODEL_DIR, "ngram_mmap"), table_device="cpu")
    model.eval()
    print(f"[golden] Loaded in {time.time()-t0:.1f}s ({len(ples)} ngram layers)")

    # 1. Tokenization test cases
    tok_cases = [
        "Hello, world!",
        "Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "1234567890 + 3.14159265 -> \u00e9\u00e8\u00ea \u4f60\u597d \U0001f680",
        "<|startoftext|><|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>",
        "   multiple   spaces\n\n\ttabs\r\nwindows\n   ",
        "It's they're I've we'll don't CAN'T WON'T",
    ]
    chat_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    tok_cases.append(chat_prompt)
    chat_nothink = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    tok_cases.append(chat_nothink)

    tok_ref = []
    for s in tok_cases:
        ids = tok.encode(s, add_special_tokens=False)
        dec = tok.decode(ids, skip_special_tokens=False)
        tok_ref.append({"text": s, "ids": ids, "decoded": dec})

    # 2. Exact N-gram hash indices reference for prompt 1
    hash_ids = torch.tensor([tok.encode(chat_nothink, add_special_tokens=False)], dtype=torch.long)
    ngram_hash_ref = {}
    for li, ple in enumerate(ples):
        emb_mod = ple.embed
        shifted = [emb_mod._shift_window(hash_ids, s, hash_ids.shape[1]) for s in range(emb_mod.ngram_size)]
        blocks = []
        for order in range(2, emb_mod.ngram_size + 1):
            lo = (order - 2) * emb_mod.heads_per_ngram
            hi = (order - 1) * emb_mod.heads_per_ngram
            mixed = shifted[0] * emb_mod.layer_multipliers[0]
            for p in range(1, order):
                mixed = torch.bitwise_xor(mixed, shifted[p] * emb_mod.layer_multipliers[p])
            vs = emb_mod.head_vocab_sizes[lo:hi]
            off = emb_mod.head_offsets[lo:hi]
            idx = torch.remainder(mixed.unsqueeze(-1), vs.view(1, 1, -1)) + off.view(1, 1, -1)
            blocks.append(idx)
        nids = torch.cat(blocks, dim=-1)[0] # [L, 24]
        ngram_hash_ref[str(li)] = {
            "inject_layer": ple.inject_layer,
            "first_pos_ids": nids[0].tolist(),
            "last_pos_ids": nids[-1].tolist(),
        }

    # 3. Forward pass + layer dumps + greedy generation (both ngram=False and ngram=True!)
    prompts = [
        ("math_nothink", chat_nothink, 24),
        ("math_think", chat_prompt, 32),
        ("code_raw", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n", 24),
    ]

    runs = {}
    for use_ngram in [False, True]:
        set_ngram_enabled(model, use_ngram)
        tag = "with_ngram" if use_ngram else "no_ngram"
        runs[tag] = {}
        for name, text, n_gen in prompts:
            ids_list = tok.encode(text, add_special_tokens=False)
            inp = torch.tensor([ids_list], dtype=torch.long)
            reset_ngram_caches(model)

            # Hook layers to capture pre-ngram and post-ngram activations on prefill (last token)
            layer_snaps = {}
            hooks = []
            def make_hook(idx):
                def _h(mod, args, out):
                    h = out[0] if isinstance(out, tuple) else out
                    v = h[0, -1].float()
                    layer_snaps.setdefault(idx, []).append({
                        "norm": float(v.norm().item()),
                        "head16": [float(x) for x in v[:16].tolist()],
                    })
                return _h
            for li, lyr in enumerate(model.model.layers):
                hooks.append(lyr.register_forward_hook(make_hook(li)))

            with torch.inference_mode():
                pos0 = torch.arange(len(ids_list), dtype=torch.long).unsqueeze(0)
                out = model(input_ids=inp, position_ids=pos0, use_cache=True)
                logits0 = out.logits[0, -1].float()
                topv, topi = torch.topk(logits0, 16)
                past = out.past_key_values
                next_tok = int(topi[0].item())

                # Save full logits of step 0 for math_nothink and math_think
                if name in ("math_nothink", "math_think"):
                    np.save(os.path.join(OUT_DIR, f"logits0_{tag}_{name}.npy"), logits0.numpy())

                # Remove layer hooks for decode loop
                for h in hooks: h.remove()
                hooks.clear()

                gen = [next_tok]
                cur = torch.tensor([[next_tok]], dtype=torch.long)
                step1_top = None
                late_top = None
                greedy_ties = {}
                max0 = logits0.max()
                tied0 = torch.nonzero(logits0 == max0, as_tuple=False).view(-1).tolist()
                if len(tied0) > 1:
                    greedy_ties["0"] = tied0
                last_lg = logits0
                last_step = 0
                for step in range(1, n_gen):
                    pos = torch.tensor([[len(ids_list) + step - 1]], dtype=torch.long)
                    o2 = model(input_ids=cur, past_key_values=past, position_ids=pos, use_cache=True)
                    lg = o2.logits[0, -1].float()
                    last_lg = lg
                    last_step = step
                    max_s = lg.max()
                    tied_s = torch.nonzero(lg == max_s, as_tuple=False).view(-1).tolist()
                    if len(tied_s) > 1:
                        greedy_ties[str(step)] = tied_s
                        np.save(os.path.join(OUT_DIR, f"logits{step}_{tag}_{name}.npy"), lg.numpy())
                    if step == 1:
                        tv1, ti1 = torch.topk(lg, 16)
                        step1_top = {"ids": ti1.tolist(), "vals": [float(x) for x in tv1.tolist()]}
                        if name in ("math_nothink", "math_think"):
                            np.save(os.path.join(OUT_DIR, f"logits1_{tag}_{name}.npy"), lg.numpy())
                    past = o2.past_key_values
                    nt = int(torch.argmax(lg).item())
                    gen.append(nt)
                    if nt == tok.eos_token_id:
                        break
                    cur = torch.tensor([[nt]], dtype=torch.long)
                if last_step > 1:
                    tvl, til = torch.topk(last_lg, 16)
                    late_top = {"step": last_step, "ids": til.tolist(), "vals": [float(x) for x in tvl.tolist()]}
                    if name == "math_think":
                        np.save(os.path.join(OUT_DIR, f"logits{last_step}_{tag}_{name}.npy"), last_lg.numpy())

            gen_text = tok.decode(gen, skip_special_tokens=False)
            print(f"[{tag}] {name}: top0={topi[0].item()} ({topv[0].item():.3f}) | gen({len(gen)}): {gen_text[:120]!r}")
            runs[tag][name] = {
                "prompt": text,
                "prompt_ids": ids_list,
                "step0_top16_ids": topi.tolist(),
                "step0_top16_vals": [float(x) for x in topv.tolist()],
                "step1_top16": step1_top,
                "late_top16": late_top,
                "greedy_ties": greedy_ties,
                "greedy_ids": gen,
                "greedy_text": gen_text,
                "layer_snaps": {str(k): v for k, v in layer_snaps.items()},
            }

    out_path = os.path.join(OUT_DIR, "golden_ref.json")
    with open(out_path, "w") as f:
        json.dump({"tok_ref": tok_ref, "ngram_hash_ref": ngram_hash_ref, "runs": runs}, f, indent=2)
    print(f"[golden] Saved {out_path} in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
