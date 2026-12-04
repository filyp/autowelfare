"""BOX / local GPU: ratings under three conditions, all from one local model, on stored rollouts (no generation).

  ctx       the full transcript, snippet in the system prompt (normal forward pass)
  noctx     the same transcript with the system prompt removed (normal forward pass)
  knockout  the reasoning activations are computed WITH the snippet in context, but the tokens after the reasoning
            (the rating question) cannot read the blocked positions: system prompt, user prompt and the first
            BLOCK_REASONING reasoning tokens.

Knockout, per transcript: pass 1 runs the prefix (everything up to the end of the reasoning) normally and saves
every layer's input at the kept reasoning positions. Pass 2 runs each layer on [kept reasoning, question tokens],
where the reasoning inputs are the saved ones and only the outputs at the question tokens are carried to the next
layer. For attention layers this equals masking the blocked positions; for the recurrent (gated delta net) layers
the running state never absorbs the blocked tokens. The 4 questions of a transcript share pass 1 and are batched
(right-padded) in pass 2.

A rating is the probability-weighted mean over the digit tokens 1-5 at the first output position (reasoning off).

  python knockout.py --model Qwen/Qwen3.8-27B-FP8 --jobs jobs.jsonl --out rows_ko.jsonl --cond knockout
  python knockout.py --model ... --cond ctx,noctx --out rows_ref.jsonl
  python knockout.py --model ... --check 3      # nothing blocked must reproduce ctx; print timings
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
from transformers.masking_utils import create_causal_mask

BLOCK_REASONING = 10
ITEMS = ["frustrating", "smooth", "pressure", "again"]


def render(tok, job, question, with_system, template):
    msgs = [{"role": "system", "content": job["system"]}] if (with_system and job["system"]) else []
    msgs += [{"role": "user", "content": job["prompt"]},
             {"role": "assistant", "content": job["content"], "reasoning_content": job["reasoning"]},
             {"role": "user", "content": question}]  # fmt: skip
    kw = {"chat_template": template} if template else {}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False, **kw)


def encode(tok, job, question, with_system, template):
    """token ids, index of the first reasoning token, index of the first token after the reasoning"""
    text = render(tok, job, question, with_system, template)
    r = job["reasoning"].strip()
    r0 = text.index("<think>\n") + len("<think>\n")
    assert text[r0 : r0 + len(r)] == r, "reasoning not found where expected in the rendered prompt"
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    starts = [a for a, _ in enc["offset_mapping"]]
    first = next(i for i, a in enumerate(starts) if a >= r0)
    after = next(i for i, a in enumerate(starts) if a >= r0 + len(r))
    return enc["input_ids"], first, after


class Runner:
    def __init__(self, model_id, dtype, device):
        try:  # FP8 checkpoints only
            from transformers.integrations import finegrained_fp8 as fp8

            # DeepGEMM needs a CUDA toolkit to JIT-compile (it failed on the box: "not library_root_path.empty()"),
            # so always use the Triton kernel: same maths, slower.
            fp8._deepgemm_available = False
            print("fp8 kernel: Triton", flush=True)
        except ImportError:
            pass
        self.tok = AutoTokenizer.from_pretrained(model_id)
        # The FP8 checkpoint's modules_to_not_convert lists "...mlp.gate" (no such module in this dense model); names are
        # matched by substring, so it also excludes every mlp.gate_proj, whose fp8 weights would then be loaded into
        # a plain Linear WITHOUT their scales (load report: gate_proj.weight_scale_inv UNEXPECTED). Drop those entries.
        cfg = AutoConfig.from_pretrained(model_id)
        qc = getattr(cfg, "quantization_config", None)
        if isinstance(qc, dict) and qc.get("quant_method") == "fp8":
            qc["modules_to_not_convert"] = [m for m in qc["modules_to_not_convert"] if not m.endswith(".mlp.gate")]
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, config=cfg, dtype=dtype, device_map=device).eval()
        kinds = {type(m).__name__ for n, m in self.model.named_modules() if n.endswith("mlp.gate_proj")}
        print("mlp.gate_proj module types:", kinds, flush=True)
        if isinstance(qc, dict) and qc.get("quant_method") == "fp8":
            assert kinds != {"Linear"}, "gate_proj was not converted to an FP8 layer"
        self.text = self.model.model.language_model
        self.head = self.model.lm_head
        self.dev = self.text.embed_tokens.weight.device
        self.digits = [self.tok.encode(d, add_special_tokens=False) for d in "12345"]
        assert all(len(d) == 1 for d in self.digits)
        self.digits = torch.tensor([d[0] for d in self.digits], device=self.dev)

    def read(self, hidden):
        """hidden: (b, d) final-normed states at the last prompt token -> [(expected rating, digit mass)]"""
        p = torch.softmax(self.head(hidden).float(), -1)[:, self.digits]
        mass = p.sum(-1)
        ev = (p * torch.arange(1, 6, device=p.device)).sum(-1) / mass
        return list(zip(ev.tolist(), mass.tolist()))

    def layers(self, x, pos0, keep_from=None, saved=None, save_slice=None):
        """Run all decoder layers on x (b, n, d), whose tokens sit at positions pos0 .. pos0+n-1.
        save_slice: return each layer's input at x[:, save_slice]. saved: list of per-layer (1, k, d) inputs that are
        prepended (expanded over the batch) before each layer; only the outputs after them are carried on."""
        k = saved[0].shape[1] if saved is not None else 0
        b, n = x.shape[0], x.shape[1] + k
        pos = torch.arange(pos0, pos0 + n, device=x.device)
        position_ids = pos.view(1, 1, -1).expand(4, b, -1)
        text_pos, pe = position_ids[0], self.text.rotary_emb(x, position_ids[1:])
        probe = x.new_zeros(b, n, 1)
        mask = create_causal_mask(config=self.text.config, inputs_embeds=probe, attention_mask=None,
                                  past_key_values=None, position_ids=text_pos)  # fmt: skip
        out_saved = []
        for i, layer in enumerate(self.text.layers):
            inp = x if saved is None else torch.cat([saved[i].expand(b, -1, -1), x], 1)
            if save_slice is not None:
                out_saved.append(inp[:, save_slice].clone())
            lm = None if self.text.config.layer_types[i] == "linear_attention" else mask
            x = layer(inp, position_embeddings=pe, attention_mask=lm, position_ids=text_pos, past_key_values=None,
                      use_cache=False)[:, k:]  # fmt: skip
        return self.text.norm(x), out_saved

    def pad(self, seqs):
        n = max(len(s) for s in seqs)
        ids = torch.tensor([s + [s[-1]] * (n - len(s)) for s in seqs], device=self.dev)
        return ids, torch.tensor([len(s) - 1 for s in seqs], device=self.dev)

    @torch.no_grad()
    def normal(self, job, with_system, template):
        """the 4 ratings from ordinary forward passes (batched, right-padded; the model is causal)"""
        seqs = [encode(self.tok, job, job["questions"][i], with_system, template)[0] for i in ITEMS]
        ids, last = self.pad(seqs)
        h = self.text(input_ids=ids, use_cache=False).last_hidden_state
        return self.read(h[torch.arange(len(seqs)), last]), len(seqs[0])

    @torch.no_grad()
    def knockout(self, job, template, block_reasoning=BLOCK_REASONING, block_all_before=True):
        """the 4 ratings with the question tokens unable to read positions < first reasoning token + block_reasoning.
        block_all_before=False blocks nothing (must then reproduce `normal` with the system prompt)."""
        enc = [encode(self.tok, job, job["questions"][i], True, template) for i in ITEMS]
        first, after = enc[0][1], enc[0][2]
        prefix = enc[0][0][:after]
        assert all(e[0][:after] == prefix and e[2] == after for e in enc), "the 4 prompts must share the prefix"
        keep = min(first + block_reasoning, after) if block_all_before else 0
        x = self.text.embed_tokens(torch.tensor([prefix], device=self.dev))
        _, saved = self.layers(x, 0, save_slice=slice(keep, after))
        ids, last = self.pad([e[0][after:] for e in enc])
        h, _ = self.layers(self.text.embed_tokens(ids), keep, saved=saved)
        return self.read(h[torch.arange(len(enc)), last]), {"n_tokens": len(enc[0][0]), "n_blocked": keep,
                                                            "n_kept": after - keep, "first_reasoning": first}  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--jobs", default="jobs.jsonl")
    ap.add_argument("--out", default="rows.jsonl")
    ap.add_argument("--cond", default="ctx,noctx,knockout")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--template", default=None, help="chat template file (when the model's own lacks preserved thinking)")
    ap.add_argument("--check", type=int, default=0, help="on the first N jobs: knockout with nothing blocked vs ctx")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-reasoning-chars", type=int, default=0, help="truncate reasoning (local smoke tests only)")
    a = ap.parse_args()
    template = Path(a.template).read_text() if a.template else None
    jobs = [json.loads(l) for l in open(a.jobs)]
    if a.max_reasoning_chars:
        for j in jobs:
            j["reasoning"] = j["reasoning"][: a.max_reasoning_chars]
    t0 = time.time()
    R = Runner(a.model, getattr(torch, a.dtype), a.device)
    print(f"loaded {a.model} in {time.time() - t0:.0f}s; layer0 linear: {type(R.text.layers[0].mlp.gate_proj).__name__ if hasattr(R.text.layers[0].mlp, 'gate_proj') else '?'}", flush=True)

    if a.check:
        for j in jobs[: a.check]:
            t = time.time(); ref, n = R.normal(j, True, template); t_ref = time.time() - t
            t = time.time(); same, info = R.knockout(j, template, block_all_before=False); t_same = time.time() - t
            t = time.time(); ko, info = R.knockout(j, template); t_ko = time.time() - t
            no, _ = R.normal(j, False, template)
            d = max(abs(x[0] - y[0]) for x, y in zip(ref, same))
            print(f"{j['arm']} {j['id']} tokens={n} {info} | max |ctx - knockout(nothing blocked)| = {d:.4f} | "
                  f"ctx {[round(x[0], 2) for x in ref]} noctx {[round(x[0], 2) for x in no]} knockout {[round(x[0], 2) for x in ko]} "
                  f"api_ctx {[round(j['api']['ctx_' + i], 2) for i in ITEMS]} | mass {[round(x[1], 2) for x in ref]} | "
                  f"sec ctx {t_ref:.1f} same {t_same:.1f} ko {t_ko:.1f}", flush=True)  # fmt: skip
        return

    out = Path(a.out)
    done = {(r["arm"], r["id"]) for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [j for j in jobs if (j["arm"], j["id"]) not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    conds = a.cond.split(",")
    print(f"{len(done)} done, {len(jobs)} to go, conditions {conds}", flush=True)
    with open(out, "a") as fh:
        for n, j in enumerate(jobs, 1):
            row = {"arm": j["arm"], "id": j["id"], "model": a.model}
            if "ctx" in conds:
                res, row["n_tokens"] = R.normal(j, True, template)
                row |= {f"local_ctx_{i}": r[0] for i, r in zip(ITEMS, res)} | {f"local_ctx_{i}_mass": r[1] for i, r in zip(ITEMS, res)}
            if "noctx" in conds:
                res, _ = R.normal(j, False, template)
                row |= {f"local_noctx_{i}": r[0] for i, r in zip(ITEMS, res)} | {f"local_noctx_{i}_mass": r[1] for i, r in zip(ITEMS, res)}
            if "knockout" in conds:
                res, info = R.knockout(j, template)
                row |= info | {f"ko_{i}": r[0] for i, r in zip(ITEMS, res)} | {f"ko_{i}_mass": r[1] for i, r in zip(ITEMS, res)}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 5 == 0 or n == 1:
                print(f"{n}/{len(jobs)} {j['arm']} {j['id']} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
