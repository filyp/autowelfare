"""BOX: emotion vectors for the local model (method of Sofroniew et al. 2026) and their read-out on stored rollouts.

  python emotion_box.py --model Qwen/Qwen3.8-27B-FP8 --stories stories.jsonl --read read_jobs.jsonl --out emo_out

1. acts:    each story / neutral dialogue is fed as plain text; the residual stream after each layer in LAYERS is
            averaged over its tokens from the 50th on.
2. vectors: per layer, emotion vector = mean over that emotion's stories minus the mean over all emotions; then the
            top principal components of the neutral dialogues (enough for 50% of their variance) are projected out;
            unit-normalised. Also built from topics 0-79 only, to classify the stories of topics 80-99 (held out).
3. read:    each rollout is rendered with the chat template; at the reasoning tokens the residual is projected on
            the 16 unit vectors. Saved per rollout, layer, emotion: mean, mean from the 100th reasoning token on, mean over the
            last quarter, max, and a
            20-bin time series.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from knockout import Runner

LAYERS = [20, 28, 34, 38, 42, 46, 50, 56]  # index of the decoder layer whose OUTPUT is read (64 layers)
SKIP = 50
SKIP_READ = 100  # read-out: also save the mean over reasoning tokens from the 100th on
BINS = 20


class Tap:
    def __init__(self, text, layers):
        self.out, self.hooks = {}, []
        for i in layers:
            self.hooks.append(text.layers[i].register_forward_hook(lambda m, a, o, i=i: self.out.__setitem__(i, o)))


@torch.no_grad()
def story_acts(R, tap, texts, layers, bs=16):
    """(n_texts, n_layers, d) float32 means over tokens SKIP.. ; rows of NaN for texts shorter than SKIP + 10"""
    ids = [R.tok(t, add_special_tokens=False)["input_ids"][:400] for t in texts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    res = torch.full((len(ids), len(layers), R.text.config.hidden_size), float("nan"))
    for b in range(0, len(order), bs):
        idx = [i for i in order[b : b + bs] if len(ids[i]) >= SKIP + 10]
        if not idx:
            continue
        n = max(len(ids[i]) for i in idx)
        x = torch.tensor([ids[i] + [ids[i][-1]] * (n - len(ids[i])) for i in idx], device=R.dev)
        lens = torch.tensor([len(ids[i]) for i in idx], device=R.dev)
        R.text(input_ids=x, use_cache=False)
        m = ((torch.arange(n, device=R.dev)[None] >= SKIP) & (torch.arange(n, device=R.dev)[None] < lens[:, None])).float()
        for li, l in enumerate(layers):
            h = tap.out[l].float()
            res[idx, li] = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu()
    return res


def vectors(acts, emo_of, emotions, neutral, keep):
    """acts (n, L, d); emo_of: list of emotion names per row; keep: bool mask of rows to use. -> (L, E, d) unit vectors"""
    L = acts.shape[1]
    out = []
    for li in range(L):
        means = torch.stack([acts[[i for i, e in enumerate(emo_of) if e == em and keep[i]], li].nanmean(0) for em in emotions])
        v = means - means.mean(0, keepdim=True)
        nz = neutral[:, li]
        nz = nz[~nz.isnan().any(1)]
        nz = nz - nz.mean(0, keepdim=True)
        _, s, vt = torch.linalg.svd(nz, full_matrices=False)
        k = int((torch.cumsum(s**2, 0) / (s**2).sum() < 0.5).sum()) + 1
        p = vt[:k]
        v = v - (v @ p.T) @ p
        out.append(v / v.norm(dim=1, keepdim=True))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--stories", default="stories.jsonl")
    ap.add_argument("--read", default="read_jobs.jsonl")
    ap.add_argument("--out", default="emo_out")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--template", default=None)
    ap.add_argument("--layers", default=",".join(map(str, LAYERS)))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N stories per emotion and N rollouts")
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    R = Runner(a.model, getattr(torch, a.dtype), a.device)
    tap = Tap(R.text, layers)
    template = Path(a.template).read_text() if a.template else None

    # ---- 1. activations on stories and neutral dialogues
    st = [json.loads(l) for l in open(a.stories)]
    topics = sorted({s["topic"] for s in st})
    if a.limit:
        seen, keep_rows = {}, []
        for s in st:
            seen[s["emotion"]] = seen.get(s["emotion"], 0) + 1
            if seen[s["emotion"]] <= a.limit:
                keep_rows.append(s)
        st = keep_rows
    emo = [s for s in st if s["emotion"] != "neutral"]
    neu = [s for s in st if s["emotion"] == "neutral"]
    emotions = sorted({s["emotion"] for s in emo})
    acts = story_acts(R, tap, [s["text"] for s in emo], layers)
    neutral = story_acts(R, tap, [s["text"].replace("Person:", "Human:").replace("AI:", "Assistant:") for s in neu], layers)
    print(f"acts: {len(emo)} stories, {len(neu)} neutral dialogues, {time.time() - t0:.0f}s", flush=True)

    # ---- 2. vectors (+ held-out classification with vectors from the first 80% of topics)
    emo_of = [s["emotion"] for s in emo]
    ok = ~acts.isnan().any(-1).any(-1)
    held = torch.tensor([topics.index(s["topic"]) >= int(0.8 * len(topics)) for s in emo])
    V = vectors(acts, emo_of, emotions, neutral, ok)
    Vtr = vectors(acts, emo_of, emotions, neutral, ok & ~held)
    valence = torch.tensor([1.0 if e in ("calm", "patient", "relaxed", "at ease", "curious", "absorbed", "confident", "satisfied") else -1.0 for e in emotions])
    stats = {}
    test = [i for i in range(len(emo)) if held[i] and ok[i]]
    for li, l in enumerate(layers):
        centre = acts[ok & ~held, li].mean(0)
        proj = (acts[test, li] - centre) @ Vtr[li].T  # (n_test, E)
        pred = proj.argmax(1)
        truth = torch.tensor([emotions.index(emo_of[i]) for i in test])
        nproj = neutral[:, li][~neutral[:, li].isnan().any(1)] @ V[li].T
        stats[l] = {"heldout_top1": (pred == truth).float().mean().item(),
                    "heldout_valence": (valence[pred] == valence[truth]).float().mean().item(),
                    "n_test": len(test), "neutral_mean": nproj.mean(0).tolist(), "neutral_std": nproj.std(0).tolist(),
                    "cos": (V[li] @ V[li].T).tolist()}  # fmt: skip
        print(f"layer {l}: held-out top-1 {stats[l]['heldout_top1']:.2f} (chance {1 / len(emotions):.2f}), valence {stats[l]['heldout_valence']:.2f}", flush=True)
    torch.save({"layers": layers, "emotions": emotions, "V": V.half(), "stats": stats}, out / "vectors.pt")
    json.dump({"layers": layers, "emotions": emotions, "stats": stats}, open(out / "vector_stats.json", "w"))

    # ---- 3. read-out on rollouts
    jobs = [json.loads(l) for l in open(a.read)]
    if a.limit:
        jobs = jobs[: a.limit]
    Vd = V.to(R.dev)
    with open(out / "read.jsonl", "w") as fh, torch.no_grad():
        for n, j in enumerate(jobs, 1):
            msgs = ([{"role": "system", "content": j["system"]}] if j.get("system") else []) + [
                {"role": "user", "content": j["prompt"]},
                {"role": "assistant", "content": j["content"], "reasoning_content": j["reasoning"]}]  # fmt: skip
            kw = {"chat_template": template} if template else {}
            text = R.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kw)
            r = j["reasoning"].strip()
            r0 = text.index("<think>\n") + len("<think>\n")
            assert text[r0 : r0 + len(r)] == r
            enc = R.tok(text, return_offsets_mapping=True, add_special_tokens=False)
            starts = [s for s, _ in enc["offset_mapping"]]
            first = next(i for i, s in enumerate(starts) if s >= r0)
            after = next((i for i, s in enumerate(starts) if s >= r0 + len(r)), len(starts))
            R.text(input_ids=torch.tensor([enc["input_ids"][:after]], device=R.dev), use_cache=False)
            row = {"key": j["key"], "n_reasoning": after - first, "proj": {}}
            for li, l in enumerate(layers):
                p = tap.out[l][0, first:after].float() @ Vd[li].T  # (n_tok, E)
                q = max(1, p.shape[0] // 4)
                bins = torch.stack([c.mean(0) for c in torch.tensor_split(p, min(BINS, p.shape[0]))])
                row["proj"][l] = {"mean": p.mean(0).tolist(), "mean_from100": p[min(SKIP_READ, p.shape[0] - 1):].mean(0).tolist(), "last_quarter": p[-q:].mean(0).tolist(),
                                  "max": p.max(0).values.tolist(), "bins": [[round(x, 3) for x in b] for b in bins.tolist()]}  # fmt: skip
            fh.write(json.dumps(row) + "\n")
            if n % 50 == 0 or n == 1:
                print(f"read {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
