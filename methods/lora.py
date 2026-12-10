"""Rung 2 of the ladder: one LoRA per author on Qwen3.5-4B (MLX, on the Mac), trained only on that author's
training texts. The training request is the same as 0-shot (title -> text), so at generation time the LoRA gets
the 0-shot prompt.
  python methods/lora.py 3      # first 3 authors (alphabetical order) per language"""
import json, math, random, re, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import generate_base as g

ROOT = g.ROOT
WORDS, EPOCHS, BATCH = 400, 2, 2


def pieces(text, n=WORDS):
    """Pieces of ~n words that end at a sentence boundary (punctuated text); without punctuation, cut every n."""
    sentences = [s for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    if len(sentences) < 3:
        p = text.split()
        return [" ".join(p[i:i + n]) for i in range(0, len(p), n) if len(p[i:i + n]) >= 120]
    out, current = [], []
    for s in sentences:
        current.append(s)
        if sum(len(x.split()) for x in current) >= n:
            out.append(" ".join(current)); current = []
    if sum(len(x.split()) for x in current) >= 120:
        out.append(" ".join(current))
    return out


def build_data(lang, author, rows, folder):
    ex = []
    for a in [x for x in rows if x["split"] == "train" and x["author"] == author]:
        for t in pieces(a["text"]):
            ex.append({"messages": [{"role": "user", "content": g.prompt("0shot", lang, a, [])},
                                    {"role": "assistant", "content": t}]})
    random.Random(author).shuffle(ex)
    n_val = max(2, len(ex) // 10)
    folder.mkdir(parents=True, exist_ok=True)
    for name, part in (("valid", ex[:n_val]), ("train", ex[n_val:])):
        with open(folder / f"{name}.jsonl", "w") as f:
            for e in part:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return len(ex) - n_val


def main():
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    per_language = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    outlines_path = ROOT / "results/outlines.jsonl"
    outlines = {json.loads(l)["video_id"]: json.loads(l)["outline"] for l in open(outlines_path)} if outlines_path.exists() else {}
    for lang in g.LANGUAGES:
        rows = [json.loads(l) for l in open(ROOT / f"data/eval/{lang}.jsonl")]
        authors = sorted({a["author"] for a in rows})[:per_language]
        out = ROOT / f"results/generations/lora/{lang}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["video_id"] for l in open(out)} if out.exists() else set()
        for author in authors:
            tests = [a for a in rows if a["split"] == "test" and a["author"] == author and a["video_id"] not in done]
            if not tests:
                continue
            base = ROOT / "adapters" / lang / author.replace("/", "_")
            n = build_data(lang, author, rows, base / "data")
            iters = max(50, math.ceil(EPOCHS * n / BATCH))
            t0 = time.time()
            if not (base / "adapters.safetensors").exists():
                subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "--model", str(g.MODEL), "--train",
                                "--data", str(base / "data"), "--adapter-path", str(base), "--mask-prompt",
                                "--batch-size", str(BATCH), "--iters", str(iters), "--learning-rate", "1e-4",
                                "--num-layers", "16", "--max-seq-length", "1024", "--grad-checkpoint",
                                "--steps-per-eval", "1000", "--steps-per-report", "50"], check=True)
            train_time = time.time() - t0
            model, tok = load(str(g.MODEL), adapter_path=str(base))
            for target in tests:
                variants = [("lora", g.prompt("0shot", lang, target, []))]
                if target["video_id"] in outlines:  # rung "Claude plans, ours writes"
                    variants.append(("outline_lora", g.prompt("0shot", lang, target, []) +
                                     "\n\nFollow this outline (content only; the voice is yours):\n" + outlines[target["video_id"]]))
                for method, request in variants:
                    p = tok.apply_chat_template([{"role": "user", "content": request}], add_generation_prompt=True,
                                                enable_thinking=False, tokenize=False)
                    text = generate(model, tok, p, max_tokens=800, sampler=sampler)
                    path = out if method == "lora" else ROOT / f"results/generations/{method}/{lang}.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with open(path, "a") as f:
                        f.write(json.dumps(dict(author=author, video_id=target["video_id"], language=lang, method=method,
                                                text=text.strip()), ensure_ascii=False) + "\n")
            print(f"lora {lang} {author[:20]}: {n} examples, {iters} steps, training {train_time/60:.1f} min", flush=True)
            del model


if __name__ == "__main__":
    main()
