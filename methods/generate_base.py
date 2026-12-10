"""Rungs 0 and 1 of the ladder: Qwen3.5-4B with no examples (0-shot) and with 5 excerpts by the author in the
prompt (5-shot). For each test text, writes ~400 words on the same title. Needs mlx-lm (Apple Silicon):
  python methods/generate_base.py 0shot 5shot"""
import json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path.home() / "llm-learning/models/Qwen3.5-4B-MLX-4bit"
LANGUAGES = {"en": "English", "es": "Spanish", "fr": "French", "pt": "Brazilian Portuguese"}
FORMAT = {"en": "a video script, as spoken to the camera", "es": "a video script, as spoken to the camera",
          "fr": "a video script, as spoken to the camera", "pt": "a blog post"}


def excerpt(t, n=200):
    return " ".join(t.split()[:n])


def prompt(method, lang, target, train):
    request = (f"Write {FORMAT[lang]} in {LANGUAGES[lang]}, about 400 words, on this topic: \"{target['title']}\". "
               "Output only the text itself, no title, no notes.")
    if method == "0shot":
        return request
    ex = random.Random(target["video_id"]).sample(train, 5)
    samples = "\n\n".join(f"<example {i+1}>\n{excerpt(e['text'])}\n</example {i+1}>" for i, e in enumerate(ex))
    return (f"Here are excerpts written by one author:\n\n{samples}\n\n"
            f"Imitate this author's voice and style closely (word choice, rhythm, tone, quirks). {request}")


def main():
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(str(MODEL))
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    for method in sys.argv[1:]:
        for lang in LANGUAGES:
            rows = [json.loads(l) for l in open(ROOT / f"data/eval/{lang}.jsonl")]
            out = ROOT / f"results/generations/{method}/{lang}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
            done = {json.loads(l)["video_id"] for l in open(out)} if out.exists() else set()
            for target in [a for a in rows if a["split"] == "test" and a["video_id"] not in done]:
                train = [a for a in rows if a["split"] == "train" and a["author"] == target["author"]]
                msgs = [{"role": "user", "content": prompt(method, lang, target, train)}]
                p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
                t0 = time.time()
                text = generate(model, tok, p, max_tokens=800, sampler=sampler)
                with open(out, "a") as f:
                    f.write(json.dumps(dict(author=target["author"], video_id=target["video_id"], language=lang,
                                            method=method, text=text.strip()), ensure_ascii=False) + "\n")
                print(method, lang, target["author"][:20], f"{time.time()-t0:.0f}s", len(text.split()), "words", flush=True)


if __name__ == "__main__":
    main()
