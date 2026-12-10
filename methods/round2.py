"""LoRA round 2: merges the outputs of the two Kaggle kernels (results/kaggle-cv-p0 and -p1) and builds one folder
per method in the format of methods/score.py and methods/quality_judge.py.
  python methods/round2.py
Outputs:
  results/generations_r2_12/  the 12 authors of round 1 (fair comparison with 0-shot and 5-shot):
      0shot, 5shot, lora, outline_lora (round 1) + lora2, outline_lora2, lora2_rerank (round 2)
  results/generations_r2_24/  all 24 authors, round 2 only
lora2 = first sample (no selection). lora2_rerank = of the 3 samples, the one with the least repetition (repeated
8-grams), a criterion that doesn't look at the authorship ruler, so the selection isn't circular."""
import json, shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def repetition(text, n=8):
    p = text.lower().split()
    g = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
    return sum(c - 1 for c in g.values()) / max(1, len(p))


def write(folder, method, recs):
    by_lang = defaultdict(list)
    for x in recs:
        by_lang[x["language"]].append({**x, "method": method})
    (folder / method).mkdir(parents=True, exist_ok=True)
    for lang, xs in by_lang.items():
        with open(folder / method / f"{lang}.jsonl", "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in xs)


def main():
    gen = [json.loads(l) for p in (0, 1) for l in open(RES / f"kaggle-cv-p{p}/generations.jsonl")]
    authors12 = {json.loads(l)["author"] for l in open(RES / "kaggle-lora/generations.jsonl")}
    cand = defaultdict(list)
    for x in gen:
        if x["method"] == "lora":
            cand[x["video_id"]].append(x)
    methods = {
        "lora2": [x for x in gen if x["method"] == "lora" and x["sample"] == 0],
        "outline_lora2": [x for x in gen if x["method"] == "outline_lora"],
        "lora2_rerank": [min(xs, key=lambda x: repetition(x["text"])) for xs in cand.values()],
    }
    for name, keep in (("generations_r2_24", lambda a: True), ("generations_r2_12", lambda a: a in authors12)):
        folder = RES / name
        shutil.rmtree(folder, ignore_errors=True)
        for m, recs in methods.items():
            write(folder, m, [x for x in recs if keep(x["author"])])
        if name.endswith("12"):
            for m in ("0shot", "5shot", "lora", "outline_lora"):
                shutil.copytree(RES / "generations_12" / m, folder / m)
        print(name, {m: sum(1 for x in recs if keep(x["author"])) for m, recs in methods.items()})
    print("mean repetition (share of words in repeated 8-grams):",
          {m: round(sum(repetition(x["text"]) for x in recs) / len(recs), 3) for m, recs in methods.items()})


if __name__ == "__main__":
    main()
