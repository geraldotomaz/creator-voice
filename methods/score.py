"""Runs the authorship ruler (evaluation/ruler.py) on the generated texts: is the target author recognized?
  python methods/score.py   -> results/scores.json and a table
  GENERATIONS: folder of generations (default results/generations); SCORES_OUT: output file;
  COPY_N: a sequence of N words identical to the author's material counts as copied (default 8)."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
import ruler

COPY_N = int(os.environ.get("COPY_N", 8))


def ngrams(words, n=COPY_N):
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def without_copies(text, known):
    """Drops the words covered by n-grams already in the author's training texts. Returns (text, copied fraction)."""
    p = text.split(); low = [w.lower() for w in p]; marked = [False] * len(p)
    for i in range(len(p) - COPY_N + 1):
        if tuple(low[i:i + COPY_N]) in known:
            for j in range(i, i + COPY_N):
                marked[j] = True
    return " ".join(w for w, m in zip(p, marked) if not m), (sum(marked) / len(p) if p else 0.0)


def main():
    calib = json.load(open(ROOT / "results/ruler_calibration.json"))
    res = {}
    for method_dir in sorted((ROOT / os.environ.get("GENERATIONS", "results/generations")).iterdir()):
        for path in sorted(method_dir.glob("*.jsonl")):
            lang = path.stem
            gen = [json.loads(l) for l in open(path)]
            ev = [json.loads(l) for l in open(ROOT / f"data/eval/{lang}.jsonl")]
            known = {}
            for a in ev:
                if a["split"] == "train":
                    known.setdefault(a["author"], set()).update(ngrams(a["text"].lower().split()))
            copies = []
            for x in gen:
                x["text"], c = without_copies(x["text"], known.get(x["author"], set())); copies.append(c)
            for variant in ruler.VARIANTS:
                model, mask, _ = ruler.train(lang, variant)
                te = [(x["author"], t) for x in gen for t in ruler.chunks(x["text"], limit=3)]
                if not te:
                    continue
                prob, top1, top3 = ruler.score(model, mask, [t for _, t in te], [a for a, _ in te])
                c = calib[f"{lang}/{variant}"]
                res[f"{method_dir.name}/{lang}/{variant}"] = dict(
                    texts=len(gen), chunks=len(te), top1=round(top1.mean(), 3), top3=round(top3.mean(), 3),
                    floor=c["floor_top1"], ceiling=c["ceiling_top1"],
                    gap_closed=round((top1.mean() - c["floor_top1"]) / (c["ceiling_top1"] - c["floor_top1"]), 3),
                    copy=round(sum(copies) / len(copies), 3))
    json.dump(res, open(ROOT / os.environ.get("SCORES_OUT", "results/scores.json"), "w"), indent=1)
    for k, v in res.items():
        print(f"{k:22} n={v['texts']:3} top1={v['top1']:.2f} top3={v['top3']:.2f} floor={v['floor']:.2f} "
              f"ceiling={v['ceiling']:.2f} gap={v['gap_closed']:+.0%} copy={v['copy']:.0%}")


if __name__ == "__main__":
    main()
