"""Authorship ruler per language: a character n-gram classifier trained on the training texts.
Measures the ceiling (real test chunks by the author) and the floor (chance = 1/N).
Variants: 'full'; 'style' (content words masked, so topic alone isn't rewarded); 'normal' (style on lowercased
text without punctuation, so FORMAT isn't rewarded: YouTube's automatic transcripts have almost no punctuation,
and a model trained on them copies that format)."""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
CHUNK_WORDS, N_FUNCTION_WORDS = 200, 300
VARIANTS = ["full", "style", "normal"]


def chunks(text, n=CHUNK_WORDS, limit=None):
    w = text.split()
    out = [" ".join(w[i:i + n]) for i in range(0, max(len(w) - n // 2, 1), n)]
    return out[:limit] if limit else out


class Mask:
    """Keeps the language's most frequent (function) words and replaces the rest with the word's 'shape'."""
    def __init__(self, texts):
        c = Counter(w for t in texts for w in re.findall(r"\w+", t.lower()))
        self.keep = {w for w, _ in c.most_common(N_FUNCTION_WORDS)}

    def __call__(self, t):
        return re.sub(r"\w+", lambda m: m.group(0) if m.group(0).lower() in self.keep
                      else ("N" if m.group(0).isdigit() else "x" * min(len(m.group(0)), 8)), t)


def normalize(t):
    return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())


def load(language):
    return [json.loads(l) for l in open(ROOT / f"data/eval/{language}.jsonl")]


def train(language, variant):
    rows = load(language)
    tr = [(a["author"], t) for a in rows if a["split"] == "train" for t in chunks(a["text"], limit=6)]
    if variant == "normal":
        m = Mask([normalize(t) for _, t in tr]); mask = lambda t: m(normalize(t))
    else:
        mask = Mask([t for _, t in tr]) if variant == "style" else (lambda t: t)
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                                          min_df=2, max_features=200_000),
                          LogisticRegression(max_iter=3000, C=10))
    model.fit([mask(t) for _, t in tr], [a for a, _ in tr])
    return model, mask, rows


def score(model, mask, texts, authors):
    """Probability of the target author and whether it is top-1 / top-3."""
    p = model.predict_proba([mask(t) for t in texts])
    cls = list(model.classes_)
    idx = np.array([cls.index(a) for a in authors])
    prob = p[np.arange(len(texts)), idx]
    rank = (p > prob[:, None]).sum(axis=1)
    return prob, rank == 0, rank < 3


def main():
    path = ROOT / "results/ruler_calibration.json"
    res = json.load(open(path)) if path.exists() else {}
    for language in sys.argv[1:] or ["en", "es", "fr", "pt"]:
        for variant in VARIANTS:
            model, mask, rows = train(language, variant)
            te = [(a["author"], t) for a in rows if a["split"] == "test" for t in chunks(a["text"], limit=3)]
            prob, top1, top3 = score(model, mask, [t for _, t in te], [a for a, _ in te])
            n = len(model.classes_)
            res[f"{language}/{variant}"] = dict(authors=n, chunks=len(te), floor_top1=round(1 / n, 3),
                                                ceiling_top1=round(top1.mean(), 3), ceiling_top3=round(top3.mean(), 3),
                                                mean_author_prob=round(prob.mean(), 3))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
