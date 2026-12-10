"""Builds the evaluation set: for each author, splits whole videos into train and test."""
import glob, json, random, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
N_TEST, MAX_TRAIN, MIN_VIDEOS = 5, 40, 15
MARKS = re.compile(r"\[(music|musique|música|applause|applaudissements|aplausos|risas|rires|laughter)[^\]]*\]", re.I)


def clean(t):
    t = MARKS.sub(" ", t).replace("&nbsp;", " ")
    return " ".join(t.split())


def main():
    authors = json.load(open(ROOT / "evaluation/authors.json"))
    df = pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/texts*/*.parquet"))).drop_duplicates("video_id")
    df = df[(df.word_count >= 150) & (df.word_count <= 3000) & (df.original_language == df.transcription_language)]
    out = ROOT / "data/eval"; out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for language, names in authors.items():
        rows = []
        for name in names:
            g = df[(df.channel == name) & (df.original_language == language)]
            if g.channel_id.nunique() > 1:  # repeated name: keep the channel with the most videos
                g = g[g.channel_id == g.channel_id.value_counts().index[0]]
            if len(g) < MIN_VIDEOS:
                print("skipped", language, name, len(g)); continue
            ids = sorted(g.video_id); random.Random(name).shuffle(ids)
            test, train = set(ids[:N_TEST]), set(ids[N_TEST:N_TEST + MAX_TRAIN])
            for _, r in g.iterrows():
                if r.video_id in test or r.video_id in train:
                    rows.append(dict(author=name, channel_id=r.channel_id, language=language, video_id=r.video_id,
                                     link=r.video_link, title=r.title, date=r.date, license=r.license,
                                     split="test" if r.video_id in test else "train", text=clean(r.text)))
        with open(out / f"{language}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[language] = pd.DataFrame(rows).groupby("split").author.agg(["nunique", "size"]).to_dict()
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
