"""Portuguese from BlogSet-BR (Apache 2.0), in the same format as data/eval/{en,es,fr}.jsonl.
Authors hand-picked among the 80 sampled (text that reads as the author's own; portals, reposters and spam left out).
Blogs mix original and copied text, so Portuguese is noisier than the transcripts."""
import glob, json, random, re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
N_TEST, MAX_TRAIN = 5, 40
AUTHORS = ["Sonia Delsin", "Inominável Ser", "osvaldo ferraz", "Charles Netto", "Jiddu Saldanha", "Beth Piancó",
           "José Antonio Klaes Roig", "Selene", "Fábio Pires", "Marcos Mundim", "Eliana Lopes", "Paulo Roberto de Almeida"]
TAG = re.compile(r"<[^>]+>|\(adsbygoogle[^;]*;|https?://\S+")
# common Portuguese words vs. common English/Spanish words, to keep only posts written in Portuguese
PT = re.compile(r"\b(que|não|uma|para|com|você|mais|isso|também|então)\b", re.I)
EN_ES = re.compile(r"\b(the|and|with|para el|que el|los|las|una vez)\b", re.I)


def clean(t):
    return " ".join(TAG.sub(" ", t or "").replace("&nbsp;", " ").split())


def main():
    d = pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / "data/blogset/train-*.parquet")))
    d = d[d.author_displayname.isin(AUTHORS)].copy()
    d["clean_text"] = d.text.map(clean)
    d["words"] = d.clean_text.str.split().str.len()
    d = d[(d.words >= 150) & (d.words <= 3000)]
    d = d[d.clean_text.map(lambda t: len(PT.findall(t)) > 2 * len(EN_ES.findall(t)))]  # Portuguese only
    d = d.drop_duplicates("post_id").drop_duplicates("clean_text")
    d = d[~d.clean_text.str[:300].duplicated()]
    rows = []
    for name in AUTHORS:
        g = d[d.author_displayname == name]
        if g.author_id.nunique() > 1:
            g = g[g.author_id == g.author_id.value_counts().index[0]]
        ids = sorted(g.post_id); random.Random(name).shuffle(ids)
        test, train = set(ids[:N_TEST]), set(ids[N_TEST:N_TEST + MAX_TRAIN])
        for _, r in g[g.post_id.isin(test | train)].iterrows():
            rows.append(dict(author=name, channel_id=r.author_id, language="pt", video_id=r.post_id, link=f"blog:{r.blog_id}",
                             title=r.title, date=str(r._published), license="Apache-2.0 (BlogSet-BR)",
                             split="test" if r.post_id in test else "train", text=r.clean_text))
    with open(ROOT / "data/eval/pt.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(pd.DataFrame(rows).groupby(["author", "split"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
