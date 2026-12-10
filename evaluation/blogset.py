"""BlogSet-BR (Apache 2.0, mirror eduagarcia/blogset-br on Hugging Face), read without storing the files.
Step 1: count posts per author (metadata only). Step 2: keep the texts of the chosen authors."""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
REPO = "datasets/eduagarcia/blogset-br/data"
OUT = ROOT / "data/blogset"
MIN_CHARS, MAX_CHARS = 900, 18000  # ~150 to 3000 words


def files(fs):
    return sorted(p for p in fs.ls(REPO, detail=False) if p.endswith(".parquet"))


def count(fs, p):
    t = pq.read_table(fs.open(p), columns=["author_id", "blog_id", "text_length"]).to_pandas()
    t = t[(t.text_length >= MIN_CHARS) & (t.text_length <= MAX_CHARS)]
    return t.groupby("author_id").agg(n=("blog_id", "size"), blogs=("blog_id", "nunique"))


def collect(fs, p, authors):
    target = OUT / Path(p).name
    if not target.exists():
        t = pq.read_table(fs.open(p))
        m = pc.and_(pc.is_in(t["author_id"].cast(pa.string()), value_set=pa.array(sorted(authors), type=pa.string())),
                    pc.and_(pc.greater_equal(t["text_length"], MIN_CHARS), pc.less_equal(t["text_length"], MAX_CHARS)))
        pq.write_table(t.filter(m), target)
    return p


def main(step):
    OUT.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    ps = files(fs)
    if step == "1":
        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(lambda p: count(fs, p), ps))
        c = pd.concat(parts).groupby(level=0).sum()
        c.to_parquet(OUT / "counts.parquet")
        print(len(c), "authors;", (c.n >= 40).sum(), "with >=40 posts;", (c.n >= 100).sum(), "with >=100")
    else:
        c = pd.read_parquet(OUT / "counts.parquet")
        # step 1 sums "blogs" per file, so it is useless here; filtering by blog happens after collection
        cands = sorted(c.index[c.n >= 60])
        authors = random.Random(7).sample(cands, min(80, len(cands)))
        json.dump(authors, open(OUT / "authors.json", "w"))
        with ThreadPoolExecutor(3) as ex:
            for i, p in enumerate(ex.map(lambda p: collect(fs, p, set(authors)), ps), 1):
                print(i, len(ps), p, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
