"""Second round for Spanish only: channels with many videos and a name that doesn't sound like an institution."""
import glob, json, os, random, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from prefilter import INSTITUTION

ROOT = Path(__file__).resolve().parent.parent
TARGET, MAX_FILES, N = 20, 40, 60

frames = []
for f in glob.glob(str(ROOT / "data/metadata/*.parquet")):
    d = pd.read_parquet(f); d["file"] = os.path.basename(f); frames.append(d)
d = pd.concat(frames).drop_duplicates("video_id")
d = d[(d.word_count >= 150) & (d.word_count <= 3000) & (d.original_language == "es")]
already = set(os.listdir(ROOT / "data/texts"))
known_channels = set(pd.concat(pd.read_parquet(f)[["channel_id"]] for f in glob.glob(str(ROOT / "data/texts/*.parquet"))).channel_id)
n = d.groupby("channel_id").agg(n=("video_id", "size"), name=("channel", "first"))
cands = [c for c, r in n.iterrows() if r.n >= 60 and not INSTITUTION.search(r["name"]) and c not in known_channels]
targets = set(random.Random(11).sample(cands, min(N, len(cands))))
d = d[d.channel_id.isin(targets)]
# videos already present in the files that were read count toward the target
missing = {c: TARGET - len(d[(d.channel_id == c) & d.file.isin(already)]) for c in targets}
chosen = []
while len(chosen) < MAX_FILES and any(v > 0 for v in missing.values()):
    rest = d[~d.file.isin(already | set(chosen))]
    gain = rest.groupby("file").apply(lambda g: sum(min(v, max(missing[c], 0)) for c, v in g.channel_id.value_counts().items()))
    a = gain.idxmax(); chosen.append(a)
    for c, v in d[d.file == a].channel_id.value_counts().items():
        missing[c] -= v
print(len(cands), "candidates;", len(chosen), "new files;", sum(v <= 0 for v in missing.values()), "complete channels")
choice = json.load(open(ROOT / "data/choice.json"))
choice["files"] = chosen
choice["channels"] += [{"channel": c, "name": n.loc[c, "name"], "language": "es", "role": "mono"} for c in targets]
json.dump(choice, open(ROOT / "data/choice_es.json", "w"), ensure_ascii=False, indent=1)
