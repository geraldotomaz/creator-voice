"""Picks candidate channels and the smallest set of files that gives each of them ~20 videos (greedy)."""
import glob, json, os, random
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PER_LANGUAGE, BILINGUAL, TARGET, MAX_FILES = 50, 40, 20, 60


def load():
    frames = []
    for f in glob.glob(str(ROOT / "data/metadata/*.parquet")):
        d = pd.read_parquet(f); d["file"] = os.path.basename(f); frames.append(d)
    df = pd.concat(frames).drop_duplicates("video_id")
    return df[(df.word_count >= 150) & (df.word_count <= 3000)]


def main():
    rnd = random.Random(7)
    d = load()
    n = d.groupby(["channel_id", "original_language"]).size().unstack(fill_value=0)
    targets = {}  # (channel, language) -> role
    bi = n[((n >= 40).sum(axis=1) >= 2) & ((n[["en", "es", "fr"]] >= 40).sum(axis=1) >= 2)]
    for c in rnd.sample(list(bi.index), min(BILINGUAL, len(bi))):
        for l in ["en", "es", "fr"]:
            if bi.loc[c, l] >= 40:
                targets[(c, l)] = "bilingual"
    for l in ["en", "es", "fr"]:
        cands = [c for c in n.index[n[l] >= 100] if (c, l) not in targets and c not in bi.index]
        for c in rnd.sample(cands, min(PER_LANGUAGE, len(cands))):
            targets[(c, l)] = "mono"
    d = d[[(c, l) in targets for c, l in zip(d.channel_id, d.original_language)]]
    missing = {k: TARGET for k in targets}
    chosen = []
    while len(chosen) < MAX_FILES and any(v > 0 for v in missing.values()):
        gain = {}
        for a, g in d[~d.file.isin(chosen)].groupby("file"):
            cnt = g.groupby(["channel_id", "original_language"]).size()
            gain[a] = sum(min(v, missing[k]) for k, v in cnt.items())
        a = max(gain, key=gain.get)
        chosen.append(a)
        for k, v in d[d.file == a].groupby(["channel_id", "original_language"]).size().items():
            missing[k] = max(0, missing[k] - v)
    ok = [k for k, v in missing.items() if v == 0]
    print("files:", len(chosen))
    print("complete:", pd.Series([l + "/" + targets[(c, l)] for c, l in ok]).value_counts().to_dict())
    names = d.drop_duplicates("channel_id").set_index("channel_id").channel.to_dict()
    json.dump({"files": chosen,
               "channels": [{"channel": c, "name": names[c], "language": l, "role": targets[(c, l)]} for c, l in ok]},
              open(ROOT / "data/choice.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
