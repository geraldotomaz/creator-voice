"""Reads only the chosen files (without storing them) and keeps the texts of the candidate channels."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/texts"
if os.environ.get("TEXTS_OUT"): OUT = ROOT / os.environ["TEXTS_OUT"]
COLS = ["video_id", "video_link", "title", "text", "channel", "channel_id", "date",
        "license", "original_language", "transcription_language", "word_count"]


def one(fs, name, channels):
    target = OUT / name
    if target.exists():
        return name, "already"
    for _ in range(3):
        try:
            t = pq.read_table(fs.open(f"datasets/PleIAs/YouTube-Commons/{name}"), columns=COLS)
            m = pc.and_(pc.is_in(t["channel_id"], value_set=pa.array(sorted(channels))),
                        pc.equal(t["original_language"], t["transcription_language"]))
            t = t.filter(m)
            pq.write_table(t, target)
            return name, t.num_rows
        except Exception as e:
            err = e
    return name, f"error {err}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    choice = json.load(open(ROOT / "data" / (sys.argv[2] if len(sys.argv) > 2 else "choice.json")))
    channels = {c["channel"] for c in choice["channels"]}
    fs = HfFileSystem()
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        for i, (n, r) in enumerate(ex.map(lambda a: one(fs, a, channels), choice["files"]), 1):
            print(i, len(choice["files"]), n, r, flush=True)


if __name__ == "__main__":
    main()
