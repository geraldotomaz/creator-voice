"""Scans only the YouTube-Commons metadata (without downloading the texts) and counts, per channel and
language, the videos with an ORIGINAL transcript (transcript in the video's language)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["video_id", "channel_id", "channel", "original_language",
        "transcription_language", "word_count", "license", "date"]
OUT = Path(__file__).resolve().parent.parent / "data" / "metadata"


def one(fs, name):
    target = OUT / (Path(name).stem + ".parquet")
    if target.exists():
        return name, "already"
    for attempt in range(3):
        try:
            df = pq.read_table(fs.open(f"datasets/PleIAs/YouTube-Commons/{name}"), columns=COLS).to_pandas()
            df = df[df.original_language == df.transcription_language]
            df.to_parquet(target)
            return name, len(df)
        except Exception as e:  # flaky network
            err = e
    return name, f"error {err}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    names = sorted(p.split("/")[-1] for p in fs.ls("datasets/PleIAs/YouTube-Commons", detail=False)
                   if p.endswith(".parquet"))
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for i, (name, r) in enumerate(ex.map(lambda n: one(fs, n), names), 1):
            print(i, len(names), name, r, flush=True)


if __name__ == "__main__":
    main()
