"""Varre só os metadados do YouTube-Commons (sem baixar os textos) e conta,
por canal e língua, os vídeos com transcrição ORIGINAL (transcrição na língua do vídeo)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLS = ["video_id", "channel_id", "channel", "original_language",
        "transcription_language", "word_count", "license", "date"]
SAIDA = Path(__file__).resolve().parent.parent / "dados" / "metadados"


def um(fs, nome):
    alvo = SAIDA / (Path(nome).stem + ".parquet")
    if alvo.exists():
        return nome, "ja"
    for tentativa in range(3):
        try:
            df = pq.read_table(fs.open(f"datasets/PleIAs/YouTube-Commons/{nome}"), columns=COLS).to_pandas()
            df = df[df.original_language == df.transcription_language]
            df.to_parquet(alvo)
            return nome, len(df)
        except Exception as e:  # rede instável
            err = e
    return nome, f"erro {err}"


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    nomes = sorted(p.split("/")[-1] for p in fs.ls("datasets/PleIAs/YouTube-Commons", detail=False)
                   if p.endswith(".parquet"))
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex:
        for i, (nome, r) in enumerate(ex.map(lambda n: um(fs, n), nomes), 1):
            print(i, len(nomes), nome, r, flush=True)


if __name__ == "__main__":
    main()
