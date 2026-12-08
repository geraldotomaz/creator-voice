"""Lê só os arquivos escolhidos (sem gravá-los) e guarda os textos dos canais candidatos."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
from huggingface_hub import HfFileSystem

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "dados/textos"
import os as _os
if _os.environ.get("SAIDA_TEXTOS"): SAIDA = RAIZ / _os.environ["SAIDA_TEXTOS"]
COLS = ["video_id", "video_link", "title", "text", "channel", "channel_id", "date",
        "license", "original_language", "transcription_language", "word_count"]


def um(fs, nome, canais):
    alvo = SAIDA / nome
    if alvo.exists():
        return nome, "ja"
    for _ in range(3):
        try:
            t = pq.read_table(fs.open(f"datasets/PleIAs/YouTube-Commons/{nome}"), columns=COLS)
            m = pc.and_(pc.is_in(t["channel_id"], value_set=pa.array(sorted(canais))),
                        pc.equal(t["original_language"], t["transcription_language"]))
            t = t.filter(m)
            pq.write_table(t, alvo)
            return nome, t.num_rows
        except Exception as e:
            err = e
    return nome, f"erro {err}"


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    e = json.load(open(RAIZ / "dados" / (sys.argv[2] if len(sys.argv) > 2 else "escolha.json")))
    canais = {c["canal"] for c in e["canais"]}
    fs = HfFileSystem()
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        for i, (n, r) in enumerate(ex.map(lambda a: um(fs, a, canais), e["arquivos"]), 1):
            print(i, len(e["arquivos"]), n, r, flush=True)


if __name__ == "__main__":
    main()
