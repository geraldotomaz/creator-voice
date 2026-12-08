"""Escolhe canais candidatos e o menor conjunto de arquivos que dá ~25 vídeos a cada um (guloso)."""
import glob, json, os, random
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
POR_LINGUA, BILINGUES, ALVO, MAX_ARQ = 50, 40, 20, 60


def carregar():
    fr = []
    for f in glob.glob(str(RAIZ / "dados/metadados/*.parquet")):
        d = pd.read_parquet(f); d["arquivo"] = os.path.basename(f); fr.append(d)
    df = pd.concat(fr).drop_duplicates("video_id")
    return df[(df.word_count >= 150) & (df.word_count <= 3000)]


def main():
    rnd = random.Random(7)
    d = carregar()
    n = d.groupby(["channel_id", "original_language"]).size().unstack(fill_value=0)
    alvos = {}  # (canal, língua) -> papel
    bi = n[((n >= 40).sum(axis=1) >= 2) & ((n[["en", "es", "fr"]] >= 40).sum(axis=1) >= 2)]
    for c in rnd.sample(list(bi.index), min(BILINGUES, len(bi))):
        for l in ["en", "es", "fr"]:
            if bi.loc[c, l] >= 40:
                alvos[(c, l)] = "bilingue"
    for l in ["en", "es", "fr"]:
        cands = [c for c in n.index[n[l] >= 100] if (c, l) not in alvos and c not in bi.index]
        for c in rnd.sample(cands, min(POR_LINGUA, len(cands))):
            alvos[(c, l)] = "mono"
    d = d[[(c, l) in alvos for c, l in zip(d.channel_id, d.original_language)]]
    falta = {k: ALVO for k in alvos}
    escolhidos = []
    while len(escolhidos) < MAX_ARQ and any(v > 0 for v in falta.values()):
        ganho = {}
        for a, g in d[~d.arquivo.isin(escolhidos)].groupby("arquivo"):
            cont = g.groupby(["channel_id", "original_language"]).size()
            ganho[a] = sum(min(v, falta[k]) for k, v in cont.items())
        a = max(ganho, key=ganho.get)
        escolhidos.append(a)
        for k, v in d[d.arquivo == a].groupby(["channel_id", "original_language"]).size().items():
            falta[k] = max(0, falta[k] - v)
    ok = [k for k, v in falta.items() if v == 0]
    print("arquivos:", len(escolhidos))
    print("completos:", pd.Series([l + "/" + alvos[(c, l)] for c, l in ok]).value_counts().to_dict())
    nomes = d.drop_duplicates("channel_id").set_index("channel_id").channel.to_dict()
    json.dump({"arquivos": escolhidos,
               "canais": [{"canal": c, "nome": nomes[c], "lingua": l, "papel": alvos[(c, l)]} for c, l in ok]},
              open(RAIZ / "dados/escolha.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
