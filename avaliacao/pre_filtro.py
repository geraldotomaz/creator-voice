"""Ranqueia canais candidatos a 'um autor só': fala em 1ª pessoa do singular e nome que não soa a instituição."""
import glob, re
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
EU = {"en": r"\b(i|i'm|i've|my|me|myself)\b",
      "fr": r"\b(je|j'|moi|mon|ma|mes)\b|\bj'",
      "es": r"\b(yo|mi|mis|me|conmigo|estoy|soy)\b"}
INST = re.compile(r"\b(tv|news|noticias|canal|radio|universit|univ|institut|school|college|conf|media|"
                  r"press|prensa|gr[aá]fica|diario|journal|france \d|bnf|biblioth|soci[eé]t[eé]|engineering|"
                  r"extension|official|oficial|notimex|telenord|informe|info)\b|tv\b", re.I)


def carregar():
    df = pd.concat(pd.read_parquet(f) for f in glob.glob(str(RAIZ / "dados/textos*/*.parquet"))).drop_duplicates("video_id")
    return df[(df.word_count >= 150) & (df.word_count <= 3000)]


def main():
    df = carregar()
    linhas = []
    for (c, l), g in df.groupby(["channel_id", "original_language"]):
        if len(g) < 20 or l not in EU:
            continue
        txt = " ".join(g.text.str.lower())
        n = len(txt.split())
        eu = len(re.findall(EU[l], txt)) / max(n, 1)
        musica = txt.count("[music") + txt.count("[musique") + txt.count("[música")
        linhas.append(dict(canal=c, lingua=l, nome=g.channel.iloc[0], videos=len(g), eu=round(eu * 100, 2),
                           inst=bool(INST.search(g.channel.iloc[0])), musica_por_video=round(musica / len(g), 1),
                           titulos=" || ".join(t[:50] for t in g.title.head(3))))
    r = pd.DataFrame(linhas).sort_values(["lingua", "eu"], ascending=[True, False])
    r.to_csv(RAIZ / "dados/pre_filtro.csv", index=False)
    return r


if __name__ == "__main__":
    r = main()
    for l, g in r[~r.inst].groupby("lingua"):
        print("=====", l, len(g))
        for _, x in g.head(22).iterrows():
            print(f"{x.eu:5} {x.videos:3} {x.musica_por_video:4} {x.nome[:28]:28} | {x.titulos[:120]}")
