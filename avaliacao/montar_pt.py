"""Português pelo BlogSet-BR (Apache 2.0): mesmo formato de dados/avaliacao/{en,es,fr}.jsonl.
Autores escolhidos à mão entre os 80 sorteados (texto com cara de autoral; portais, repostadores e spam fora).
Os blogs misturam texto próprio com copiado, então o pt é mais ruidoso que as transcrições."""
import glob, json, random, re
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
N_TESTE, MAX_TREINO = 5, 40
AUTORES = ["Sonia Delsin", "Inominável Ser", "osvaldo ferraz", "Charles Netto", "Jiddu Saldanha", "Beth Piancó",
           "José Antonio Klaes Roig", "Selene", "Fábio Pires", "Marcos Mundim", "Eliana Lopes", "Paulo Roberto de Almeida"]
TAG = re.compile(r"<[^>]+>|\(adsbygoogle[^;]*;|https?://\S+")
PT = re.compile(r"\b(que|não|uma|para|com|você|mais|isso|também|então)\b", re.I)
EN_ES = re.compile(r"\b(the|and|with|para el|que el|los|las|una vez)\b", re.I)


def limpar(t):
    return " ".join(TAG.sub(" ", t or "").replace("&nbsp;", " ").split())


def main():
    d = pd.concat(pd.read_parquet(f) for f in glob.glob(str(RAIZ / "dados/blogset/train-*.parquet")))
    d = d[d.author_displayname.isin(AUTORES)].copy()
    d["texto"] = d.text.map(limpar)
    d["palavras"] = d.texto.str.split().str.len()
    d = d[(d.palavras >= 150) & (d.palavras <= 3000)]
    d = d[d.texto.map(lambda t: len(PT.findall(t)) > 2 * len(EN_ES.findall(t)))]  # só português
    d = d.drop_duplicates("post_id").drop_duplicates("texto")
    d = d[~d.texto.str[:300].duplicated()]
    linhas = []
    for nome in AUTORES:
        g = d[d.author_displayname == nome]
        if g.author_id.nunique() > 1:
            g = g[g.author_id == g.author_id.value_counts().index[0]]
        ids = sorted(g.post_id); random.Random(nome).shuffle(ids)
        teste, treino = set(ids[:N_TESTE]), set(ids[N_TESTE:N_TESTE + MAX_TREINO])
        for _, r in g[g.post_id.isin(teste | treino)].iterrows():
            linhas.append(dict(autor=nome, canal_id=r.author_id, lingua="pt", video_id=r.post_id, link=f"blog:{r.blog_id}",
                               titulo=r.title, data=str(r._published), licenca="Apache-2.0 (BlogSet-BR)",
                               parte="teste" if r.post_id in teste else "treino", texto=r.texto))
    with open(RAIZ / "dados/avaliacao/pt.jsonl", "w") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(pd.DataFrame(linhas).groupby(["autor", "parte"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
