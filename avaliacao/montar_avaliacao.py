"""Monta o conjunto de avaliação: por autor, separa vídeos inteiros em treino e teste."""
import glob, json, random, re
from pathlib import Path
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
N_TESTE, MAX_TREINO, MIN_VIDEOS = 5, 40, 15
MARCAS = re.compile(r"\[(music|musique|música|applause|applaudissements|aplausos|risas|rires|laughter)[^\]]*\]", re.I)


def limpar(t):
    t = MARCAS.sub(" ", t).replace("&nbsp;", " ")
    return " ".join(t.split())


def main():
    autores = json.load(open(RAIZ / "avaliacao/autores.json"))
    df = pd.concat(pd.read_parquet(f) for f in glob.glob(str(RAIZ / "dados/textos*/*.parquet"))).drop_duplicates("video_id")
    df = df[(df.word_count >= 150) & (df.word_count <= 3000) & (df.original_language == df.transcription_language)]
    saida = RAIZ / "dados/avaliacao"; saida.mkdir(parents=True, exist_ok=True)
    resumo = {}
    for lingua, nomes in autores.items():
        linhas = []
        for nome in nomes:
            g = df[(df.channel == nome) & (df.original_language == lingua)]
            if g.channel_id.nunique() > 1:  # nome repetido: fica com o canal de mais vídeos
                g = g[g.channel_id == g.channel_id.value_counts().index[0]]
            if len(g) < MIN_VIDEOS:
                print("pulado", lingua, nome, len(g)); continue
            ids = sorted(g.video_id); random.Random(nome).shuffle(ids)
            teste, treino = set(ids[:N_TESTE]), set(ids[N_TESTE:N_TESTE + MAX_TREINO])
            for _, r in g.iterrows():
                if r.video_id in teste or r.video_id in treino:
                    linhas.append(dict(autor=nome, canal_id=r.channel_id, lingua=lingua, video_id=r.video_id,
                                       link=r.video_link, titulo=r.title, data=r.date, licenca=r.license,
                                       parte="teste" if r.video_id in teste else "treino", texto=limpar(r.text)))
        with open(saida / f"{lingua}.jsonl", "w") as f:
            for l in linhas:
                f.write(json.dumps(l, ensure_ascii=False) + "\n")
        resumo[lingua] = pd.DataFrame(linhas).groupby("parte").autor.agg(["nunique", "size"]).to_dict()
    print(json.dumps(resumo, ensure_ascii=False))


if __name__ == "__main__":
    main()
