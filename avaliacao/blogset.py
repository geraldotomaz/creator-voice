"""BlogSet-BR (Apache 2.0, espelho eduagarcia/blogset-br no HF), lido sem gravar os arquivos.
Passo 1: conta posts por autor (só metadados). Passo 2: guarda os textos dos autores escolhidos."""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

RAIZ = Path(__file__).resolve().parent.parent
REPO = "datasets/eduagarcia/blogset-br/data"
SAIDA = RAIZ / "dados/blogset"
MIN_CHARS, MAX_CHARS = 900, 18000  # ~150 a 3000 palavras


def arquivos(fs):
    return sorted(p for p in fs.ls(REPO, detail=False) if p.endswith(".parquet"))


def contar(fs, p):
    t = pq.read_table(fs.open(p), columns=["author_id", "blog_id", "text_length"]).to_pandas()
    t = t[(t.text_length >= MIN_CHARS) & (t.text_length <= MAX_CHARS)]
    return t.groupby("author_id").agg(n=("blog_id", "size"), blogs=("blog_id", "nunique"))


def coletar(fs, p, autores):
    alvo = SAIDA / Path(p).name
    if not alvo.exists():
        t = pq.read_table(fs.open(p))
        m = pc.and_(pc.is_in(t["author_id"].cast(pa.string()), value_set=pa.array(sorted(autores), type=pa.string())),
                    pc.and_(pc.greater_equal(t["text_length"], MIN_CHARS), pc.less_equal(t["text_length"], MAX_CHARS)))
        pq.write_table(t.filter(m), alvo)
    return p


def main(passo):
    SAIDA.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    ps = arquivos(fs)
    if passo == "1":
        with ThreadPoolExecutor(4) as ex:
            partes = list(ex.map(lambda p: contar(fs, p), ps))
        c = pd.concat(partes).groupby(level=0).sum()
        c.to_parquet(SAIDA / "contagem.parquet")
        print(len(c), "autores;", (c.n >= 40).sum(), "com >=40 posts;", (c.n >= 100).sum(), "com >=100")
    else:
        c = pd.read_parquet(SAIDA / "contagem.parquet")
        cands = sorted(c.index[c.n >= 60])  # "blogs" do passo 1 soma por arquivo e não serve; o filtro de blogs fica para depois da coleta
        autores = random.Random(7).sample(cands, min(80, len(cands)))
        json.dump(autores, open(SAIDA / "autores.json", "w"))
        with ThreadPoolExecutor(3) as ex:
            for i, p in enumerate(ex.map(lambda p: coletar(fs, p, set(autores)), ps), 1):
                print(i, len(ps), p, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
