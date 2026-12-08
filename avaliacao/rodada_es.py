"""Segunda rodada só para espanhol: canais com muitos vídeos e nome que não soa a instituição."""
import glob, json, os, random, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from pre_filtro import INST

RAIZ = Path(__file__).resolve().parent.parent
ALVO, MAX_ARQ, N = 20, 40, 60

fr = []
for f in glob.glob(str(RAIZ / "dados/metadados/*.parquet")):
    d = pd.read_parquet(f); d["arquivo"] = os.path.basename(f); fr.append(d)
d = pd.concat(fr).drop_duplicates("video_id")
d = d[(d.word_count >= 150) & (d.word_count <= 3000) & (d.original_language == "es")]
ja = set(os.listdir(RAIZ / "dados/textos"))
ja_canais = set(pd.concat(pd.read_parquet(f)[["channel_id"]] for f in glob.glob(str(RAIZ / "dados/textos/*.parquet"))).channel_id)
n = d.groupby("channel_id").agg(n=("video_id", "size"), nome=("channel", "first"))
cands = [c for c, r in n.iterrows() if r.n >= 60 and not INST.search(r.nome) and c not in ja_canais]
alvos = set(random.Random(11).sample(cands, min(N, len(cands))))
d = d[d.channel_id.isin(alvos)]
# vídeos já presentes nos arquivos lidos contam
falta = {c: ALVO - len(d[(d.channel_id == c) & d.arquivo.isin(ja)]) for c in alvos}
esc = []
while len(esc) < MAX_ARQ and any(v > 0 for v in falta.values()):
    rest = d[~d.arquivo.isin(ja | set(esc))]
    ganho = rest.groupby("arquivo").apply(lambda g: sum(min(v, max(falta[c], 0)) for c, v in g.channel_id.value_counts().items()))
    a = ganho.idxmax(); esc.append(a)
    for c, v in d[d.arquivo == a].channel_id.value_counts().items():
        falta[c] -= v
print(len(cands), "candidatos;", len(esc), "arquivos novos;", sum(v <= 0 for v in falta.values()), "canais completos")
e = json.load(open(RAIZ / "dados/escolha.json"))
e["arquivos"] = esc
e["canais"] += [{"canal": c, "nome": n.loc[c, "nome"], "lingua": "es", "papel": "mono"} for c in alvos]
json.dump(e, open(RAIZ / "dados/escolha_es.json", "w"), ensure_ascii=False, indent=1)
