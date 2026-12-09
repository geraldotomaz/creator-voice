"""Rodada 2 do LoRA: junta as saídas dos kernels treino-cv-p0/p1 e monta pastas por método no formato de
metodos/pontuar.py e metodos/juiz_qualidade.py.
  python3 metodos/rodada2.py
Saídas:
  resultados/geracoes_r2_12/  os 12 autores da rodada 1 (comparação justa com 0-shot e 5-shot):
      0shot, 5shot, lora, esq_lora (rodada 1) + lora2, esq_lora2, lora2_rerank (rodada 2)
  resultados/geracoes_r2_24/  os 24 autores, só rodada 2
lora2 = 1ª amostra (sem escolha). lora2_rerank = das 3 amostras, a com menos repetição (8-gramas repetidos),
critério que não olha a régua de autoria, para não ser circular."""
import json, shutil
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"


def repeticao(texto, n=8):
    p = texto.lower().split()
    g = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
    return sum(c - 1 for c in g.values()) / max(1, len(p))


def gravar(pasta, metodo, regs):
    por_lin = defaultdict(list)
    for x in regs:
        por_lin[x["lingua"]].append({**x, "metodo": metodo})
    (pasta / metodo).mkdir(parents=True, exist_ok=True)
    for lin, xs in por_lin.items():
        with open(pasta / metodo / f"{lin}.jsonl", "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in xs)


def main():
    g = [json.loads(l) for p in (0, 1) for l in open(RES / f"kaggle-cv-p{p}/geracoes.jsonl")]
    autores12 = {json.loads(l)["autor"] for l in open(RES / "kaggle-lora/geracoes.jsonl")}
    cand = defaultdict(list)
    for x in g:
        if x["metodo"] == "lora":
            cand[x["video_id"]].append(x)
    metodos = {
        "lora2": [x for x in g if x["metodo"] == "lora" and x["amostra"] == 0],
        "esq_lora2": [x for x in g if x["metodo"] == "esq_lora"],
        "lora2_rerank": [min(xs, key=lambda x: repeticao(x["texto"])) for xs in cand.values()],
    }
    for nome, filtro in (("geracoes_r2_24", lambda a: True), ("geracoes_r2_12", lambda a: a in autores12)):
        pasta = RES / nome
        shutil.rmtree(pasta, ignore_errors=True)
        for m, regs in metodos.items():
            gravar(pasta, m, [x for x in regs if filtro(x["autor"])])
        if nome.endswith("12"):
            for m in ("0shot", "5shot", "lora", "esq_lora"):
                shutil.copytree(RES / "geracoes_12" / m, pasta / m)
        print(nome, {m: sum(1 for x in regs if filtro(x["autor"])) for m, regs in metodos.items()})
    print("repetição média (fração de palavras em 8-gramas repetidos):",
          {m: round(sum(repeticao(x["texto"]) for x in regs) / len(regs), 3) for m, regs in metodos.items()})


if __name__ == "__main__":
    main()
