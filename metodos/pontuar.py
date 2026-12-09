"""Passa a régua de autoria (avaliacao/regua.py) nos textos gerados: o autor-alvo é reconhecido?
  .venv/bin/python metodos/pontuar.py   -> resultados/pontuacao.json e tabela"""
import json, sys
from pathlib import Path
RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "avaliacao"))
import regua

N_COPIA = int(__import__("os").environ.get("N_COPIA", 8))  # sequência de N palavras igual ao material do autor conta como cópia


def ngramas(palavras, n=N_COPIA):
    return {tuple(palavras[i:i + n]) for i in range(len(palavras) - n + 1)}


def sem_copia(texto, conhecidos):
    """Tira as palavras cobertas por 8-gramas que já estão no treino do autor. Devolve (texto, fração copiada)."""
    p = texto.split(); baixo = [w.lower() for w in p]; marcado = [False] * len(p)
    for i in range(len(p) - N_COPIA + 1):
        if tuple(baixo[i:i + N_COPIA]) in conhecidos:
            for j in range(i, i + N_COPIA):
                marcado[j] = True
    return " ".join(w for w, m in zip(p, marcado) if not m), (sum(marcado) / len(p) if p else 0.0)

def main():
    calib = json.load(open(RAIZ / "resultados/regua_calibracao.json"))
    res = {}
    for metodo_dir in sorted((RAIZ / __import__("os").environ.get("GERACOES", "resultados/geracoes")).iterdir()):
        for arq in sorted(metodo_dir.glob("*.jsonl")):
            lin = arq.stem
            g = [json.loads(l) for l in open(arq)]
            aval = [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lin}.jsonl")]
            conhecidos = {}
            for a in aval:
                if a["parte"] == "treino":
                    conhecidos.setdefault(a["autor"], set()).update(ngramas(a["texto"].lower().split()))
            copias = []
            for x in g:
                x["texto"], c = sem_copia(x["texto"], conhecidos.get(x["autor"], set())); copias.append(c)
            for versao in ["completo", "estilo", "normal"]:
                modelo, masc, _ = regua.treinar(lin, versao)
                te = [(x["autor"], t) for x in g for t in regua.trechos(x["texto"], maximo=3)]
                if not te:
                    continue
                prob, top1, top3 = regua.pontuar(modelo, masc, [t for _, t in te], [a for a, _ in te])
                c = calib[f"{lin}/{versao}"]
                res[f"{metodo_dir.name}/{lin}/{versao}"] = dict(textos=len(g), trechos=len(te), top1=round(top1.mean(), 3),
                    top3=round(top3.mean(), 3), piso=c["piso_top1"], teto=c["teto_top1"],
                    fechou_do_gap=round((top1.mean() - c["piso_top1"]) / (c["teto_top1"] - c["piso_top1"]), 3),
                    copia=round(sum(copias) / len(copias), 3))
    json.dump(res, open(RAIZ / __import__("os").environ.get("SAIDA_PONTOS", "resultados/pontuacao.json"), "w"), indent=1)
    for k, v in res.items():
        print(f"{k:22} n={v['textos']:3} top1={v['top1']:.2f} top3={v['top3']:.2f} piso={v['piso']:.2f} teto={v['teto']:.2f} gap={v['fechou_do_gap']:+.0%} cópia={v['copia']:.0%}")

if __name__ == "__main__":
    main()
