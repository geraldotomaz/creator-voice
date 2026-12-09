"""Régua de autoria por língua: classificador de n-gramas de caracteres treinado nos textos de treino.
Mede o teto (trechos reais de teste do próprio autor) e o piso (acaso = 1/N).
Versões: 'completo'; 'estilo' (palavras de conteúdo mascaradas, para não premiar só o assunto); 'normal' (estilo
sobre texto em minúsculas e sem pontuação, para não premiar o FORMATO: as transcrições automáticas do YouTube
quase não têm pontuação, e um modelo treinado nelas copia esse formato)."""
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

RAIZ = Path(__file__).resolve().parent.parent
PALAVRAS_TRECHO, N_FUNCIONAIS = 200, 300


def trechos(texto, n=PALAVRAS_TRECHO, maximo=None):
    w = texto.split()
    out = [" ".join(w[i:i + n]) for i in range(0, max(len(w) - n // 2, 1), n)]
    return out[:maximo] if maximo else out


class Mascara:
    """Mantém as palavras mais frequentes da língua (funcionais) e troca o resto pelo 'formato' da palavra."""
    def __init__(self, textos):
        c = Counter(w for t in textos for w in re.findall(r"\w+", t.lower()))
        self.manter = {w for w, _ in c.most_common(N_FUNCIONAIS)}

    def __call__(self, t):
        return re.sub(r"\w+", lambda m: m.group(0) if m.group(0).lower() in self.manter
                      else ("N" if m.group(0).isdigit() else "x" * min(len(m.group(0)), 8)), t)


def normalizar(t):
    return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())


def carregar(lingua):
    return [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lingua}.jsonl")]


def treinar(lingua, versao):
    linhas = carregar(lingua)
    tr = [(a["autor"], t) for a in linhas if a["parte"] == "treino" for t in trechos(a["texto"], maximo=6)]
    if versao == "normal":
        m = Mascara([normalizar(t) for _, t in tr]); masc = lambda t: m(normalizar(t))
    else:
        masc = Mascara([t for _, t in tr]) if versao == "estilo" else (lambda t: t)
    modelo = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                                           min_df=2, max_features=200_000),
                           LogisticRegression(max_iter=3000, C=10))
    modelo.fit([masc(t) for _, t in tr], [a for a, _ in tr])
    return modelo, masc, linhas


def pontuar(modelo, masc, textos, autores):
    """Probabilidade do autor-alvo e se ele é o top-1 / top-3."""
    p = modelo.predict_proba([masc(t) for t in textos])
    cls = list(modelo.classes_)
    idx = np.array([cls.index(a) for a in autores])
    prob = p[np.arange(len(textos)), idx]
    rank = (p > prob[:, None]).sum(axis=1)
    return prob, rank == 0, rank < 3


def main():
    arq = RAIZ / "resultados/regua_calibracao.json"
    res = json.load(open(arq)) if arq.exists() else {}
    for lingua in sys.argv[1:] or ["en", "es", "fr", "pt"]:
        for versao in ["completo", "estilo", "normal"]:
            modelo, masc, linhas = treinar(lingua, versao)
            te = [(a["autor"], t) for a in linhas if a["parte"] == "teste" for t in trechos(a["texto"], maximo=3)]
            prob, top1, top3 = pontuar(modelo, masc, [t for _, t in te], [a for a, _ in te])
            n = len(modelo.classes_)
            res[f"{lingua}/{versao}"] = dict(autores=n, trechos=len(te), piso_top1=round(1 / n, 3),
                                            teto_top1=round(top1.mean(), 3), teto_top3=round(top3.mean(), 3),
                                            prob_media_autor=round(prob.mean(), 3))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (RAIZ / "resultados").mkdir(exist_ok=True)
    json.dump(res, open(arq, "w"), indent=1)


if __name__ == "__main__":
    main()
