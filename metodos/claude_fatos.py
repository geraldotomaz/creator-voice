"""Teste "com fatos": o nosso LoRA contra o Claude, todos recebendo os mesmos fatos do vídeo.

O teste antigo pedia o texto só a partir do título, então qualquer modelo inventava o conteúdo. Aqui os fatos
de cada vídeo de teste (o que acontece, nomes, números, em tópicos neutros, sem as frases do autor) são
extraídos pelo Claude Sonnet da transcrição real, como se fossem as anotações do criador.
  passo 1  fatos:    ~/llm-learning/.venv/bin/python metodos/claude_fatos.py fatos
  passo 2  claude:   ~/llm-learning/.venv/bin/python metodos/claude_fatos.py claude    (Opus 5.5, 0-shot e 5-shot)
  passo 3  kaggle:   ~/llm-learning/.venv/bin/python metodos/claude_fatos.py kaggle <pasta>  (autores.jsonl só
           com o prompt "fatos_lora" para os 12 autores; o kernel kaggle_lora.py treina e gera)
Saídas: resultados/fatos.jsonl e resultados/geracoes_fatos/<metodo>/<lingua>.jsonl.
"""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock

sys.path.insert(0, str(Path(__file__).parent))
import gerar_base as g

RAIZ = g.RAIZ
SONNET, OPUS = ("us.anthropic.claude-sonnet-5-5", (2.0, 10.0)), ("us.anthropic.claude-opus-5-5", (4.0, 20.0))
EXTRAIR = ("Below is the transcript of a video (or a blog post). List the facts a writer would need to cover the "
           "same content: what happens or is discussed, in order, with the specific names, numbers and details. "
           "6 to 10 short bullet points, at most 150 words, in {lingua}. Neutral wording: do not quote sentences, "
           "catchphrases or greetings, and say nothing about style.\n\n<transcript>\n{texto}\n</transcript>")
SUFIXO = "\n\nCover these facts (content only; the voice is yours):\n{fatos}"


def autores12():
    return {json.loads(l)["autor"] for l in open(RAIZ / "resultados/kaggle-lora/geracoes.jsonl")}


def alvos():
    a12, out = autores12(), []
    for lin in g.LINGUAS:
        linhas = [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lin}.jsonl")]
        for a in linhas:
            if a["parte"] == "teste" and a["autor"] in a12:
                treino = [b for b in linhas if b["parte"] == "treino" and b["autor"] == a["autor"]]
                out.append((a, treino))
    return out


def chamar(c, modelo, texto, max_tokens):
    r = c.messages.create(model=modelo[0], max_tokens=max_tokens, messages=[{"role": "user", "content": texto}],
                          output_config={"effort": "low"})
    custo = (r.usage.input_tokens * modelo[1][0] + r.usage.output_tokens * modelo[1][1]) / 1e6
    return "".join(b.text for b in r.content if b.type == "text").strip(), custo


def passo_fatos(c):
    saida = RAIZ / "resultados/fatos.jsonl"
    feitos = {json.loads(l)["video_id"] for l in open(saida)} if saida.exists() else set()
    lista = [a for a, _ in alvos() if a["video_id"] not in feitos]

    def um(a):
        t, custo = chamar(c, SONNET, EXTRAIR.format(lingua=g.LINGUAS[a["lingua"]], texto=" ".join(a["texto"].split()[:3000])), 800)
        return {"video_id": a["video_id"], "autor": a["autor"], "lingua": a["lingua"], "fatos": t, "custo_usd": custo}

    total = 0.0
    with ThreadPoolExecutor(6) as ex, open(saida, "a") as f:
        for r in ex.map(um, lista):
            total += r["custo_usd"]; f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(lista), f"fatos, US$ {total:.2f}")


def fatos():
    return {json.loads(l)["video_id"]: json.loads(l)["fatos"] for l in open(RAIZ / "resultados/fatos.jsonl")}


def passo_claude(c):
    fx, trava, total = fatos(), threading.Lock(), [0.0]
    pasta = RAIZ / "resultados/geracoes_fatos"
    tarefas = []
    for metodo, base in (("claude0_fatos", "0shot"), ("claude5_fatos", "5shot")):
        for a, treino in alvos():
            arq = pasta / metodo / f"{a['lingua']}.jsonl"
            feitos = {json.loads(l)["video_id"] for l in open(arq)} if arq.exists() else set()
            if a["video_id"] not in feitos:
                tarefas.append((metodo, arq, a, g.prompt(base, a["lingua"], a, treino) + SUFIXO.format(fatos=fx[a["video_id"]])))

    def um(t):
        metodo, arq, a, pedido = t
        texto, custo = chamar(c, OPUS, pedido, 1500)
        with trava:
            total[0] += custo; arq.parent.mkdir(parents=True, exist_ok=True)
            with open(arq, "a") as f:
                f.write(json.dumps({"autor": a["autor"], "video_id": a["video_id"], "lingua": a["lingua"],
                                    "metodo": metodo, "texto": texto}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(um, tarefas))
    print(len(tarefas), f"textos do Claude, US$ {total[0]:.2f}")


def passo_kaggle(destino):
    fx, a12 = fatos(), autores12()
    origem = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/private/tmp/claude-501/s/819436350035/scratchpad/kaggle-cv/autores.jsonl")
    destino = Path(destino); destino.mkdir(parents=True, exist_ok=True)
    linhas = []
    for l in open(origem):
        a = json.loads(l)
        if a["autor"] not in a12:
            continue
        for t in a["testes"]:
            alvo = {"titulo": t.get("titulo"), "video_id": t["video_id"]}
            base = t["prompts"]["lora"]  # o mesmo pedido "0shot" usado no treino do LoRA
            t["prompts"] = {"fatos_lora": base + SUFIXO.format(fatos=fx[t["video_id"]])}
        linhas.append(json.dumps(a, ensure_ascii=False))
    (destino / "autores.jsonl").write_text("\n".join(linhas) + "\n")
    print(len(linhas), "autores ->", destino / "autores.jsonl")


if __name__ == "__main__":
    c = AnthropicBedrock(aws_region="us-east-1")
    {"fatos": lambda: passo_fatos(c), "claude": lambda: passo_claude(c),
     "kaggle": lambda: passo_kaggle(sys.argv[2])}[sys.argv[1]]()
