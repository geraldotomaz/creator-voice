"""Degraus 0 e 1 da escada: Qwen3.5-4B sem exemplos (0-shot) e com 5 trechos do autor no prompt (5-shot).
Para cada texto de teste, gera ~400 palavras sobre o mesmo título. Roda com o venv do llm-learning (tem mlx_lm):
  ~/llm-learning/.venv/bin/python metodos/gerar_base.py 0shot 5shot"""
import json, random, sys, time
from pathlib import Path
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

RAIZ = Path(__file__).resolve().parent.parent
MODELO = Path.home() / "llm-learning/modelos/Qwen3.5-4B-MLX-4bit"
LINGUAS = {"en": "English", "es": "Spanish", "fr": "French", "pt": "Brazilian Portuguese"}
FORMATO = {"en": "a video script, as spoken to the camera", "es": "a video script, as spoken to the camera",
           "fr": "a video script, as spoken to the camera", "pt": "a blog post"}


def trecho(t, n=200):
    p = t.split()
    return " ".join(p[:n])


def prompt(metodo, lin, alvo, treino):
    pedido = (f"Write {FORMATO[lin]} in {LINGUAS[lin]}, about 400 words, on this topic: \"{alvo['titulo']}\". "
              "Output only the text itself, no title, no notes.")
    if metodo == "0shot":
        return pedido
    ex = random.Random(alvo["video_id"]).sample(treino, 5)
    amostras = "\n\n".join(f"<example {i+1}>\n{trecho(e['texto'])}\n</example {i+1}>" for i, e in enumerate(ex))
    return (f"Here are excerpts written by one author:\n\n{amostras}\n\n"
            f"Imitate this author's voice and style closely (word choice, rhythm, tone, quirks). {pedido}")


def main():
    modelo, tok = load(str(MODELO))
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    for metodo in sys.argv[1:]:
        for lin in LINGUAS:
            linhas = [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lin}.jsonl")]
            saida = RAIZ / f"resultados/geracoes/{metodo}/{lin}.jsonl"; saida.parent.mkdir(parents=True, exist_ok=True)
            feitos = {json.loads(l)["video_id"] for l in open(saida)} if saida.exists() else set()
            for alvo in [a for a in linhas if a["parte"] == "teste" and a["video_id"] not in feitos]:
                treino = [a for a in linhas if a["parte"] == "treino" and a["autor"] == alvo["autor"]]
                msgs = [{"role": "user", "content": prompt(metodo, lin, alvo, treino)}]
                p = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
                t0 = time.time()
                texto = generate(modelo, tok, p, max_tokens=800, sampler=sampler)
                with open(saida, "a") as f:
                    f.write(json.dumps(dict(autor=alvo["autor"], video_id=alvo["video_id"], lingua=lin, metodo=metodo,
                                            texto=texto.strip()), ensure_ascii=False) + "\n")
                print(metodo, lin, alvo["autor"][:20], f"{time.time()-t0:.0f}s", len(texto.split()), "palavras", flush=True)


if __name__ == "__main__":
    main()
