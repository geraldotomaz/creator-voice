"""Degrau 2 da escada: um LoRA por autor no Qwen3.5-4B, treinado só com os textos de treino dele.
O pedido do treino é o mesmo do 0-shot (título -> texto), então na geração o LoRA recebe o prompt do 0-shot.
  ~/llm-learning/.venv/bin/python metodos/lora.py 3      # 3 primeiros autores (ordem alfabética) por língua"""
import json, math, random, subprocess, sys, time
from pathlib import Path
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
sys.path.insert(0, str(Path(__file__).parent))
import gerar_base as g

RAIZ = g.RAIZ
PALAVRAS, EPOCAS, LOTE = 400, 2, 2


def pedacos(texto, n=PALAVRAS):
    """Pedaços de ~n palavras que terminam em fim de frase (texto pontuado); sem pontuação, corta a cada n."""
    import re
    frases = [f for f in re.split(r"(?<=[.!?…])\s+", texto) if f.strip()]
    if len(frases) < 3:
        p = texto.split()
        return [" ".join(p[i:i + n]) for i in range(0, len(p), n) if len(p[i:i + n]) >= 120]
    saida, atual = [], []
    for f in frases:
        atual.append(f)
        if sum(len(x.split()) for x in atual) >= n:
            saida.append(" ".join(atual)); atual = []
    if sum(len(x.split()) for x in atual) >= 120:
        saida.append(" ".join(atual))
    return saida


def dados(lin, autor, linhas, pasta):
    ex = []
    for a in [x for x in linhas if x["parte"] == "treino" and x["autor"] == autor]:
        for t in pedacos(a["texto"]):
            ex.append({"messages": [{"role": "user", "content": g.prompt("0shot", lin, a, [])},
                                    {"role": "assistant", "content": t}]})
    random.Random(autor).shuffle(ex)
    nval = max(2, len(ex) // 10)
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, parte in (("valid", ex[:nval]), ("train", ex[nval:])):
        with open(pasta / f"{nome}.jsonl", "w") as f:
            for e in parte:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return len(ex) - nval


def main():
    por_lingua = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20)
    arq_esq = RAIZ / "resultados/esqueletos.jsonl"
    esqueletos = {json.loads(l)["video_id"]: json.loads(l)["esqueleto"] for l in open(arq_esq)} if arq_esq.exists() else {}
    for lin in g.LINGUAS:
        linhas = [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lin}.jsonl")]
        autores = sorted({a["autor"] for a in linhas})[:por_lingua]
        saida = RAIZ / f"resultados/geracoes/lora/{lin}.jsonl"; saida.parent.mkdir(parents=True, exist_ok=True)
        feitos = {json.loads(l)["video_id"] for l in open(saida)} if saida.exists() else set()
        for autor in autores:
            testes = [a for a in linhas if a["parte"] == "teste" and a["autor"] == autor and a["video_id"] not in feitos]
            if not testes:
                continue
            base = RAIZ / "adaptadores" / lin / autor.replace("/", "_")
            n = dados(lin, autor, linhas, base / "dados")
            iters = max(50, math.ceil(EPOCAS * n / LOTE))
            t0 = time.time()
            if not (base / "adapters.safetensors").exists():
                subprocess.run([sys.executable, "-m", "mlx_lm", "lora", "--model", str(g.MODELO), "--train",
                                "--data", str(base / "dados"), "--adapter-path", str(base), "--mask-prompt",
                                "--batch-size", str(LOTE), "--iters", str(iters), "--learning-rate", "1e-4",
                                "--num-layers", "16", "--max-seq-length", "1024", "--grad-checkpoint",
                                "--steps-per-eval", "1000", "--steps-per-report", "50"], check=True)
            treino = time.time() - t0
            modelo, tok = load(str(g.MODELO), adapter_path=str(base))
            for alvo in testes:
                variantes = [("lora", g.prompt("0shot", lin, alvo, []))]
                if alvo["video_id"] in esqueletos:  # degrau "Claude planeja, o nosso escreve"
                    variantes.append(("esq_lora", g.prompt("0shot", lin, alvo, []) +
                                      "\n\nFollow this outline (content only; the voice is yours):\n" + esqueletos[alvo["video_id"]]))
                for metodo, pedido in variantes:
                    p = tok.apply_chat_template([{"role": "user", "content": pedido}], add_generation_prompt=True,
                                                enable_thinking=False, tokenize=False)
                    texto = generate(modelo, tok, p, max_tokens=800, sampler=sampler)
                    arq = saida if metodo == "lora" else RAIZ / f"resultados/geracoes/{metodo}/{lin}.jsonl"
                    arq.parent.mkdir(parents=True, exist_ok=True)
                    with open(arq, "a") as f:
                        f.write(json.dumps(dict(autor=autor, video_id=alvo["video_id"], lingua=lin, metodo=metodo,
                                                texto=texto.strip()), ensure_ascii=False) + "\n")
            print(f"lora {lin} {autor[:20]}: {n} exemplos, {iters} passos, treino {treino/60:.1f} min", flush=True)
            del modelo


if __name__ == "__main__":
    main()
