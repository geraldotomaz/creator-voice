"""Degrau "Claude planeja, o nosso escreve": o Claude (Bedrock) recebe só o título, a língua e o formato
e devolve um esqueleto de conteúdo, sem estilo. Nenhum texto do criador vai para a nuvem.
  ~/llm-learning/.venv/bin/python metodos/esqueleto.py 3"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock
sys.path.insert(0, str(Path(__file__).parent))
import gerar_base as g

MODELO = "us.anthropic.claude-sonnet-5-5"
PRECO = (2.0, 10.0)  # US$/milhão (entrada, saída), igual à API
PEDIDO = ("Plan the content of {formato} in {lingua} on this topic: \"{titulo}\". Give a short skeleton only: the hook idea, "
          "4 to 6 key points in order, and the closing. Bullet points, at most 120 words, written in {lingua}. "
          "Do not write the final text and do not imitate any style.")


def main():
    por_lingua = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    c = AnthropicBedrock(aws_region="us-east-1")
    saida = g.RAIZ / "resultados/esqueletos.jsonl"
    feitos = {json.loads(l)["video_id"] for l in open(saida)} if saida.exists() else set()
    alvos = []
    for lin in g.LINGUAS:
        linhas = [json.loads(l) for l in open(g.RAIZ / f"dados/avaliacao/{lin}.jsonl")]
        autores = sorted({a["autor"] for a in linhas})[:por_lingua]
        alvos += [a for a in linhas if a["parte"] == "teste" and a["autor"] in autores and a["video_id"] not in feitos]

    def um(a):
        r = c.messages.create(model=MODELO, max_tokens=600, messages=[{"role": "user", "content": PEDIDO.format(
            formato=g.FORMATO[a["lingua"]], lingua=g.LINGUAS[a["lingua"]], titulo=a["titulo"])}])
        custo = (r.usage.input_tokens * PRECO[0] + r.usage.output_tokens * PRECO[1]) / 1e6
        return dict(video_id=a["video_id"], autor=a["autor"], lingua=a["lingua"], esqueleto="".join(b.text for b in r.content if b.type == "text").strip(), custo_usd=custo)

    total = 0.0
    with ThreadPoolExecutor(6) as ex, open(saida, "a") as f:
        for r in ex.map(um, alvos):
            total += r["custo_usd"]; f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(alvos), f"esqueletos, US$ {total:.2f}")


if __name__ == "__main__":
    main()
