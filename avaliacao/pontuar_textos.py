"""Restaura pontuação e maiúsculas nas transcrições automáticas (en/es/fr), sem trocar palavras.
Claude Haiku 5.5 pelo Bedrock, em pedaços de ~1.200 palavras. Se as palavras do resultado divergirem das
originais (mais de 5% de diferença: acentos corrigidos contam como diferença), fica o texto original. Saída: dados/avaliacao_pontuada/{lingua}.jsonl.
  ~/llm-learning/.venv/bin/python avaliacao/pontuar_textos.py en es fr"""
import difflib, json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock

RAIZ = Path(__file__).resolve().parent.parent
MODELO, PRECO = "us.anthropic.claude-haiku-5-5", (0.10, 0.50)
PEDACO = 1200
PEDIDO = ("This is an automatic transcript of someone speaking. Add punctuation, capitalization and paragraph breaks. "
          "Do NOT add, remove, reorder or change any word, even filler words or mistakes. Output only the text.\n\n<transcript>\n{t}\n</transcript>")


def palavras(t):
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def main():
    c, trava, gasto = AnthropicBedrock(aws_region="us-east-1"), threading.Lock(), [0.0, 0, 0]

    def pontuar(texto):
        w = texto.split()
        partes = [" ".join(w[i:i + PEDACO]) for i in range(0, len(w), PEDACO)]
        saida = []
        for p in partes:
            r = c.messages.create(model=MODELO, max_tokens=8000, thinking={"type": "disabled"},
                                  output_config={"effort": "low"}, messages=[{"role": "user", "content": PEDIDO.format(t=p)}])
            novo = "".join(b.text for b in r.content if b.type == "text").strip()
            sim = difflib.SequenceMatcher(None, palavras(p), palavras(novo), autojunk=False).ratio()
            with trava:
                gasto[0] += (r.usage.input_tokens * PRECO[0] + r.usage.output_tokens * PRECO[1]) / 1e6
                gasto[1 if sim >= 0.95 else 2] += 1
            saida.append(novo if sim >= 0.95 and r.stop_reason == "end_turn" else p)
        return "\n\n".join(saida)

    destino = RAIZ / "dados/avaliacao_pontuada"; destino.mkdir(parents=True, exist_ok=True)
    for lin in sys.argv[1:]:
        linhas = [json.loads(l) for l in open(RAIZ / f"dados/avaliacao/{lin}.jsonl")]
        with ThreadPoolExecutor(12) as ex:
            textos = list(ex.map(pontuar, [a["texto"] for a in linhas]))
        with open(destino / f"{lin}.jsonl", "w") as f:
            for a, t in zip(linhas, textos):
                f.write(json.dumps({**a, "texto": t}, ensure_ascii=False) + "\n")
        print(lin, len(linhas), f"textos; pedaços aceitos {gasto[1]}, recusados {gasto[2]}; US$ {gasto[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
