"""Restores punctuation and capitalization in automatic transcripts (en/es/fr) without changing any word.
Claude Haiku 5.5 through Amazon Bedrock, in chunks of ~1,200 words. If the words of the result differ from the
original by more than 5% (fixed accents count as differences), the original text is kept.
Output: data/eval_punctuated/{language}.jsonl.  COSTS MONEY.
  python evaluation/punctuate_texts.py en es fr"""
import difflib, json, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock

ROOT = Path(__file__).resolve().parent.parent
MODEL, PRICE = "us.anthropic.claude-haiku-5-5", (0.10, 0.50)  # USD per million tokens (input, output)
CHUNK = 1200
REQUEST = ("This is an automatic transcript of someone speaking. Add punctuation, capitalization and paragraph breaks. "
           "Do NOT add, remove, reorder or change any word, even filler words or mistakes. Output only the text.\n\n<transcript>\n{t}\n</transcript>")


def words(t):
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def main():
    c, lock, spent = AnthropicBedrock(aws_region="us-east-1"), threading.Lock(), [0.0, 0, 0]

    def punctuate(text):
        w = text.split()
        chunks = [" ".join(w[i:i + CHUNK]) for i in range(0, len(w), CHUNK)]
        out = []
        for p in chunks:
            r = c.messages.create(model=MODEL, max_tokens=8000, thinking={"type": "disabled"},
                                  output_config={"effort": "low"}, messages=[{"role": "user", "content": REQUEST.format(t=p)}])
            new = "".join(b.text for b in r.content if b.type == "text").strip()
            sim = difflib.SequenceMatcher(None, words(p), words(new), autojunk=False).ratio()
            with lock:
                spent[0] += (r.usage.input_tokens * PRICE[0] + r.usage.output_tokens * PRICE[1]) / 1e6
                spent[1 if sim >= 0.95 else 2] += 1
            out.append(new if sim >= 0.95 and r.stop_reason == "end_turn" else p)
        return "\n\n".join(out)

    target = ROOT / "data/eval_punctuated"; target.mkdir(parents=True, exist_ok=True)
    for lang in sys.argv[1:]:
        rows = [json.loads(l) for l in open(ROOT / f"data/eval/{lang}.jsonl")]
        with ThreadPoolExecutor(12) as ex:
            texts = list(ex.map(punctuate, [a["text"] for a in rows]))
        with open(target / f"{lang}.jsonl", "w") as f:
            for a, t in zip(rows, texts):
                f.write(json.dumps({**a, "text": t}, ensure_ascii=False) + "\n")
        print(lang, len(rows), f"texts; chunks accepted {spent[1]}, rejected {spent[2]}; USD {spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
