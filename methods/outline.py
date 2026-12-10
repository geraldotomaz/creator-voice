"""Rung "Claude plans, ours writes": Claude (Bedrock) gets only the title, the language and the format and
returns a content outline with no style. No text by the creator goes to the cloud.  COSTS MONEY.
  python methods/outline.py 3"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock
sys.path.insert(0, str(Path(__file__).parent))
import generate_base as g

MODEL = "us.anthropic.claude-sonnet-5-5"
PRICE = (2.0, 10.0)  # USD per million tokens (input, output), same as the API
REQUEST = ("Plan the content of {format} in {language} on this topic: \"{title}\". Give a short skeleton only: the hook idea, "
           "4 to 6 key points in order, and the closing. Bullet points, at most 120 words, written in {language}. "
           "Do not write the final text and do not imitate any style.")


def main():
    per_language = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    c = AnthropicBedrock(aws_region="us-east-1")
    out = g.ROOT / "results/outlines.jsonl"
    done = {json.loads(l)["video_id"] for l in open(out)} if out.exists() else set()
    targets = []
    for lang in g.LANGUAGES:
        rows = [json.loads(l) for l in open(g.ROOT / f"data/eval/{lang}.jsonl")]
        authors = sorted({a["author"] for a in rows})[:per_language]
        targets += [a for a in rows if a["split"] == "test" and a["author"] in authors and a["video_id"] not in done]

    def one(a):
        r = c.messages.create(model=MODEL, max_tokens=600, messages=[{"role": "user", "content": REQUEST.format(
            format=g.FORMAT[a["language"]], language=g.LANGUAGES[a["language"]], title=a["title"])}])
        cost = (r.usage.input_tokens * PRICE[0] + r.usage.output_tokens * PRICE[1]) / 1e6
        return dict(video_id=a["video_id"], author=a["author"], language=a["language"],
                    outline="".join(b.text for b in r.content if b.type == "text").strip(), cost_usd=cost)

    total = 0.0
    with ThreadPoolExecutor(6) as ex, open(out, "a") as f:
        for r in ex.map(one, targets):
            total += r["cost_usd"]; f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(targets), f"outlines, USD {total:.2f}")


if __name__ == "__main__":
    main()
