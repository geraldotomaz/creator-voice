"""The "with facts" test: our LoRA against Claude, all given the same facts about the video.

The earlier test asked for the text from the title alone, so every model made up the content. Here the facts of
each test video (what happens, names, numbers, as neutral bullet points, without the author's sentences) are
extracted by Claude Sonnet from the real transcript, as if they were the creator's notes.  COSTS MONEY.
  step 1  facts:   python methods/claude_facts.py facts
  step 2  claude:  python methods/claude_facts.py claude    (Opus 5.5, 0-shot and 5-shot)
  step 3  kaggle:  python methods/claude_facts.py kaggle <dir> <authors.jsonl>  (authors.jsonl with only the
          "facts_lora" prompt for the 12 authors; the kaggle_lora.py kernel trains and generates)
Outputs: results/facts.jsonl and results/generations_facts/<method>/<language>.jsonl.
"""
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from anthropic import AnthropicBedrock

sys.path.insert(0, str(Path(__file__).parent))
import generate_base as g

ROOT = g.ROOT
SONNET, OPUS = ("us.anthropic.claude-sonnet-5-5", (2.0, 10.0)), ("us.anthropic.claude-opus-5-5", (4.0, 20.0))
EXTRACT = ("Below is the transcript of a video (or a blog post). List the facts a writer would need to cover the "
           "same content: what happens or is discussed, in order, with the specific names, numbers and details. "
           "6 to 10 short bullet points, at most 150 words, in {language}. Neutral wording: do not quote sentences, "
           "catchphrases or greetings, and say nothing about style.\n\n<transcript>\n{text}\n</transcript>")
SUFFIX = "\n\nCover these facts (content only; the voice is yours):\n{facts}"


def authors12():
    return {json.loads(l)["author"] for l in open(ROOT / "results/kaggle-lora/generations.jsonl")}


def targets():
    a12, out = authors12(), []
    for lang in g.LANGUAGES:
        rows = [json.loads(l) for l in open(ROOT / f"data/eval/{lang}.jsonl")]
        for a in rows:
            if a["split"] == "test" and a["author"] in a12:
                train = [b for b in rows if b["split"] == "train" and b["author"] == a["author"]]
                out.append((a, train))
    return out


def call(c, model, text, max_tokens):
    r = c.messages.create(model=model[0], max_tokens=max_tokens, messages=[{"role": "user", "content": text}],
                          output_config={"effort": "low"})
    cost = (r.usage.input_tokens * model[1][0] + r.usage.output_tokens * model[1][1]) / 1e6
    return "".join(b.text for b in r.content if b.type == "text").strip(), cost


def step_facts(c):
    out = ROOT / "results/facts.jsonl"
    done = {json.loads(l)["video_id"] for l in open(out)} if out.exists() else set()
    todo = [a for a, _ in targets() if a["video_id"] not in done]

    def one(a):
        t, cost = call(c, SONNET, EXTRACT.format(language=g.LANGUAGES[a["language"]], text=" ".join(a["text"].split()[:3000])), 800)
        return {"video_id": a["video_id"], "author": a["author"], "language": a["language"], "facts": t, "cost_usd": cost}

    total = 0.0
    with ThreadPoolExecutor(6) as ex, open(out, "a") as f:
        for r in ex.map(one, todo):
            total += r["cost_usd"]; f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(todo), f"facts, USD {total:.2f}")


def facts():
    return {json.loads(l)["video_id"]: json.loads(l)["facts"] for l in open(ROOT / "results/facts.jsonl")}


def step_claude(c):
    fx, lock, total = facts(), threading.Lock(), [0.0]
    folder = ROOT / "results/generations_facts"
    tasks = []
    for method, base in (("claude0_facts", "0shot"), ("claude5_facts", "5shot")):
        for a, train in targets():
            path = folder / method / f"{a['language']}.jsonl"
            done = {json.loads(l)["video_id"] for l in open(path)} if path.exists() else set()
            if a["video_id"] not in done:
                tasks.append((method, path, a, g.prompt(base, a["language"], a, train) + SUFFIX.format(facts=fx[a["video_id"]])))

    def one(t):
        method, path, a, request = t
        text, cost = call(c, OPUS, request, 1500)
        with lock:
            total[0] += cost; path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps({"author": a["author"], "video_id": a["video_id"], "language": a["language"],
                                    "method": method, "text": text}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, tasks))
    print(len(tasks), f"Claude texts, USD {total[0]:.2f}")


def step_kaggle(target_dir, source):
    fx, a12 = facts(), authors12()
    target_dir = Path(target_dir); target_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for l in open(source):
        a = json.loads(l)
        if a["author"] not in a12:
            continue
        for t in a["tests"]:
            base = t["prompts"]["lora"]  # the same "0shot" request used to train the LoRA
            t["prompts"] = {"facts_lora": base + SUFFIX.format(facts=fx[t["video_id"]])}
        rows.append(json.dumps(a, ensure_ascii=False))
    (target_dir / "authors.jsonl").write_text("\n".join(rows) + "\n")
    print(len(rows), "authors ->", target_dir / "authors.jsonl")


if __name__ == "__main__":
    c = AnthropicBedrock(aws_region="us-east-1")
    {"facts": lambda: step_facts(c), "claude": lambda: step_claude(c),
     "kaggle": lambda: step_kaggle(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
