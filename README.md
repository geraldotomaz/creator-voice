# creator-voice

**Can a small, open model that runs on a laptop write in a specific creator's
voice better than a frontier model given a few examples?** This repository is
the study that tries to answer that, across languages (English, Spanish,
French and Portuguese), with a measurement you can rerun.

Sister projects: [llm-learning](https://github.com/geraldotomaz/llm-learning)
(an open tutoring model) and [smart](https://github.com/geraldotomaz/smart).

> **Status: research.** Short answer so far: **not yet.** With the same video
> facts as input, Claude given 5 examples of the creator matches or beats our
> fine-tuned 4B model on voice and is far ahead on quality (82% usable texts vs.
> 5%).

## Results so far

Each method writes a ~400-word text for videos held out from training. Two
separate measurements:

- **Voice:** an authorship classifier trained on each creator's real texts
  tries to recognize the target creator. The score is the share of the gap
  between chance and the classifier's accuracy on real held-out texts that the
  generated text closes: 0% is chance, 100% is as recognizable as the creator's
  own writing. Above 100% means "more typical than the real thing", i.e. the
  classifier is saturated.
- **Quality:** a Claude Sonnet judge checks coherence, invented facts and
  repetition, and whether the text is usable as a draft.

Final test, all methods given the same 6–10 neutral facts of each video
(12 creators, 60 texts per method):

| Method | Voice | Quality (1–5) | Usable |
|---|---|---|---|
| Claude Opus 5.5, no examples | +61% | 4.40 | 98% |
| **Claude Opus 5.5, 5 examples of the creator** | **+97%** | 3.78 | **82%** |
| Qwen3.5-4B + per-creator LoRA | +90% | 1.72 | 5% |

What we learned (the full log, including mistakes we corrected, is in
[docs/estudo.md](docs/estudo.md), in Portuguese):

- **A per-creator LoRA does learn voice.** Without facts, LoRA round 2 closed
  87% of the gap against 68% for 5-shot prompting on the same 4B model, and
  copied far less from the training texts (8% vs. 46%). A test on the middle of
  texts showed the signal isn't just catchphrases.
- **But a 4B model can't write a usable text.** Coherence and factual
  discipline collapse, so the voice advantage doesn't matter.
- **Facts inflate the voice score for everyone**, because they carry the
  creator's names and topics. Compare methods only on the same input.
- **An early "LoRA beats 5-shot" claim didn't hold** once copying was
  controlled for; the correction is recorded in the study.

Open paths: a larger model; using the small model only to *rewrite* a draft in
the creator's voice (editing instead of generating); or relying on a frontier
model with the creator's examples and competing on workflow instead.

## How it works

```
avaliacao/   evaluation set and the authorship ruler
metodos/     the methods being compared, the quality judge and the scoring
docs/        the study log, market research notes, the data authorization
```

- **Evaluation set** (`avaliacao/`). `mapear_canais.py` scans YouTube-Commons
  metadata for channels with original-language transcripts.
  `pre_filtro.py` and `escolher.py` pick single-person channels (no TV,
  governments or companies). `montar_avaliacao.py` splits each creator's videos
  into train and test by whole video. `pontuar_textos.py` restores punctuation
  in automatic transcripts without changing words. Portuguese comes from
  BlogSet-BR (`blogset.py`, `montar_pt.py`), because YouTube-Commons has no
  original Portuguese.
- **Authorship ruler** (`avaliacao/regua.py`). A character n-gram TF-IDF +
  logistic regression classifier per language, on 200-word chunks. The "normal"
  variant lowercases and strips punctuation so it can't reward transcript
  artifacts. On real held-out texts it gets roughly 65–95% top-1, depending on
  language and variant, against 6–8% chance.
- **Methods** (`metodos/`). 0-shot and 5-shot prompting (`gerar_base.py`), a
  LoRA per creator (`lora.py` locally, `kaggle_lora.py` on a free Kaggle GPU),
  "Claude plans, the small model writes" (`esqueleto.py`), and Claude with
  facts (`claude_fatos.py`). `pontuar.py` runs the ruler and
  `juiz_qualidade.py` the quality judge.

## Running it

Requires Python 3.12. Local generation uses
[MLX](https://github.com/ml-explore/mlx) and needs an Apple Silicon Mac.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python avaliacao/mapear_canais.py          # scan YouTube-Commons metadata
python avaliacao/pre_filtro.py             # rank single-person channels
python avaliacao/escolher.py               # pick channels and the files that hold their videos
python avaliacao/baixar_textos.py          # read only those texts
python avaliacao/montar_avaliacao.py       # build the train/test split
python avaliacao/regua.py                  # fit the ruler, print floor and ceiling
python metodos/gerar_base.py 0shot 5shot   # free, local generation
python metodos/pontuar.py                  # score the generated texts
```

Scripts that call Claude (`pontuar_textos.py`, `esqueleto.py`,
`claude_fatos.py`, `juiz_qualidade.py`) **cost money**. They call Claude
through Amazon Bedrock (`us-east-1`), with the credentials of your AWS session.
Docstrings mention `~/llm-learning/.venv/bin/python` because the study shared
that environment; `pip install -r requirements.txt` gives you the same.
The Kaggle training reads a dataset that is private to the author: build
`autores.jsonl` with `metodos/lora.py`, upload it as your own Kaggle dataset
and change the `getomaz/...` ids before pushing the kernel.

## Data and licenses

- **Code:** [MIT](LICENSE).
- **Data is not redistributed here.** The scripts download it:
  [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons)
  (transcripts of CC BY videos; the creators are credited by channel name in
  `avaliacao/autores.json`) and
  [BlogSet-BR](https://huggingface.co/datasets/eduagarcia/blogset-br)
  (Apache-2.0).
- **No adapters are published.** Models that imitate a real person's voice
  are trained only for measurement and are not released.
- The goal is a tool a creator trains on **their own** content. Training data
  never comes from scraping creators' platforms.

## Use of Claude outputs

Claude, by Anthropic, is used as data generator, baseline and judge under an
express authorization for this project (section D.4 of Anthropic's Commercial
Terms); scope and conditions are in
[docs/autorizacao-anthropic.md](docs/autorizacao-anthropic.md).

This project is **not an Anthropic product and is not endorsed by Anthropic.**

## Language

Code, comments and the study log are in Portuguese. This README is in English
for reach.
