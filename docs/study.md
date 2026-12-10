# Feasibility study: an open "creator voice" model

Date: 2026-12-08. Phase 0 (study, no GPU and no cost).

## Question

Can a small open model (~4B, running on a Mac) write hooks, scripts and captions **in the style of a specific
creator**, in several languages (pt, en, es as the core; fr and de if there is data), better than just putting
examples in the prompt?

## Data constraint (important)

- Anthropic approved this project under Section D.4, including for commercial use. Scope and conditions are in
  `docs/anthropic-authorization.md`. Claude may be teacher, data generator and judge.
- Mind the condition on rights over third-party content: train only on the user's own data, synthetic data or
  openly licensed data.
- No scraping of creators' content: platform terms and copyright.

## What the literature says (papers read in full)

### 1. Catch Me If You Can? Not Yet (EMNLP 2025 Findings, arXiv 2509.14543)
- Test with ~400 authors and more than 40k generations per model, using GPT-4o, Gemini 2.0 Flash, Gemma 3 27B,
  DeepSeek V3 and Llama 4. It only compares 5 examples in the prompt against none. **It does not test fine-tuning.**
- Models imitate structured text (news, email) well. **They imitate informal text (blogs, forums) poorly.**
  - Blogs, GPT-4o top-5 attribution accuracy: 39%.
  - Authorship verification: about 19%.
- More examples, from 2 up to 10, change "very little".
- Choosing examples on the same topic makes imitation **worse**. For example, on Enron attribution falls from 69 to 36.
- AI detector: almost every output is flagged as AI.
- Metrics used:
  - authorship attribution and verification with classifiers (Longformer, ModernBERT);
  - style distance with LIWC and WritePrints;
  - GPTZero.

### 2. Small Is Enough (CIIS 2026, arXiv 2607.29238)
- LoRA on Qwen2.5 from 0.5B to 7B to rewrite "AI-sounding" text in the style of **one** author.
  - Data: 487 paragraphs, 1,242 training pairs.
  - Setup: rank 8, alpha 16, lr 2e-4, 3 epochs, loss on the response only.
- Training took 10 to 68 minutes on a laptop GPU. The author calls 3B the "sweet spot".
- **But** the authorship score stayed near chance (0.51 to 0.53). The authors themselves say the gain was
  "naturalizing" the text, not recovering the style.
- No untrained baseline and no comparison with examples in the prompt.

### 3. Theory-Grounded Evaluation (ICML 2026 workshop, arXiv 2604.26460)
- Uses 50 blog authors and Qwen3 32B, testing 4 training-free methods: no personalization, 5 examples,
  extracted style profile, and contrastive.
- On the authorship metric (LUAR) **all of them stay below the floor between different authors** (0.48 to 0.51
  against 0.626). The author's real text scores 0.756.
- **The LLM judge is misleading:** the "profile" method got a trait score **higher than the author's own text**
  (0.54 against 0.43). In other words, the judge measures whether the instruction was followed, not authorship.
- The metrics barely correlate with each other (r ≈ 0.01 to 0.07).
- Contamination: giving the target's first sentence in the prompt inflates the result.

### Conclusions that apply to us
1. **Nobody compared, on the same metric, examples in the prompt vs. LoRA vs. LoRA plus preference tuning (DPO).**
   That is a real gap and a good result to publish.
2. **Evaluation is the hard part.** It needs:
   - a calibrated floor and ceiling (the author's real text vs. other authors' text);
   - an authorship metric that is not an LLM judge;
   - an LLM judge only as a secondary criterion (quality and facts).
3. All of this was done **in English only**, and only on blogs, email and news. There is no evaluation of style
   imitation that is **multilingual**, or on creator formats (hook, short script, caption). That is the empty space.
   A new question nobody has answered: does the style of a creator who speaks two languages transfer between them?
4. Informal text is the hard case, and creator text is informal. Improvements will be modest. Promise little.

## Open competition

**writer-cli** (paperfoot, MIT, Rust): LoRA with MLX on the user's texts, with Gemma 4 26B-A4B (17 GB download).
- Result from its own draft: LoRA alone closed only **~5%** of the style distance (0.306 to 0.290).
  Generating several candidates and ranking them got to ~35%.
- DPO against AI rewrites is in the README, but has no published result (the commit says it was blocked).
- No comparison with examples in the prompt and no human evaluation. Repository with 0 stars, idle since Apr 2026.
- Lesson: **ranking candidates paid off more than LoRA**. We need to test that too.
- There are also Writekin (QLoRA on MLX) and voice/audio tools (Voicebox, OmniVoice), which are a different problem.

Our possible edge:
- multilingual (pt, en, es and more);
- creator formats;
- a 4B model that runs on any Mac;
- **rigorous, published evaluation**.

## Available data

| Source | License | Use |
|---|---|---|
| YouTube-Commons (PleIAs, ~2M videos, transcripts) | CC BY (4.0 on the card; to check) | Evaluation: each channel is an "author". 71% English; has pt, es, fr, de, ru. The language label is often wrong, so the language must be re-identified with our own identifier (e.g. GlotLID or fastText lid.176). Use only original transcripts, never machine translations (translation erases style). Requires crediting the channel. |
| The user's own texts (their export) | Theirs | Training the personal adapter, only on their machine. |
| Synthetic data from an open teacher | Apache 2.0 | A base "writing for social media" adapter. |

Use real channels **only for research evaluation, with credit**. The product trains only on the user's own texts.
Do not publish adapters that imitate real creators.

## Risks

- **Impersonation:** a model that imitates someone can be used to pass as that person. Mitigations:
  - the product trains only on texts the user provides;
  - no distribution of third-party adapters;
  - a usage notice.
- **Multilingual authorship metric:** LUAR was trained on English Reddit. Main metric: a character n-gram
  classifier trained per language (language-independent), with floor and ceiling calibrated for each language.
  Secondary: a multilingual style encoder, if a validated one exists; otherwise, validate ours on human data.
- **Language imbalance:** English dominates YouTube-Commons. Fix the same number of channels per language and
  report results per language, never just the average.
- **Small gains:** the literature suggests modest gains. The value may be more in the benchmark than in the model.
- **Focus:** competes for time and Kaggle GPU quota with the tutor.

## Recommendation

**Go ahead, starting with evaluation, not training.** Phase 1:
1. Build the multilingual evaluation set: ~10 channels per language (pt, en, es; fr and de if available),
   original transcripts, training and test texts split by whole video.
2. Metrics:
   - n-gram authorship attribution, with a calibrated floor and ceiling;
   - content faithfulness;
   - an open judge only for quality and facts.
3. Comparison ladder on Qwen3.5-4B, same set and same metric:
   - no examples;
   - 5 random examples of the author;
   - a LoRA per author;
   - LoRA plus ranking of N candidates;
   - later, DPO against the model's generic output;
   - extra: bilingual channels, train in one language and test in the other.
4. Criterion to move on to a product: the LoRA (or the ranking) beats 5 examples in the prompt by a clear margin.
   If it doesn't, the product becomes just "examples in the prompt plus ranking", with no training, which is simpler.

Estimated Phase 1 cost: zero (Mac plus Kaggle).

## Sources

- https://arxiv.org/abs/2509.14543
- https://arxiv.org/abs/2607.29238
- https://arxiv.org/abs/2604.26460
- https://github.com/paperfoot/writer-cli
- https://huggingface.co/datasets/PleIAs/YouTube-Commons
- Further reading (abstracts only): OPPU (arXiv 2402.04401), MTA (2511.20072), Profile-to-PEFT (2510.16282),
  "Does Every User Need a Private LoRA?" (2610.02353), CARD (2601.06352), LLMPopcorn (2502.12945).

## Phase 1: mapping YouTube-Commons (2026-12-08)

A scan of the metadata of the 439 files (`evaluation/map_channels.py`), counting only original transcripts
(transcript language equal to the video's) and videos with at least 150 words.

| Language | Original videos | Channels with ≥20 videos | ≥40 videos |
|---|---|---|---|
| en | 2,183,071 | 12,955 | 6,425 |
| fr | 155,350 | 915 | 432 |
| es | 164,994 | 755 | 326 |
| de | 42,796 | 280 | 114 |
| it | 36,062 | 240 | 98 |
| ru | 33,329 | 108 | 37 |
| nl | 28,938 | 89 | 37 |
| **pt** | **0** | 0 | 0 |

- **There is no original Portuguese**: pt videos only appear as translations. Portuguese needs another source.
- 373 bilingual channels (≥10 videos in two languages): en+fr 105, en+es 79, de+en 62. Enough for the
  cross-language transfer test.

## Phase 1: evaluation set and authorship ruler (2026-12-08)

Authors hand-picked among single-person channels (`evaluation/authors.json`), after a prefilter
(`evaluation/prefilter.py`: speaks in the first person singular, name that doesn't sound like an institution).
TV stations, governments, universities, companies and channels with several presenters were left out.

| Language | Authors | Training videos | Test videos |
|---|---|---|---|
| en | 16 | 549 | 80 |
| fr | 12 | 427 | 60 |
| es | 12 | 294 | 60 |

Split by whole video: 5 test videos per author, up to 40 for training (`evaluation/build_eval_set.py`).
Spanish: many large channels are news, so a second, Spanish-only round was needed.

Ruler (`evaluation/ruler.py`): character n-grams (2 to 4) with logistic regression, on 200-word chunks (the size
of a short script). The "style" variant masks content words and keeps the 300 most frequent, so topic alone isn't
rewarded.

| Language | Floor (chance) | Ceiling top-1, full | Ceiling top-1, style | Ceiling top-3, style |
|---|---|---|---|---|
| en | 6.2% | 95.2% | 83.4% | 94.3% |
| es | 8.3% | 93.3% | 84.1% | 97.6% |
| fr | 8.3% | 90.7% | 79.6% | 95.1% |

Reading: the ruler separates each author's real text well (80 to 95% against 6 to 8% chance), even on style
alone. There is a wide margin between floor and ceiling to measure how close each method gets to the author.
Caution: automatic transcripts carry marks of each channel's speech recognition; generated text won't, which may
lower every method's score equally. Compare methods with each other, always on the same ruler.

## Phase 1: Portuguese from BlogSet-BR (2026-12-08)

- Source: BlogSet-BR (Apache 2.0). The PUCRS website refused the automated download (403), so I used the
  `eduagarcia/blogset-br` mirror on Hugging Face (the mirror's card has no license; the original work's applies).
- Counts: 575,922 authors; 245 with 60 posts or more (between 900 and 18,000 characters). I sampled 80 and
  hand-picked 12 whose text reads as their own. Portals, reposters, spam and ads were left out
  (`evaluation/build_pt.py`).
- Each author writes on several blogs (`author_id` is the person, so this doesn't affect authorship).
- Cleaning: strips HTML and ad code, removes repeated posts and posts in another language.
- **Caveat:** blogs mix the author's own text with copied text (third-party columns, chain letters, news).
  Portuguese is noisier than the transcripts and is not the same format (blog, not speech). Compare pt with the
  other languages with care.

| Language | Authors | Floor | Ceiling (full text) | Ceiling (style only) | Top-3 (style only) |
|---|---|---|---|---|---|
| pt | 12 | 8% | 87% | 64% | 84% |

The style-only ceiling in pt (64%) is below en/es/fr (80 to 84%): expected, given the noise and the absence of the
channel marks that transcripts carry. There is still a large margin over chance to compare methods.

## Ladder, rungs 0 and 1: 0-shot and 5-shot on Qwen3.5-4B (2026-12-09)

Each method writes ~400 words on the title of each test text (5 per author). The ruler (style only) tries to
recognize the author. "Closes the gap" = (accuracy − chance) / (ceiling − chance). Passages copied from the
author's material are **removed before scoring**, and the copy rate is measured separately (`methods/score.py`).

| Method | en | es | fr | pt | Copy (5+ words) |
|---|---|---|---|---|---|
| 0-shot | 5% | 18% | 6% | 22% | 0% |
| 5-shot (without copies of 8+ words) | 38% | 90% | 62% | 90% | |
| 5-shot (without copies of 5+ words) | 30% | 76% | 48% | 90% | 26–54% |

- 0-shot stays near chance: without examples, the text is generic.
- 5-shot copies a lot from the examples (up to half the words in sequences of 5+), but even with the copies
  removed, the rest is still recognized as the author's: it really picks up style.
- **The bar for the LoRA:** get close to 5-shot **without** pasting examples into the prompt and with far less
  copying. Copying becomes an official metric: recycling sentences from old scripts is a defect for the product.

## Ladder, rungs 2 and 3: LoRA and "Claude plans + LoRA writes" (2026-12-09)

A LoRA per author (QLoRA r=16, alpha=32, 2 epochs), trained on Kaggle (T4) only on the author's training texts;
3 authors per language (12). At generation time the LoRA gets the same request as 0-shot (no examples).
In rung 3, Claude Sonnet 5.5 (Bedrock) writes a content outline from the title alone.
Comparison on the same 12 authors (5 texts each, 15 per language), style ruler, copies of 5+ words removed.

| Method | en | es | fr | pt | Mean | Copy (5+ words) |
|---|---|---|---|---|---|---|
| 0-shot | −8% | 30% | −12% | 9% | 5% | 0–1% |
| 5-shot | 10% | 55% | 33% | 58% | 39% | 30–57% |
| **LoRA** | 77% | 61% | 52% | 54% | **61%** | 2–18% |
| **Claude outline + LoRA** | 81% | 63% | 64% | 75% | **71%** | 0–20% |

- **The LoRA beats 5-shot** with no examples in the prompt and far less copying. Claude's outline adds more.
- Training per author: 3 to 16 min on the T4 (46 to 164 examples); it didn't fit on the 16 GB Mac (swap and a
  full disk).
- **Caveats:** small sample (15 texts per language, 3 authors); the ruler is statistical, not human; quality
  evaluation (does the text make sense? is it on topic?) and a human reading are still missing.
  Next: extend to all authors and measure quality with a judge (content, not style).

## CORRECTION (2026-12-09): "LoRA beats 5-shot" does not hold

Two problems with the previous section:

1. **Format was fooling the ruler.** YouTube's automatic transcripts (en/es/fr) have almost no punctuation or
   capitalization (0.01–0.3% punctuation). The LoRA, trained on them, writes the same way; 0-shot and 5-shot
   punctuate normally (~2%). The character n-gram ruler was rewarding format. New "normal" ruler variant
   (lowercase, no punctuation, content masked), 12 authors, copies of 5+ words removed:

   | Method | en | es | fr | pt | Mean | Copy |
   |---|---|---|---|---|---|---|
   | 0-shot | 48% | 30% | 12% | 16% | 27% | 0–1% |
   | 5-shot | 78% | 56% | 76% | 63% | **68%** | 30–57% |
   | LoRA | 80% | 62% | 51% | 30% | **56%** | 2–18% |
   | Outline + LoRA | 81% | 64% | 52% | 57% | **64%** | 0–20% |

   Without the format effect, 5-shot ties or beats the LoRA on style; the LoRA only wins on copying.

2. **Quality (Claude Sonnet 5.5 judge, quality only, n=60 per method, USD 2.15):**

   | Method | Score (1–5) | Coherent | On topic | No invention | No repetition | Publishable |
   |---|---|---|---|---|---|---|
   | 0-shot | 1.95 | 30% | 80% | 18% | 73% | 8% |
   | 5-shot | 1.30 | 2% | 22% | 17% | 30% | 2% |
   | LoRA | 1.05 | 2% | 23% | 43% | 2% | 0% |
   | Outline + LoRA | 1.27 | 10% | 48% | 52% | 15% | 0% |

   **No method produces publishable text.** The LoRA loops almost always (98%). Likely causes: training on
   unpunctuated transcripts cut every 400 words, generation without a repetition penalty, and the 4B model. The
   judge is strict (even 0-shot is only 8% publishable), but the picture is clear.

**Revised conclusion:** we don't know yet whether the LoRA is worth it. Before adding authors, fix the training
data (punctuated text) and the generation (repetition penalty), and require minimum quality along with style.

## LoRA round 2 (2026-12-09)

Changes from round 1: data with restored punctuation (Haiku), pieces cut at sentence ends, repetition penalty 1.1
and 3 candidates per text. Training and generation on Kaggle (two kernels, 24 authors). `lora2` = first
candidate; `lora2_rerank` = the candidate with the fewest repeated 8-grams (a criterion that doesn't use the
ruler, so it isn't circular). Assembly: `methods/round2.py`.

**Normalized ruler, copies of 5 words removed, the 12 authors of round 1** (mean of the 4 languages):

| Method | top-1 | Gap closed | Copy | Repetition (8-grams) |
|---|---|---|---|---|
| 0-shot | 0.27 | +27% | 0% | 0.01 |
| 5-shot | 0.55 | +68% | 46% | 0.06 |
| LoRA (round 1) | 0.48 | +56% | 10% | 0.60 |
| outline + LoRA (round 1) | 0.52 | +63% | 11% | 0.54 |
| **LoRA (round 2)** | **0.71** | **+87%** | 8% | 0.11 |
| outline + LoRA (round 2) | 0.67 | +83% | 7% | 0.10 |
| LoRA round 2, least repetition of 3 | 0.71 | +86% | 8% | 0.03 |

- On the ruler, the round 2 LoRA **passes 5-shot** (+87% against +68%) while copying 6× less. By language:
  en/es/fr reach or pass the ceiling (+97% to +108%); pt (blogs, no punctuation restoration) stays at +42%.
- Passing the ceiling (gap > 100%) means the generated text is more "typical" of the author than the real texts
  held out for testing: the ruler saturates. From there on it no longer tells methods apart in en/es/fr.
- With all 24 authors the picture repeats (en/es/fr +102% to +119%, pt +36% to +63%).

**Quality (Sonnet judge, 60 texts per method):**

| Method | Score (1–5) | Coherent | On topic | No invention | No repetition | Usable |
|---|---|---|---|---|---|---|
| 0-shot | 1.95 | 30% | 80% | 18% | 73% | 8% |
| 5-shot | 1.30 | 2% | 22% | 17% | 30% | 2% |
| LoRA (round 1) | 1.05 | 2% | 23% | 43% | 2% | 0% |
| LoRA (round 2) | 1.32 | 8% | 35% | 22% | 32% | 0% |
| outline + LoRA (round 2) | 1.55 | 15% | 60% | 22% | 40% | 2% |
| LoRA round 2, least repetition | 1.45 | 10% | 33% | 18% | 40% | 2% |

- Repetition dropped a lot (no repetition: 2% → 32–40%), but nothing is publishable.
- Honest reading: the **voice** shows up (the author's openings, catchphrases and rhythm appear), the **content**
  doesn't. The test asks for a text about a video (episode, product, news) from the title alone: without the
  facts, any model makes things up. Claude still has to be measured on the same task to know how much of this is
  the 4B's limit and how much is the test's.
- Suggested next test: give the facts (creator notes or an outline with facts) and also measure Claude as a
  quality reference.

**Is it just catchphrases?** A no-cost test: remove the first and last 80 words of each text (openings and
sign-offs, where catchphrases live) and run the ruler again (`results/scores_r2_12_middle.json`).
LoRA round 2 on the middle: en +109%, es +122%, fr +83%, pt +23% (mean +84%); 5-shot: +75%, +63%, +68%, +67%
(mean +68%). The voice signal is still there in the middle of the text: it isn't just catchphrases. Limits that
remain: the ruler measures surface style, it was trained on the same texts as the LoRA, and no human has
evaluated the texts yet.

## Test with facts: our LoRA against Claude (2026-12-10)

Every method gets the same facts for each test video (6 to 10 neutral bullet points, extracted by Sonnet from the
real transcript, as if they were the creator's notes; `methods/claude_facts.py`). 12 authors, 60 texts per
method. Quality judge with the facts in the request (anything beyond them counts as invented).

| Method | Voice (ruler, gap) | Copy | Score (1–5) | Coherent | No invention | Usable |
|---|---|---|---|---|---|---|
| Claude Opus 5.5, no examples | +61% | 2% | 4.40 | 100% | 65% | 98% |
| **Claude Opus 5.5, 5 examples of the creator** | **+97%** | 8% | 3.78 | 98% | 42% | **82%** |
| Our LoRA (round 2) + facts | +90% | 7% | 1.72 | 30% | 27% | 5% |

Voice per language (en/es/fr/pt): Claude 5-shot +82/+104/+94/+107; LoRA +115/+85/+85/+76.

**Conclusion:** Claude with 5 examples of the creator ties or wins on voice and is far better on quality (82%
usable against 5%). The facts inflate everyone's ruler score (even Claude without examples rises from +27%, the
small model's level without facts, to +61%), because they carry the author's names and topics. The 4B LoRA, as it
stands, does not compete with Claude for writing the final text. Paths left: a larger model; the LoRA only
rewriting, in the creator's voice, a text Claude wrote (editing instead of generating); or the product using
Claude with the creator's examples and differentiating on something else (workflow, voice memory, feedback from
the creator).
