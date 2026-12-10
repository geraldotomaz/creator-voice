# Anthropic authorization (Section D.4 of the Commercial Terms)

Received by email and recorded on 2026-12-08. The original email is kept outside the repository.
It applies to the project and to the API organization identified in the request, including future versions
within the approved scope.

## What is authorized

Using Claude API outputs to develop, train, fine-tune and evaluate specialized models for the creator economy:

- generating synthetic training sets with Claude;
- SFT, distillation, LoRA and other adaptation techniques;
- generating preference data for RL and DPO;
- specialized models based on creators' content, knowledge, methodology and intellectual property;
- Claude as teacher, evaluator or data generator throughout the cycle;
- deploying, distributing and **commercially using** the models (apps, APIs, SaaS, marketplaces), including
  subscriptions, licensing, usage-based billing and revenue sharing;
- offering the models to creators, publishers, educational institutions, companies and their audiences.

## Conditions and how we meet them

| Condition | How we meet it |
|---|---|
| Models aimed at creator use cases, not general-purpose competitors of Claude | Fixed scope: hooks, scripts, captions and the creator's voice. Generation and evaluation prompts stay in that domain. No "general assistant". |
| Rights and permissions for all third-party content used in training | Training only on: (a) the user's own texts, (b) synthetic data, (c) open data under a license that allows it (e.g. YouTube-Commons CC BY, with credit per channel). No platform scraping. Real channels used only for evaluation, with credit; no publishing of adapters that imitate real creators without their permission. |
| Comply with the Usage Policy and the other Commercial Terms | No content generated to impersonate real people, deceive audiences or spread misinformation. An AI-generated content notice in the product. |
| Protect privacy and confidential information | The user's texts stay on their machine (local training). No personal data in prompts to Claude unless necessary; remove names, contacts and third-party data before generating. |
| Do not present it as an Anthropic product or as endorsed by Anthropic | A notice in the README and in the model cards. No Anthropic branding. |

## Difference from llm-learning

The llm-learning authorization (tutoring) is **non-commercial** and separate. Do not mix data or adapters between
the two projects without checking each one's scope.
