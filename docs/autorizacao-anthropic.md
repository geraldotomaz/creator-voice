# Autorização da Anthropic (Seção D.4 dos Commercial Terms)

Recebida por e-mail e registrada em 2026-12-08. Guardar o e-mail original fora do repositório.
Vale para o projeto e para a organização de API identificados no pedido, incluindo versões futuras
dentro do escopo aprovado.

## O que está autorizado

Usar saídas da API do Claude para desenvolver, treinar, ajustar e avaliar modelos especializados para a creator economy:

- gerar conjuntos de treino sintéticos com o Claude;
- SFT, destilação, LoRA e outras técnicas de adaptação;
- gerar dados de preferência para RL e DPO;
- modelos especializados baseados em conteúdo, conhecimento, metodologia e propriedade intelectual dos criadores;
- Claude como professor, avaliador ou gerador de dados em todo o ciclo;
- implantar, distribuir e **usar comercialmente** os modelos (apps, APIs, SaaS, marketplaces), inclusive
  assinatura, licenciamento, cobrança por uso e divisão de receita;
- oferecer os modelos a criadores, editoras, instituições de ensino, empresas e seus públicos.

## Condições e como cumprimos

| Condição | Como cumprimos |
|---|---|
| Modelos voltados a casos de uso de criadores, não concorrentes de uso geral do Claude | Escopo fixo: ganchos, roteiros, legendas e voz do criador. Prompts de geração e avaliação ficam nesse domínio. Nada de "assistente geral". |
| Direitos e permissões sobre todo conteúdo de terceiros usado no treino | Treino só com: (a) textos do próprio usuário, (b) dados sintéticos, (c) dados abertos com licença que permite (ex.: YouTube-Commons CC-BY, com crédito por canal). Sem raspagem de plataformas. Canais reais usados só para avaliação, com crédito; não publicar adaptadores que imitem criadores reais sem permissão deles. |
| Cumprir a Usage Policy e os demais Commercial Terms | Não gerar conteúdo para se passar por pessoas reais, enganar público ou desinformar. Aviso de conteúdo gerado por IA no produto. |
| Proteger privacidade e informações confidenciais | Textos do usuário ficam na máquina dele (treino local). Nada de dado pessoal nos prompts ao Claude sem necessidade; remover nomes, contatos e dados de terceiros antes de gerar. |
| Não apresentar como produto da Anthropic nem endossado por ela | Aviso no README e nos cards dos modelos. Sem marca da Anthropic. |

## Diferença para o llm-learning

A autorização do llm-learning (tutoria) é **não comercial** e separada. Não misturar dados nem adaptadores
entre os dois projetos sem checar o escopo de cada um.
