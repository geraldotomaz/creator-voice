# Estudo de viabilidade: modelo aberto de "voz do criador"

Data: 2026-12-08. Fase 0 (estudo, sem GPU e sem custo).

## Pergunta

Um modelo pequeno e aberto (~4B, rodando num Mac) consegue escrever ganchos, roteiros e legendas
**no estilo de um criador específico**, em várias línguas (pt, en, es como núcleo; fr e de se houver dados),
melhor do que só mandar exemplos no prompt?

## Restrição de dados (importante)

- A Anthropic aprovou este projeto pela Seção D.4, inclusive para uso comercial. Escopo e condições em
  `docs/autorizacao-anthropic.md`. O Claude pode ser professor, gerador de dados e juiz.
- Atenção à condição de direitos sobre conteúdo de terceiros: treino só com dados do usuário, sintéticos ou de licença aberta.
- Nada de raspar conteúdo de criadores: termos das plataformas e direito autoral.

## O que a literatura diz (artigos lidos na íntegra)

### 1. Catch Me If You Can? Not Yet (EMNLP 2025 Findings, arXiv 2509.14543)
- Teste com ~400 autores e mais de 40 mil gerações por modelo, usando GPT-4o, Gemini 2.0 Flash, Gemma 3 27B, DeepSeek V3 e Llama 4.
  Só compara 5 exemplos no prompt contra nenhum. **Não testa fine-tuning.**
- Texto estruturado (notícia, e-mail) os modelos imitam bem. **Texto informal (blog, fórum) eles imitam mal.**
  - Blog, acurácia de atribuição top-5 do GPT-4o: 39%.
  - Verificação de autoria: cerca de 19%.
- Mais exemplos, de 2 até 10, mudam "muito pouco".
- Escolher exemplos do mesmo assunto **piora** a imitação. Por exemplo, no Enron a atribuição cai de 69 para 36.
- Detector de IA: quase toda saída é marcada como IA.
- Métricas usadas:
  - atribuição e verificação de autoria com classificadores (Longformer, ModernBERT);
  - distância de estilo com LIWC e WritePrints;
  - GPTZero.

### 2. Small Is Enough (CIIS 2026, arXiv 2607.29238)
- LoRA em Qwen2.5 de 0,5B a 7B para reescrever texto "com cara de IA" no estilo de **um** autor.
  - Dados: 487 parágrafos, 1.242 pares de treino.
  - Configuração: rank 8, alpha 16, lr 2e-4, 3 épocas, perda só na resposta.
- O treino levou de 10 a 68 minutos numa GPU de notebook. O autor chama o 3B de "ponto ideal".
- **Mas** a pontuação de autoria ficou perto do acaso (0,51 a 0,53). Os próprios autores dizem que o ganho foi
  "naturalizar" o texto, não recuperar o estilo.
- Não tem linha de base sem treino nem comparação com exemplos no prompt.

### 3. Theory-Grounded Evaluation (ICML 2026 workshop, arXiv 2604.26460)
- Usa 50 autores de blog e o Qwen3 32B, testando 4 métodos sem treino: sem personalização, 5 exemplos,
  extrair perfil de estilo e contrastivo.
- Na métrica de autoria (LUAR) **todos ficam abaixo do piso entre autores diferentes** (0,48 a 0,51 contra 0,626).
  O texto real do autor dá 0,756.
- **Juiz LLM engana:** o método "perfil" tirou nota de traços **maior que o próprio autor** (0,54 contra 0,43).
  Ou seja, o juiz mede se a instrução foi seguida, não autoria.
- As métricas quase não se correlacionam entre si (r ≈ 0,01 a 0,07).
- Contaminação: dar a primeira frase do alvo no prompt infla o resultado.

### Conclusões que valem para nós
1. **Ninguém comparou, na mesma métrica, exemplos no prompt contra LoRA contra LoRA mais preferência (DPO).**
   É uma lacuna real e um bom resultado para publicar.
2. **Avaliação é a parte difícil.** É preciso:
   - piso e teto calibrados (texto real do autor contra texto de outros autores);
   - métrica de autoria que não seja juiz LLM;
   - juiz LLM só como critério secundário (qualidade e fatos).
3. Tudo isso foi feito **só em inglês** e só em blog, e-mail e notícia. Não há avaliação de imitação de estilo
   **multilíngue**, nem em formatos de criador (gancho, roteiro curto, legenda). Esse é o espaço vazio.
   Pergunta nova que ninguém respondeu: o estilo de um criador que fala duas línguas se transfere entre elas?
4. Texto informal é o caso difícil, e texto de criador é informal. Melhoras serão modestas. Prometer pouco.

## Concorrência aberta

**writer-cli** (paperfoot, MIT, Rust): faz LoRA no MLX sobre os textos do usuário, com Gemma 4 26B-A4B (download de 17 GB).
- Resultado do próprio rascunho: o LoRA sozinho fechou só **~5%** da distância de estilo (0,306 para 0,290).
  Gerar vários candidatos e ranquear levou a ~35%.
- O DPO contra reescritas de IA aparece no README, mas não tem resultado publicado (o commit diz que ficou bloqueado).
- Não tem comparação com exemplos no prompt nem avaliação humana. Repositório com 0 estrelas e parado desde abr/2026.
- Lição: **ranquear candidatos rendeu mais que o LoRA**. É preciso testar isso também.
- Também existem Writekin (QLoRA no MLX) e ferramentas de voz/áudio (Voicebox, OmniVoice), que são outro problema.

Nosso diferencial possível:
- multilíngue (pt, en, es e mais);
- formatos de criador;
- modelo de 4B que roda em qualquer Mac;
- **avaliação rigorosa e publicada**.

## Dados disponíveis

| Fonte | Licença | Uso |
|---|---|---|
| YouTube-Commons (PleIAs, ~2 mi vídeos, transcrições) | CC-BY (4.0 no card; checar) | Avaliação: cada canal é um "autor". 71% em inglês; tem pt, es, fr, de, ru. A etiqueta de idioma erra com frequência, então é preciso reidentificar o idioma com um identificador próprio (ex.: GlotLID ou fastText lid.176). Usar só transcrições originais, nunca as traduzidas automaticamente (a tradução apaga o estilo). Exige crédito ao canal. |
| Textos do próprio usuário (exportação dele) | Dele | Treino do adaptador pessoal, só na máquina dele. |
| Sintéticos do professor aberto | Apache 2.0 | Adaptador base de "escrita para redes". |

Usar canais reais **só para avaliação de pesquisa, com crédito**. O produto treina apenas com textos do próprio usuário.
Não publicar adaptadores que imitam criadores reais.

## Riscos

- **Personificação:** um modelo que imita alguém pode ser usado para se passar pela pessoa. Mitigações:
  - o produto treina só com textos que o próprio usuário fornece;
  - não distribuir adaptadores de terceiros;
  - aviso de uso.
- **Métrica de autoria multilíngue:** o LUAR foi treinado em Reddit em inglês. Métrica principal: classificador de
  n-gramas de caracteres treinado por idioma (independe de língua), com piso e teto calibrados em cada idioma.
  Secundária: codificador multilíngue de estilo, se houver um validado; senão, validar o nosso nos dados humanos.
- **Desequilíbrio de idiomas:** inglês domina o YouTube-Commons. Fixar a mesma quantidade de canais por idioma
  e reportar resultado por idioma, nunca só a média.
- **Ganho pequeno:** a literatura sugere ganhos modestos. O valor pode estar mais no benchmark do que no modelo.
- **Foco:** disputa tempo e cota de GPU do Kaggle com o tutor.

## Recomendação

**Seguir, começando pela avaliação, não pelo treino.** Fase 1:
1. Montar o conjunto de avaliação multilíngue: ~10 canais por idioma (pt, en, es; fr e de se houver),
   transcrições originais, textos de treino e de teste separados por vídeo inteiro.
2. Métricas:
   - atribuição de autoria por n-gramas, com piso e teto calibrados;
   - fidelidade ao conteúdo;
   - juiz aberto só para qualidade e fatos.
3. Escada de comparação no Qwen3.5-4B, mesmo conjunto e mesma métrica:
   - sem exemplos;
   - 5 exemplos aleatórios do autor;
   - LoRA por autor;
   - LoRA mais ranqueamento de N candidatos;
   - depois, DPO contra a saída genérica do modelo.
   - extra: canais bilíngues, treinar com uma língua e testar na outra.
4. Critério de seguir para produto: o LoRA (ou o ranqueamento) superar os 5 exemplos no prompt com folga clara.
   Se não superar, o produto vira só "exemplos no prompt mais ranqueamento", sem treino, o que é mais simples.

Custo estimado da Fase 1: zero (Mac mais Kaggle).

## Fontes

- https://arxiv.org/abs/2509.14543
- https://arxiv.org/abs/2607.29238
- https://arxiv.org/abs/2604.26460
- https://github.com/paperfoot/writer-cli
- https://huggingface.co/datasets/PleIAs/YouTube-Commons
- Leitura complementar (só resumos): OPPU (arXiv 2402.04401), MTA (2511.20072), Profile-to-PEFT (2510.16282),
  "Does Every User Need a Private LoRA?" (2610.02353), CARD (2601.06352), LLMPopcorn (2502.12945).

## Fase 1: mapeamento do YouTube-Commons (2026-12-08)

Varredura dos metadados dos 439 arquivos (`avaliacao/mapear_canais.py`), contando só transcrições originais
(língua da transcrição igual à do vídeo) e vídeos com pelo menos 150 palavras.

| Língua | Vídeos originais | Canais com ≥20 vídeos | ≥40 vídeos |
|---|---|---|---|
| en | 2.183.071 | 12.955 | 6.425 |
| fr | 155.350 | 915 | 432 |
| es | 164.994 | 755 | 326 |
| de | 42.796 | 280 | 114 |
| it | 36.062 | 240 | 98 |
| ru | 33.329 | 108 | 37 |
| nl | 28.938 | 89 | 37 |
| **pt** | **0** | 0 | 0 |

- **Não há português original**: vídeos em pt só aparecem traduzidos. O português precisa de outra fonte.
- 373 canais bilíngues (≥10 vídeos em duas línguas): en+fr 105, en+es 79, de+en 62. Dá para o teste de transferência entre línguas.

## Fase 1: conjunto de avaliação e régua de autoria (2026-12-08)

Autores escolhidos à mão entre canais de uma pessoa só (`avaliacao/autores.json`), depois de um pré-filtro
(`avaliacao/pre_filtro.py`: fala em 1ª pessoa do singular, nome que não soa a instituição). Ficaram de fora
TVs, governos, universidades, empresas e canais com vários apresentadores.

| Língua | Autores | Vídeos de treino | Vídeos de teste |
|---|---|---|---|
| en | 16 | 549 | 80 |
| fr | 12 | 427 | 60 |
| es | 12 | 294 | 60 |

Separação por vídeo inteiro: 5 vídeos de teste por autor, até 40 de treino (`avaliacao/montar_avaliacao.py`).
Espanhol: muitos canais grandes são noticiário; foi preciso uma segunda rodada só de espanhol.

Régua (`avaliacao/regua.py`): n-gramas de caracteres (2 a 4) com regressão logística, em trechos de 200 palavras
(o tamanho de um roteiro curto). Versão "estilo" mascara palavras de conteúdo e mantém as 300 mais frequentes,
para não premiar só o assunto.

| Língua | Piso (acaso) | Teto top-1, completo | Teto top-1, estilo | Teto top-3, estilo |
|---|---|---|---|---|
| en | 6,2% | 95,2% | 83,4% | 94,3% |
| es | 8,3% | 93,3% | 84,1% | 97,6% |
| fr | 8,3% | 90,7% | 79,6% | 95,1% |

Leitura: a régua separa bem o texto real de cada autor (80 a 95% contra 6 a 8% do acaso), inclusive só pelo
estilo. Há folga larga entre piso e teto para medir quanto cada método se aproxima do autor.
Cuidado: transcrições automáticas têm marcas do reconhecimento de voz de cada canal; o texto gerado não terá,
o que pode baixar a nota de todos os métodos por igual. Comparar métodos entre si, sempre na mesma régua.

## Fase 1: português pelo BlogSet-BR (2026-12-08)

- Fonte: BlogSet-BR (Apache 2.0). O site da PUCRS recusou o download automático (403), então usei o espelho
  `eduagarcia/blogset-br` no Hugging Face (o card do espelho não traz licença; vale a da obra original).
- Contagem: 575.922 autores; 245 com 60 posts ou mais (entre 900 e 18.000 caracteres). Sorteei 80 e escolhi à mão 12
  com texto de cara autoral. Ficaram de fora portais, repostadores, spam e anúncios (`avaliacao/montar_pt.py`).
- Cada autor escreve em vários blogs (`author_id` é a pessoa, então isso não atrapalha a autoria).
- Limpeza: tira HTML e código de anúncio, remove posts repetidos e posts em outra língua.
- **Ressalva:** blog mistura texto próprio com texto copiado (crônica de terceiros, corrente, notícia). O português é
  mais ruidoso que as transcrições e não é o mesmo formato (blog, não fala). Compare pt com os outros idiomas com cuidado.

| Língua | Autores | Piso | Teto (texto completo) | Teto (só estilo) | Top-3 (só estilo) |
|---|---|---|---|---|---|
| pt | 12 | 8% | 87% | 64% | 84% |

O teto só de estilo em pt (64%) fica abaixo de en/es/fr (80 a 84%): esperado pelo ruído e pela falta das marcas de
canal que as transcrições têm. Ainda assim há folga grande sobre o acaso para comparar métodos.

## Escada, degraus 0 e 1: 0-shot e 5-shot no Qwen3.5-4B (2026-12-09)

Cada método gera ~400 palavras sobre o título de cada texto de teste (5 por autor). A régua (só estilo)
tenta reconhecer o autor. "Fecha o gap" = (acerto − acaso) / (teto − acaso). Os trechos copiados do material
do autor são **retirados antes de pontuar**, e a taxa de cópia é medida à parte (`metodos/pontuar.py`).

| Método | en | es | fr | pt | Cópia (5+ palavras) |
|---|---|---|---|---|---|
| 0-shot | 5% | 18% | 6% | 22% | 0% |
| 5-shot (sem cópias de 8+ palavras) | 38% | 90% | 62% | 90% | |
| 5-shot (sem cópias de 5+ palavras) | 30% | 76% | 48% | 90% | 26–54% |

- O 0-shot fica perto do acaso: sem exemplos, o texto é genérico.
- O 5-shot copia muito dos exemplos (até metade das palavras em sequências de 5+), mas, mesmo
  retirando as cópias, o resto ainda é reconhecido como do autor: ele pega estilo de verdade.
- **Barra para o LoRA:** chegar perto do 5-shot **sem** colar exemplos no prompt e com cópia bem menor.
  Cópia passa a ser métrica oficial: reciclar frases dos roteiros antigos é defeito para o produto.

## Escada, degraus 2 e 3: LoRA e "Claude planeja + LoRA escreve" (2026-12-09)

LoRA por autor (QLoRA r=16, alpha=32, 2 épocas), treinado no Kaggle (T4) só com os textos de treino do
autor; 3 autores por língua (12). Na geração, o LoRA recebe o mesmo pedido do 0-shot (sem exemplos).
No degrau 3, o Claude Sonnet 5.5 (Bedrock) faz um esqueleto de conteúdo só a partir do título.
Comparação nos mesmos 12 autores (5 textos cada, 15 por língua), régua de estilo, cópias de 5+ palavras retiradas.

| Método | en | es | fr | pt | Média | Cópia (5+ palavras) |
|---|---|---|---|---|---|---|
| 0-shot | −8% | 30% | −12% | 9% | 5% | 0–1% |
| 5-shot | 10% | 55% | 33% | 58% | 39% | 30–57% |
| **LoRA** | 77% | 61% | 52% | 54% | **61%** | 2–18% |
| **Esqueleto do Claude + LoRA** | 81% | 63% | 64% | 75% | **71%** | 0–20% |

- **O LoRA bate o 5-shot** sem exemplos no prompt e copiando muito menos. O esqueleto do Claude soma mais.
- Treino por autor: 3 a 16 min na T4 (46 a 164 exemplos); no Mac de 16 GB não coube (swap e disco cheio).
- **Ressalvas:** amostra pequena (15 textos por língua, 3 autores); a régua é estatística, não humana;
  ainda falta a avaliação de qualidade (o texto faz sentido? é fiel ao tema?) e uma leitura humana.
  Próximo: ampliar para todos os autores e medir qualidade com um juiz (conteúdo, não estilo).

## CORREÇÃO (2026-12-09): o "LoRA bate o 5-shot" não se sustenta

Dois problemas na seção anterior:

1. **Formato confundia a régua.** As transcrições automáticas do YouTube (en/es/fr) quase não têm pontuação nem
   maiúsculas (0,01–0,3% de pontuação). O LoRA, treinado nelas, escreve igual; o 0-shot e o 5-shot pontuam
   normalmente (~2%). A régua de n-gramas de caracteres premiava o formato. Nova versão "normal" da régua
   (minúsculas, sem pontuação, conteúdo mascarado), 12 autores, cópias de 5+ palavras retiradas:

   | Método | en | es | fr | pt | Média | Cópia |
   |---|---|---|---|---|---|---|
   | 0-shot | 48% | 30% | 12% | 16% | 27% | 0–1% |
   | 5-shot | 78% | 56% | 76% | 63% | **68%** | 30–57% |
   | LoRA | 80% | 62% | 51% | 30% | **56%** | 2–18% |
   | Esqueleto + LoRA | 81% | 64% | 52% | 57% | **64%** | 0–20% |

   Sem o efeito do formato, o 5-shot empata ou supera o LoRA em estilo; o LoRA só ganha em cópia.

2. **Qualidade (juiz Claude Sonnet 5.5, só qualidade, n=60 por método, US$ 2,15):**

   | Método | Nota (1–5) | Coerente | No tema | Sem invenção | Sem repetição | Publicável |
   |---|---|---|---|---|---|---|
   | 0-shot | 1,95 | 30% | 80% | 18% | 73% | 8% |
   | 5-shot | 1,30 | 2% | 22% | 17% | 30% | 2% |
   | LoRA | 1,05 | 2% | 23% | 43% | 2% | 0% |
   | Esqueleto + LoRA | 1,27 | 10% | 48% | 52% | 15% | 0% |

   **Nenhum método produz texto publicável.** O LoRA entra em loop quase sempre (98%). Causas prováveis: treino
   em transcrição sem pontuação cortada a cada 400 palavras, geração sem penalidade de repetição, e o modelo de
   4B. O juiz é exigente (até o 0-shot só tem 8% publicável), mas o quadro é claro.

**Conclusão revisada:** ainda não sabemos se o LoRA vale. Antes de ampliar autores, consertar os dados de treino
(texto pontuado) e a geração (penalidade de repetição), e exigir qualidade mínima junto com estilo.

## Rodada 2 do LoRA (2026-12-09)

Mudanças em relação à rodada 1: dados com pontuação restaurada (Haiku), pedaços cortados em fim de frase,
penalidade de repetição 1,1 e 3 candidatos por texto. Treino e geração no Kaggle (kernels `treino-cv-p0/p1`,
24 autores). `lora2` = 1º candidato; `lora2_rerank` = o candidato com menos 8-gramas repetidos (critério que
não usa a régua, para não ser circular). Montagem: `metodos/rodada2.py`.

**Régua normalizada, cópia de 5 palavras retirada, os 12 autores da rodada 1** (média das 4 línguas):

| Método | top-1 | Fechou do gap | Cópia | Repetição (8-gramas) |
|---|---|---|---|---|
| 0-shot | 0,27 | +27% | 0% | 0,01 |
| 5-shot | 0,55 | +68% | 46% | 0,06 |
| LoRA (rodada 1) | 0,48 | +56% | 10% | 0,60 |
| esqueleto + LoRA (rodada 1) | 0,52 | +63% | 11% | 0,54 |
| **LoRA (rodada 2)** | **0,71** | **+87%** | 8% | 0,11 |
| esqueleto + LoRA (rodada 2) | 0,67 | +83% | 7% | 0,10 |
| LoRA rodada 2, menos repetição de 3 | 0,71 | +86% | 8% | 0,03 |

- Na régua, o LoRA da rodada 2 **passa o 5-shot** (+87% contra +68%) copiando 6× menos. Por língua: en/es/fr
  chegam ou passam do teto (+97% a +108%); pt (blogs, sem restauração de pontuação) fica em +42%.
- Passar do teto (gap > 100%) quer dizer que o texto gerado é mais "típico" do autor que os textos reais
  guardados para teste: a régua satura. Daqui para cima ela não distingue mais métodos em en/es/fr.
- Nos 24 autores o quadro se repete (en/es/fr +102% a +119%, pt +36% a +63%).

**Qualidade (juiz Sonnet, 60 textos por método):**

| Método | Nota (1–5) | Coerente | No tema | Sem invenção | Sem repetição | Usável |
|---|---|---|---|---|---|---|
| 0-shot | 1,95 | 30% | 80% | 18% | 73% | 8% |
| 5-shot | 1,30 | 2% | 22% | 17% | 30% | 2% |
| LoRA (rodada 1) | 1,05 | 2% | 23% | 43% | 2% | 0% |
| LoRA (rodada 2) | 1,32 | 8% | 35% | 22% | 32% | 0% |
| esqueleto + LoRA (rodada 2) | 1,55 | 15% | 60% | 22% | 40% | 2% |
| LoRA rodada 2, menos repetição | 1,45 | 10% | 33% | 18% | 40% | 2% |

- A repetição caiu muito (sem repetição: 2% → 32–40%), mas nada é publicável.
- Leitura honesta: a **voz** está resolvida (abertura, bordões e ritmo do autor aparecem; ex.: "What's up,
  Dapper Squad? It's your boy Darius..."), o **conteúdo** não. O pedido do teste é escrever sobre um vídeo
  (episódio, produto, notícia) a partir só do título: sem os fatos, qualquer modelo inventa. Falta medir o
  Claude na mesma tarefa para saber quanto disso é limite do 4B e quanto é limite do teste.
- Próximo teste sugerido: dar os fatos (notas do criador ou esqueleto com fatos) e medir também o Claude como
  referência de qualidade.

**É só bordão?** Teste sem custo: tirar as primeiras e as últimas 80 palavras de cada texto (aberturas e
despedidas, onde ficam os bordões) e passar a régua de novo (`resultados/pontuacao_r2_12_miolo.json`).
LoRA rodada 2 no miolo: en +109%, es +122%, fr +83%, pt +23% (média +84%); 5-shot: +75%, +63%, +68%, +67%
(média +68%). O sinal de voz continua no meio do texto: não é só bordão. Limites que continuam: a régua mede
estilo de superfície, foi treinada nos mesmos textos que o LoRA e nenhum humano avaliou ainda.

## Teste com fatos: o nosso LoRA contra o Claude (2026-12-10)

Todos recebem os mesmos fatos de cada vídeo de teste (6 a 10 tópicos neutros, extraídos pelo Sonnet da
transcrição real, como se fossem as anotações do criador; `metodos/claude_fatos.py`). 12 autores, 60 textos por
método. Juiz de qualidade com os fatos no pedido (o que passa deles conta como invenção).

| Método | Voz (régua, gap) | Cópia | Nota (1–5) | Coerente | Sem invenção | Usável |
|---|---|---|---|---|---|---|
| Claude Opus 5.5, sem exemplos | +61% | 2% | 4,40 | 100% | 65% | 98% |
| **Claude Opus 5.5, 5 exemplos do criador** | **+97%** | 8% | 3,78 | 98% | 42% | **82%** |
| Nosso LoRA (rodada 2) + fatos | +90% | 7% | 1,72 | 30% | 27% | 5% |

Voz por língua (en/es/fr/pt): Claude 5-shot +82/+104/+94/+107; LoRA +115/+85/+85/+76.

**Conclusão:** o Claude com 5 exemplos do criador empata ou ganha na voz e é muito superior em qualidade
(82% usável contra 5%). Os fatos inflam a régua de todos (até o Claude sem exemplos sobe de +27%, nível do
modelo pequeno sem fatos, para +61%), porque trazem nomes e temas do autor. O LoRA de 4B, como está, não
compete com o Claude para escrever o texto final. Caminhos que sobram: modelo maior; o LoRA só reescrevendo
na voz um texto que o Claude escreveu (edição em vez de geração); ou o produto usar o Claude com os
exemplos do criador e diferenciar em outra coisa (fluxo, memória da voz, feedback do criador).
