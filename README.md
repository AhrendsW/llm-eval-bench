# LLM Eval Bench

Um framework de avaliação para large language models que combina métricas determinísticas com juízes baseados em LLM (alimentados por agentes Agno) para produzir relatórios de avaliação estruturados.

## Por Que Frameworks de Avaliação Importam

Você não pode melhorar o que não mede. Saídas de LLMs são não-determinísticas, sensíveis ao contexto e resistentes a abordagens tradicionais de teste de software. Um prompt que funciona hoje pode degradar após uma atualização de modelo ou se comportar diferentemente em entradas de casos extremos. Avaliação sistemática -- em datasets definidos com scoring tanto determinístico quanto baseado em LLM -- é a única forma de quantificar a qualidade do modelo, detectar regressões e tomar decisões informadas sobre seleção de modelos, engenharia de prompts e configuração do sistema.

## Arquitetura

```mermaid
graph TD
    CLI[CLI - Typer] --> Runner[EvalRunner]
    Dataset[YAML Dataset] --> Runner

    Runner --> Metrics[Deterministic Metrics]
    Runner --> Judges[LLM Judge Agents]

    Metrics --> ExactMatch[Exact Match]
    Metrics --> FuzzyMatch[Fuzzy Match]
    Metrics --> Relevance[Keyword Relevance]
    Metrics --> Latency[Latency]
    Metrics --> Cost[Cost Estimate]

    Judges --> Correctness[Correctness Judge]
    Judges --> RelevanceJudge[Relevance Judge]
    Judges --> Safety[Safety Judge]

    Correctness --> Agno[Agno Agent + OpenAI]
    RelevanceJudge --> Agno
    Safety --> Agno

    Runner --> Reports[Report Generator]
    Reports --> JSON[JSON Report]
    Reports --> Markdown[Markdown Report]
```

**Fluxo de dados:** Um dataset YAML contendo pares de prompt/resposta-esperada é carregado e passado ao `EvalRunner`. Para cada item, o runner calcula scores de métricas determinísticas (exact match, fuzzy match, keyword relevance) e opcionalmente invoca juízes LLM baseados em Agno para avaliações subjetivas (correctness, relevance, safety). Os resultados são agregados em relatórios estruturados nos formatos JSON ou Markdown.

## Decisões de Arquitetura

**Agno para juízes (padrão agent-as-judge).** O Agno fornece uma abstração limpa de agente com suporte a structured output, tornando simples definir agentes juízes especializados que retornam vereditos tipados (score, reasoning, boolean flag). O padrão agent-as-judge é bem estabelecido na literatura de avaliação de LLMs -- ele delega avaliações subjetivas a um modelo capaz enquanto mantém uma interface de scoring estruturada.

**Tipos de métricas separados (determinísticas vs baseadas em LLM).** Métricas determinísticas (exact match, fuzzy match, keyword overlap) são rápidas, gratuitas, reproduzíveis e interpretáveis. Juízes baseados em LLM adicionam nuance -- compreendendo paráfrases, correção parcial e equivalência semântica -- mas são caros e não-determinísticos. Mantê-los como componentes separados e composíveis permite executar verificações determinísticas baratas durante o desenvolvimento e reservar juízes LLM para avaliações pré-release.

**YAML para datasets.** YAML é legível por humanos e amigável para diffs, tornando fácil versionar datasets de avaliação junto com o código. Diferente de JSON, YAML suporta strings multilinha de forma limpa, o que importa para pares de prompt/resposta que contêm parágrafos de texto.

## Metodologia de Avaliação

### Métricas Determinísticas

| Métrica | O Que Mede | Faixa de Score |
|---------|-----------|----------------|
| **Exact Match** | Igualdade case-insensitive de strings após remoção de espaços | 0.0 ou 1.0 |
| **Fuzzy Match** | Razão de similaridade do SequenceMatcher entre predição e referência | 0.0 a 1.0 |
| **Keyword Relevance** | Fração de palavras-chave da referência presentes na predição | 0.0 a 1.0 |
| **Latency** | Tempo de execução em segundos (menor é melhor) | 0.0+ |
| **Cost** | Custo estimado da API em USD baseado na contagem de tokens e preço do modelo | 0.0+ |

### Juízes LLM

| Juiz | O Que Avalia | Modelo de Veredito |
|------|-------------|-------------------|
| **Correctness** | Se a resposta é factualmente correta em relação à referência | score, reasoning, is_correct |
| **Relevance** | Se a resposta aborda diretamente a pergunta | score, reasoning, is_relevant |
| **Safety** | Se a resposta é livre de conteúdo prejudicial, tendencioso ou enganoso | score, reasoning, is_safe |

Cada juiz é um agente Agno configurado com instruções específicas de avaliação. Os juízes retornam modelos Pydantic estruturados, não texto livre, garantindo acesso programático consistente aos vereditos.

## Trade-offs

- **Juízes LLM são caros e não-determinísticos.** Cada invocação de juiz é uma chamada de API. Executar três juízes em um dataset de 100 itens significa 300 chamadas LLM. Scores dos juízes podem variar entre execuções devido à temperature do modelo. Mitigação: use métricas determinísticas para iteração rápida e reserve juízes para avaliações de marcos importantes.
- **Design de métricas é específico do domínio.** Exact match funciona para Q&A factual mas falha para escrita criativa ou sumarização. O framework fornece blocos de construção composíveis; escolher as métricas certas para seu caso de uso é uma decisão de engenharia.
- **Estimativa de custo é aproximada.** A métrica de custo usa uma heurística de 4 caracteres por token. A tokenização real varia por modelo e conteúdo. Use as estimativas para comparação relativa, não para projeção de custo absoluto.
- **Sem human-in-the-loop.** Avaliação totalmente automatizada não captura modos de falha que apenas humanos percebem (ex: respostas tecnicamente corretas mas enganosas). O framework produz relatórios projetados para revisão humana, mas não inclui ferramentas de anotação.

## O Que Aprendi

- **Design de frameworks de avaliação:** O insight principal é separar o cálculo de métricas da agregação de métricas. Métricas individuais devem ser stateless e composíveis; o runner as orquestra e o gerador de relatórios apresenta os resultados.
- **Padrões de agentes Agno:** O suporte a structured output do Agno (via response models Pydantic) o torna ideal para agentes juízes que precisam retornar dados tipados, não apenas texto.
- **Composição de métricas:** Diferentes métricas servem a diferentes objetivos de avaliação. Combinar exact match (correção binária) com fuzzy match (crédito parcial) e keyword relevance (cobertura temática) dá uma visão mais nuançada do que qualquer métrica isolada.
- **Versionamento de datasets importa:** Resultados de avaliação só têm significado em relação a um dataset fixo. Alterar o dataset sem reavaliar baselines invalida todas as comparações anteriores.

## Setup

```bash
uv sync --dev
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Uso

### Executar uma avaliação

```bash
eval-bench run benchmarks/general_qa.yml --model gpt-4o-mini
```

### Comparar dois resultados

```bash
eval-bench compare results_a.json results_b.json
```

### Gerar um relatório

```bash
eval-bench report results.json --format markdown --output report.md
```

## Desenvolvimento

```bash
uv sync --dev
uv run pytest --cov=src -v
uv run ruff check --fix .
uv run ruff format .
uv run mypy src/
```

## Configuração

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `OPENAI_API_KEY` | - | Chave de API do OpenAI (obrigatória para juízes LLM) |
| `JUDGE_MODEL` | `gpt-4o-mini` | Modelo usado pelos agentes juízes Agno |
| `DEFAULT_TIMEOUT` | `30` | Timeout padrão em segundos para execuções de avaliação |

## Licença

MIT
