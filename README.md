# Interação com Modelos em Larga Escala - Projetos

Repositório com os dois trabalhos práticos da unidade curricular **Interação com Modelos em Larga Escala**, do curso de **Inteligência Artificial e Ciência de Dados** (Universidade da Beira Interior).

**Autora:** Leonor Rebola (leonor.rebola@ubi.pt), nº 53663

Os dois trabalhos partilham o mesmo cenário (uma loja de retalho) e seguem a mesma ideia de base: o código calcula e verifica, e o LLM interpreta e comunica. O TP2 reutiliza os dados de trajetórias produzidos no TP1.

| | TP1 | TP2 |
|---|---|---|
| **Título** | From Raw Detections to Real Intelligence | Retail Vision Intelligence System |
| **Tema** | Análise de eventos de câmara e briefing semanal | Inspeção de prateleiras com visão, regras e memória |
| **LLM** | `llama3.1:8b` (local, via Ollama) | `gemini-2.5-flash` (API Google AI Studio) |
| **Prompting** | Zero-shot (A) e Few-shot (B) | Zero-shot (A), Chain-of-Thought (B) e Few-shot (C) |
| **Relatório** | `tp1/tp1_imle_53663.pdf` | `tp2/tp2_imle_53663.pdf` |

```
interacao/
├── tp1/   Pipeline de stitching, métricas, insights e briefing semanal
└── tp2/   Inspeção de prateleiras, regras em linguagem natural, RAG e relatórios
```

---

## TP1: From Raw Detections to Real Intelligence

Pipeline que recebe um fluxo de eventos anónimos de câmara (entradas e saídas por zona, sem identificador de pessoa) e produz um briefing semanal para o gestor da loja, com insights, anomalias e recomendações.

O dataset tem cerca de 250 mil eventos de uma semana (`data/events.csv`) e a planta da loja com adjacências e tempos de deslocação (`data/zones.json`).

**Módulos (`tp1/src/`)**

1. `stitcher.py`: reconstrói trajetórias individuais com um algoritmo greedy, filtrando associações implausíveis (sobreposição, gap excessivo, impossibilidade física) e pontuando as restantes por gap temporal, atributos demográficos e adjacência.
2. `analytics.py`: calcula em Python as métricas de tráfego, zonas, funil e anomalias.
3. `insights.py`: o LLM local transforma as métricas em insights acionáveis em JSON, com duas estratégias de prompt comparadas.
4. `report.py`: gera o briefing semanal em Markdown.

O LLM nunca vê os dados em bruto. Recebe apenas as métricas já calculadas, o que reduz o risco de alucinação.

**Avaliação (`evaluate.py`)**, resultados em `tp1/evaluation_report.json`:

| Métrica | Resultado |
|---|---|
| Trajetórias reconstruídas | 14 390 |
| Consistência / cobertura | 100% / 100% |
| Completude | 87,2% |
| Precisão numérica dos insights | 95,2% |
| Taxa de alucinação no relatório | 4,2% |

O script `inject_anomalies.py` injeta três anomalias conhecidas (queda para zero, pico de tráfego e queda de 80%) para testar a deteção. O resultado fica em `tp1/output/evaluation_injected.json`.

**Executar** (requer [Ollama](https://ollama.com) a correr com o modelo instalado):

```bash
cd tp1
pip install -r requirements.txt
ollama pull llama3.1:8b

python src/stitcher.py  --input data/events.csv --output output/journeys.csv --zones data/zones.json
python src/analytics.py --input output/journeys.csv --output output/metrics.json
python src/insights.py  --input output/metrics.json --output output/insights.json
python src/report.py    --input output/insights.json --metrics output/metrics.json --output output/weekly_report.md
```

Mais detalhes em [`tp1/README.md`](tp1/README.md).

---

## TP2: Retail Vision Intelligence System

Sistema de inspeção contínua de prateleiras com memória histórica. Analisa fotografias com um modelo multimodal, aprende as regras do gestor em linguagem natural, guarda as inspeções numa memória pesquisável e gera relatórios que cruzam a análise visual com os dados de trajetória do TP1.

**Componentes (`tp2/src/`)**

- `shelf_inspector.py`: análise visual das imagens, devolve um JSON estruturado com os problemas detetados, com três estratégias de prompting.
- `rule_engine.py`: converte regras em português (por exemplo, "na zona Z_S1, se o fill rate cair abaixo de 60%, nível crítico") em configurações executáveis, e deteta regras ambíguas.
- `rag_memory.py`: indexa as inspeções num índice FAISS (embeddings `gemini-embedding-001`) e responde a perguntas sobre o histórico.
- `report_generator.py`: gera relatórios Markdown com contexto histórico.
- `journey_context.py`: liga as inspeções aos dados de trajetória (`data/journeys.csv`, vindos do TP1).
- `interface.py`: interface de linha de comandos que junta tudo.

**Dataset:** 581 imagens em `tp2/data/images/`, entre fotografias próprias de supermercados portugueses e imagens do [SKU-110K](https://huggingface.co/datasets/PrashantDixit0/SKU-110K) (Goldman et al., 2019). Destas, 17 foram anotadas manualmente como ground truth.

**Avaliação (`evaluate.py`)**, resultados em `tp2/evaluation_report.json`:

| Estratégia | Deteção de problemas | Falsos positivos | Precisão da severidade |
|---|---|---|---|
| A: Zero-shot | 84,6% | 37,3% | 70,8% |
| B: Chain-of-Thought | 69,2% | 69,1% | 61,1% |
| C: Few-shot | 84,6% | 18,6% | 62,5% |

Outros resultados: recall@3 do RAG de 0,6; faithfulness 4,4/5 e relevância 4,8/5 (avaliadas por LLM-as-judge); correção das regras de 100%, com 80% de regras interpretadas com sucesso; nota média do relatório de 4,67/5.

**Executar** (requer uma chave gratuita do [Google AI Studio](https://aistudio.google.com)):

```bash
cd tp2
pip install -r requirements.txt
cp .env.example .env        # definir GEMINI_API_KEY no .env

python src/interface.py     # modo recomendado; escrever "help" para ver os comandos
```

Também é possível usar cada componente em separado, por exemplo:

```bash
python src/shelf_inspector.py compare data/images/IMG_9058.jpg Z_S6
python src/rag_memory.py query "quando foi a última vez que Z_S1 teve problemas?"
python evaluate.py --images-dir data/images --output evaluation_report.json
```

Mais detalhes em [`tp2/README.md`](tp2/README.md).

---

## Notas

- Os dois trabalhos têm ambientes independentes (`requirements.txt` próprio em cada pasta).
- O TP1 corre localmente sem chaves de API. O TP2 precisa de ligação à internet e de uma chave Gemini.
- Os relatórios completos, com decisões de design e discussão dos resultados, estão nos PDFs de cada pasta.
