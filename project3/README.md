# Projeto Extração de Grafo de Conhecimento Clínico com Modelos de Linguagem


## Slides

[Link para os slides da apresentação](https://docs.google.com/presentation/d/1XzYmtX5d0DQvTAKTLr42NxZCEjxujM-WOhrE0LB7qpE/edit?usp=sharing)


## Demonstração Executável

- **Notebook Principal (Google Colab / Jupyter):** [`pipelines/notebooks/notebook_projeto3.ipynb`](pipelines/notebooks/notebook_projeto3.ipynb)
  - O notebook detecta automaticamente o ambiente Google Colab (`IN_COLAB`), clona o repositório [`4wardAerial/mc896`](https://github.com/4wardAerial/mc896), monta o Google Drive para persistência de modelos e checkpoints (`/content/drive/MyDrive/mc896_modelos`) e empacota os artefatos gerados ao final da execução (Seção 10).


## Metodologia

O pipeline do Projeto 3 integra modelos de linguagem pré-treinados no domínio biomédico (**BioBERT**) e anotação assistida por **LLM** (*Large Language Model*) para extrair entidades clínicas refinadas, polaridade (negação e incerteza) e relações semânticas a partir de relatos de casos clínicos do **MultiCaRe**, confrontando os resultados com os *baselines* baseados em regras (**P1**) e CRF (**P2**).

```text
[MACCROBAT (200 casos BRAT)] ──(70/15/15)──► [Treino / Dev / Teste Gold]
                                                    │
[MultiCaRe (56 P2 + 3.000 casos)] ──(dedup PMID)───┤
                                                    ▼
                     ┌────────────────────────────────────────────────────────────┐
                     │ 1. Segmentação de Sentenças & Alinhamento de Offsets       │
                     └──────────────────────────────┬─────────────────────────────┘
                                                    │
          ┌─────────────────────────────────────────┼─────────────────────────────────────────┐
          ▼                                         ▼                                         ▼
[2. Baselines P1 e P2]                [3. NER BioBERT (16 tipos)]              [4. Negação BioBERT]
Gazetteers + CRF + NegEx              Fine-tuning BIO (MACCROBAT)              POS / NEG / UNCERTAIN
          │                                         │                                         │
          │                                         └────────────────────┬────────────────────┘
          │                                                              ▼
          │                                           [5. Rotulagem LLM (MultiCaRe)]
          │                                           claude-opus-5-5 (CAUSE, TREATS, REVEALS)
          │                                           + Calibração Gold & Auditoria Humana
          │                                                              │
          │                                                              ▼
          │                                           [6. Relações BioBERT Multirrótulo]
          │                                           Perda Mascarada (MACCROBAT + LLM)
          │                                           + Ajuste de Limiares no Dev
          │                                                              │
          └──────────────────────────────────┬───────────────────────────┘
                                             ▼
                     ┌────────────────────────────────────────────────────────────┐
                     │ 7–8. Inferência no MultiCaRe & Construção do Grafo         │
                     │      (nodes.csv, edges.csv)                                │
                     └──────────────────────────────┬─────────────────────────────┘
                                                    ▼
                     ┌────────────────────────────────────────────────────────────┐
                     │ 9. Avaliação Comparativa (P1 × P2 × P3) & Visualizações    │
                     └────────────────────────────────────────────────────────────┘
```


### Estágios do Pipeline

1. **Ingestão, Deduplicação e Segmentação de Sentenças (Seção 1):**
   - Leitura das anotações BRAT (`.txt` e `.ann`) do **MACCROBAT**, resolvendo eventos (`E`) para suas entidades gatilho (`T`), normalizando atributos de polaridade (`POLARITY_MAP`) e dividindo os 200 documentos em **70% treino, 15% validação (*dev*) e 15% teste** (`SEED = 42`).
   - Seleção dos **56 casos de referência do P2** (`split = "p2"`) somados a uma amostra de até **3.000 relatos clínicos do MultiCaRe** (`split = "infer"`, entre 300 e 15.000 caracteres), removendo artigos presentes simultaneamente no MACCROBAT (`overlap_maccrobat_multicare.csv.gz`) para evitar vazamento de dados.
   - Quebra em sentenças por expressão regular (`_BOUNDARY`) mantendo os deslocamentos (*offsets*) exatos de caracteres no documento original.

2. **Reprodução dos Baselines P1 e P2 (Seção 2):**
   - Execução do extrator baseado em dicionários normalizados por *stemming* (**P1**) e do modelo sequencial `sklearn-crfsuite` (**P2**, treinado com supervisão fraca nos 56 casos do P2) sobre o conjunto de teste do MACCROBAT e sobre todo o recorte do MultiCaRe.

3. **Reconhecimento de Entidades Nomeadas com BioBERT (Seção 3):**
   - *Fine-tuning* do `dmis-lab/biobert-base-cased-v1.2` (`do_lower_case=False`, `MAX_LEN = 256`) no esquema **BIO** para **16 tipos clínicos** (`Sign_symptom`, `Disease_disorder`, `Diagnostic_procedure`, `Lab_value`, `Medication`, `Therapeutic_procedure`, `Dosage`, `Frequency`, `Administration`, `Duration`, `Biological_structure`, `Severity`, `History`, `Family_history`, `Age`, `Sex`).
   - Sobreposições aninhadas são resolvidas priorizando a entidade de menor extensão (`resolve_nested`), e subtokens de continuação recebem rótulo `-100`. Treinamento por 4 épocas (`lr = 3e-5`, *batch* 16, `fp16`), selecionando o melhor modelo pelo micro-F1 no *dev*.

4. **Classificação de Polaridade e Incerteza (Seção 4):**
   - Classificação contextual (`POS`, `NEG`, `UNCERTAIN`) das entidades clínicas utilizando marcadores explícitos de fronteira na sentença (`[E] ... [/E]`):

~~~python
def mark(text, offset, spans):
    # Insere marcadores [E]...[/E] ou [H]...[/H], [T]...[/T] preservando offsets
    ins = []
    for s, e, a, b in spans:
        ins += [(min(max(s - offset, 0), len(text)), 1, a + " "),
                (min(max(e - offset, 0), len(text)), 0, " " + b)]
    for p, _, m in sorted(ins, reverse=True):
        text = text[:p] + m + text[p:]
    return text
~~~

   - Para mitigar o desbalanceamento (~90% `POS`), a função de entropia cruzada aplica pesos inversamente proporcionais à raiz quadrada da frequência de cada classe ($w_c = \sqrt{N / (3 \cdot N_c)}$), sendo comparada diretamente com o algoritmo baseado em regras **NegEx** do P2.

5. **Anotação Assistida por LLM e Calibração (Seção 5):**
   - Como o MACCROBAT anota apenas `MODIFY` e `CAUSE`, emprega-se um LLM (`claude-opus-5-5` com saída estruturada validada via Pydantic) para rotular `CAUSE`, `TREATS` e `REVEALS` em pares candidatos não negados do MultiCaRe.
   - O *prompt* é calibrado contra as anotações humanas de `CAUSE` no *dev* e *teste* do MACCROBAT (`results_llm_calibration.csv`) e auditado manualmente pela equipe em uma amostra de 100 pares (`revisao_llm.csv`: 70 rotulados + 30 vazios). Na Seção 5.5, o conjunto é expandido com 1.000 sentenças aleatórias extras e 1.000 sentenças filtradas por gatilhos causais (`CAUSE_TRIGGER`, exclusivas para treino).

6. **Extração Multirrótulo de Relações com Perda Mascarada (Seção 6):**
   - Pares candidatos intrassentença são filtrados por compatibilidade de tipos (`CANDIDATE_PAIRS`) e marcados com `[H] ... [/H]` e `[T] ... [/T]`.
   - Como cada fonte anota um subconjunto distinto de relações (`ANNOTATED_BY["gold"] = {"MODIFY", "CAUSE"}` e `ANNOTATED_BY["llm"] = {"CAUSE", "TREATS", "REVEALS"}`), implementa-se o `MaskedTrainer`, que calcula a entropia cruzada binária apenas nas relações anotadas pela respectiva fonte (`mask`):

~~~python
def masked_bce(logits, targets, mask, pos_weight=None):
    # Calcula a perda multirrótulo apenas nas relações anotadas pela fonte
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    return (loss * mask).sum() / mask.sum().clamp(min=1)
~~~

   - Após o treino com subamostragem de negativos (`REL_NEG_KEEP = 0.3`) e ponderação $\sqrt{\text{neg}/\text{pos}}$, os limiares de decisão de cada relação são otimizados no conjunto *dev* (`thresholds.json`) e avaliados no teste com intervalos de confiança de 95% via *bootstrap* por documento (`1.000` reamostragens).

7. **Inferência no MultiCaRe e Construção do Grafo (Seções 7 e 8):**
   - Execução encadeada dos modelos de NER, Negação e Relações sobre o MultiCaRe (`entities_pred.csv.gz` e `relations_pred.csv.gz`), excluindo entidades negadas (`polarity == "NEG"`) da predição de relações entre entidades.
   - Montagem do grafo de propriedades (`nodes.csv` e `edges.csv`), normalizando rótulos textuais por *stemming* (`norm_label`) e consolidando atributos modificadores nas arestas.


### Confronto com Trabalho Anterior

| Dimensão | Projeto 1 (P1) | Projeto 2 (P2) | Projeto 3 (P3) |
| :--- | :--- | :--- | :--- |
| **Extração de Entidades (NER)** | Dicionários (*gazetteers*) e casamento guloso por *stems* (4 tipos). | CRF (`sklearn-crfsuite`) com engenharia de atributos e supervisão fraca nos 56 casos do P2 (4 tipos). | **BioBERT** (*fine-tuning* supervisionado no MACCROBAT) cobrindo **16 tipos clínicos**, mapeados para 7 tipos de nós no grafo. |
| **Negação e Incerteza** | Não tratada (todas as menções assumidas positivas). | Algoritmo **NegEx** baseado em regras e janela fixa de $\pm 5$ tokens (apenas `POS`/`NEG`, ignorando exames). | **BioBERT** classificador contextual com marcadores `[E]...[/E]` em 3 classes (`POS`, `NEG`, `UNCERTAIN`), gerando arestas `NEG_*` e atributo `uncertain`. |
| **Extração de Relações** | Apenas ligações estruturais entre `Patient` e entidades extraídas. | Gatilhos lexicais por expressão regular em janela de até 10 palavras entre entidades. | **LLM (`claude-opus-5-5`) + BioBERT Multirrótulo com Perda Mascarada**, extraindo `MODIFY`, `CAUSE`, `TREATS` e `REVEALS` com limiares calibrados no *dev*. |
| **Expressividade do Grafo** | Grafo estrelado centrado no paciente, sem semântica inter-entidades. | Grafo centrado no paciente com arestas esparsas baseadas em padrões superficiais. | Grafo clínico denso com cadeias causais/terapêuticas/diagnósticas, resultados laboratoriais (`ExamResult`) e modificadores clínicos (`dosage`, `severity`, `frequency`, `duration`). |


## Trabalhos Estudados

- **BioBERT:** Modelo de linguagem baseado na arquitetura BERT pré-treinado em larga escala sobre resumos do PubMed e artigos completos do PubMed Central (PMC). A versão *cased* (`dmis-lab/biobert-base-cased-v1.2`) foi adotada por preservar capitalização relevante para siglas clínicas, marcadores laboratoriais e fármacos.
- **MACCROBAT:** Corpus de relatos de casos clínicos anotados manualmente com granularidade fina de entidades, modificadores, polaridade e relações semânticas (`MODIFY` e `CAUSE`), servindo como base supervisionada para transferência de domínio.
- **MultiCaRe:** Repositório estruturado de relatos de casos clínicos do PubMed Central, utilizado como corpus-alvo de extração e alinhado às diretrizes de segmentação de sentenças clínicas (*Breaking Sentences*) para captura de valores laboratoriais e posologias.
- **Aprendizado com Rótulos Parciais e Supervisão por LLM:** Uso de LLMs generativos com validação de esquema estruturado para suprir lacunas de anotação (`TREATS`, `REVEALS`) em domínios especializados, combinado com treinamento multirrótulo mascarado para fundir fontes heterogêneas sem introduzir falsos negativos artificiais.


## Fonte de Dados Adicionais

- **Nome:** **MACCROBAT2020** (*Medical Case Reports Annotated Corpus*)
- **Link:** [https://figshare.com/articles/dataset/MACCROBAT2020/9764942](https://figshare.com/articles/dataset/MACCROBAT2020/9764942)
- **Resumo:** Conjunto de **200 relatos de casos clínicos** extraídos do PubMed Central e anotados no formato padrão **BRAT** (`.txt` e `.ann`), com **41 tipos de entidade**, um atributo de polaridade (`NEG`, `UNCERTAIN` e variantes; a ausência dele equivale a `POS`) e **8 tipos de relação** (`MODIFY`, `OVERLAP`, `BEFORE`, `AFTER`, `SUB_PROCEDURE`, `IDENTICAL`, `CAUSE`, `CO-OCCURRENCE`). O projeto usa 16 dos tipos de entidade (mapeados para os 7 tipos de nó do grafo) e as relações `MODIFY` e `CAUSE`.
- **Papel no Projeto:**
  1. **Treinamento e Validação Supervisionada:** Fornece os conjuntos de treino (140 documentos), validação (30 documentos) e teste (30 documentos) para os modelos BioBERT de NER, Negação e Extração de Relações.
  2. **Benchmark Unificado:** Permite avaliar objetivamente os extratores dos Projetos 1, 2 e 3 sobre as mesmas anotações-ouro humanas, tanto em casamento exato (*exact*) quanto por sobreposição (*overlap*).
  3. **Calibração do LLM:** Suas partições de *dev* e *test* servem como referência humana para aferir a precisão e cobertura do LLM na relação `CAUSE` antes da rotulagem em escala do MultiCaRe.
  4. **Controle de Vazamento (*Data Leakage*):** Os PMIDs do MACCROBAT são cruzados com os metadados do MultiCaRe (`overlap_maccrobat_multicare.csv.gz`) para excluir artigos sobrepostos da amostra de inferência.


## Modelo Lógico

O grafo de conhecimento segue o **Modelo de Grafos de Propriedades** (*Property Graph*), serializado em `data/processed/nodes.csv` e `data/processed/edges.csv`:

- **Nós (`nodes.csv`):**
  - `Patient` (`P:<doc_id>`): representa cada caso clínico, com propriedades `age`, `gender` e `split`.
  - `Diagnosis` (`Diagnosis:<norm_label>`): diagnósticos e condições clínicas (`Disease_disorder`).
  - `Symptom` (`Symptom:<norm_label>`): sinais e sintomas clínicos (`Sign_symptom`).
  - `Exam` (`Exam:<norm_label>`): procedimentos diagnósticos e exames laboratoriais/imagem (`Diagnostic_procedure`).
  - `Treatment` (`Treatment:<norm_label>`): medicamentos e procedimentos terapêuticos (`Medication`, `Therapeutic_procedure`).
  - `ExamResult` (`R:<doc_id>:Exam:<norm_label>:<valor>`): valores quantitativos ou qualitativos (`Lab_value`) associados a um exame específico.
  - `History` (`History:<norm_label>`) e `FamilyHistory` (`FamilyHistory:<norm_label>`): antecedentes pessoais e familiares.

- **Arestas (`edges.csv`):**
  - **Paciente $\rightarrow$ Entidade (Positiva ou Incerta):** `DIAGNOSED_WITH`, `HAS_SYMPTOM`, `UNDERWENT_EXAM`, `TREATED_BY`, `HAS_HISTORY`, `FAMILY_HISTORY`. Armazenam contagem de ocorrências (`count`), número de casos (`n_cases`), flag `uncertain` (quando `polarity == "UNCERTAIN"`) e modificadores agregados via `MODIFY` (`dosage`, `frequency`, `administration`, `duration`, `severity`, `biological_structure`).
  - **Paciente $\rightarrow$ Entidade (Negada):** `NEG_DIAGNOSED_WITH`, `NEG_HAS_SYMPTOM`, `NEG_UNDERWENT_EXAM`, `NEG_TREATED_BY`, `NEG_HAS_HISTORY`, `NEG_FAMILY_HISTORY`.
  - **Exame $\rightarrow$ Resultado:** `HAS_RESULT` (`Exam` $\rightarrow$ `ExamResult`).
  - **Entidade $\rightarrow$ Entidade:** `CAUSE` (etiologia e eventos adversos), `TREATS` (indicação terapêutica) e `REVEALS` (achado diagnóstico).


## Análises que podem ser realizadas

1. **Mapeamento de Cadeias Causais e Reações Adversas (`CAUSE`):** Identificação das associações etiológicas mais recorrentes entre doenças, sintomas e medicamentos (`n_cases`), permitindo investigar complicações clínicas e eventos adversos medicamentosos.
2. **Padrões de Prescrição e Posologia (`TREATS` + Modificadores `MODIFY`):** Análise de quais fármacos e procedimentos são empregados para cada diagnóstico ou sintoma, enriquecida com propriedades estruturadas de dosagem (`Dosage`), frequência (`Frequency`), via de administração (`Administration`) e duração (`Duration`).
3. **Rendimento Diagnóstico de Exames (`REVEALS` + `HAS_RESULT`):** Investigação de quais procedimentos diagnósticos (`CT`, `MRI`, biópsias, marcadores séricos) mais frequentemente confirmam determinadas patologias, associando os exames aos seus respectivos valores laboratoriais (`ExamResult`).
4. **Diagnóstico Diferencial com Suporte a Negação (`NEG_*` e `uncertain`):** Recuperação de casos semelhantes levando em conta não apenas sintomas presentes, mas também diagnósticos e achados explicitamente descartados (`NEG_DIAGNOSED_WITH`, `NEG_HAS_SYMPTOM`) e hipóteses clínicas em investigação (`uncertain`).
5. **Estratificação Epidemiológica e Comorbidades (`Patient`, `History`, `FamilyHistory`):** Cruzamento de perfis demográficos (idade e sexo) e antecedentes clínicos com desfechos e condutas terapêuticas ao longo de milhares de relatos do MultiCaRe.


## Ferramentas

- **PyTorch & Hugging Face `transformers`:** Base para o *fine-tuning* e inferência em lotes com precisão mista (`fp16` via `torch.autocast`) dos três modelos baseados em `dmis-lab/biobert-base-cased-v1.2` (NER, Negação e Relações).
- **Anthropic SDK (`anthropic`) & `Pydantic`:** A Seção 5 tem o caminho de anotação automatizada por API, com saída JSON validada (`SentenceLabels`), concorrência com `ThreadPoolExecutor` e cache persistente em disco (`llm_cache.jsonl`) indexado pelo hash SHA-1 dos *prompts*. Como a equipe não tinha chave de API, os rótulos foram gerados fora do notebook: a seção grava os *prompts* sem resposta em `llm_pendentes.jsonl`, as respostas do Claude, no mesmo formato JSON, são acrescentadas ao `llm_cache.jsonl`, e o notebook as lê do cache.
- **`scikit-learn` & `sklearn-crfsuite`:** Implementação do *baseline* sequencial CRF do P2 e cálculo das métricas de avaliação (`precision_recall_fscore_support`, `f1_score`).
- **`pandas`, `pyarrow` & `NumPy`:** Manipulação eficiente dos arquivos `.parquet` do MultiCaRe, geração vetorizada de pares candidatos por autojunção (*self-join*) e cálculo vetorizado de intervalos de confiança via *bootstrap*.
- **`NetworkX` & `Matplotlib`:** Construção, extração de subgrafos e geração das figuras comparativas de desempenho e topologia do grafo em `assets/images/`.
- **Google Colab & Google Drive:** Ambiente de execução com GPU para aceleração do treinamento e sincronização automática dos pesos e resultados gerados.


## Resultados

Os arquivos de métricas consolidados são exportados na Seção 9 para `data/processed/` (`results_ner.csv`, `results_negation.csv`, `results_relations.csv`, `results_llm_calibration.csv` e `results_graphs.csv`) e ilustrados nas figuras salvas em `assets/images/`.


### 1. Extração de Entidades (Teste MACCROBAT - P1 × P2 × P3)

| Modelo | Modo | Diagnosis | Symptom | Exam | Treatment | P | R | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1 regras | exact | 0.122 | 0.331 | 0.285 | 0.220 | 0.693 | 0.163 | 0.264 |
| P1 regras | overlap | 0.169 | 0.369 | 0.315 | 0.290 | 0.803 | 0.189 | 0.306 |
| P2 CRF | exact | 0.064 | 0.288 | 0.278 | 0.182 | 0.698 | 0.142 | 0.236 |
| P2 CRF | overlap | 0.100 | 0.321 | 0.311 | 0.222 | 0.798 | 0.163 | 0.271 |
| P3 BioBERT | exact | 0.528 | 0.660 | 0.774 | 0.740 | 0.675 | 0.742 | 0.707 |
| P3 BioBERT | overlap | 0.657 | 0.788 | 0.908 | 0.874 | 0.801 | 0.881 | 0.839 |

![Comparação de F1 na Extração de Entidades](assets/images/entidades_teste_f1.png)


### 2. Classificação de Negação e Incerteza (Teste MACCROBAT - P2 NegEx × P3 BioBERT)


| Modelo | Classe | P | R | F1 | n_ouro |
| :--- | :--- | :---: | :---: | :---: | :---: |
| P2 NegEx | POS | 0.942 | 0.998 | 0.969 | 1655 |
| P2 NegEx | NEG | 0.957 | 0.559 | 0.706 | 161 |
| P2 NegEx | UNCERTAIN | 0.000 | 0.000 | 0.000 | 32 |
| P3 BioBERT | POS | 0.991 | 0.976 | 0.984 | 1655 |
| P3 BioBERT | NEG | 0.819 | 0.957 | 0.883 | 161 |
| P3 BioBERT | UNCERTAIN | 0.552 | 0.500 | 0.525 | 32 |

![Comparação de F1 na Classificação de Negação](assets/images/negacao_teste_f1.png)


### 3. Calibração do LLM (CAUSE, dev + teste do MACCROBAT)

O mesmo *prompt* usado no MultiCaRe foi aplicado às entidades-ouro do dev e do teste do MACCROBAT, e o `CAUSE` do LLM foi comparado com o `CAUSE` humano. A precisão baixa vem em boa parte de causas reais que o MACCROBAT não anotou, como mostram os exemplos de "falso positivo" abaixo.

| Label | Precision | Recall | F1 | TP | Pred | Gold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CAUSE | 0.275 | 0.864 | 0.418 | 19 | 69 | 22 |

| head_text | tail_text | gold_cause | llm_cause | evidence |
| :--- | :--- | :---: | :---: | :--- |
| corticosteroid therapy | type 2 diabetes mellitus | False | True | corticosteroid therapy complicated by adrenal insufficiency, type 2 diabetes mellitus |
| corticosteroid therapy | osteoporosis | False | True | corticosteroid therapy complicated by adrenal insufficiency, type 2 diabetes mellitus and osteoporosis |
| corticosteroid therapy | adrenal insufficiency | False | True | corticosteroid therapy complicated by adrenal insufficiency |
| adenocarcinoma | metastasis | False | True | metastasis from rectal adenocarcinoma |
| cold | fever | False | True | a cold with fever and a strong cough |
| cold | cough | False | True | a cold with fever and a strong cough |
| SCC | lymphangitic carcinomatosis | False | True | lymphangitic carcinomatosis in the lung metastatic from SCC |
| SCC | metastatic | False | True | metastatic from SCC |
| thrombocytopenia | epistaxis | False | True | secondary to acute idiopathic thrombocytopenia |
| thrombocytopenia | bleeding | False | True | secondary to acute idiopathic thrombocytopenia |
| thrombocytopenia | rash | False | True | secondary to acute idiopathic thrombocytopenia |
| varicella infection | heart block | False | True | heart block secondary to varicella infection |
| thrombocytopenia | petechiae | False | True | petechiae and purpuric rash (figure 1) secondary to acute thrombocytopenia |
| thrombocytopenia | rash | False | True | purpuric rash (figure 1) secondary to acute thrombocytopenia |
| varicella infection | thrombocytopenia | False | True | thrombocytopenia presumed to be due to varicella infection |


### 4. Extração de Relações (P2 regras × P3 BioBERT)

Avaliação sobre entidades-ouro: `MODIFY` e `CAUSE` contra o teste do MACCROBAT (humano); `CAUSE`, `TREATS` e `REVEALS` contra o teste dos rótulos do LLM. `F1_min` e `F1_max` formam o IC 95% por *bootstrap* por documento.

| Ouro | Modelo | Label | Precision | Recall | F1 | F1_min | F1_max | TP | Pred | Gold |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| humano | P2 regras | CAUSE | 0.188 | 0.273 | 0.222 | 0.000 | 0.421 | 3 | 16 | 11 |
| LLM | P2 regras | CAUSE | 0.667 | 0.222 | 0.333 | 0.000 | 0.600 | 4 | 6 | 18 |
| LLM | P2 regras | REVEALS | 0.878 | 0.404 | 0.554 | 0.458 | 0.649 | 72 | 82 | 178 |
| LLM | P2 regras | TREATS | 0.857 | 0.293 | 0.436 | 0.250 | 0.618 | 12 | 14 | 41 |
| humano | P3 BioBERT | CAUSE | 0.214 | 0.818 | 0.340 | 0.050 | 0.636 | 9 | 42 | 11 |
| humano | P3 BioBERT | MODIFY | 0.874 | 0.879 | 0.877 | 0.853 | 0.899 | 1047 | 1198 | 1191 |
| LLM | P3 BioBERT | CAUSE | 0.550 | 0.611 | 0.579 | 0.387 | 0.774 | 11 | 20 | 18 |
| LLM | P3 BioBERT | REVEALS | 0.819 | 0.888 | 0.852 | 0.782 | 0.914 | 158 | 193 | 178 |
| LLM | P3 BioBERT | TREATS | 0.587 | 0.902 | 0.712 | 0.584 | 0.814 | 37 | 63 | 41 |

Efeito do limiar por relação escolhido no dev, em comparação com o limiar fixo de 0,5 (métricas no teste):

| Ouro | Label | F1 (0.5) | F1 (dev) | Precision (dev) | Recall (dev) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| humano | CAUSE | 0.256 | 0.340 | 0.214 | 0.818 |
| humano | MODIFY | 0.858 | 0.877 | 0.874 | 0.879 |
| LLM | CAUSE | 0.571 | 0.579 | 0.550 | 0.611 |
| LLM | REVEALS | 0.824 | 0.852 | 0.819 | 0.888 |
| LLM | TREATS | 0.712 | 0.712 | 0.587 | 0.902 |

![Comparação de F1 na Extração de Relações](assets/images/relacoes_f1.png)


### 5. Inferência no MultiCaRe e Comparação dos Grafos

Os três modelos rodaram em cadeia sobre os 3.056 casos do MultiCaRe (cerca de 900 mil pares candidatos de relação, ~20 min em GPU T4). Resultado: cerca de 294 mil entidades (5,9% negadas e 1,5% incertas) e 145 mil relações (`MODIFY` 104 mil, `REVEALS` 26 mil, `TREATS` 11,9 mil, `CAUSE` 2,9 mil).

| | P1 regras | P2 CRF | P3 BioBERT |
| :--- | :---: | :---: | :---: |
| Nós `Diagnosis` | 57 | 80 | 6.757 |
| Nós `Symptom` | 93 | 125 | 11.692 |
| Nós `Exam` | 73 | 331 | 17.408 |
| Nós `Treatment` | 92 | 100 | 10.064 |
| Nós `ExamResult`, `History`, `FamilyHistory` | 0 | 0 | 38.407 |
| Arestas paciente → entidade (presentes) | 21.814 | 18.808 | 138.322 |
| Arestas negadas (`NEG_*`) | 0 | 0 | 16.401 |
| Arestas entidade → entidade (`CAUSE`, `TREATS`, `REVEALS`) | 0 | 0 | 31.827 |
| Arestas `HAS_RESULT` | 0 | 0 | 34.503 |
| Tipos de aresta | 4 | 4 | 14 |

Os três grafos têm os mesmos 3.056 nós `Patient`. A tabela completa fica em `data/processed/results_graphs.csv`.

![Tamanho dos Grafos P1, P2 e P3](assets/images/nos_arestas_grafo.png)

![Visualização do Grafo P3](assets/images/grafo_pmc9387390_01.png)


### Aplicação: apoio ao diagnóstico diferencial

A aplicação usa o grafo para sugerir diagnósticos a partir dos achados de um caso (sintomas, exames, história). Ela fica fora do notebook, em [`src/aplicacao/`](src/aplicacao/README.md), com uma interface em Streamlit e uma avaliação própria. Os detalhes e as instruções para rodar estão no [README da aplicação](src/aplicacao/README.md).

1. **Grafo de casos.** Cada caso é ligado aos seus achados e diagnósticos (entidades negadas ficam de fora). As siglas são expandidas pela definição no próprio texto, e cada diagnóstico vira um descritor **MeSH** de doença, o que junta sinônimos.
2. **Ranking.** Os K casos com mais achados em comum (cosseno com peso IDF) votam nos seus diagnósticos. Opcionalmente, as arestas `CAUSE` e `REVEALS` ligadas aos achados do caso somam evidência com peso λ.
3. **Evidência.** Cada sugestão mostra os casos parecidos que têm o diagnóstico, com os achados em comum, e as relações do grafo que a apoiam.

**Avaliação.** O ouro são os descritores MeSH de doença do artigo no PubMed (tópico principal) ou, quando o artigo não tem MeSH, as palavras-chave dos autores ligadas a um descritor. São 2.026 casos com ouro. Cada caso consulta o grafo sem ele mesmo e sem os outros casos do mesmo artigo, e sem os achados que já nomeiam o diagnóstico. Metade dos artigos escolhe K e λ; a outra metade (1.011 casos) dá o resultado. A métrica é o hit@k (um diagnóstico do ouro entre os k primeiros sugeridos).

| Grafo | Método | hit@1 | hit@5 | hit@10 (IC 95%) | MRR |
|---|---|---|---|---|---|
| P1 | casos parecidos | 0.045 | 0.093 | 0.112 (0.094–0.131) | 0.066 |
| P2 | casos parecidos | 0.045 | 0.066 | 0.094 (0.076–0.112) | 0.058 |
| P3 | popularidade | 0.045 | 0.101 | 0.132 (0.110–0.152) | 0.075 |
| P3 | só relações | 0.048 | 0.153 | 0.234 (0.208–0.264) | 0.105 |
| P3 | casos parecidos | 0.092 | 0.238 | 0.318 (0.288–0.346) | 0.163 |
| P3 | casos parecidos + relações (K=50, λ=0.5) | 0.094 | 0.239 | 0.319 (0.291–0.348) | 0.166 |
| P3 | referência: diagnóstico citado no caso | 0.195 | 0.439 | 0.480 | 0.299 |

Com o mesmo método, o grafo do P3 acerta cerca de 3 vezes mais que os do P1 e do P2, que conhecem só cerca de 50 doenças (o P3 conhece cerca de 1.460). Sozinhas, as relações do P3 já superam bem a popularidade; somadas aos casos parecidos, quase não mudam o resultado. A "referência" não é diagnóstico diferencial: ela só lê o diagnóstico escrito no texto.

![Hit@k da aplicação](assets/images/aplicacao_hit_at_k.png)

![Captura de Tela da Aplicação](assets/images/aplicacao-tela1.png)


## Como Modelos de Linguagem foram Usados

Os modelos de linguagem atuaram em **duas frentes complementares** ao longo do projeto:

1. **Modelos de Linguagem Biomédicos Especializados:**
   - **Reconhecimento de Entidades (NER):** Classificação sequencial de tokens em esquema BIO para identificar 16 categorias clínicas finas, superando a cobertura limitada dos dicionários estáticos (P1) e do CRF treinado com supervisão fraca (P2).
   - **Detecção Contextual de Polaridade:** Classificação de entidades demarcadas no contexto da sentença (`[E] ... [/E]`) em `POS`, `NEG` e `UNCERTAIN`, capturando escopos sintáticos complexos de negação e incerteza diagnóstica que escapam às janelas fixas do `NegEx`.
   - **Extração Multirrótulo de Relações:** Classificação simultânea de pares de entidades (`[H] ... [/H]` e `[T] ... [/T]`) nas relações `MODIFY`, `CAUSE`, `TREATS` e `REVEALS` com função de perda mascarada.

2. **Large Language Model Generativo:**
   - **Supervisão Fraca Estruturada:** Como o corpus anotado manualmente (MACCROBAT) não contempla as relações `TREATS` e `REVEALS`, o LLM foi utilizado para anotar pares candidatos em sentenças do MultiCaRe via saída estruturada (JSON/Pydantic), gerando também o trecho mínimo de evidência textual (`evidence`).
   - **Enriquecimento Direcionado e Validação:** Além de sentenças aleatórias, o LLM rotulou sentenças filtradas por gatilhos causais (`CAUSE_TRIGGER`) para balancear exemplos de `CAUSE` no treino, tendo sua qualidade validada tanto contra o padrão-ouro humano do MACCROBAT quanto por revisão manual da equipe (`revisao_llm.csv`).


## Referências Bibliográficas

- **BioBERT:** Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2020). *BioBERT: a pre-trained biomedical language representation model for biomedical text mining*. Bioinformatics, 36(4), 1234–1240. https://doi.org/10.1093/bioinformatics/btz682
- **MACCROBAT:** Caufield, J. H., Zhou, Y., Bai, Y., Liem, D. A., Garlid, A. O., Chang, K. W., ... & Ping, P. (2019). *A comprehensive typing system for information extraction from clinical narratives*. MedRxiv / Figshare Dataset: https://figshare.com/articles/dataset/MACCROBAT2020/9764942
- **MultiCaRe:** Nievas Offidani, M., & Delrieux, C. (2024). *Dataset of clinical cases, images, image labels and captions from open access case reports from PubMed Central (1990–2023)*. Data in Brief, 52, 110008. Versão atualizada: Nievas Offidani, M., Roffet, F., González Galtier, M. C., Massiris, M., & Delrieux, C. (2025). *An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications*. Data, 10(8), 123. https://doi.org/10.3390/data10080123. Dados: https://doi.org/10.5281/zenodo.10079369