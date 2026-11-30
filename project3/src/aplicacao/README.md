# Aplicação: apoio ao diagnóstico diferencial

A aplicação usa o grafo do P3 para sugerir diagnósticos a partir dos achados de um caso clínico (sintomas, exames, história) e é avaliada contra os termos MeSH dos artigos do MultiCaRe. Ela fica fora do notebook: lê os arquivos que o pipeline gravou em `data/interim/` e, no modo de texto novo, os modelos de `models/`.

## Como funciona

1. **Grafo de casos.** Cada caso do MultiCaRe (3.056) é um paciente ligado aos achados e aos diagnósticos extraídos (entidades negadas ficam de fora). As siglas são expandidas pela definição no próprio texto ("acute myeloid leukemia (AML)"), e cada diagnóstico vira um descritor MeSH de doença, o que junta sinônimos ("bladder cancer" → *Urinary Bladder Neoplasms*).
2. **Ranking.** Para um caso, os diagnósticos são pontuados por duas fontes:
   - **casos parecidos**: os K casos com mais achados em comum (cosseno com peso IDF) somam a similaridade nos seus diagnósticos;
   - **relações** (só no P3): arestas Diagnóstico `CAUSE` Sintoma e Exame `REVEALS` Diagnóstico ligadas aos achados do caso, com peso λ.
3. **Evidências.** Cada sugestão mostra os casos parecidos que têm o diagnóstico (com os achados em comum) e as relações do grafo que a apoiam.

## Avaliação

- **Ouro:** descritores MeSH de doença (árvore C sem sinais e sintomas, e F03) marcados como tópico principal do artigo no PubMed. Só 490 dos 3.055 artigos têm MeSH, porque muitas revistas de relato de caso não são indexadas no MEDLINE. Nos outros, entram as palavras-chave dos autores ligadas a um descritor de doença. No total, são 2.026 casos com ouro, e os dois tipos aparecem separados nos resultados.
- **Sem vazamento:** cada caso consulta o grafo sem ele mesmo e sem os outros casos do mesmo artigo. A consulta também não leva os achados que já nomeiam o diagnóstico do ouro (ex.: "thrombocytopenia" extraída como sintoma).
- **Divisão:** metade dos artigos (dev) escolhe K e λ; a outra metade (teste) dá o resultado, com IC 95% por bootstrap.
- **Métricas:** hit@k (um descritor do ouro entre os k primeiros), hit@k pela árvore (vale também o pai ou filho direto no MeSH) e MRR.
- **Comparação:** os grafos do P1 (regras), do P2 (CRF) e do P3, a popularidade como baseline e, como referência, o diagnóstico citado no próprio texto (extração, não diagnóstico diferencial).

Resultado no teste (1.011 casos):

| Grafo | Método | hit@1 | hit@5 | hit@10 (IC 95%) | MRR |
|---|---|---|---|---|---|
| P1 | casos parecidos | 0.045 | 0.093 | 0.112 (0.094–0.131) | 0.066 |
| P2 | casos parecidos | 0.045 | 0.066 | 0.094 (0.076–0.112) | 0.058 |
| P3 | popularidade | 0.045 | 0.101 | 0.132 (0.110–0.152) | 0.075 |
| P3 | só relações | 0.048 | 0.153 | 0.234 (0.208–0.264) | 0.105 |
| P3 | casos parecidos | 0.092 | 0.238 | 0.318 (0.288–0.346) | 0.163 |
| P3 | casos parecidos + relações (K=50, λ=0.5) | 0.094 | 0.239 | 0.319 (0.291–0.348) | 0.166 |
| P3 | referência: diagnóstico citado no caso | 0.195 | 0.439 | 0.480 | 0.299 |

O P1 e o P2 conhecem cerca de 50 doenças; o P3, cerca de 1.460. As relações do P3 (4.496 arestas `CAUSE`/`REVEALS` ligando achados a diagnósticos MeSH) sozinhas já superam bem a popularidade, mas somadas aos casos parecidos quase não mudam o resultado geral; no ouro de MeSH principal (213 casos), o hit@10 vai de 0.183 para 0.207, dentro do IC. A tabela completa fica em `data/processed/results_aplicacao.csv`, e a figura em `assets/images/aplicacao_hit_at_k.png`.

## Como rodar

Na raiz do repositório, com os pacotes de `project3/src/requirements.txt`:

```bash
python project3/src/aplicacao/mesh.py        # uma vez: MeSH 2026 (NLM) e MeSH/palavras-chave dos artigos (PubMed)
python project3/src/aplicacao/avaliacao.py   # avaliação (cerca de 1 min): tabela e figura
python project3/src/aplicacao/testes.py      # testes (segundos)
streamlit run project3/src/aplicacao/app.py --server.address localhost
```

O `mesh.py` só precisa rodar de novo com `--refazer`: os arquivos que ele grava (`data/interim/mesh_doencas.csv.gz` e `mesh_casos.csv.gz`) vão para o git. O arquivo da NLM (`data/raw/mesh/desc2026.gz`, 16 MB) não vai, e é baixado de novo se faltar.

A aplicação é uma página web: o último comando abre `http://localhost:8501` no navegador. No Windows, basta dar dois cliques em `abrir_app.bat` (nesta pasta), que sobe o servidor e abre o navegador; para fechar, feche a janela preta.

O app tem três abas:

- **Caso do MultiCaRe:** o texto com as entidades coloridas ao lado do grafo do caso (serve também para validar a extração), os diagnósticos sugeridos com as evidências e o ouro MeSH.
- **Texto novo:** cola-se um relato em inglês, e os modelos do P3 extraem entidades, negação e relações no CPU (de 5 a 40 s, conforme o tamanho do texto; a primeira análise também carrega os modelos). A extração é a mesma da seção 7: em 5 casos sorteados do MultiCaRe, deu exatamente as mesmas entidades, negações e relações do `entities_pred` e do `relations_pred`. Para isso, copie a pasta `mc896_modelos` do Drive para `project3/models/`, com as subpastas `ner`, `negacao` e `relacoes`.
- **Avaliação:** a tabela e a figura acima.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `comum.py` | caminhos, leitura e normalização (as mesmas do notebook), expansão de siglas |
| `mesh.py` | vocabulário MeSH de doenças, MeSH dos artigos, ligação texto → descritor |
| `grafo.py` | grafo de casos, ranking e evidências |
| `avaliacao.py` | hit@k dos grafos P1, P2 e P3 |
| `extracao.py` | inferência dos modelos do P3 num texto novo (a mesma da seção 7 do notebook) |
| `app.py` | interface em Streamlit |
| `testes.py` | testes |
| `abrir_app.bat` | atalho do Windows: sobe o app e abre o navegador |
