"""Apoio ao diagnóstico diferencial com o grafo do P3.

    streamlit run project3/src/aplicacao/app.py
"""
import html
import random

import pandas as pd
import streamlit as st

from avaliacao import RESULTS, article, construir_grafos
from comum import FIGS
from grafo import FINDING_TYPES, query_from_entities
from mesh import gold_labels

st.set_page_config(page_title="P3 · Diagnóstico diferencial", page_icon="🩺", layout="wide")

TYPE_COLORS = {"Diagnosis": "#e4572e", "Symptom": "#f3a712", "Exam": "#29b6f6", "Treatment": "#66bb6a",
               "ExamResult": "#ce93d8", "History": "#8d6e63", "FamilyHistory": "#bcaaa4"}
TYPE_PT = {"Diagnosis": "diagnóstico", "Symptom": "sintoma", "Exam": "exame", "Treatment": "tratamento",
           "ExamResult": "resultado de exame", "History": "história", "FamilyHistory": "história familiar"}
PATIENT_EDGE = {"Diagnosis": "DIAGNOSED_WITH", "Symptom": "HAS_SYMPTOM", "Exam": "UNDERWENT_EXAM",
                "Treatment": "TREATED_BY", "History": "HAS_HISTORY", "FamilyHistory": "FAMILY_HISTORY"}
EXAMPLE = ("A 58-year-old man presented with fever, productive cough and shortness of breath for five days. "
           "He had a history of type 2 diabetes mellitus and hypertension. He denied chest pain. "
           "Chest X-ray revealed a right lower lobe consolidation. Laboratory tests showed leukocytosis and elevated C-reactive protein. "
           "He was treated with intravenous ceftriaxone and azithromycin, and his symptoms resolved.")


# ---------------------------------------------------------------- dados (carregados uma vez)

@st.cache_resource(show_spinner="Montando os grafos do P1, P2 e P3...")
def load():
    graphs, texts, mapper = construir_grafos()
    return graphs, texts, mapper, gold_labels()


@st.cache_data
def best_params():
    # K e λ escolhidos no dev pela avaliação (avaliacao.py); padrão se ela ainda não rodou
    out = {"P1": (100, 0.0), "P2": (100, 0.0), "P3": (50, 0.5)}
    if RESULTS.exists():
        r = pd.read_csv(RESULTS)
        r = r[(r.ouro == "todos") & r["método"].str.startswith("Casos parecidos")]
        for g, part in r.groupby("grafo"):
            row = part[part["método"] == "Casos parecidos + relações"]
            row = row if len(row) else part
            p = eval(row.iloc[0]["parâmetros"])
            out[g] = (int(p.get("K", 50)), float(p.get("λ", 0.0)))
    return out


graphs, texts, mapper, gold = load()


# ---------------------------------------------------------------- visualização

def highlight(text, ents):
    """Texto com as entidades coloridas pelo tipo; negadas riscadas, incertas sublinhadas."""
    ents = ents[ents.coarse.isin(TYPE_COLORS)].sort_values(["start", "end"])
    out, pos = [], 0
    for e in ents.itertuples():
        s, t = int(e.start), int(e.end)
        if s < pos:
            continue
        out.append(html.escape(text[pos:s]))
        style = f"background:{TYPE_COLORS[e.coarse]}33;border-bottom:2px solid {TYPE_COLORS[e.coarse]};padding:0 2px;border-radius:3px"
        if e.polarity == "NEG":
            style += ";text-decoration:line-through"
        elif e.polarity == "UNCERTAIN":
            style += ";border-bottom-style:dashed"
        tip = f"{TYPE_PT[e.coarse]}" + {"NEG": " (negado)", "UNCERTAIN": " (incerto)"}.get(e.polarity, "")
        if isinstance(e.ui, str):
            tip += f" · MeSH: {mapper.name.get(e.ui, e.ui)}"
        out.append(f'<span style="{style}" title="{html.escape(tip)}">{html.escape(text[s:t])}</span>')
        pos = t
    out.append(html.escape(text[pos:]))
    legend = " ".join(f'<span style="background:{c}33;border-bottom:2px solid {c};padding:0 4px;border-radius:3px">{TYPE_PT[t]}</span>'
                      for t, c in TYPE_COLORS.items())
    body = "".join(out).replace("\n", "<br>")
    return (f'<div style="font-size:0.8rem;margin-bottom:6px">{legend} · <s>negado</s> · '
            f'<span style="border-bottom:2px dashed #888">incerto</span></div>'
            f'<div style="line-height:1.9;max-height:520px;overflow-y:auto;padding-right:8px">{body}</div>')


def case_dot(ents, rels, max_findings=30):
    """Grafo do caso em DOT: paciente -> entidades (negadas tracejadas) e relações entre entidades."""
    # texto -> string DOT entre aspas (sem aspas, barras ou quebras de linha soltas)
    q = lambda s: '"' + " ".join(str(s).replace("\\", "/").replace('"', "'").split()) + '"'
    ents = ents[ents.coarse.isin(PATIENT_EDGE)]
    linked = set(rels.h_key) | set(rels.t_key)
    nodes = ents.drop_duplicates("key")
    keep = nodes[(nodes.coarse == "Diagnosis") | nodes.key.isin(linked)]
    rest = nodes[~nodes.key.isin(keep.key)].head(max(0, max_findings - len(keep)))
    nodes = pd.concat([keep, rest])
    pol = ents.groupby("key").polarity.agg(lambda s: "POS" if (s != "NEG").any() else "NEG")
    lines = ["digraph G {", "rankdir=LR; bgcolor=transparent;",
             'node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10, color="#666666"];',
             'edge [fontname=Helvetica, fontsize=8, color="#888888", fontcolor="#555555"];',
             'P [label="Paciente", shape=ellipse, fillcolor="#9aa5b1"];']
    for n in nodes.itertuples():
        label = q(str(n.expanded)[:40])
        if isinstance(n.ui, str):   # segunda linha com o descritor MeSH ("\n" escrito é a quebra de linha do DOT)
            label = label[:-1] + "\\n[" + q(mapper.name.get(n.ui, n.ui))[1:-1] + ']"'
        lines.append(f"{q(n.key)} [label={label}, fillcolor={q(TYPE_COLORS[n.coarse] + '66')}];")
        neg = pol.get(n.key) == "NEG"
        rel = ("NEG_" if neg else "") + PATIENT_EDGE[n.coarse]
        style = ', style=dashed, color="#c0392b", fontcolor="#c0392b"' if neg else ""
        lines.append(f"P -> {q(n.key)} [label={q(rel)}{style}];")
    shown = set(nodes.key)
    for r in rels.drop_duplicates(["h_key", "t_key", "label"]).itertuples():
        if r.h_key in shown and r.t_key in shown and r.h_key != r.t_key:
            lines.append(f'{q(r.h_key)} -> {q(r.t_key)} [label={q(r.label)}, color="#1baf7a", fontcolor="#1baf7a", penwidth=1.6];')
    lines.append("}")
    return "\n".join(lines)


def gold_mark(ui, gold_uis):
    if not gold_uis:
        return ""
    if ui in gold_uis:
        return "✅ igual"
    if any(mapper.related(ui, g) for g in gold_uis):
        return "≈ pai/filho"
    return ""


def show_ranking(g, keys, exclude, k, lam, gold_uis, n=10):
    sugg = g.explain(keys, exclude=exclude, k=k, lam=lam, n=n)
    if not sugg:
        st.warning("Nenhum achado do caso está no grafo: não há o que sugerir.")
        return
    table = pd.DataFrame([{"#": i + 1, "diagnóstico (MeSH)": s["diagnóstico"], "pontuação": s["pontuação"],
                           "ouro": gold_mark(s["ui"], gold_uis), "casos no grafo": s["casos com o diagnóstico"]}
                          for i, s in enumerate(sugg)])
    top = max(table["pontuação"].max(), 1e-9)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"pontuação": st.column_config.ProgressColumn(min_value=0, max_value=top, format="%.2f")})
    st.caption("Evidências de cada sugestão:")
    for i, s in enumerate(sugg):
        with st.expander(f"{i + 1}. {s['diagnóstico']}  {gold_mark(s['ui'], gold_uis)}"):
            if s["casos parecidos"]:
                st.markdown("**Casos parecidos com esse diagnóstico** (similaridade · achados em comum):")
                for doc, sim, shared in s["casos parecidos"]:
                    st.markdown(f"- `{doc}` · {sim:.2f} · {', '.join(shared[:8]) or '—'}")
            if s["relações"]:
                st.markdown("**Relações no grafo** (achado do caso · nº de casos com a relação):")
                for f, n_cases in s["relações"]:
                    st.markdown(f"- {f} · {n_cases}")
            if not s["casos parecidos"] and not s["relações"]:
                st.markdown("Só pela frequência no grafo.")


def show_case(text, ents, rels, keys, g, exclude, k, lam, gold_uis):
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Texto")
        st.markdown(highlight(text, ents), unsafe_allow_html=True)
    with right:
        st.subheader("Grafo do caso")
        st.graphviz_chart(case_dot(ents, rels), width="stretch")
    st.subheader("Diagnósticos sugeridos pelo grafo")
    used = sorted(g.label.get(x, x.split(":", 1)[1]) for x in keys if x in g.col)
    st.caption(f"Consulta: {len(used)} achados do caso que existem no grafo — " + ", ".join(used[:40]) + (" ..." if len(used) > 40 else ""))
    show_ranking(g, keys, exclude, k, lam, gold_uis)


# ---------------------------------------------------------------- página

st.title("🩺 Diagnóstico diferencial com o grafo clínico")
st.caption("Os achados de um caso (sintomas, exames, história) consultam o grafo de 3.056 relatos de caso do MultiCaRe: "
           "casos parecidos e relações CAUSE/REVEALS sugerem diagnósticos, que viram descritores MeSH.")

params = best_params()
with st.sidebar:
    st.header("Configuração")
    gname = st.radio("Grafo", list(graphs), index=list(graphs).index("P3"),
                     help="P1: regras; P2: CRF; P3: BioBERT + relações. Os três sobre os mesmos casos.")
    g = graphs[gname]
    k0, lam0 = params.get(gname, (50, 0.5))
    k = st.select_slider("Casos parecidos (K)", options=[10, 25, 50, 100, 200], value=k0)
    lam = st.select_slider("Peso das relações (λ)", options=[0.0, 0.25, 0.5, 1.0, 2.0], value=lam0,
                           disabled=not g.n_rel, help="Só o P3 tem relações entre entidades.")
    st.caption(f"Padrão: os valores escolhidos no dev (K={k0}, λ={lam0}).")
    st.divider()
    st.markdown(f"**{g.name}**: {len(g.cases)} casos · {len(g.features)} achados · {len(g.uis)} diagnósticos MeSH · {g.n_rel} relações")

tab_case, tab_new, tab_eval = st.tabs(["Caso do MultiCaRe", "Texto novo", "Avaliação"])

with tab_case:
    only_gold = st.checkbox("Só casos com ouro MeSH", value=True)
    fmt = lambda d: f"{d} · {', '.join(mapper.name.get(u, u) for u in sorted(gold[d][1]))}" if d in gold else d
    options = [fmt(d) for d in (sorted(d for d in texts if d in gold) if only_gold else sorted(texts))]
    if "case" not in st.session_state or st.session_state.case not in options:
        st.session_state.case = options[0]
    c1, c2 = st.columns([4, 1])
    with c2:
        st.write("")
        if st.button("🎲 Sortear caso", width="stretch"):
            st.session_state.case = random.choice(options)
    with c1:
        doc = st.selectbox("Caso", options, key="case").split(" · ")[0]
    hide = st.checkbox("Tirar do grafo o próprio caso e os outros casos do mesmo artigo (como na avaliação)", value=True)
    exclude = {d for d in texts if article(d) == article(doc)} if hide else set()
    src, gold_uis = gold.get(doc, (None, set()))
    if gold_uis:
        st.info(f"**Ouro** ({'MeSH principal do artigo' if src == 'mesh' else 'palavras-chave do artigo'}): "
                + " · ".join(mapper.name.get(u, u) for u in sorted(gold_uis)))
    ents = g.ents[g.ents.doc_id == doc]
    rels = g.rels[g.rels.doc_id == doc] if len(g.rels) else g.rels
    show_case(texts[doc], ents, rels, g.case_keys(doc), g, exclude, k, lam, gold_uis)

with tab_new:
    import extracao
    if not extracao.models_available():
        st.warning(f"Os modelos do P3 não estão em `{extracao.MODEL_DIR}`. Copie a pasta `mc896_modelos` do Drive "
                   "para `project3/models/` (com as subpastas `ner`, `negacao` e `relacoes`) e recarregue a página.")
    else:
        text = st.text_area("Texto do caso (em inglês, como os relatos do MultiCaRe)", EXAMPLE, height=180)
        if st.button("Analisar", type="primary") and text.strip():
            with st.spinner("Extraindo entidades, negação e relações (CPU)..."):
                ents_new, rels_new = extracao.extract(text)
            p3 = graphs["P3"]
            ents_q, rels_q, keys = query_from_entities(ents_new, rels_new, text, mapper)
            st.success(f"{len(ents_new)} entidades e {len(rels_new)} relações extraídas.")
            show_case(text, ents_q, rels_q, keys, p3, set(), *params.get("P3", (50, 0.5)), set())

with tab_eval:
    if not RESULTS.exists():
        st.info("Rode `python project3/src/aplicacao/avaliacao.py` para gerar a avaliação.")
    else:
        r = pd.read_csv(RESULTS)
        st.markdown("Casos do MultiCaRe com ouro: descritores MeSH de doença marcados como tópico principal do artigo, "
                    "ou, nos artigos sem MeSH, as palavras-chave dos autores ligadas a um descritor de doença. "
                    "Cada caso consulta o grafo **sem ele mesmo e sem os outros casos do mesmo artigo**, e sem os achados "
                    "que já nomeiam o diagnóstico. K e λ foram escolhidos em metade dos casos (dev); a tabela é a outra metade (teste).")
        subset = st.radio("Ouro", ["todos", "MeSH principal", "palavras-chave"], horizontal=True)
        cols = ["grafo", "método", "n", "hit@1", "hit@3", "hit@5", "hit@10", "hit@10 min", "hit@10 max", "hit@10 árvore", "mrr", "parâmetros"]
        st.dataframe(r[r.ouro == subset][cols].round(3), hide_index=True, width="stretch")
        st.caption("hit@k: fração dos casos com um descritor do ouro entre os k primeiros. min/max: IC 95% por bootstrap. "
                   "árvore: vale também o pai/filho direto na árvore MeSH. A referência mostra quantas vezes o próprio "
                   "texto cita o diagnóstico (extração, não diagnóstico diferencial).")
        fig = FIGS / "aplicacao_hit_at_k.png"
        if fig.exists():
            st.image(str(fig))
