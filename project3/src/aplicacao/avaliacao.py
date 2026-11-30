"""Avaliação da aplicação: os diagnósticos sugeridos pelo grafo acertam o MeSH do artigo?

Para cada caso do MultiCaRe com ouro (mesh.py), os achados do caso (sintomas, exames, história) consultam o grafo
sem o próprio caso, e a lista de diagnósticos é comparada com os descritores de doença do artigo.
Os casos com ouro são divididos ao meio: no dev escolhem-se K (vizinhos) e λ (peso das relações); o teste dá o resultado.

    python project3/src/aplicacao/avaliacao.py
"""
import sys
import numpy as np
import pandas as pd

from comum import (DOCS, ENTITIES_BASELINE, ENTITIES_PRED, FIGS, PROCESSED, RELATIONS_PRED, read)
from grafo import GrafoDiagnostico
from mesh import MeshMapper, gold_labels

KS = (1, 3, 5, 10)
GRID_K = (10, 25, 50, 100, 200)
GRID_LAM = (0.25, 0.5, 1.0, 2.0)
SEED = 42
RESULTS = PROCESSED / "results_aplicacao.csv"
COLORS = {"P1": "#2a78d6", "P2": "#eb6834", "P3": "#1baf7a"}


def construir_grafos(mapper=None, quais=("P1", "P2", "P3")):
    """Grafos do P1, P2 e P3 sobre os mesmos casos do MultiCaRe."""
    mapper = mapper or MeshMapper()
    docs = read(DOCS)
    mc = docs[docs.source == "multicare"]
    texts = dict(zip(mc.doc_id, mc.text))
    graphs = {}
    if {"P1", "P2"} & set(quais):
        base = read(ENTITIES_BASELINE)
        for name, src in (("P1", "p1"), ("P2", "p2")):
            if name in quais:
                graphs[name] = GrafoDiagnostico(name, base[base.source == src], None, texts, mapper)
    if "P3" in quais:
        rels = read(RELATIONS_PRED) if RELATIONS_PRED.exists() else None
        if rels is None:
            print("sem relations_pred: o P3 fica só com os casos parecidos")
        graphs["P3"] = GrafoDiagnostico("P3", read(ENTITIES_PRED), rels, texts, mapper)
    return graphs, texts, mapper


def metrics(ranked, gold, mapper):
    out = {}
    for k in KS:
        out[f"hit@{k}"] = float(any(u in gold for u in ranked[:k]))
        out[f"hit@{k} árvore"] = float(any(mapper.related(u, g) for u in ranked[:k] for g in gold))
    out["mrr"] = next((1 / (i + 1) for i, u in enumerate(ranked) if u in gold), 0.0)
    return out


def ranking(total, uis, n=100):
    order = np.argsort(-total)[:n]
    return [uis[i] for i in order if total[i] > 0]


def bootstrap(values, n=1000):
    v = np.asarray(values)
    means = v[np.random.default_rng(SEED).integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def article(doc_id):
    return doc_id.split("_")[0]


def query_keys(g, doc_id, gold_uis):
    # achados do caso, menos os que já nomeiam o diagnóstico do ouro (ex.: "thrombocytopenia" como sintoma):
    # sem isso o acerto viria de ler o diagnóstico, não de inferi-lo
    keep = set()
    for k in g.case_keys(doc_id):
        ui = g.mapper.map(k.split(":", 1)[1])
        if not (ui and any(g.mapper.related(ui, x) for x in gold_uis)):
            keep.add(k)
    return keep


def evaluate_graph(g, gold, dev, test):
    """Linhas de resultado (método x divisão) para um grafo; escolhe K e λ no dev.
    Cada caso consulta o grafo sem ele mesmo e sem os outros casos do mesmo artigo."""
    siblings = {}
    for d in g.cases:
        siblings.setdefault(article(d), set()).add(d)
    keys = {d: query_keys(g, d, gold[d][1]) for d in dev + test}
    comps = {d: g.components(keys[d], exclude=siblings[article(d)]) for d in dev + test}
    norm = lambda a: a / a.max() if a.max() > 0 else a

    def run(docs, score):
        return pd.DataFrame([{**metrics(ranking(score(d), g.uis), gold[d][1], g.mapper), "doc_id": d,
                              "ouro": gold[d][0], "achados": len(keys[d])} for d in docs])

    def knn(k, lam):
        return lambda d: g.combine(*comps[d], k=k, lam=lam)[0]

    methods = {"Popularidade": (lambda d: norm(comps[d][2]), {})}
    best = max(GRID_K, key=lambda k: tuple(run(dev, knn(k, 0))[["hit@10", "mrr"]].mean()))
    methods["Casos parecidos"] = (knn(best, 0), {"K": best})
    if g.n_rel:
        methods["Só relações"] = (lambda d: norm(comps[d][1]) + 1e-3 * norm(comps[d][2]), {})
        kb, lb = max(((k, l) for k in GRID_K for l in GRID_LAM),
                     key=lambda kl: tuple(run(dev, knn(*kl))[["hit@10", "mrr"]].mean()))
        methods["Casos parecidos + relações"] = (knn(kb, lb), {"K": kb, "λ": lb})
    # referência: o próprio caso cita o diagnóstico (extração, não é diagnóstico diferencial)
    own = lambda d: np.array([u in g.diagnoses.get(d, set()) for u in g.uis], float) + 1e-3 * norm(comps[d][2])
    methods["Referência: diagnóstico citado no caso"] = (own, {})

    rows, per_case = [], {}
    for name, (score, params) in methods.items():
        res = run(test, score)
        per_case[name] = res
        for subset, part in (("todos", res), ("MeSH principal", res[res.ouro == "mesh"]),
                             ("palavras-chave", res[res.ouro == "keyword"])):
            lo, hi = bootstrap(part["hit@10"]) if len(part) else (np.nan, np.nan)
            rows.append({"grafo": g.name, "método": name, "ouro": subset, "n": len(part),
                         **{c: part[c].mean() for c in part.columns if c.startswith(("hit", "mrr"))},
                         "hit@10 min": lo, "hit@10 max": hi, "parâmetros": params})
    return rows, per_case


def figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = results[(results.ouro == "todos") & ~results["método"].str.startswith("Referência")]
    labels = [f"{a}\n{b}" for a, b in zip(r.grafo, r["método"])]
    fig, ax = plt.subplots(figsize=(max(8, 1.3 * len(r)), 4.5))
    x = np.arange(len(r))
    for k, (col, alpha) in enumerate((("hit@1", 0.45), ("hit@5", 0.7), ("hit@10", 1.0))):
        b = ax.bar(x + (k - 1) * 0.27, r[col], 0.27, color=[COLORS[g] for g in r.grafo], alpha=alpha,
                   edgecolor="white", label=col)
        ax.bar_label(b, labels=[f"{v:.2f}" for v in r[col]], fontsize=7, padding=2)
    ax.errorbar(x + 0.27, r["hit@10"], yerr=[r["hit@10"] - r["hit@10 min"], r["hit@10 max"] - r["hit@10"]],
                fmt="none", ecolor="#555555", capsize=3, lw=1)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("fração dos casos de teste")
    ax.set_title("Diagnóstico diferencial: acerto do MeSH entre os k primeiros (barras: hit@1, @5, @10; traço: IC 95% do @10)",
                 fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "aplicacao_hit_at_k.png", dpi=150, bbox_inches="tight")


def main():
    graphs, texts, mapper = construir_grafos()
    gold = {d: v for d, v in gold_labels().items() if d in texts}
    # divisão por artigo: casos do mesmo artigo ficam juntos no dev ou no teste
    arts = np.random.default_rng(SEED).permutation(sorted({article(d) for d in gold}))
    dev_arts = set(arts[: len(arts) // 2])
    dev = sorted(d for d in gold if article(d) in dev_arts)
    test = sorted(d for d in gold if article(d) not in dev_arts)
    print(f"{len(gold)} casos com ouro: dev {len(dev)}, teste {len(test)}")
    rows = []
    for g in graphs.values():
        print(f"{g.name}: {len(g.features)} achados, {len(g.uis)} diagnósticos MeSH, {g.n_rel} relações")
        r, _ = evaluate_graph(g, gold, dev, test)
        rows += r
    results = pd.DataFrame(rows)
    results.to_csv(RESULTS, index=False)
    figure(results)
    show = results[results.ouro == "todos"].drop(columns="ouro")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(show[["grafo", "método", "n", "hit@1", "hit@5", "hit@10", "hit@10 min", "hit@10 max",
                    "hit@10 árvore", "mrr", "parâmetros"]].round(3).to_string(index=False))
    print("gravado:", RESULTS.name, "e", "aplicacao_hit_at_k.png")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # o console do Windows (cp1252) não imprime "λ"
    main()
