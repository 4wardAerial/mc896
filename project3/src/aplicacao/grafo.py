"""Grafo de casos clínicos e ranking de diagnósticos diferenciais.

Cada caso do MultiCaRe é um paciente ligado a achados (sintomas, exames, história) e a diagnósticos.
Para um caso novo, os diagnósticos são ordenados por duas fontes do grafo:
  - casos parecidos: pacientes com achados em comum (cosseno com peso IDF); os diagnósticos deles somam a similaridade;
  - relações (só no P3): Diagnóstico -CAUSE-> Sintoma e Exame -REVEALS-> Diagnóstico ligados aos achados do caso.
Os diagnósticos viram descritores MeSH de doença, para juntar sinônimos e poder avaliar.
"""
import math
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse

from comum import FINE_TO_COARSE, abbreviations, norm_label

FINDING_TYPES = ("Symptom", "Exam", "History")   # o que se sabe na apresentação do caso


def prepare(ents, texts, mapper):
    """Tipo do grafo, chave do nó e descritor MeSH de cada entidade (siglas expandidas pelo próprio texto)."""
    ents = ents.copy()
    ents["coarse"] = ents.fine_type.map(FINE_TO_COARSE).fillna(ents.coarse_type)
    abbr = {d: abbreviations(t) for d, t in texts.items()}
    ents["expanded"] = [abbr.get(d, {}).get(str(t).strip(), str(t)) for d, t in zip(ents.doc_id, ents.text)]
    ents["key"] = ents.coarse + ":" + ents.expanded.map(norm_label)
    is_diag = ents.coarse == "Diagnosis"
    ents["ui"] = None
    ents.loc[is_diag, "ui"] = ents.loc[is_diag, "expanded"].map(mapper.map)
    return ents


def join_rels(rels, ents):
    """Relações com o tipo, a chave e o descritor da cabeça (h_) e da cauda (t_); fora as que tocam entidade negada."""
    cols = ["doc_id", "head_id", "tail_id", "label"]
    fields = ["coarse", "key", "ui", "polarity", "expanded"]
    if rels is None or not len(rels):
        return pd.DataFrame(columns=cols + [p + f for p in ("h_", "t_") for f in fields])
    info = ents.set_index("ent_id")[fields]
    info = info[~info.index.duplicated()]
    r = rels[cols].join(info.add_prefix("h_"), on="head_id").join(info.add_prefix("t_"), on="tail_id")
    r = r.dropna(subset=["h_key", "t_key"])
    return r[(r.h_polarity != "NEG") & (r.t_polarity != "NEG")]


def query_from_entities(ents, rels, text, mapper):
    """Entidades e relações de um texto novo no formato do grafo, e as chaves dos achados para a consulta."""
    ents = prepare(ents.assign(doc_id="novo"), {"novo": text}, mapper)
    keys = set(ents[(ents.polarity != "NEG") & ents.coarse.isin(FINDING_TYPES)].key)
    return ents, join_rels(rels, ents), keys


class GrafoDiagnostico:
    def __init__(self, name, ents, rels, texts, mapper):
        self.name, self.mapper = name, mapper
        ents = prepare(ents[ents.doc_id.isin(texts.keys())], texts, mapper)
        self.ents = ents
        ok = ents.polarity != "NEG"
        self.cases = sorted(texts)
        self.row = {d: i for i, d in enumerate(self.cases)}

        # achados e diagnósticos de cada caso
        f = ents[ok & ents.coarse.isin(FINDING_TYPES)]
        self.findings = f.groupby("doc_id").key.apply(set).to_dict()
        d = ents[ok & ents.ui.notna()]
        self.diagnoses = d.groupby("doc_id").ui.apply(set).to_dict()
        self.label = (f.assign(t=f.expanded.str.lower()).groupby("key").t
                      .agg(lambda s: s.value_counts().index[0]).to_dict())

        # matriz caso x achado com peso IDF, linhas com norma 1
        self.features = sorted(set(f.key))
        self.col = {k: j for j, k in enumerate(self.features)}
        df = np.zeros(len(self.features))
        rows, cols = [], []
        for doc, keys in self.findings.items():
            for k in keys:
                rows.append(self.row[doc])
                cols.append(self.col[k])
        np.add.at(df, cols, 1)
        n = len(self.cases)
        self.idf = np.log((n + 1) / (df + 1)) + 1
        X = sparse.csr_matrix((self.idf[cols], (rows, cols)), shape=(n, len(self.features)))
        norms = np.sqrt(X.multiply(X).sum(1)).A1
        self.X = sparse.diags(1 / np.maximum(norms, 1e-9)) @ X

        # matriz caso x diagnóstico
        self.uis = sorted({u for s in self.diagnoses.values() for u in s})
        self.ucol = {u: j for j, u in enumerate(self.uis)}
        r = [self.row[doc] for doc, s in self.diagnoses.items() for _ in s]
        c = [self.ucol[u] for s in self.diagnoses.values() for u in s]
        self.D = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, len(self.uis)))
        self.pop = np.asarray(self.D.sum(0)).ravel()

        # relações: achado -> [(diagnóstico, casos)]
        self.rel_by_finding = defaultdict(lambda: defaultdict(set))
        self.n_rel = 0
        r = join_rels(rels[rels.label.isin(["CAUSE", "REVEALS", "TREATS"])] if rels is not None else None, ents)
        self.rels = r   # para mostrar o grafo de cada caso
        cause = r[(r.label == "CAUSE") & r.h_ui.notna() & r.t_coarse.isin(FINDING_TYPES)]
        reveals = r[(r.label == "REVEALS") & r.t_ui.notna() & (r.h_coarse == "Exam")]
        for fk, ui, doc in list(zip(cause.t_key, cause.h_ui, cause.doc_id)) + list(zip(reveals.h_key, reveals.t_ui, reveals.doc_id)):
            self.rel_by_finding[fk][ui].add(doc)
            self.n_rel += 1

    # ------------------------------------------------------------ consulta

    def vector(self, keys):
        cols = [self.col[k] for k in keys if k in self.col]
        v = sparse.csr_matrix((self.idf[cols], ([0] * len(cols), cols)), shape=(1, len(self.features)))
        return v / max(np.sqrt(v.multiply(v).sum()), 1e-9)

    def components(self, keys, exclude=()):
        """Similaridade com cada caso, pontuação das relações e popularidade de cada descritor.
        exclude: casos que ficam fora do grafo (na avaliação, o próprio caso e os outros casos do mesmo artigo)."""
        exclude = {exclude} if isinstance(exclude, str) else set(exclude or ())
        sim = (self.X @ self.vector(keys).T).toarray().ravel()
        pop = self.pop.copy()
        rows = [self.row[d] for d in exclude if d in self.row]
        if rows:
            sim[rows] = -1
            pop -= np.asarray(self.D[rows].sum(0)).ravel()
        rel = np.zeros(len(self.uis))
        for f in keys:
            if f not in self.col:
                continue
            for ui, docs in self.rel_by_finding.get(f, {}).items():
                n = len(docs - exclude)
                if n and ui in self.ucol:
                    rel[self.ucol[ui]] += self.idf[self.col[f]] * math.log1p(n)
        return sim, rel, pop

    def combine(self, sim, rel, pop, k=50, lam=0.5):
        top = np.argsort(-sim)[:k]
        top = top[sim[top] > 0]
        knn = np.asarray(self.D[top].T @ sim[top]).ravel()
        norm = lambda a: a / a.max() if a.max() > 0 else a
        return norm(knn) + lam * norm(rel) + 1e-3 * norm(pop), top

    def scores(self, keys, exclude=(), k=50, lam=0.5):
        sim, rel, pop = self.components(keys, exclude)
        total, top = self.combine(sim, rel, pop, k, lam)
        return total, rel, pop, sim, top

    def rank(self, keys, exclude=(), k=50, lam=0.5, n=10):
        total = self.scores(keys, exclude, k, lam)[0]
        order = np.argsort(-total)
        return [self.uis[i] for i in order[:n] if total[i] > 0]

    def explain(self, keys, exclude=(), k=50, lam=0.5, n=10):
        """Ranking com as evidências: casos parecidos que têm o diagnóstico e relações com os achados."""
        total, rel, pop, sim, top = self.scores(keys, exclude, k, lam)
        keys = set(keys)
        exclude = {exclude} if isinstance(exclude, str) else set(exclude or ())
        out = []
        for i in np.argsort(-total)[:n]:
            if total[i] <= 0:
                break
            ui = self.uis[i]
            neigh = [(self.cases[j], float(sim[j]), sorted(self.label.get(f, f) for f in keys & self.findings.get(self.cases[j], set())))
                     for j in top if ui in self.diagnoses.get(self.cases[j], set())]
            rels = sorted(((self.label.get(f, f), len(self.rel_by_finding[f][ui] - exclude)) for f in keys
                           if f in self.rel_by_finding and ui in self.rel_by_finding[f]), key=lambda x: -x[1])
            out.append({"ui": ui, "diagnóstico": self.mapper.name.get(ui, ui), "pontuação": float(total[i]),
                        "casos parecidos": neigh[:5], "relações": [r for r in rels if r[1] > 0][:5],
                        "casos com o diagnóstico": int(pop[i])})
        return out

    def case_keys(self, doc_id):
        return self.findings.get(doc_id, set())
