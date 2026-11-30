"""MeSH: vocabulário de doenças (NLM) e termos MeSH de cada artigo do MultiCaRe (PubMed).

Rodar uma vez (grava em data/interim/):
    python project3/src/aplicacao/mesh.py
"""
import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

from comum import DOCS, MESH_CASOS, MESH_DOENCAS, MESH_XML, norm_label, read

TOOL = "mc896_course_project"   # identificação pedida pela NCBI (sem e-mail)
MESH_URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz"

# descritores genéricos demais para contar como diagnóstico
GENERIC = {"D004194",   # Disease
           "D013577",   # Syndrome
           "D020969",   # Disease Attributes
           "D010335",   # Pathologic Processes
           "D009461"}   # Neurologic Manifestations


def is_disease(trees):
    # doenças: árvore C (menos sinais e sintomas, C23.888) e transtornos mentais (F03)
    return any((t.startswith("C") and not t.startswith("C23.888")) or t.startswith("F03") for t in trees)


# ---------------------------------------------------------------- vocabulário

def build_vocabulary():
    if not MESH_XML.exists():
        MESH_XML.parent.mkdir(parents=True, exist_ok=True)
        print("baixando", MESH_URL)
        urllib.request.urlretrieve(MESH_URL, MESH_XML)
    rows = []
    with gzip.open(MESH_XML) as f:
        for _, rec in ET.iterparse(f):
            if rec.tag != "DescriptorRecord":
                continue
            trees = [t.text for t in rec.iter("TreeNumber")]
            if is_disease(trees):
                terms = {t.text for t in rec.iter("Term") for t in t.iter("String")}
                rows.append({"ui": rec.findtext("DescriptorUI"), "name": rec.findtext("DescriptorName/String"),
                             "trees": "|".join(trees), "terms": "|".join(sorted(terms))})
            rec.clear()
    df = pd.DataFrame(rows)
    df.to_csv(MESH_DOENCAS, index=False)
    print(len(df), "descritores de doença em", MESH_DOENCAS.name)
    return df


class MeshMapper:
    """Liga o texto de um nó de diagnóstico a um descritor MeSH de doença."""

    def __init__(self, vocab=None):
        vocab = pd.read_csv(MESH_DOENCAS) if vocab is None else vocab
        self.name = dict(zip(vocab.ui, vocab.name))
        self.trees = {u: t.split("|") for u, t in zip(vocab.ui, vocab.trees)}
        self.index = {}
        for ui, terms in zip(vocab.ui, vocab.terms):
            if ui in GENERIC:
                continue
            for term in terms.split("|"):
                for form in self._forms(term):
                    self.index.setdefault(form, ui)
        self._cache = {}

    @staticmethod
    def _forms(term):
        # "Carcinoma, Hepatocellular" também vale como "hepatocellular carcinoma"
        out = {norm_label(term)}
        if ", " in term:
            head, *rest = term.split(", ")
            out.add(norm_label(" ".join(rest[::-1] + [head])))
        return {f for f in out if f}

    def map(self, label):
        # termo inteiro; senão, o maior trecho contínuo de palavras que é um termo MeSH
        key = norm_label(label)
        if key in self._cache:
            return self._cache[key]
        words, ui = key.split(), self.index.get(key)
        for n in range(len(words) - 1, 0, -1):
            if ui:
                break
            for i in range(len(words) - n + 1):
                ui = self.index.get(" ".join(words[i:i + n]))
                if ui:
                    break
        self._cache[key] = ui
        return ui

    def related(self, a, b):
        # mesmo descritor ou pai/filho direto na árvore (ex.: Pancreatic Neoplasms e Pancreatic Ductal Carcinoma).
        # ancestrais mais distantes não contam: "Neoplasms" acertaria qualquer câncer
        if a == b:
            return True
        ta, tb = self.trees.get(a, []), self.trees.get(b, [])
        return any(x.rsplit(".", 1)[0] == y or y.rsplit(".", 1)[0] == x for x in ta for y in tb)


# ---------------------------------------------------------------- MeSH dos artigos

def _get(url, data=None, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": TOOL})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as err:   # a NCBI devolve 429 quando passa de 3 pedidos por segundo
            if k == tries - 1:
                raise
            print("  tentando de novo:", err)
            time.sleep(2 * (k + 1))


def pmc_to_pmid(pmcids, batch=200):
    out = {}
    for i in range(0, len(pmcids), batch):
        ids = ",".join(pmcids[i:i + batch])
        url = f"https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/?ids={ids}&format=json&tool={TOOL}"
        for r in json.loads(_get(url))["records"]:
            if r.get("pmid"):
                out[r["pmcid"]] = str(r["pmid"])
        time.sleep(0.4)
    return out


def article_mesh(pmids, batch=200):
    # MeSH: (pmid, "mesh", ui, nome, major); major se o descritor ou algum qualificador é tópico principal.
    # palavras-chave dos autores: (pmid, "keyword", None, texto, None), para os artigos sem MeSH
    rows = []
    for i in range(0, len(pmids), batch):
        data = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(pmids[i:i + batch]),
                                       "retmode": "xml", "tool": TOOL}).encode()
        root = ET.fromstring(_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", data))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext("MedlineCitation/PMID")
            for mh in art.iter("MeshHeading"):
                d = mh.find("DescriptorName")
                major = d.get("MajorTopicYN") == "Y" or any(q.get("MajorTopicYN") == "Y" for q in mh.iter("QualifierName"))
                rows.append({"pmid": pmid, "kind": "mesh", "ui": d.get("UI"), "name": d.text, "major": major})
            for kw in art.iter("Keyword"):
                if kw.text and kw.text.strip():
                    rows.append({"pmid": pmid, "kind": "keyword", "ui": None, "name": kw.text.strip(), "major": None})
        print(f"  MeSH: {min(i + batch, len(pmids))}/{len(pmids)} artigos")
        time.sleep(0.4)
    return pd.DataFrame(rows, columns=["pmid", "kind", "ui", "name", "major"])


def build_case_mesh(vocab):
    docs = read(DOCS)
    mc = docs[docs.source == "multicare"][["doc_id"]].copy()
    mc["pmcid"] = mc.doc_id.str.split("_").str[0]
    pmid = pmc_to_pmid(sorted(mc.pmcid.unique()))
    mc["pmid"] = mc.pmcid.map(pmid)
    print(f"{mc.pmid.notna().sum()} de {len(mc)} casos com PMID")
    mesh = article_mesh(sorted(mc.pmid.dropna().unique()))
    out = mc.merge(mesh, on="pmid", how="inner")
    # palavras-chave viram descritor de doença pelo mesmo mapeamento dos nós do grafo
    mapper = MeshMapper(vocab)
    kw = out.kind == "keyword"
    out.loc[kw, "ui"] = out.loc[kw, "name"].map(mapper.map)
    out["disease"] = out.ui.isin(set(vocab.ui)) & ~out.ui.isin(GENERIC)
    out.to_csv(MESH_CASOS, index=False)
    g = gold_labels(out)
    print(f"{out[out.kind == 'mesh'].doc_id.nunique()} casos com MeSH | ouro: "
          f"{sum(s == 'mesh' for s, _ in g.values())} pelo MeSH principal, "
          f"{sum(s == 'keyword' for s, _ in g.values())} pelas palavras-chave")
    return out


def gold_labels(case_mesh=None):
    """doc_id -> (fonte, {ui}): MeSH principais de doença; sem eles, palavras-chave ligadas a doenças."""
    m = pd.read_csv(MESH_CASOS, dtype=str) if case_mesh is None else case_mesh.astype(str)
    m = m[m.disease == "True"]
    out = {}
    for doc, g in m.groupby("doc_id"):
        major = set(g[(g.kind == "mesh") & (g.major == "True")].ui)
        kw = set(g[g.kind == "keyword"].ui)
        if major:
            out[doc] = ("mesh", major)
        elif kw:
            out[doc] = ("keyword", kw)
    return out


if __name__ == "__main__":
    vocab = pd.read_csv(MESH_DOENCAS) if MESH_DOENCAS.exists() and "--refazer" not in sys.argv else build_vocabulary()
    if not MESH_CASOS.exists() or "--refazer" in sys.argv:
        build_case_mesh(vocab)
