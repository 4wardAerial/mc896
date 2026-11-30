"""Testes da aplicação (rodam em segundos, sem GPU e sem os modelos).

    python project3/src/aplicacao/testes.py      (ou: pytest project3/src/aplicacao/testes.py)
"""
import pandas as pd

from avaliacao import metrics, query_keys
from comum import abbreviations, norm_label
from grafo import GrafoDiagnostico, query_from_entities
from mesh import MeshMapper

MAPPER = MeshMapper()


def test_siglas():
    assert abbreviations("acute myeloid leukemia (AML) was") == {"AML": "acute myeloid leukemia"}
    assert abbreviations("Parkinson disease (PD)") == {"PD": "Parkinson disease"}
    assert abbreviations("a value (normal 3-5) was") == {}


def test_normalizacao_igual_ao_notebook():
    assert norm_label("Pancreatic Cysts") == "pancreatic cyst"
    assert norm_label("abscess") == "abscess"


def test_mapeamento_mesh():
    name = lambda t: MAPPER.name.get(MAPPER.map(t))
    assert name("bladder cancer") == "Urinary Bladder Neoplasms"
    assert name("hepatocellular carcinoma") == "Carcinoma, Hepatocellular"   # forma invertida do MeSH
    assert name("acute pancreatitis with necrosis") is not None              # trecho mais longo que é termo
    assert MAPPER.map("disease") is None                                     # descritor genérico demais
    assert MAPPER.map("fever") is None                                       # sintoma (C23.888) não é diagnóstico


def test_arvore_so_pai_e_filho():
    lung, adeno = MAPPER.map("lung cancer"), MAPPER.map("lung adenocarcinoma")
    nsclc = MAPPER.map("non-small cell lung carcinoma")
    assert MAPPER.related(lung, adeno)          # Lung Neoplasms é pai direto de Adenocarcinoma of Lung
    assert MAPPER.related(adeno, lung)
    assert not MAPPER.related(lung, nsclc)      # neto (passa por Carcinoma, Bronchogenic): não vale
    assert not MAPPER.related(MAPPER.map("neoplasm"), adeno)   # ancestral distante não vale


def _toy():
    # 4 casos: A e B têm febre e tosse com pneumonia; C e D têm dor torácica com infarto
    rows = []
    for doc, items in {"A_01": [("fever", "Sign_symptom"), ("cough", "Sign_symptom"), ("pneumonia", "Disease_disorder")],
                       "B_01": [("fever", "Sign_symptom"), ("cough", "Sign_symptom"), ("pneumonia", "Disease_disorder")],
                       "C_01": [("chest pain", "Sign_symptom"), ("myocardial infarction", "Disease_disorder")],
                       "D_01": [("chest pain", "Sign_symptom"), ("dyspnea", "Sign_symptom"),
                                ("myocardial infarction", "Disease_disorder"), ("tuberculosis", "Disease_disorder")]}.items():
        for k, (t, ft) in enumerate(items):
            rows.append({"doc_id": doc, "ent_id": f"{doc}_{k}", "text": t, "fine_type": ft, "coarse_type": None, "polarity": "POS"})
    ents = pd.DataFrame(rows)
    texts = {d: " ".join(ents[ents.doc_id == d].text) for d in ents.doc_id.unique()}
    return GrafoDiagnostico("teste", ents, None, texts, MAPPER)


def test_ranking_casos_parecidos():
    g = _toy()
    top = g.rank(g.case_keys("A_01"), exclude={"A_01"}, k=2, lam=0)
    assert MAPPER.name[top[0]] == "Pneumonia"


def test_sem_vazamento_do_proprio_caso():
    g = _toy()
    tb = MAPPER.map("tuberculosis")   # só o caso D tem tuberculose
    keys = g.case_keys("D_01")
    assert tb in g.rank(keys, exclude=set(), k=3, lam=0)          # com o próprio caso no grafo, aparece
    assert tb not in g.rank(keys, exclude={"D_01"}, k=3, lam=0)   # sem ele, não pode aparecer


def test_consulta_sem_achado_que_nomeia_o_diagnostico():
    g = _toy()
    gold = {MAPPER.map("pneumonia")}
    g.findings["A_01"] = g.findings["A_01"] | {"Symptom:pneumonia"}   # sintoma que já é o diagnóstico
    assert "Symptom:pneumonia" not in query_keys(g, "A_01", gold)
    assert "Symptom:fever" in query_keys(g, "A_01", gold)


def test_metricas():
    a, b, c = MAPPER.map("pneumonia"), MAPPER.map("tuberculosis"), MAPPER.map("asthma")
    m = metrics([c, b, a], {a}, MAPPER)
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and abs(m["mrr"] - 1 / 3) < 1e-9


def test_texto_novo_no_formato_do_grafo():
    ents = pd.DataFrame([{"ent_id": "novo_e0", "text": "fever", "fine_type": "Sign_symptom", "coarse_type": "Symptom",
                          "polarity": "POS", "start": 0, "end": 5},
                         {"ent_id": "novo_e1", "text": "cough", "fine_type": "Sign_symptom", "coarse_type": "Symptom",
                          "polarity": "NEG", "start": 10, "end": 15}])
    _, _, keys = query_from_entities(ents, None, "fever, no cough", MAPPER)
    assert keys == {"Symptom:fever"}   # o negado fica fora da consulta


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok ", name)
    print(len(tests), "testes passaram")
