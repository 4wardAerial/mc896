"""Caminhos, leitura dos arquivos do pipeline e normalização de texto (as mesmas do notebook)."""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # project3/
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
FIGS = ROOT / "assets" / "images"

DOCS = INTERIM / "docs.csv.gz"
ENTITIES_PRED = INTERIM / "entities_pred.csv.gz"
RELATIONS_PRED = INTERIM / "relations_pred.csv.gz"
ENTITIES_BASELINE = INTERIM / "entities_baseline.csv.gz"

MESH_XML = RAW / "mesh" / "desc2026.gz"              # baixado da NLM (não vai para o git)
MESH_DOENCAS = INTERIM / "mesh_doencas.csv.gz"       # descritores de doença com sinônimos e árvore
MESH_CASOS = INTERIM / "mesh_casos.csv.gz"           # MeSH de cada artigo do MultiCaRe (PubMed)

ID_COLUMNS = ["doc_id", "sent_id", "ent_id", "head_id", "tail_id"]

# tipo do MACCROBAT -> tipo do grafo (igual ao notebook)
FINE_TO_COARSE = {
    "Disease_disorder": "Diagnosis", "Sign_symptom": "Symptom", "Diagnostic_procedure": "Exam",
    "Medication": "Treatment", "Therapeutic_procedure": "Treatment", "Lab_value": "ExamResult",
    "History": "History", "Family_history": "FamilyHistory",
}

_STEM = re.compile(r"(?<!s)s$")
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def stem(tok):
    return _STEM.sub("", tok.lower())


def norm_label(text):
    # mesma normalização dos nós do grafo no notebook: minúsculas, sem pontuação, sem s final
    return " ".join(stem(w) for w in _WORD.findall(str(text).lower()))


_PAREN = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9\-']{1,9})\s*\)")


def _long_form(short, before):
    # Schwartz & Hearst (2003): casa as letras da sigla, de trás para frente, com o texto antes do parêntese
    s, l = len(short) - 1, len(before) - 1
    while s >= 0:
        c = short[s].lower()
        if not c.isalnum():
            s -= 1
            continue
        while l >= 0 and (before[l].lower() != c or (s == 0 and l > 0 and before[l - 1].isalnum())):
            l -= 1
        if l < 0:
            return None
        s, l = s - 1, l - 1
    start = before.rfind(" ", 0, l + 1) + 1
    return before[start:].strip()


def abbreviations(text):
    """sigla -> forma longa, pelas definições do próprio texto: "acute myeloid leukemia (AML)"."""
    out = {}
    for m in _PAREN.finditer(text):
        short = m.group(1)
        if not any(ch.isupper() for ch in short) or short in out:
            continue
        words = text[:m.start()].rstrip().split()
        window = " ".join(words[-min(len(short) + 5, 2 * len(short)):])
        lf = _long_form(short, window)
        if lf and len(lf) > len(short) and len(lf.split()) <= len(short) + 5:
            out[short] = lf
    return out


def read(path):
    # ids como texto (os PMIDs do MACCROBAT seriam lidos como número)
    return pd.read_csv(path, dtype={c: str for c in ID_COLUMNS})
