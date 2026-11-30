"""Extração de um texto novo com os modelos do P3 (a mesma inferência da seção 7 do notebook, no CPU).

Os modelos ficam em project3/models/{ner,negacao,relacoes} (copie a pasta mc896_modelos do Drive).
A variável de ambiente P3_MODELS troca a pasta.
"""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from comum import FINE_TO_COARSE, MODELS

MODEL_DIR = Path(os.environ.get("P3_MODELS", MODELS))
MAX_LEN = 256
NEG_TYPES = ["Sign_symptom", "Disease_disorder", "Medication", "Therapeutic_procedure", "Diagnostic_procedure"]
RELATIONS = ["MODIFY", "CAUSE", "TREATS", "REVEALS"]
CANDIDATE_PAIRS = {   # igual à seção 0.3 do notebook
    "MODIFY": {
        ("Lab_value", "Diagnostic_procedure"), ("Lab_value", "Sign_symptom"), ("Lab_value", "Disease_disorder"),
        ("Lab_value", "Biological_structure"), ("Lab_value", "Therapeutic_procedure"), ("Lab_value", "Medication"),
        ("Biological_structure", "Sign_symptom"), ("Biological_structure", "Diagnostic_procedure"),
        ("Biological_structure", "Disease_disorder"), ("Biological_structure", "Therapeutic_procedure"),
        ("Biological_structure", "Biological_structure"), ("Biological_structure", "Lab_value"),
        ("Severity", "Sign_symptom"), ("Severity", "Disease_disorder"),
        ("Duration", "Sign_symptom"), ("Duration", "Medication"),
        ("Dosage", "Medication"), ("Dosage", "Therapeutic_procedure"), ("Administration", "Medication"),
        ("Frequency", "Medication"), ("Frequency", "Sign_symptom"), ("Frequency", "Diagnostic_procedure"),
        ("Sign_symptom", "Diagnostic_procedure"), ("Sign_symptom", "Sign_symptom"),
        ("Sign_symptom", "Therapeutic_procedure"), ("Sign_symptom", "Disease_disorder"),
        ("Disease_disorder", "Diagnostic_procedure"), ("Disease_disorder", "Disease_disorder"),
        ("Disease_disorder", "Sign_symptom"),
        ("Diagnostic_procedure", "Lab_value"), ("Diagnostic_procedure", "Disease_disorder"),
    },
    "CAUSE": {
        ("Disease_disorder", "Sign_symptom"), ("Disease_disorder", "Disease_disorder"),
        ("Sign_symptom", "Sign_symptom"), ("Sign_symptom", "Disease_disorder"),
        ("Medication", "Sign_symptom"), ("Medication", "Disease_disorder"),
    },
    "TREATS": {
        ("Medication", "Disease_disorder"), ("Medication", "Sign_symptom"),
        ("Therapeutic_procedure", "Disease_disorder"), ("Therapeutic_procedure", "Sign_symptom"),
    },
    "REVEALS": {
        ("Diagnostic_procedure", "Disease_disorder"), ("Diagnostic_procedure", "Sign_symptom"),
    },
}
_BOUNDARY = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z])")


def models_available():
    return all((MODEL_DIR / m / "config.json").exists() for m in ("ner", "negacao", "relacoes"))


@lru_cache(maxsize=None)
def _load(name):
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer
    path = MODEL_DIR / name
    cls = AutoModelForTokenClassification if name == "ner" else AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(path, do_lower_case=False)
    return tok, cls.from_pretrained(path).eval()


def split_sentences(text):
    out, start = [], 0
    for m in list(_BOUNDARY.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        chunk = text[start:end]
        if chunk.strip():
            lead = len(chunk) - len(chunk.lstrip())
            s, e = start + lead, start + len(chunk.rstrip())
            out.append({"sent_id": f"novo_s{len(out)}", "start": s, "end": e, "text": text[s:e]})
        start = m.end() if m else len(text)
    return out


def _mark(text, offset, spans):
    ins = []
    for s, e, a, b in spans:
        ins += [(min(max(s - offset, 0), len(text)), 1, a + " "), (min(max(e - offset, 0), len(text)), 0, " " + b)]
    for p, _, m in sorted(ins, reverse=True):
        text = text[:p] + m + text[p:]
    return text


def _batches(tok, model, texts, batch_size=32):
    import torch
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=MAX_LEN, padding=True,
                      return_tensors="pt", return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping")
            yield enc, offsets, model(**enc).logits


def entities(text):
    tok, model = _load("ner")
    sents = split_sentences(text)
    rows = []
    for b, (enc, offsets, logits) in enumerate(_batches(tok, model, [s["text"] for s in sents])):
        pred = logits.argmax(-1)
        for j in range(len(pred)):
            sent = sents[b * 32 + j]
            word_ids = enc.word_ids(j)
            spans, prev = [], None
            for i, w in enumerate(word_ids):   # rótulo da 1ª subpalavra de cada palavra
                if w is None:
                    continue
                a, e = offsets[j][i].tolist()
                if w == prev:
                    spans[-1][1] = e
                    continue
                spans.append([a, e, model.config.id2label[int(pred[j][i])]])
                prev = w
            cur = None
            for a, e, lab in spans + [[0, 0, "O"]]:
                typ = lab[2:] if lab != "O" else None
                if cur and (lab == "O" or lab.startswith("B-") or typ != cur[2]):
                    rows.append(cur)
                    cur = None
                if typ and cur is None:
                    cur = [sent["start"] + a, sent["start"] + e, typ, sent["sent_id"]]
                elif cur:
                    cur[1] = sent["start"] + e
    ents = pd.DataFrame([{"doc_id": "novo", "ent_id": f"novo_e{k}", "sent_id": sid, "start": s, "end": e,
                          "text": text[s:e], "fine_type": t, "coarse_type": FINE_TO_COARSE.get(t), "polarity": "POS",
                          "source": "biobert"} for k, (s, e, t, sid) in enumerate(rows)])
    return ents, pd.DataFrame(sents)


def polarity(ents, sents):
    if not len(ents):
        return ents
    tok, model = _load("negacao")
    sent = sents.set_index("sent_id")
    sel = ents[ents.fine_type.isin(NEG_TYPES)]
    texts = [_mark(sent.text[e.sent_id], sent.start[e.sent_id], [(e.start, e.end, "[E]", "[/E]")]) for e in sel.itertuples()]
    labels = [model.config.id2label[int(k)] for _, _, lg in _batches(tok, model, texts) for k in lg.argmax(-1)]
    ents = ents.copy()
    ents.loc[sel.index, "polarity"] = labels
    return ents


def relations(ents, sents):
    import torch
    cols = ["doc_id", "head_id", "tail_id", "label", "source", "score"]
    ok = ents[ents.polarity != "NEG"]
    if not len(ok):
        return pd.DataFrame(columns=cols)
    tok, model = _load("relacoes")
    th_path = MODEL_DIR / "relacoes" / "thresholds.json"
    th = json.loads(th_path.read_text()) if th_path.exists() else {r: 0.5 for r in RELATIONS}
    sent = sents.set_index("sent_id")
    pairs = []
    for _, g in ok.groupby("sent_id"):
        recs = list(g.itertuples())
        for h in recs:
            for t in recs:
                if h.ent_id == t.ent_id or (h.start < t.end and t.start < h.end):
                    continue
                if any((h.fine_type, t.fine_type) in CANDIDATE_PAIRS[r] for r in RELATIONS):
                    pairs.append((h, t))
    texts = [_mark(sent.text[h.sent_id], sent.start[h.sent_id],
                   [(h.start, h.end, "[H]", "[/H]"), (t.start, t.end, "[T]", "[/T]")]) for h, t in pairs]
    probs = [p for _, _, lg in _batches(tok, model, texts) for p in torch.sigmoid(lg).tolist()]
    rows = [{"doc_id": "novo", "head_id": h.ent_id, "tail_id": t.ent_id, "label": r, "source": "biobert", "score": p[k]}
            for (h, t), p in zip(pairs, probs) for k, r in enumerate(RELATIONS)
            if p[k] >= th[r] and (h.fine_type, t.fine_type) in CANDIDATE_PAIRS[r]]
    return pd.DataFrame(rows, columns=cols)


def extract(text):
    """Entidades (com polaridade) e relações de um texto novo."""
    ents, sents = entities(text)
    ents = polarity(ents, sents)
    return ents, relations(ents, sents)
