"""Interface de validation humaine des candidats de reranking.

Les jugements automatiques restent dans des colonnes distinctes; seuls les choix
explicites des deux validateurs humains peuvent former un label humain accepté.
"""
from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timezone

import streamlit as st


st.set_page_config(page_title="Validation reranker", page_icon="🧪", layout="wide")
st.title("Validation des passages pour le reranker")
st.caption("Les scores automatiques servent à prioriser les cas. Ils ne remplacent pas les jugements humains.")

uploaded = st.file_uploader("Charger un CSV de candidats sourcés", type=["csv"])
reviewer = st.text_input("Identifiant du validateur", key="reviewer_id").strip()
if not uploaded:
    st.info("Le fichier doit contenir query_id, question, passage_id, passage, document, page et split.")
    st.stop()

reader = csv.DictReader(io.StringIO(uploaded.getvalue().decode("utf-8-sig")))
rows = list(reader)
required = {"query_id", "question", "passage_id", "passage", "document", "page", "split"}
if not rows or not required.issubset(reader.fieldnames or []):
    st.error("CSV vide ou colonnes obligatoires absentes.")
    st.stop()

first_col, second_col = "reviewer_1", "reviewer_2"
for row in rows:
    row.setdefault(first_col, "")
    row.setdefault(second_col, "")
    row.setdefault("reviewer_1_id", "")
    row.setdefault("reviewer_2_id", "")
    row.setdefault("reviewed_at", "")

upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
if st.session_state.get("review_dataset_hash") == upload_hash:
    rows = st.session_state.get("review_rows", rows)
else:
    st.session_state["review_dataset_hash"] = upload_hash
    st.session_state["review_rows"] = rows
    st.session_state["skipped_examples"] = {}
skipped_by_reviewer = st.session_state.setdefault("skipped_examples", {})
skipped = set(skipped_by_reviewer.get(reviewer, []))
pending = [row for row in rows if reviewer not in {row["reviewer_1_id"], row["reviewer_2_id"]}
           and (not row[first_col] or not row[second_col])
           and row.get("example_id", row["query_id"] + row["passage_id"]) not in skipped]
pending.sort(key=lambda item: 0 if item.get("auto_label") and item.get("independent_label")
             and item["auto_label"] != item["independent_label"] else 1)
st.write(f"{len(rows)} candidats · {len(pending)} à examiner par {reviewer or 'un validateur'}")
if not reviewer:
    st.warning("Saisis un identifiant avant d’enregistrer un jugement.")
    st.stop()

if not pending:
    st.success("Aucun candidat restant pour ce validateur.")
    st.stop()

row = pending[0]
st.subheader(f"Cas {row['query_id']} · passage {row['passage_id']}")
st.markdown("**Question**")
st.write(row["question"])
st.markdown("**Passage candidat**")
st.write(row["passage"])
st.caption(f"Source : {row['document']} · page {row['page']} · split {row['split']}")
if row.get("auto_label") or row.get("independent_label"):
    st.caption(f"Pré-contrôle automatique : {row.get('auto_label', '—')} · deuxième contrôle automatique : {row.get('independent_label', '—')}")

choice_values = {"A juger": None, "0 - hors sujet": "0", "1 - faible": "1",
                 "2 - pertinent": "2", "3 - tres pertinent": "3",
                 "Rejeter": "rejected", "Passer": "skip"}
choice = st.radio("Pertinence du passage", list(choice_values), index=0)
if st.button("Enregistrer le jugement", type="primary",
             disabled=choice_values[choice] in (None, "skip")):
    if reviewer in {row["reviewer_1_id"], row["reviewer_2_id"]}:
        st.error("Une autre personne doit effectuer la seconde validation.")
    else:
        col = first_col if not row[first_col] else second_col
        id_col = "reviewer_1_id" if col == first_col else "reviewer_2_id"
        row[col] = choice_values[choice]
        row[id_col] = reviewer
        row["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        st.session_state["review_rows"] = rows
        st.rerun()
if st.button("Passer au suivant", disabled=choice_values[choice] != "skip"):
    skipped_by_reviewer.setdefault(reviewer, []).append(row.get("example_id", row["query_id"] + row["passage_id"]))
    st.rerun()

all_rows = st.session_state.get("review_rows", rows)
agreements = sum(bool(r[first_col] and r[second_col] and r[first_col] == r[second_col]) for r in all_rows)
disagreements = sum(bool(r[first_col] and r[second_col] and r[first_col] != r[second_col]) for r in all_rows)
st.divider()
st.write(f"Validations concordantes : {agreements} · désaccords à arbitrer : {disagreements}")
if disagreements:
    st.warning("Les désaccords restent en attente d’arbitrage et ne sont pas exportés comme labels vérifiés.")

output = io.StringIO(newline="")
columns = list(dict.fromkeys([*(reader.fieldnames or []), first_col, second_col,
                              "reviewer_1_id", "reviewer_2_id", "reviewed_at", "human_label", "validation_status"]))
writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
writer.writeheader()
for item in all_rows:
    complete = bool(item[first_col] and item[second_col])
    agree = complete and item[first_col] == item[second_col]
    rejected = agree and item[first_col] == "rejected"
    item["human_label"] = item[first_col] if agree and not rejected else ""
    item["validation_status"] = "rejected" if rejected else "verified_agreement" if agree else "needs_adjudication" if complete else "pending"
    writer.writerow(item)
st.download_button("Télécharger les validations", output.getvalue().encode("utf-8"),
                   file_name="jugements_reranker_valides.csv", mime="text/csv")
