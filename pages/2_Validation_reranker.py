"""Validation à deux avis indépendants et arbitrage des désaccords."""
from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timezone

import streamlit as st


st.set_page_config(page_title="Validation reranker", page_icon="🧪", layout="wide")
st.title("Validation des passages pour le reranker")
st.caption("Les contrôles automatiques priorisent les cas; seuls les jugements humains alimentent les labels validés.")

uploaded = st.file_uploader("Charger les candidats ou le dernier export de validations", type=["csv"])
reviewer = st.text_input("Identifiant du validateur ou arbitre", key="reviewer_id").strip()
mode = st.radio("Mode", ["Avis indépendant", "Arbitrer un désaccord"], horizontal=True)
if not uploaded:
    st.info("Charge le CSV de candidats. Télécharge l’export à la fin de chaque session, puis recharge-le pour reprendre.")
    st.stop()

reader = csv.DictReader(io.StringIO(uploaded.getvalue().decode("utf-8-sig")))
rows = list(reader)
required = {"query_id", "question", "passage_id", "passage", "document", "page", "split"}
if not rows or not required.issubset(reader.fieldnames or []):
    st.error("CSV vide ou colonnes obligatoires absentes.")
    st.stop()

first_col, second_col = "reviewer_1", "reviewer_2"
for row in rows:
    for column in (first_col, second_col, "reviewer_1_id", "reviewer_2_id", "reviewed_at",
                   "human_label", "validation_status", "adjudicator_id", "adjudicated_at"):
        row.setdefault(column, "")

upload_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
if st.session_state.get("review_dataset_hash") != upload_hash:
    st.session_state["review_dataset_hash"] = upload_hash
    st.session_state["review_rows"] = rows
    st.session_state["skipped_examples"] = {}
rows = st.session_state.get("review_rows", rows)
skipped_by_reviewer = st.session_state.setdefault("skipped_examples", {})
skipped = set(skipped_by_reviewer.get(reviewer, []))
ambiguous_auto = sum(bool(row.get("auto_label")) and bool(row.get("independent_label"))
                     and row["auto_label"] != row["independent_label"]
                     and row.get("validation_status", "pending_human") in {"pending_human", "needs_adjudication"}
                     for row in rows)

if mode == "Arbitrer un désaccord":
    pending = [row for row in rows if row[first_col] and row[second_col]
               and row[first_col] != row[second_col] and not row["adjudicator_id"]]
else:
    pending = [row for row in rows if reviewer not in {row["reviewer_1_id"], row["reviewer_2_id"]}
               and (not row[first_col] or not row[second_col])
               and row.get("example_id", row["query_id"] + row["passage_id"]) not in skipped]
    pending.sort(key=lambda item: 0 if item.get("auto_label") and item.get("independent_label")
                 and item["auto_label"] != item["independent_label"] else 1)
st.write(f"{len(rows)} candidats · {len(pending)} cas en attente dans ce mode")
st.caption(f"{ambiguous_auto} désaccords automatiques encore à examiner en priorité; ces scores ne sont pas des jugements humains.")
if not reviewer:
    st.warning("Saisis un identifiant avant d’enregistrer un jugement.")
    st.stop()
if not pending:
    st.success("Aucun cas en attente dans ce mode.")
else:
    row = pending[0]
    st.subheader(f"Cas {row['query_id']} · passage {row['passage_id']}")
    st.markdown("**Question**")
    st.write(row["question"])
    st.markdown("**Passage candidat**")
    st.write(row["passage"])
    st.caption(f"Source : {row['document']} · page {row['page']} · split {row['split']}")
    if row.get("review_reason"):
        st.info(f"Priorité : {row['review_reason']} — {row.get('review_note', '')}")
    if mode == "Arbitrer un désaccord":
        st.caption(f"Avis initiaux : {row[first_col]} ({row['reviewer_1_id']}) · {row[second_col]} ({row['reviewer_2_id']})")
    elif row.get("auto_label") or row.get("independent_label"):
        st.caption(f"Contrôle automatique indicatif : {row.get('auto_label', '—')} · second contrôle : {row.get('independent_label', '—')}")

    choice_values = {"À juger": None, "0 - hors sujet": "0", "1 - faible": "1",
                     "2 - pertinent": "2", "3 - très pertinent": "3", "Rejeter": "rejected", "Passer": "skip"}
    choice = st.radio("Pertinence du passage", list(choice_values), index=0)
    if st.button("Enregistrer le jugement", type="primary", disabled=choice_values[choice] in (None, "skip")):
        label = choice_values[choice]
        if mode == "Avis indépendant":
            if reviewer in {row["reviewer_1_id"], row["reviewer_2_id"]}:
                st.error("Une autre personne doit effectuer le second avis.")
                st.stop()
            col = first_col if not row[first_col] else second_col
            id_col = "reviewer_1_id" if col == first_col else "reviewer_2_id"
            row[col], row[id_col] = label, reviewer
            row["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            if row[first_col] and row[first_col] == row[second_col]:
                row["human_label"] = "" if label == "rejected" else label
                row["validation_status"] = "rejected" if label == "rejected" else "verified_agreement"
                row["relevance"] = "" if label == "rejected" else label
            elif row[first_col] and row[second_col]:
                row["human_label"] = ""
                row["validation_status"] = "needs_adjudication"
                row["relevance"] = ""
        else:
            if reviewer in {row["reviewer_1_id"], row["reviewer_2_id"]}:
                st.error("L’arbitre doit être distinct des deux validateurs initiaux.")
                st.stop()
            row["human_label"] = "" if label == "rejected" else label
            row["validation_status"] = "rejected" if label == "rejected" else "adjudicated"
            row["relevance"] = "" if label == "rejected" else label
            row["adjudicator_id"] = reviewer
            row["adjudicated_at"] = datetime.now(timezone.utc).isoformat()
        st.session_state["review_rows"] = rows
        st.rerun()
    if st.button("Passer au suivant", disabled=choice_values[choice] != "skip"):
        skipped_by_reviewer.setdefault(reviewer, []).append(row.get("example_id", row["query_id"] + row["passage_id"]))
        st.rerun()

all_rows = st.session_state.get("review_rows", rows)
agreements = sum(r["validation_status"] == "verified_agreement" for r in all_rows)
adjudicated = sum(r["validation_status"] == "adjudicated" for r in all_rows)
disagreements = sum(r["validation_status"] == "needs_adjudication" for r in all_rows)
st.divider()
st.write(f"Accords indépendants : {agreements} · arbitrés : {adjudicated} · désaccords ouverts : {disagreements}")
if disagreements:
    st.warning("Les désaccords ouverts ne sont pas exportés comme labels validés.")

output = io.StringIO(newline="")
columns = list(dict.fromkeys([*(reader.fieldnames or []), first_col, second_col, "reviewer_1_id",
                              "reviewer_2_id", "reviewed_at", "human_label", "validation_status",
                              "adjudicator_id", "adjudicated_at"]))
writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
writer.writeheader()
for item in all_rows:
    writer.writerow(item)
st.download_button("Télécharger les validations pour reprise", output.getvalue().encode("utf-8"),
                   file_name="jugements_reranker_valides.csv", mime="text/csv")
