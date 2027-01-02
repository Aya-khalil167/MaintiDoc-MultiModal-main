"""Validation humaine ciblée du jeu de reranking."""
from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timezone

import streamlit as st


st.set_page_config(page_title="Validation du reranker", page_icon="🧪", layout="wide")
st.title("Validation des passages pour le reranker")
st.caption("Les contrôles automatiques priorisent les cas. Un jugement humain suffit pour la file ciblée; un second avis sert uniquement à résoudre un désaccord humain.")

uploaded = st.file_uploader("Charger les candidats ou le dernier export de validations", type=["csv"])
reviewer = st.text_input("Identifiant du validateur ou arbitre", key="reviewer_id").strip()
mode = st.radio("Mode de revue", ["Valider un cas prioritaire", "Donner un second avis", "Arbitrer un désaccord humain"], horizontal=True)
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
    row.setdefault("review_reason", "")
    row.setdefault("review_note", "")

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

if mode == "Arbitrer un désaccord humain":
    pending = [row for row in rows if row[first_col] and row[second_col]
               and row[first_col] != row[second_col] and not row["adjudicator_id"]]
elif mode == "Donner un second avis":
    pending = [row for row in rows if row[first_col] and not row[second_col]
               and row.get("validation_status") in {"verified_human", "pending_second_review"}
               and reviewer != row["reviewer_1_id"]]
else:
    pending = [row for row in rows if not row.get("human_label")
               and row.get("validation_status") not in {"rejected", "adjudicated"}
               and (not row[first_col] or row.get("validation_status") in {"pending_human", "pending_human_test", "pending_human_disagreement", "pending_human_sample"})
               and reviewer not in {row["reviewer_1_id"], row["reviewer_2_id"]}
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
    st.markdown("**Passage original**")
    st.write(row["passage"])
    st.caption(f"Source : {row['document']} · page {row['page']} · split {row['split']}")
    if row.get("review_reason"):
        st.info(f"Pourquoi ce cas est dans la file : {row['review_reason']} — {row.get('review_note', '')}")
    st.markdown("**Justification proposée**")
    st.write(row.get("justification") or row.get("label_justification") or row.get("review_note") or "Aucune justification enregistrée; évaluer uniquement la question et le passage source.")
    if mode == "Arbitrer un désaccord humain":
        st.caption(f"Avis initiaux : {row[first_col]} ({row['reviewer_1_id']}) · {row[second_col]} ({row['reviewer_2_id']})")
    elif mode == "Donner un second avis":
        st.caption(f"Premier avis : {row[first_col]} ({row['reviewer_1_id']}). Le second avis n'est demandé que si une revue supplémentaire est souhaitée.")
    else:
        st.caption(f"Propositions automatiques indicatives : {row.get('auto_label', '—')} · contrôle indépendant : {row.get('independent_label', '—')}. Elles ne sont pas des validations humaines.")

    choice_values = {"À juger": None, "Non pertinent": "0", "Pertinence faible": "1",
                     "Pertinent": "2", "Très pertinent": "3", "Rejeter (source ou passage invalide)": "rejected", "Passer": "skip"}
    choice = st.radio("Pertinence du passage", list(choice_values), index=0)
    if st.button("Enregistrer le jugement", type="primary", disabled=choice_values[choice] in (None, "skip")):
        label = choice_values[choice]
        if mode == "Valider un cas prioritaire":
            if reviewer in {row["reviewer_1_id"], row["reviewer_2_id"]}:
                st.error("Une autre personne doit effectuer le second avis.")
                st.stop()
            row[first_col], row["reviewer_1_id"] = label, reviewer
            row["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            row["human_label"] = "" if label == "rejected" else label
            row["validation_status"] = "rejected" if label == "rejected" else "verified_human"
            row["relevance"] = "" if label == "rejected" else label
        elif mode == "Donner un second avis":
            if reviewer == row["reviewer_1_id"]:
                st.error("Le second avis doit provenir d'une autre personne.")
                st.stop()
            row[second_col], row["reviewer_2_id"] = label, reviewer
            row["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            if label == "rejected":
                row["validation_status"], row["human_label"], row["relevance"] = "rejected", "", ""
            elif label == row[first_col]:
                row["validation_status"], row["human_label"], row["relevance"] = "verified_agreement", label, label
            else:
                row["validation_status"], row["human_label"], row["relevance"] = "needs_adjudication", "", ""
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
human_verified = sum(r["validation_status"] in {"verified_human", "verified_agreement"} for r in all_rows)
adjudicated = sum(r["validation_status"] == "adjudicated" for r in all_rows)
disagreements = sum(r["validation_status"] == "needs_adjudication" for r in all_rows)
st.divider()
st.write(f"Jugements humains enregistrés : {human_verified} · arbitrés : {adjudicated} · désaccords humains ouverts : {disagreements}")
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
