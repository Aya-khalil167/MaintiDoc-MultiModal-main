"""Page Streamlit : activité 7 — extraction de factures par un VLM (Qwen2.5-VL-3B) fine-tuné avec LoRA.

Affiche les résultats de l'évaluation (avant / après fine-tuning) et des exemples de prédictions sur le jeu de test.
Aucun GPU n'est nécessaire : les prédictions ont été calculées sur Google Colab (GPU T4) et enregistrées dans
finetune_vlm/resultats/.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent.parent
RES = RACINE / "finetune_vlm" / "resultats"
IMAGES = RACINE / "finetune_vlm" / "data"

st.title("🧾 Extraction de factures — VLM fine-tuné")
st.caption("Activité n°7 : Qwen2.5-VL-3B-Instruct + LoRA (q_proj, v_proj), entraîné sur Google Colab (GPU T4).")

if not (RES / "comparaison.csv").exists():
    st.error(f"Résultats introuvables dans {RES}. Lance Streamlit depuis la racine du projet.")
    st.stop()


def charger(nom):
    return json.loads((RES / nom).read_text(encoding="utf-8"))


def feuilles(x, chemin=""):
    if isinstance(x, dict) and x:
        return {k: v for key, y in x.items() for k, v in feuilles(y, f"{chemin}.{key}" if chemin else key).items()}
    if isinstance(x, list) and x:
        return {k: v for i, y in enumerate(x) for k, v in feuilles(y, f"{chemin}[{i}]").items()}
    return {chemin: x}


def ecarts(cible, pred):
    if not isinstance(pred, dict):
        return ["sortie non exploitable (JSON invalide)"]
    a, b = feuilles(cible), feuilles(pred)
    res = []
    for k in sorted(a.keys() | b.keys()):
        va, vb = a.get(k, "(absent)"), b.get(k, "(absent)")
        try:
            egal = float(va) == float(vb)
        except (TypeError, ValueError):
            egal = va == vb
        if not egal:
            res.append(f"`{k}` : attendu `{va}` → prédit `{vb}`")
    return res


bilan = pd.read_csv(RES / "comparaison.csv", index_col=0)
avant, apres = charger("predictions_avant.json"), charger("predictions_apres.json")
n = len(apres)
ok_av = sum(not ecarts(r["target"], r["prediction"]) for r in avant)
ok_ap = sum(not ecarts(r["target"], r["prediction"]) for r in apres)

st.subheader("Résultats sur le jeu de test")
c1, c2, c3 = st.columns(3)
c1.metric("Factures entièrement exactes", f"{ok_ap}/{n}", f"{ok_ap - ok_av:+d} vs modèle de base")
c2.metric("Facture exacte (%)", f"{bilan.loc['Facture exacte', 'Après (%)']:.1f}",
          f"{bilan.loc['Facture exacte', 'Gain (points)']:+.1f} pts")
c3.metric("Lignes exactes (%)", f"{bilan.loc['Lignes exactes', 'Après (%)']:.1f}",
          f"{bilan.loc['Lignes exactes', 'Gain (points)']:+.1f} pts")
st.dataframe(bilan.round(2))

g1, g2 = st.columns(2)
if (RES / "comparaison.png").exists():
    g1.image(str(RES / "comparaison.png"), caption="Scores avant / après fine-tuning")
if (RES / "loss.png").exists():
    g2.image(str(RES / "loss.png"), caption="Courbes de loss (entraînement et validation)")

st.subheader("Exemples de prédictions")
choix = st.radio("Afficher", ["Toutes les factures", "Seulement les erreurs restantes"], horizontal=True)
indices = [i for i, r in enumerate(apres) if choix == "Toutes les factures" or ecarts(r["target"], r["prediction"])]
if not indices:
    st.success("Aucune erreur restante sur ce jeu de test.")
else:
    i = st.selectbox("Facture de test", indices, format_func=lambda i: f"{apres[i]['image']}")
    r_av, r_ap = avant[i], apres[i]
    img = IMAGES / r_ap["image"]
    if img.exists():
        st.image(str(img), width=420)
    e_av, e_ap = ecarts(r_ap["target"], r_av["prediction"]), ecarts(r_ap["target"], r_ap["prediction"])
    a, b = st.columns(2)
    a.metric("Écarts — modèle de base", len(e_av))
    b.metric("Écarts — modèle fine-tuné", len(e_ap))
    for e in e_ap:
        st.warning(e)
    t1, t2, t3 = st.tabs(["JSON attendu", "Modèle de base", "Modèle fine-tuné"])
    t1.json(r_ap["target"])
    t2.json(r_av["prediction"] or {"erreur": "sortie non exploitable"})
    t3.json(r_ap["prediction"] or {"erreur": "sortie non exploitable"})

with st.expander("À propos de cette démonstration"):
    st.markdown(
        "- Les prédictions affichées proviennent de l'évaluation faite sur Google Colab (GPU T4) sur 30 factures de test "
        "jamais vues à l'entraînement.\n"
        "- L'inférence en direct sur une nouvelle facture demande un GPU : elle est faite dans le notebook "
        "`finetune_vlm/colab_vlm_factures.ipynb` (adaptateur LoRA chargé sur le modèle de base).\n"
        "- Détails : `finetune_vlm/COMPTE_RENDU.md` (dépôt `FineTuning-VLM-Factures`)."
    )
