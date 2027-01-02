"""Panneau Streamlit de tickets avec authentification et contrôle serveur des rôles."""
import streamlit as st

from sav import comptes
from sav import maintenance as MT
from sav import securite

CATEGORIES = ["developpement", "bug", "reunion", "redaction", "analyse_donnees",
              "administratif", "support_client", "autre"]
PRIORITES = ["haute", "moyenne", "basse"]
ICONES = {MT.OUVERT: "✅", MT.REFUSE: "❌", MT.ANNULE: "🚫"}


def _action(ticket_id: str, action: str):
    """Appelé par les boutons : c'est l'humain qui décide, jamais l'agent."""
    user = st.session_state["utilisateur"]
    try:
        if action == "approuver":
            corrections = {"categorie": st.session_state.get(f"cat_{ticket_id}"),
                           "priorite": st.session_state.get(f"pri_{ticket_id}"),
                           "bloquant": st.session_state.get(f"blo_{ticket_id}")}
            corrections = {k: v for k, v in corrections.items() if v is not None}
            t = MT.approuver_et_creer(ticket_id, user, corrections)
            msg = f"Ticket {t['id']} ouvert (approuvé par {user})." if t else "Ce brouillon n'est plus en attente."
        else:
            fn = MT.refuser_brouillon if action == "refuser" else MT.annuler_brouillon
            t = fn(ticket_id, user)
            msg = f"Brouillon {ticket_id} {'refusé' if action == 'refuser' else 'annulé'}." if t \
                else "Ce brouillon n'est plus en attente."
        st.session_state["ticket_msg"] = ("ok", msg)
    except (securite.AccesRefuse, securite.JetonInvalide) as e:
        st.session_state["ticket_msg"] = ("err", f"Action refusée par le serveur : {e}")


def panneau_tickets():
    with st.sidebar:
        st.header("3. Tickets de maintenance")
        users = securite.liste_utilisateurs()
        user = st.session_state.get("utilisateur")
        if user not in users:
            st.session_state.pop("utilisateur", None)
            with st.form("ticket_login"):
                username = st.text_input("Compte technicien", key="ticket_username")
                password = st.text_input("Mot de passe", type="password", key="ticket_password")
                submitted = st.form_submit_button("Se connecter")
            if submitted:
                if username in users and comptes.authentifier(username, password):
                    st.session_state["utilisateur"] = username
                    st.rerun()
                st.error("Identifiants invalides.")
            return
        st.caption(f"Session : {user}")
        if st.button("Se déconnecter", key="ticket_logout"):
            st.session_state.pop("utilisateur", None)
            st.rerun()
        peut_agir = "approuver" in securite.PERMISSIONS.get(users[user], set())
        st.caption(f"Rôle : {users[user]}" + ("" if peut_agir else " (lecture seule : approbation impossible)"))
        if "ticket_msg" in st.session_state:
            niveau, msg = st.session_state.pop("ticket_msg")
            (st.success if niveau == "ok" else st.error)(msg)

        attente = MT.lister_tickets(MT.EN_ATTENTE)
        st.caption(f"{len(attente)} brouillon(s) en attente d'approbation humaine")
        for t in attente:
            with st.container(border=True):
                st.markdown(f"**{t['id']}** · {t['equipment_id']}")
                st.write(t["description"])
                st.caption("Proposition du modèle fine-tuné, à vérifier avant approbation :")
                cat = t["categorie"] if t["categorie"] in CATEGORIES else "autre"
                pri = t["priorite"] if t["priorite"] in PRIORITES else "moyenne"
                st.selectbox("Catégorie", CATEGORIES, index=CATEGORIES.index(cat), key=f"cat_{t['id']}")
                st.selectbox("Priorité", PRIORITES, index=PRIORITES.index(pri), key=f"pri_{t['id']}")
                st.checkbox("Bloquant", value=bool(t["bloquant"]), key=f"blo_{t['id']}")
                c1, c2, c3 = st.columns(3)
                c1.button("✅ Approuver", key=f"ok_{t['id']}", on_click=_action, args=(t["id"], "approuver"),
                          disabled=not peut_agir)
                c2.button("❌ Refuser", key=f"no_{t['id']}", on_click=_action, args=(t["id"], "refuser"),
                          disabled=not peut_agir)
                c3.button("🚫 Annuler", key=f"an_{t['id']}", on_click=_action, args=(t["id"], "annuler"),
                          disabled=not peut_agir)

        ouverts = MT.lister_tickets(MT.OUVERT)
        with st.expander(f"Tickets ouverts ({len(ouverts)})"):
            for t in ouverts:
                st.write(f"✅ {t['id']} · {t['equipment_id']} · {t['categorie']} / {t['priorite']} "
                         f"· approuvé par {t.get('approuve_par') or 'inconnu'}"
                         + (" (corrigé par l'humain)" if t.get("corrections_humaines") else ""))
        clos = [t for t in MT.lister_tickets() if t["statut"] in (MT.REFUSE, MT.ANNULE)]
        if clos:
            with st.expander(f"Brouillons refusés / annulés ({len(clos)})"):
                for t in clos:
                    st.write(f"{ICONES[t['statut']]} {t['id']} · {t['equipment_id']} · {t['statut']}")
