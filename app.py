import asyncio, os, pathlib, re, tempfile
import streamlit as st
import config as C
import tools
from agent import build_agent, ask, simple_rag
from ingest import ingest_pdf, describe_photo

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")


@st.cache_resource
def get_agent():
    return build_agent()


def fmt_call(name, args):
    a = ", ".join(f'{k}="{v}"' for k, v in args.items())
    return f"{name}({a})"


FIG_WORDS = ("schéma", "schema", "figure", "diagramme", "image", "montre", "show", "illustr", "photo")


def _is_table_image(s):
    """Heuristique : un tableau détecté comme 'figure vectorielle' est décrit comme un tableau."""
    cap = ((s.get("caption") or s.get("text") or "")).lower()
    return any(w in cap for w in ("tableau", "table ", "colonnes", "lignes"))


def render_figures(sources, max_n=3):
    """Affiche directement les figures retrouvées (sans ouvrir les sources)."""
    cands, seen = [], set()
    for s in sources:
        path = s.get("image_path")
        if path and path not in seen:
            seen.add(path); cands.append(s)
    figs = [s for s in cands if not _is_table_image(s)] or cands   # écarte les tableaux pris pour des figures
    for s in figs[:max_n]:
        st.image(s["image_path"], caption=f"{s.get('source')} — p.{s.get('page')}")


def render_sources(sources):
    seen, uniq = set(), []
    for s in sources:
        key = (s.get("source"), s.get("page"), s.get("type"), s.get("image_path"), (s.get("text") or "")[:80])
        if key not in seen:
            seen.add(key); uniq.append(s)
    with st.expander(f"Sources ({len(uniq)})"):
        for s in uniq:
            st.markdown(f"**{s.get('source')} — p.{s.get('page')}** ({s.get('type')})")
            if s.get("image_path"):
                st.image(s["image_path"])
            txt = (s.get("text") or "").strip()
            if txt:
                if s.get("type") == "table":
                    st.markdown(txt)          # tableau Markdown extrait : permet de repérer une colonne décalée
                else:
                    st.text(txt[:2500] + (" …" if len(txt) > 2500 else ""))
            st.divider()


SAV_MODE = "SAV agentique (orchestrateur)"


def run_sav(question, photo):
    """Appelle l'orchestrateur SAV (LangGraph) : dépanneur (MCP) + agent garantie."""
    from sav.orchestrateur import ask as sav_ask   # import tardif : MaintiDoc marche même sans les dépendances SAV
    img_path = None
    if photo:
        img_path = str(pathlib.Path(tempfile.gettempdir()) / photo.name)
        pathlib.Path(img_path).write_bytes(photo.getvalue())
    return asyncio.run(sav_ask(question, img_path))


def render_sav(res):
    """Détail du travail des agents (routage, image, réponse de chaque agent, figures)."""
    called = [n for n, f in (("dépanneur", "need_depanneur"), ("garantie", "need_garantie")) if res.get(f)]
    st.caption("Agents appelés par l'orchestrateur : " + (", ".join(called) or "aucun"))
    if res.get("image_desc"):
        with st.expander("Description de l'image (modèle de vision)"):
            st.write(res["image_desc"])
    if res.get("rep_depanneur"):
        figs = re.findall(r"fichier : ([^\s)]+\.(?:png|jpg|jpeg))", res["rep_depanneur"])
        for p in dict.fromkeys(f for f in figs if os.path.exists(f)):
            st.image(p, caption=p, width=450)
        with st.expander("Détail — agent dépanneur (RAG multimodal via MCP)"):
            st.markdown(res["rep_depanneur"])
    if res.get("rep_garantie"):
        with st.expander("Détail — agent vérificateur de garantie"):
            st.markdown(res["rep_garantie"])


if "chat" not in st.session_state:
    st.session_state.chat = []

# ---------------- Barre latérale ----------------
with st.sidebar:
    st.header("1. Document")
    pdf = st.file_uploader("Charger un PDF", type="pdf")
    if pdf and st.button("Indexer le document"):
        p = pathlib.Path(tempfile.gettempdir()) / pdf.name
        p.write_bytes(pdf.getvalue())
        with st.status("Indexation…") as s:
            stats = ingest_pdf(str(p), progress=lambda m: s.update(label=m))
        st.session_state.last_stats = stats
        st.session_state.select_doc = pdf.name
        st.rerun()
    if "last_stats" in st.session_state:
        t = st.session_state.last_stats
        st.success(f"{t['pages']} pages, {t['tables']} tableaux, {t['images']} images")

    docs = tools.list_documents()
    names = [d[0] for d in docs]
    if docs:
        labels = {n: f"{n} ({p} p.)" for n, p in docs}
        choice = st.selectbox("Document interrogé", ["Tous les documents"] + names,
                              format_func=lambda n: labels.get(n, n), key="select_doc")
        tools.ACTIVE["doc"] = None if choice == "Tous les documents" else choice
    else:
        tools.ACTIVE["doc"] = None
        st.info("Aucun document indexé pour l'instant.")

    photo = st.file_uploader("Photo (optionnel)", type=["png", "jpg", "jpeg"])

    st.header("2. Mode")
    mode = st.radio(
        "Pipeline", ["Agent LangChain", "RAG simple", SAV_MODE],
        help="Agent : le LLM choisit lui-même ses outils (texte, tableaux, figures, CLIP) "
             "et peut enchaîner plusieurs recherches. RAG simple : recherche fixe puis une seule génération (plus rapide). "
             "SAV agentique : orchestrateur LangGraph qui appelle l'agent dépanneur (RAG via serveur MCP, ChromaDB) "
             "et l'agent vérificateur de garantie.",
    )
    if mode == SAV_MODE:
        st.caption("Nécessite le serveur MCP : `python -m sav.mcp_server` (autre terminal). "
                   "Le sélecteur de document ne s'applique pas à ce mode.")
    st.caption(f"LLM : {C.LLM_MODEL} · VLM : {C.VLM_MODEL}")
    if st.button("Effacer la conversation"):
        st.session_state.chat = []
        st.rerun()

# ---------------- Zone principale ----------------
st.title("🔧 MaintiDoc — RAG multimodal agentique")
st.caption("Texte, tableaux et figures de vos PDF — LLM local (Ollama), index PGVector.")

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("calls"):
            st.caption("Outils appelés : " + ", ".join(fmt_call(n, a) for n, a in m["calls"]))
        if m.get("sav"):
            render_sav(m["sav"])
        if m.get("show_figs") and m.get("sources"):
            render_figures(m["sources"])
        if m.get("sources"):
            render_sources(m["sources"])

if q := st.chat_input("Posez votre question sur le document…"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    full_q = q
    if photo and mode != SAV_MODE:   # en mode SAV, l'orchestrateur décrit lui-même l'image
        p = pathlib.Path(tempfile.gettempdir()) / photo.name
        p.write_bytes(photo.getvalue())
        full_q += f"\n\n[Description automatique de la photo jointe : {describe_photo(str(p))}]"
        st.sidebar.image(photo)
    tools.SOURCES.clear()
    sav_res = None
    with st.chat_message("assistant"):
        with st.spinner("Recherche…"):
            if mode == SAV_MODE:
                try:
                    sav_res = run_sav(q, photo)
                    ans = sav_res["final"]
                    ans = re.sub(r"!\[[^\]]*\]\(fichier : [^)]*\)", "", ans).strip()
                    calls = [(n, {}) for n, f in (("agent_depanneur", "need_depanneur"), ("agent_garantie", "need_garantie")) if sav_res.get(f)]
                except Exception as e:
                    sav_res, calls = None, []
                    ans = (f"Erreur SAV : {e}\n\nVérifiez qu'Ollama est ouvert et que le serveur MCP tourne "
                           "(`python -m sav.mcp_server`).")
            elif mode == "Agent LangChain":
                ans, calls = ask(get_agent(), history, full_q)
                if not calls:  # l'agent a répondu sans chercher : réponse non fondée -> recherche forcée
                    tools.SOURCES.clear()
                    ans, calls = simple_rag(history, full_q)
                    ans = "⚠️ L'agent n'avait lancé aucune recherche ; réponse regénérée avec une recherche forcée.\n\n" + ans
            else:
                ans, calls = simple_rag(history, full_q)
        st.markdown(ans)
        if calls:
            st.caption("Outils appelés : " + ", ".join(fmt_call(n, a) for n, a in calls))
        sources = list(tools.SOURCES)
        show_figs = any(w in q.lower() for w in FIG_WORDS)
        if sav_res:
            render_sav(sav_res)
        else:
            if show_figs:
                render_figures(sources)
            if mode != SAV_MODE:
                render_sources(sources)
    st.session_state.chat.append({"role": "assistant", "content": ans, "calls": calls,
                                  "sources": sources, "show_figs": show_figs, "sav": sav_res})

    # ---------------- Tickets de maintenance (validation humaine) ----------------
from sav import maintenance as MT

CATEGORIES = ["developpement", "bug", "reunion", "redaction", "analyse_donnees",
              "administratif", "support_client", "autre"]
PRIORITES = ["haute", "moyenne", "basse"]


def _decider(ticket_id, accepte):
    """Appelé par les boutons : c'est l'humain qui décide, jamais l'agent."""
    corrections = {"categorie": st.session_state.get(f"cat_{ticket_id}"),
                   "priorite": st.session_state.get(f"pri_{ticket_id}"),
                   "bloquant": st.session_state.get(f"blo_{ticket_id}")}
    MT.decider_ticket(ticket_id, accepte, corrections)


with st.sidebar:
    st.header("3. Tickets de maintenance")
    attente = MT.lister_tickets(MT.EN_ATTENTE)
    st.caption(f"{len(attente)} ticket(s) en attente de validation humaine")
    for t in attente:
        with st.container(border=True):
            st.markdown(f"**{t['id']}** · {t['numero_serie']}")
            st.write(t["description"])
            st.caption("Proposition du modèle fine-tuné, à vérifier avant validation :")
            cat = t["categorie"] if t["categorie"] in CATEGORIES else "autre"
            pri = t["priorite"] if t["priorite"] in PRIORITES else "moyenne"
            st.selectbox("Catégorie", CATEGORIES, index=CATEGORIES.index(cat), key=f"cat_{t['id']}")
            st.selectbox("Priorité", PRIORITES, index=PRIORITES.index(pri), key=f"pri_{t['id']}")
            st.checkbox("Bloquant", value=bool(t["bloquant"]), key=f"blo_{t['id']}")
            c1, c2 = st.columns(2)
            c1.button("✅ Valider", key=f"ok_{t['id']}", on_click=_decider, args=(t["id"], True))
            c2.button("❌ Refuser", key=f"no_{t['id']}", on_click=_decider, args=(t["id"], False))
    traites = [t for t in MT.lister_tickets() if t["statut"] != MT.EN_ATTENTE]
    if traites:
        with st.expander(f"Tickets traités ({len(traites)})"):
            for t in traites:
                icone = "✅" if t["statut"] == MT.VALIDE else "❌"
                corr = " (corrigé par l'humain)" if t.get("corrections_humaines") else ""
                st.write(f"{icone} {t['id']} · {t['numero_serie']} · {t['categorie']} / {t['priorite']}{corr}")