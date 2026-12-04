import pathlib, tempfile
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
        "Pipeline", ["Agent LangChain", "RAG simple"],
        help="Agent : le LLM choisit lui-même ses outils (texte, tableaux, figures, CLIP) "
             "et peut enchaîner plusieurs recherches. RAG simple : recherche fixe puis une seule génération (plus rapide).",
    )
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
    if photo:
        p = pathlib.Path(tempfile.gettempdir()) / photo.name
        p.write_bytes(photo.getvalue())
        full_q += f"\n\n[Description automatique de la photo jointe : {describe_photo(str(p))}]"
        st.sidebar.image(photo)
    tools.SOURCES.clear()
    with st.chat_message("assistant"):
        with st.spinner("Recherche…"):
            if mode == "Agent LangChain":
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
        if show_figs:
            render_figures(sources)
        render_sources(sources)
    st.session_state.chat.append({"role": "assistant", "content": ans, "calls": calls,
                                  "sources": sources, "show_figs": show_figs})
