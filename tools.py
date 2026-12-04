"""Outils de recherche exposés à l'agent LangChain."""
import psycopg2
from langchain_core.tools import tool
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.core.vector_stores.types import VectorStoreQuery
import config as C
from stores import text_index, clip, clip_store

SOURCES: list[dict] = []   # références collectées pendant une question (affichées dans l'UI)
ACTIVE = {"doc": None}     # document interrogé (None = tous les documents)


def list_documents() -> list[tuple[str, int]]:
    """Documents déjà indexés : [(nom_fichier, nb_pages), ...]."""
    try:
        with psycopg2.connect(**C.PG) as cx, cx.cursor() as cur:
            cur.execute(
                "SELECT metadata_->>'source', MAX((metadata_->>'page')::int) "
                "FROM data_text_chunks GROUP BY 1 ORDER BY 1"
            )
            return [(r[0], r[1] or 0) for r in cur.fetchall() if r[0]]
    except Exception:  # base absente ou table pas encore créée
        return []


def _filters(typ: str | None = None):
    fs = []
    if typ:
        fs.append(MetadataFilter(key="type", value=typ))
    if ACTIVE["doc"]:
        fs.append(MetadataFilter(key="source", value=ACTIVE["doc"]))
    return MetadataFilters(filters=fs) if fs else None


def _fmt(nodes) -> str:
    lines = []
    for n in nodes:
        m = n.metadata
        SOURCES.append({**m, "text": n.get_content()})
        lines.append(f"[{m.get('source')} p.{m.get('page')} | {m.get('type')}]\n{n.get_content()[:2500]}")
    return "\n\n---\n\n".join(lines) or "Aucun résultat."


def _search(q: str, k: int, typ: str | None):
    kw = {}
    f = _filters(typ)
    if f:
        kw["filters"] = f
    return [r.node for r in text_index().as_retriever(similarity_top_k=k, **kw).retrieve(q)]


@tool
def search_text(query: str) -> str:
    """Recherche dans le texte du document. À utiliser pour les explications, procédures, définitions."""
    return _fmt(_search(query, 5, "text"))


@tool
def search_tables(query: str) -> str:
    """Recherche dans les tableaux (valeurs, spécifications, résultats chiffrés, comparatifs)."""
    return _fmt(_search(query, 3, "table"))


@tool
def search_figures(query: str) -> str:
    """Recherche de figures/schémas par leur description textuelle (légendes générées)."""
    return _fmt(_search(query, 3, "image"))


@tool
def search_images_clip(query: str) -> str:
    """Recherche visuelle CLIP : trouve les images dont le contenu correspond à la requête (de préférence en anglais)."""
    vec = clip().encode(query).tolist()
    f = _filters()
    res = clip_store().query(VectorStoreQuery(query_embedding=vec, similarity_top_k=3,
                                              **({"filters": f} if f else {})))
    return _fmt(res.nodes)


TOOLS = [search_text, search_tables, search_figures, search_images_clip]
