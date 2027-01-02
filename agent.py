from langchain.agents import create_agent
from langchain_ollama import ChatOllama
import config as C
from tools import TOOLS, search_text, search_tables, search_figures

SYSTEM = """Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance.
Règles :
- Réponds UNIQUEMENT à partir des résultats des outils de recherche. Appelle-les avant de répondre.
- Choisis l'outil adapté : texte (search_text), tableaux/valeurs (search_tables),
  schémas (search_figures, search_images_clip). Tu peux en enchaîner plusieurs
  et reformuler la requête si le premier résultat est insuffisant.
- Pour une demande de schéma, figure ou image : appelle search_figures ET search_images_clip
  (pour CLIP, écris la requête en anglais, ex. "Transformer model architecture encoder decoder").
- L'interface affiche automatiquement les figures trouvées sous ta réponse. Si un outil a renvoyé des figures,
  ne dis JAMAIS que tu n'as pas trouvé de schéma : décris brièvement ce que montrent ces figures et cite leur page.
- Cite chaque affirmation sous la forme [fichier p.N], avec le vrai nom du fichier.
- Si l'information est absente, dis-le clairement ; n'invente rien.
- Tu ne pilotes aucun équipement. Pour toute action à risque, renvoie à un technicien habilité.
- Réponds dans la langue de l'utilisateur."""

SYSTEM_SIMPLE = """Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance.
Réponds UNIQUEMENT à partir du CONTEXTE fourni. Cite chaque affirmation sous la forme [fichier p.N].
Si l'information est absente du contexte, dis-le clairement ; n'invente rien.
L'interface affiche automatiquement les figures retrouvées : si le contexte contient des figures, décris-les brièvement au lieu de dire qu'il n'y en a pas.
Tu ne pilotes aucun équipement. Réponds dans la langue de l'utilisateur."""


def build_agent():
    llm = ChatOllama(model=C.AGENT_MODEL, temperature=0)
    return create_agent(llm, TOOLS, system_prompt=SYSTEM)


def ask(agent, history: list[dict], question: str):
    """Mode Agent LangChain. Retourne (réponse, [(outil, arguments), ...])."""
    msgs = history + [{"role": "user", "content": question}]
    out = agent.invoke({"messages": msgs})
    calls = []
    for m in out["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            calls.append((tc["name"], tc["args"]))
    return out["messages"][-1].content, calls


def simple_rag(history: list[dict], question: str):
    """Mode RAG simple : recherche fixe (texte + tableaux + figures) puis une seule génération."""
    calls = [(t.name, {"query": question}) for t in (search_text, search_tables, search_figures)]
    context = "\n\n=====\n\n".join(t.invoke({"query": question}) for t in (search_text, search_tables, search_figures))
    llm = ChatOllama(model=C.AGENT_MODEL, temperature=0)
    msgs = [("system", SYSTEM_SIMPLE)]
    msgs += [(m["role"], m["content"]) for m in history]
    msgs.append(("user", f"CONTEXTE :\n{context}\n\nQUESTION : {question}"))
    return llm.invoke(msgs).content, calls
