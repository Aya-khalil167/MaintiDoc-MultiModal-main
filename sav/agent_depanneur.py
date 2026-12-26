"""Étape 6 – Agent dépanneur (LangGraph : LLM + ToolNode, outils fournis par le serveur MCP)."""
import asyncio
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from sav import config as C

SYSTEM_PROMPT = (
    "Tu es l'agent DÉPANNEUR d'un service après-vente.\n"
    "Outils disponibles :\n"
    "- `rag_multimodal` : recherche dans la documentation technique (texte, tableaux, figures). "
    "Appelle-le pour toute question technique avant de répondre.\n"
    "- `historique_equipement(numero_serie)` : interventions passées d'un équipement. "
    "Appelle-le si le client demande l'historique ou si cela aide au diagnostic.\n"
    "- `preparer_ticket_maintenance(numero_serie, description)` : prépare un BROUILLON de ticket. "
    "Appelle-le seulement si le client demande un ticket, ou si la panne est bloquante, ET qu'un numéro de série "
    "est fourni. Sans numéro de série, demande-le. Précise toujours que le ticket est en attente de validation "
    "humaine : ne dis jamais qu'il est créé.\n"
    "Règles : réponds uniquement à partir des résultats des outils ; n'invente rien ; "
        "pour la documentation (résultats de rag_multimodal uniquement), cite tes sources sous la forme [fichier p.N] "
    "et mentionne les figures (chemin de l'image) ; n'ajoute aucune citation ni image pour l'historique ou les "
    "tickets ; réponds dans la langue de l'utilisateur ; la vérification de garantie n'est pas ton rôle."
)


def build_graph(llm, tools):
    """Graphe : START -> llm -> (tools -> llm)* -> END."""
    llm_with_tools = llm.bind_tools(tools)

    def call_llm(state: MessagesState):
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(msgs)]}

    g = StateGraph(MessagesState)
    g.add_node("llm", call_llm)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", tools_condition)  # -> "tools" ou END
    g.add_edge("tools", "llm")
    return g.compile()


async def load_mcp_tools():
    client = MultiServerMCPClient({"sav": {"url": C.MCP_URL, "transport": "streamable_http"}})
    return await client.get_tools()


async def create_depanneur():
    """Utilisé aussi par l'orchestrateur (étape 8)."""
    tools = await load_mcp_tools()
    llm = ChatOllama(model=C.LLM_MODEL, temperature=0)
    return build_graph(llm, tools)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return content


async def ask(question: str) -> str:
    graph = await create_depanneur()
    result = await graph.ainvoke({"messages": [HumanMessage(content=question)]})
    for m in result["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            print(f"[outil appelé] {tc['name']}({tc['args']})")
    return _text(result["messages"][-1].content)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Combien de têtes d'attention utilise le Transformer ?"
    print("\nRéponse :\n" + asyncio.run(ask(q)))
