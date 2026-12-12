"""Étape 7 – Agent vérificateur de garantie (LangGraph : LLM + ToolNode, outil @tool local)."""
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from sav import config as C
from sav.garantie import verifier_garantie_produit

SYSTEM_PROMPT = (
    "Tu es l'agent VÉRIFICATEUR DE GARANTIE d'un service après-vente.\n"
    "- Repère le numéro de série dans la demande (format SN-xxxx).\n"
    "- Appelle TOUJOURS l'outil `verifier_garantie_produit` avec ce numéro ; "
    "ne devine jamais le statut.\n"
    "- Si aucun numéro de série n'est fourni, demande-le à l'utilisateur.\n"
    "- Réponds brièvement : statut (sous garantie / hors garantie / inconnu), "
    "date de fin de garantie et jours restants si disponibles.\n"
    "- Réponds dans la langue de l'utilisateur. Tu ne fais pas de diagnostic technique."
)

TOOLS = [verifier_garantie_produit]


def build_graph(llm, tools=TOOLS):
    """Graphe : START -> llm -> (tools -> llm)* -> END."""
    llm_with_tools = llm.bind_tools(tools)

    def call_llm(state: MessagesState):
        msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(msgs)]}

    g = StateGraph(MessagesState)
    g.add_node("llm", call_llm)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", tools_condition)
    g.add_edge("tools", "llm")
    return g.compile()


def create_garantie():
    """Utilisé aussi par l'orchestrateur (étape 8)."""
    return build_graph(ChatOllama(model=C.LLM_MODEL, temperature=0))


def ask(question: str) -> str:
    result = create_garantie().invoke({"messages": [HumanMessage(content=question)]})
    for m in result["messages"]:
        for tc in getattr(m, "tool_calls", None) or []:
            print(f"[outil appelé] {tc['name']}({tc['args']})")
    return result["messages"][-1].content


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Mon produit SN-1001 est-il encore sous garantie ?"
    print("\nRéponse :\n" + ask(q))