"""Petit client de test du serveur MCP (le serveur doit être lancé dans un autre terminal).

    python -m sav.test_mcp_client "Combien de têtes d'attention ?"
"""
import asyncio
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

from sav import config as C


async def main(question: str):
    client = MultiServerMCPClient({"sav": {"url": C.MCP_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()
    print("Outils exposés par le serveur MCP :", [t.name for t in tools])
    outil = next(t for t in tools if t.name == "rag_multimodal")
    resultat = await outil.ainvoke({"question": question})
    if isinstance(resultat, list):   # le serveur MCP renvoie une liste de blocs {"type": "text", "text": ...}
        resultat = "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in resultat)
    print("\n--- Résultat de rag_multimodal ---\n")
    print(resultat)


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "Combien de têtes d'attention utilise le Transformer ?"))