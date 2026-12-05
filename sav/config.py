"""Configuration du projet SAV (agents LangGraph + MCP + RAG multimodal)."""
import os

# Modèles (locaux, via Ollama)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")      # raisonnement + appels d'outils
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:3b")    # description des images / photos
EMBED_MODEL = "BAAI/bge-m3"                           # embeddings texte
CLIP_MODEL = "clip-ViT-B-32"                          # embeddings images

# Base vectorielle ChromaDB
CHROMA_DIR = "sav/chroma_db"
COLLECTION_TEXT = "sav_text"
COLLECTION_IMAGES = "sav_images"
IMG_DIR = "sav/data/images"

# Serveur MCP (transport Streamable HTTP)
MCP_HOST = "127.0.0.1"
MCP_PORT = 8000
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"

# Données de garantie (outil du vérificateur)
WARRANTY_FILE = "sav/data/garanties.json"