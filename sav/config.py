"""Configuration du projet SAV (agents LangGraph + MCP + RAG multimodal)."""
import os

from dotenv import load_dotenv

load_dotenv()


def _bool_env(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}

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

# Services cible de l'ingestion documentaire (utilisés par sav.ingest_qdrant).
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "maintidoc-local-qdrant-key")
QDRANT_COLLECTION_TEXT = os.getenv("QDRANT_COLLECTION_TEXT", "maintidoc_text")
QDRANT_COLLECTION_IMAGES = os.getenv("QDRANT_COLLECTION_IMAGES", "maintidoc_images")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ROOT_USER", "maintidoc")
MINIO_SECRET_KEY = os.getenv("MINIO_ROOT_PASSWORD", "maintidoc-local-minio-secret")
MINIO_BUCKET_DOCUMENTS = os.getenv("MINIO_BUCKET_DOCUMENTS", "maintidoc-documents")
MINIO_SECURE = _bool_env("MINIO_SECURE")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

# Serveur MCP (transport Streamable HTTP)
MCP_HOST = "127.0.0.1"
MCP_PORT = 8000
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"

# Données de garantie (outil du vérificateur)
WARRANTY_FILE = "sav/data/garanties.json"
