"""Étape 2 — Indexation d'un PDF (texte, tableaux, images) dans ChromaDB.

Usage :
    python -m sav.ingest_chroma chemin/vers/manuel.pdf
"""
import pathlib
import sys
from functools import lru_cache

import chromadb
import fitz  # PyMuPDF
import ollama

from sav import config as C


# ---------------------------------------------------------------- modèles
@lru_cache
def _text_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.EMBED_MODEL)


@lru_cache
def _clip_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(C.CLIP_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embeddings texte (bge-m3)."""
    return _text_model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_images(paths: list[str]) -> list[list[float]]:
    """Embeddings images (CLIP)."""
    from PIL import Image
    imgs = [Image.open(p).convert("RGB") for p in paths]
    return _clip_model().encode(imgs, normalize_embeddings=True, show_progress_bar=False).tolist()


def caption(path: str) -> str:
    """Légende d'une image générée par le modèle de vision (Ollama)."""
    try:
        r = ollama.chat(
            model=C.VLM_MODEL,
            messages=[{
                "role": "user",
                "content": "Décris précisément cette figure technique (composants, flèches, "
                           "étiquettes, valeurs lisibles) en 3-5 phrases.",
                "images": [path],
            }],
            options={"num_ctx": 6144},
        )
        return r["message"]["content"].strip()
    except Exception as e:  # on n'interrompt pas l'indexation
        print(f"[caption] échec pour {path}: {e}")
        return "Figure sans description automatique."


# ------------------------------------------------------------ extraction
def split_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Découpe un texte en morceaux qui se chevauchent légèrement."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def parse_pdf(pdf_path: str):
    """Retourne (textes, tableaux, images) extraits du PDF, page par page."""
    pdf = pathlib.Path(pdf_path)
    out = pathlib.Path(C.IMG_DIR)
    out.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    texts, tables, images = [], [], []
    for pno, page in enumerate(doc, 1):
        t = page.get_text("text").strip()
        if t:
            texts.append({"page": pno, "text": t})
        for ti, tab in enumerate(page.find_tables().tables):
            md = tab.to_markdown()
            if md.strip():
                tables.append({"page": pno, "text": md, "table_id": ti})
        # images raster intégrées
        for ii, img in enumerate(page.get_images(full=True)):
            pix = fitz.Pixmap(doc, img[0])
            if pix.n - pix.alpha >= 4:
                pix = fitz.Pixmap(fitz.csRGB, pix)
            if pix.width < 100 or pix.height < 100:
                continue
            p = out / f"{pdf.stem}_p{pno}_img{ii}.png"
            pix.save(p)
            images.append({"page": pno, "path": str(p)})
        # figures vectorielles (schémas)
        for di, bbox in enumerate(page.cluster_drawings()):
            if bbox.width > 120 and bbox.height > 120:
                p = out / f"{pdf.stem}_p{pno}_fig{di}.png"
                page.get_pixmap(clip=bbox, dpi=150).save(p)
                images.append({"page": pno, "path": str(p)})
    return texts, tables, images


# ------------------------------------------------------------ indexation
def get_collections():
    client = chromadb.PersistentClient(path=C.CHROMA_DIR)
    text = client.get_or_create_collection(C.COLLECTION_TEXT, metadata={"hnsw:space": "cosine"})
    imgs = client.get_or_create_collection(C.COLLECTION_IMAGES, metadata={"hnsw:space": "cosine"})
    return text, imgs


def ingest_pdf(pdf_path: str, progress=print) -> dict:
    pdf = pathlib.Path(pdf_path)
    col_text, col_img = get_collections()

    progress("Extraction du PDF…")
    texts, tables, images = parse_pdf(pdf_path)

    # 1) texte + tableaux -> collection texte
    ids, docs, metas = [], [], []
    for t in texts:
        for i, ch in enumerate(split_text(t["text"])):
            ids.append(f"{pdf.name}-p{t['page']}-text{i}")
            docs.append(ch)
            metas.append({"source": pdf.name, "page": t["page"], "type": "text"})
    for tb in tables:
        ids.append(f"{pdf.name}-p{tb['page']}-table{tb['table_id']}")
        docs.append(tb["text"])
        metas.append({"source": pdf.name, "page": tb["page"], "type": "table"})
    progress(f"Indexation de {len(texts)} pages et {len(tables)} tableaux…")
    if docs:
        col_text.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embed_texts(docs))

    # 2) images -> légende (texte) + vecteur CLIP (images)
    progress(f"Traitement de {len(images)} images (CLIP + légendes)…")
    for n, im in enumerate(images):
        cap = caption(im["path"])
        meta = {"source": pdf.name, "page": im["page"], "type": "image",
                "image_path": im["path"], "caption": cap}
        col_img.upsert(ids=[f"{pdf.name}-p{im['page']}-img{n}"], documents=[cap],
                       metadatas=[meta], embeddings=embed_images([im["path"]]))
        fig_text = f"[Figure page {im['page']}] {cap}"   # la légende reste cherchable en texte
        col_text.upsert(ids=[f"{pdf.name}-p{im['page']}-fig{n}"], documents=[fig_text],
                        metadatas=[meta], embeddings=embed_texts([fig_text]))

    stats = {"pages": len(texts), "tables": len(tables), "images": len(images),
             "chunks_texte_total": col_text.count(), "images_total": col_img.count()}
    progress(f"Indexation terminée : {stats}")
    return stats


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage : python -m sav.ingest_chroma chemin_du_pdf")
        sys.exit(1)
    ingest_pdf(sys.argv[1])