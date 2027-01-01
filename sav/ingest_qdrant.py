"""Ingestion traçable PDF -> MinIO + Qdrant (les droits sont lus dans le manifeste)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import uuid
from pathlib import Path

import fitz
from minio import Minio
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from sav import config as C

MANIFEST = Path("data/corpus/manifest.csv")
CHUNK_SIZE, CHUNK_OVERLAP = 1200, 150
ALLOWED_RIGHTS = {"public-domain-us", "CC-BY-4.0", "public-release-unlimited"}
NAMESPACE = uuid.UUID("ef741a41-4ff4-40f8-9751-810289734a3f")


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decouper(text: str) -> list[str]:
    """Découpe sans mélanger les pages et conserve un chevauchement fixe."""
    clean = re.sub(r"\s+", " ", text).strip()
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [clean[start:start + CHUNK_SIZE] for start in range(0, len(clean), step) if clean[start:start + CHUNK_SIZE]]


def lire_manifeste(path: Path = MANIFEST) -> list[dict]:
    """Refuse un document sans provenance, famille ou droit explicitement autorisé."""
    requis = {"path", "source_url", "rights", "family", "equipment", "version", "access"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not requis.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonnes obligatoires du manifeste : {', '.join(sorted(requis))}")
        documents = []
        for row in reader:
            row = {key: (value or "").strip() for key, value in row.items()}
            if not all(row[key] for key in requis):
                raise ValueError(f"Entrée de manifeste incomplète : {row.get('path', '')}")
            if row["rights"] not in ALLOWED_RIGHTS:
                raise ValueError(f"Droit non autorisé pour l'indexation dérivée : {row['rights']}")
            if row["family"] not in {"moteurs_electriques", "pompes"}:
                raise ValueError(f"Famille inconnue : {row['family']}")
            pdf = Path(row["path"])
            if not pdf.is_file() or pdf.suffix.lower() != ".pdf":
                raise ValueError(f"PDF absent ou extension invalide : {pdf}")
            documents.append({**row, "file": pdf, "sha256": checksum(pdf)})
    if len(documents) != len({d["sha256"] for d in documents}):
        raise ValueError("Le manifeste contient des documents identiques (SHA-256 dupliqué).")
    return documents


def extraire_pages(pdf: Path) -> list[dict]:
    """Extrait texte/tableaux/figures et OCRise seulement les pages quasi vides."""
    from PIL import Image
    import pytesseract

    pages = []
    with fitz.open(pdf) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            ocr = False
            if len(text) < 40:
                try:
                    pixmap = page.get_pixmap(dpi=200, alpha=False)
                    image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                    text = pytesseract.image_to_string(image, lang="eng+fra").strip()
                    ocr = bool(text)
                except Exception as error:
                    raise RuntimeError("OCR nécessaire mais Tesseract (eng+fra) n'est pas disponible.") from error
            tables = []
            try:
                for table in page.find_tables().tables:
                    markdown = table.to_markdown().strip()
                    if markdown:
                        tables.append(markdown)
            except Exception:
                pass
            figures = []
            for index, image_info in enumerate(page.get_images(full=True)):
                extracted = document.extract_image(image_info[0])
                if extracted["width"] < 80 or extracted["height"] < 80:
                    continue
                figures.append({"bytes": extracted["image"], "ext": extracted["ext"], "index": index})
            for index, box in enumerate(page.cluster_drawings()):
                if box.width >= 100 and box.height >= 100:
                    pixmap = page.get_pixmap(clip=box, dpi=144, alpha=False)
                    figures.append({"bytes": pixmap.tobytes("png"), "ext": "png", "index": 10000 + index})
            pages.append({"page": page_number, "text": text, "tables": tables, "figures": figures, "ocr": ocr})
    return pages


def _clients():
    if not C.MINIO_SECRET_KEY:
        raise RuntimeError("MINIO_ROOT_PASSWORD doit être défini via .env.")
    minio = Minio(C.MINIO_ENDPOINT, C.MINIO_ACCESS_KEY, C.MINIO_SECRET_KEY, secure=C.MINIO_SECURE)
    qdrant = QdrantClient(url=C.QDRANT_URL, api_key=C.QDRANT_API_KEY, timeout=30)
    return minio, qdrant


def _collection(client: QdrantClient, name: str, size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(name, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
        client.create_payload_index(name, "family", models.PayloadSchemaType.KEYWORD)
        client.create_payload_index(name, "sha256", models.PayloadSchemaType.KEYWORD)


def _deja_indexe(qdrant: QdrantClient, digest: str) -> bool:
    """Reprise idempotente : saute un document seulement si texte et figures sont présents."""
    filtre = models.Filter(must=[models.FieldCondition(
        key="sha256", match=models.MatchValue(value=digest))])
    texte = qdrant.count(C.QDRANT_COLLECTION_TEXT, count_filter=filtre, exact=True).count
    figures = qdrant.count(C.QDRANT_COLLECTION_IMAGES, count_filter=filtre, exact=True).count
    return texte > 0 and figures > 0


def ingerer_document(row: dict, minio: Minio, qdrant: QdrantClient, text_model, clip_model) -> dict:
    pdf: Path = row["file"]
    digest = row["sha256"]
    object_name = f"{digest}/{pdf.name}"
    minio.fput_object(C.MINIO_BUCKET_DOCUMENTS, object_name, str(pdf), content_type="application/pdf",
                      metadata={"sha256": digest, "source-url": row["source_url"], "rights": row["rights"]})
    pages = extraire_pages(pdf)
    text_points, image_inputs = [], []
    for page in pages:
        page_texts = ([page["text"]] if page["text"] else []) + page["tables"]
        for part_index, source_text in enumerate(page_texts):
            for chunk_index, chunk in enumerate(decouper(source_text)):
                payload = {"text": chunk, "document": pdf.name, "page": page["page"],
                           "family": row["family"], "equipment": row["equipment"],
                           "version": row["version"], "rights": row["rights"],
                           "access": row["access"], "source_url": row["source_url"],
                           "sha256": digest, "object_name": object_name,
                           "ocr": page["ocr"], "part": part_index}
                key = f"{digest}:{page['page']}:text:{part_index}:{chunk_index}"
                text_points.append((uuid.uuid5(NAMESPACE, key), chunk, payload))
        for figure in page["figures"]:
            image_id = f"{digest[:16]}_p{page['page']}_fig{figure['index']}.{figure['ext']}"
            image_path = Path(C.IMG_DIR) / image_id
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(figure["bytes"])
            payload = {"image_path": str(image_path), "document": pdf.name, "page": page["page"],
                       "family": row["family"], "equipment": row["equipment"],
                       "version": row["version"], "rights": row["rights"],
                       "access": row["access"], "source_url": row["source_url"],
                       "sha256": digest, "object_name": object_name}
            point_id = uuid.uuid5(NAMESPACE, f"{digest}:{page['page']}:image:{figure['index']}")
            image_inputs.append((image_path, point_id, payload))
    if text_points:
        vectors = text_model.encode([point[1] for point in text_points], normalize_embeddings=True,
                                    show_progress_bar=False, batch_size=8).tolist()
        qdrant.upsert(C.QDRANT_COLLECTION_TEXT, points=[
            models.PointStruct(id=str(point[0]), vector=vector, payload=point[2])
            for point, vector in zip(text_points, vectors)
        ])
    if image_inputs:
        from PIL import Image
        for start in range(0, len(image_inputs), 16):
            batch = image_inputs[start:start + 16]
            images = []
            for image_path, _, _ in batch:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image.thumbnail((512, 512))
                    images.append(image)
            vectors = clip_model.encode(images, normalize_embeddings=True, show_progress_bar=False,
                                        batch_size=8).tolist()
            image_points = [models.PointStruct(id=str(point_id), vector=vector, payload=payload)
                            for (_, point_id, payload), vector in zip(batch, vectors)]
            qdrant.upsert(C.QDRANT_COLLECTION_IMAGES, points=image_points)
    return {"document": pdf.name, "sha256": digest, "pages": len(pages),
            "ocr_pages": sum(page["ocr"] for page in pages),
            "chunks": len(text_points), "figures": len(image_points), "minio_object": object_name}


def main() -> None:
    rows = lire_manifeste(Path(sys.argv[1]) if len(sys.argv) > 1 else MANIFEST)
    minio, qdrant = _clients()
    _collection(qdrant, C.QDRANT_COLLECTION_TEXT, 1024)
    _collection(qdrant, C.QDRANT_COLLECTION_IMAGES, 512)
    text_model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    clip_model = SentenceTransformer(C.CLIP_MODEL, device="cpu")
    results = []
    for row in rows:
        if _deja_indexe(qdrant, row["sha256"]):
            results.append({"document": row["file"].name, "sha256": row["sha256"], "status": "déjà indexé"})
            continue
        results.append(ingerer_document(row, minio, qdrant, text_model, clip_model))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
