"""Construit une file de candidats sourcés; aucun label humain n'est créé ici.

Les questions viennent d'Ollama à partir d'un passage réel. Chaque question reçoit
un passage d'origine, un hard negative lexical et un negative de l'autre famille.
Les deux estimations automatiques sont exportées séparément; `relevance` reste vide.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

QDRANT = "http://localhost:6333"
COLLECTION = "maintidoc_text"
API_KEY = "maintidoc-local-qdrant-key"
OLLAMA = "http://localhost:11434/api/generate"
TOKEN = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)


def _request(url: str, body: dict | None = None, headers: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"Service Ollama/Qdrant HTTP {error.code}: {detail[:500]}") from error


def lire_passages() -> list[dict]:
    points, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": True, "with_vectors": False}
        if offset is not None:
            body["offset"] = offset
        result = _request(f"{QDRANT}/collections/{COLLECTION}/points/scroll", body,
                          {"api-key": API_KEY, "Content-Type": "application/json"})["result"]
        points.extend(result["points"])
        offset = result.get("next_page_offset")
        if offset is None:
            break
    return [p["payload"] | {"passage_id": str(p["id"])} for p in points
            if (p.get("payload") or {}).get("text", "").strip()]


def questions_ollama(passage: str, model: str, count: int) -> list[str]:
    questions = []
    # Certains passages amènent Qwen à ne renvoyer qu'un élément malgré la liste demandée.
    # On récupère alors les questions restantes une par une au lieu d'abandonner le corpus.
    for attempt in range(6):
        missing = count - len(questions)
        if missing <= 0:
            break
        prompt = (f"Génère exactement {missing} question(s) naturelle(s) et différente(s) en français. "
                  "Chaque question doit être answerable uniquement par le passage. N'ajoute aucun fait et ne réponds pas. "
                  'Retourne un objet JSON avec la clé questions et une liste de questions.\nPASSAGE:\n' + passage[:1800])
        try:
            result = _request(OLLAMA, {"model": model, "prompt": prompt, "format": "json", "stream": False,
                                       "options": {"temperature": 0.5 + attempt * 0.08,
                                                   "top_p": 0.9, "repeat_penalty": 1.15,
                                                   "num_predict": max(140, missing * 45)}})
        except RuntimeError:
            continue
        raw = result.get("response", "")
        try:
            parsed = json.loads(raw)
            values = parsed.get("questions", []) if isinstance(parsed, dict) else parsed
        except json.JSONDecodeError:
            values = [line.strip(" -*0123456789.)\t\"") for line in raw.splitlines()]
        for value in values if isinstance(values, list) else []:
            if isinstance(value, dict):
                value = value.get("question", "")
            question = re.sub(r"\s+", " ", str(value)).strip().strip('"')
            if len(question) >= 12 and len(question) <= 300:
                normalized = question.casefold()
                if not any(normalized == prior.casefold() for prior in questions):
                    questions.append(question if question.endswith("?") else question + " ?")
                    if len(questions) >= count:
                        break
    # Une réponse partielle reste exploitable : l'appelant passe alors à un autre
    # passage source au lieu de perdre toute la génération.
    return questions[:count]


def lexical_score(question: str, passage: str) -> int:
    query = set(t.casefold() for t in TOKEN.findall(question))
    words = set(t.casefold() for t in TOKEN.findall(passage))
    if not query:
        return 0
    ratio = len(query & words) / len(query)
    return 3 if ratio >= .65 else 2 if ratio >= .4 else 1 if ratio >= .2 else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=300, help="Nombre de questions candidates")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--output", type=Path, default=Path("finetune/data/candidats_reranker.csv"))
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count doit être positif")
    passages = lire_passages()
    if len(passages) < 3:
        raise RuntimeError("Il faut au moins trois passages indexés pour créer des négatifs.")
    by_family: dict[str, list[dict]] = defaultdict(list)
    for passage in passages:
        by_family[passage.get("family", "inconnue")].append(passage)
    families = sorted(by_family)
    if len(families) < 2:
        raise RuntimeError("Les deux familles moteurs/pompes doivent être présentes.")
    # Un appel génère cinq questions à partir de chaque passage source pour réduire
    # le coût CPU sans réduire le nombre final de paires candidates.
    questions_par_passage = 3
    source_count = (args.count + questions_par_passage - 1) // questions_par_passage
    sources = sorted(passages, key=lambda p: hashlib.sha256(p["passage_id"].encode()).hexdigest())
    if len(sources) < source_count:
        raise RuntimeError(f"Seulement {len(sources)} passages sources distincts disponibles.")

    rows, seen_questions = [], set()
    split_by_doc = {doc: ("train", "validation", "test")[int(hashlib.sha256(doc.encode()).hexdigest(), 16) % 10 // 4]
                    for doc in {p.get("document", "") for p in passages}}
    for source in sources:
        if len(seen_questions) >= args.count:
            break
        questions = questions_ollama(source["text"], args.model, questions_par_passage)
        for question in questions:
            if len(seen_questions) >= args.count:
                break
            normalized = question.casefold()
            if normalized in seen_questions:
                continue
            seen_questions.add(normalized)
            family = source.get("family", "")
            same_family = [p for p in by_family[family] if p["passage_id"] != source["passage_id"]
                           and p.get("document") != source.get("document")]
            if not same_family:
                same_family = [p for p in by_family[family] if p["passage_id"] != source["passage_id"]]
            other_family = [p for f, group in by_family.items() if f != family for p in group]
            if not same_family or not other_family:
                continue
            q_tokens = set(t.casefold() for t in TOKEN.findall(question))
            hard = max(same_family, key=lambda p: len(q_tokens & set(t.casefold() for t in TOKEN.findall(p["text"]))))
            negative = other_family[int(hashlib.sha256(source["passage_id"].encode()).hexdigest(), 16) % len(other_family)]
            query_id = f"q{len(seen_questions):04d}"
            candidates = [(source, "source_candidate", 3), (hard, "hard_negative_candidate", 1),
                          (negative, "negative_candidate", 0)]
            for passage, role, proposed in candidates:
                rows.append({"query_id": query_id, "question": question,
                             "passage_id": passage["passage_id"], "passage": passage["text"],
                             "document": passage.get("document", ""), "page": passage.get("page", ""),
                             "split": split_by_doc.get(passage.get("document", ""), "train"),
                             "source_url": passage.get("source_url", ""), "sha256": passage.get("sha256", ""),
                             "rights": passage.get("rights", ""), "construction_role": role,
                             "auto_label": proposed, "independent_label": lexical_score(question, passage["text"]),
                             "relevance": "", "reviewer_1": "", "reviewer_2": ""})
    if len(seen_questions) < args.count:
        raise RuntimeError(f"Seulement {len(seen_questions)} questions uniques générées sur {args.count} demandées.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["query_id", "question", "passage_id", "passage", "document", "page", "split",
               "source_url", "sha256", "rights", "construction_role", "auto_label",
               "independent_label", "relevance", "reviewer_1", "reviewer_2"]
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"questions": len(seen_questions), "candidate_pairs": len(rows),
                      "unvalidated_human_labels": sum(not r["relevance"] for r in rows),
                      "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
