"""Étape C – Classification de tickets avec le modèle fine-tuné (Qwen2.5-1.5B-Instruct + adaptateur LoRA).

À partir d'une description libre, renvoie {"categorie", "priorite", "bloquant"}.
Le modèle et l'adaptateur (finetune/adaptateur) viennent de l'activité pratique n°6.
"""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = os.getenv("FT_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_DIR = Path(os.getenv("FT_ADAPTER_DIR", ROOT / "finetune" / "adaptateur"))

# Identique au prompt système utilisé à l'entraînement (finetune/data/train.jsonl)
SYSTEM_PROMPT = (
    "Tu es un assistant de gestion de tâches. Classe la tâche de l'utilisateur et réponds uniquement "
    "avec un objet JSON valide, sans texte autour. Champs : categorie (developpement, bug, reunion, "
    "redaction, analyse_donnees, administratif, support_client, autre), priorite (haute, moyenne, basse), "
    "bloquant (true ou false)."
)

CATEGORIES = {"developpement", "bug", "reunion", "redaction", "analyse_donnees",
              "administratif", "support_client", "autre"}
PRIORITES = {"haute", "moyenne", "basse"}


@lru_cache(maxsize=1)
def _charger():
    """Chargement paresseux (torch/transformers/peft ne sont importés qu'au premier appel)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(f"Adaptateur introuvable : {ADAPTER_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(ADAPTER_DIR)).merge_and_unload()
    model.eval()
    return tokenizer, model


def _generer(description: str) -> str:
    import torch

    tokenizer, model = _charger()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": description}]
    texte = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    entree = tokenizer(texte, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        sortie = model.generate(**entree, max_new_tokens=64, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    return tokenizer.decode(sortie[0][entree["input_ids"].shape[1]:], skip_special_tokens=True)


def analyser_reponse(brut: str) -> dict:
    """Transforme la sortie brute du modèle en dict validé (valeurs autorisées uniquement)."""
    txt = brut.strip().replace("```json", "").replace("```", "").strip()
    try:
        d = json.loads(txt)
    except json.JSONDecodeError:
        d = None
    if not isinstance(d, dict):
        return {"valide": False, "brut": brut}
    ok = (d.get("categorie") in CATEGORIES and d.get("priorite") in PRIORITES
          and isinstance(d.get("bloquant"), bool))
    return {"categorie": d.get("categorie"), "priorite": d.get("priorite"),
            "bloquant": d.get("bloquant"), "valide": ok}


def classer(description: str, generer=_generer) -> dict:
    """Classe une description de problème. `generer` est injectable pour les tests."""
    return analyser_reponse(generer(description))


@tool
def classer_ticket(description: str) -> str:
    """Classe un problème de maintenance (catégorie, priorité, bloquant) avec le modèle fine-tuné LoRA.
    Renvoie un objet JSON. À utiliser pour préparer un ticket."""
    return json.dumps(classer(description), ensure_ascii=False)


if __name__ == "__main__":
    desc = " ".join(sys.argv[1:]) or "Le distributeur est à l'arrêt, plus aucune boisson ne sort"
    print(json.dumps(classer(desc), ensure_ascii=False, indent=2))