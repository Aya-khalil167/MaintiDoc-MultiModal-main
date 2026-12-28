# Activité pratique n°7 — Fine-tuning d'un VLM pour l'extraction de factures

Intégrée au projet MaintiDoc / SAV : un modèle vision-langage (Qwen2.5-VL-3B-Instruct) est affiné avec LoRA
pour lire l'image d'une facture et produire un JSON structuré.

## Données (`data/`)

| Fichier | Exemples |
|---------|----------|
| `train.jsonl` | 242 |
| `validation.jsonl` | 30 |
| `test.jsonl` | 30 |

Les 300 images (`images/facture_XXXXX.jpg`) ne sont pas versionnées (poids) ; 3 exemples sont dans `data/exemples/`.

Chaque ligne d'un `.jsonl` contient une image et le JSON attendu :

```json
{"image": "images/facture_00240.jpg",
 "label": {"numero": "FAC-2025-00240", "date": "2025-03-28", "date_echeance": "2025-05-12",
           "mode_paiement": "Virement", "devise": "MAD",
           "fournisseur": {"nom": "...", "adresse": "...", "ville": "..."},
           "client": {"nom": "...", "adresse": "...", "ville": "..."},
           "lignes": [{"designation": "...", "quantite": 2, "prix_unitaire_ht": 282.1, "montant_ht": 564.2}],
           "total_ht": 12445.4, "taux_tva": 20, "montant_tva": 2489.08, "total_ttc": 14934.48}}
```

## Méthode

- Modèle : `Qwen/Qwen2.5-VL-3B-Instruct`, entraîné sur Google Colab (GPU T4).
- LoRA (r=8, alpha=16, dropout 0.05) sur `q_proj` et `v_proj`, `SFTTrainer` avec `completion_only_loss=True`.
- Métriques : JSON strict, % de champs exacts, facture exacte, numéro exact, TTC exact, lignes exactes
  (avec normalisation des dates et des nombres avant comparaison).

## Contenu du dossier

- `colab_vlm_factures.ipynb` : notebook complet (baseline, entraînement, courbes, évaluation, prédictions).
- `resultats/` : courbes de loss, tableau avant/après, prédictions.
- `COMPTE_RENDU.md` : résultats, interprétation, difficultés, améliorations.
- L'adaptateur LoRA n'est pas versionné (`.gitignore`).
