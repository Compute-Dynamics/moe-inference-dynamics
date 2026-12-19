# Résultats — état au 2026-12-19

Pré-enregistrement : `docs/preregistration.md` (commit `1e4dfed`, antérieur à toute mesure).
**Toutes les mesures ont été faites sur batterie** (36 % → 11 %), sans `powermetrics` (pas de sudo) : la fréquence GPU n'est donc pas connue. Le monitoring par `ioreg` et `pmset` indique un GPU utilisé à 96-98 % et aucune alerte thermique.

## Choix techniques tranchés par prototype (`results/proto/hooks.json`)

| Choix | Options testées | Observé | Recommandation |
|---|---|---|---|
| Méthode de capture | monkeypatch du bloc MoE / wrapper sur `gate` | NLL identique au bit près (2,740448 dans les 3 cas) ; 128 tokens générés identiques dans les 8 conditions ; surcoût dans le bruit (IC qui se recouvrent) ; le top-k recalculé hors ligne depuis les logits de gate ne coïncide qu'à 99,97 % | **monkeypatch** : il enregistre les indices réellement utilisés |
| Chronométrage | synchrone (`mx.eval` à chaque token) / pipeliné (`async_eval`) | 140 contre 162 tok/s : le mode synchrone expose ≈ 1 ms de construction du graphe CPU par token | **pipeliné** pour les débits, **synchrone** pour l'attribution des coûts |
| Répétitions | 5 | IC 95 % ≈ ±1 % en pipeliné, ±4 à 8 % en synchrone | 5 suffit en pipeliné ; passer à 10 en synchrone |
| Taille des documents | 2048 / 512 tokens max | à 2048 : seulement 16 documents arXiv | 512 (64 à 167 documents par domaine) |

## EXP-001 Baseline — `results/runtime_baseline/olmoe.json`

| Hypothèse | Prédit | Mesuré | Verdict |
|---|---|---|---|
| H1a decode batch 1, ctx 128 | 110 à 175 tok/s | **160,5 tok/s** [134,6 ; 164,4] = 92 % du modèle qmv, 80 % du plafond physique | **confirmée** |
| H1b pente du contexte | ≈ 1,0 µs/token | **1,06 µs/token** (6,23 ms à ctx 128 → 8,26 ms à 2048) | **confirmée** |
| H1c prefill | plafond entre 800 et 2 100 tok/s, < +30 % de 512 à 2048 | **1 880 tok/s** (90 % du plafond de calcul) ; +4 % de 512 à 2048 ; bascule entre 64 et 256 tokens | **confirmée** |

Le roofline explique le decode et le prefill à 10 % près. Les 8 % restants en decode correspondent à l'overhead de dispatch (≈ 20 noyaux × 16 couches).

## EXP-002 Activation — `results/expert_activation/`

| Hypothèse | Prédit | Mesuré | Verdict |
|---|---|---|---|
| H2a code, arxiv > c4 (spécialisation max) | ≥ 12/16 couches | code : **16/16** ; arxiv : **15/16** | **confirmée** (réplique le §5.3 du papier) |
| H2b un expert > 50 % sur code ou arxiv | oui | arxiv, couche 15, expert 17 : **87 %** ; code, couche 5 : 86 %. Hors pré-enregistrement : math 98 % (couche 9), wiki_fr **98 %** (couche 8) | **confirmée** |
| H2c accord prefill/decode | ≥ 99 % | **99,75 à 99,86 %** | **confirmée** |
| H2d co-activation faible | médiane ≈ 11 %, < 1 % des paires > 50 % | médiane 5,3 à 9,2 % ; **1,9 %** des paires > 50 % (0,1 % en couche 1 ; 3,6 % en couche 10) ; certaines paires à 100 % | **réfutée** sur le seuil de 1 %. Les paires fortes se concentrent dans les couches profondes |
| H2e spécialisation par vocabulaire croissante avec la profondeur | ρ > 0,5 | ρ = 0,26 (p = 0,32) : forte hausse de la couche 0 (39 %) à la couche 2 (60 %), puis plateau autour de 50-58 % | **réfutée**. Attention : ma métrique (concentration max par token, moyennée sur les tokens) n'est pas exactement celle du papier (moyenne par expert) |

Contrôle comptable : 25 165 824 activations = 6 × 64 × 512 × 8 × 16. **OK.**

## EXP-003 Déséquilibre — `results/expert_load_imbalance/`

| Hypothèse | Prédit | Mesuré | Verdict |
|---|---|---|---|
| H3a c4 équilibré | max/moyenne ≤ 2 dans ≥ 14/16 couches ; entropie ≥ 0,95 | entropie **0,980** ✓, mais max/moyenne ≤ 2 dans seulement **3/16** couches | **réfutée** : la distribution est globalement uniforme, mais un expert chaud par couche reçoit plus de 2 fois la moyenne |
| H3b domaines spécialisés | ≥ 3 sur ≥ 4 couches | ≥ 3 sur : code 16, math 16, wiki_fr 16, arxiv 14, wiki_en 7 (c4 : 2) | **confirmée** |
| H3c fenêtre de 64 tokens plus déséquilibrée | Gini fenêtre ≥ 2 × Gini corpus | ratio 1,15 à 2,19 (seul c4 ≥ 2) ; contre le témoin par permutation : 1,06 à 1,70 | **réfutée** sur le seuil de 2 ×, mais l'excès de concentration temporelle est réel et significatif face au témoin |

## EXP-004 Localité (simulation) — `results/expert_temporal_locality/simulation.json`

| Hypothèse | Prédit | Mesuré | Verdict |
|---|---|---|---|
| H4a recouvrement avec le token précédent | 25 à 50 % | **37 à 47 %** (code et math 46-47 %, c4 37 %) ; texte généré : 38 à 46 % | **confirmée** |
| H4b LRU, C=16 | ≥ 40 % | **53 à 67 %** | **confirmée** |
| H4b LRU, C=32 | ≥ 65 % | **77 à 88 %** | **confirmée** |
| H4b Belady − LRU, C=16 | ≥ 10 points | **11 à 15 points** | **confirmée** |
| H4b LFU ≥ LRU aux petites capacités | oui | oui, dans 6/6 domaines | **confirmée** |
| H4c vrai cache SSD | — | **non exécuté** (batterie) ; script prêt : `scripts/expert_cache_ssd.py` | en attente |

Distance de réutilisation médiane : **2 à 3 tokens** ; 89 à 92 % des réutilisations surviennent dans les 16 tokens. Un cache **statique** (experts les plus fréquents, profilés hors ligne) est nettement moins bon qu'un LRU dynamique sur les domaines généralistes : c4, C=16, 23 % contre 53 %.

**Recommandation (politique de cache, tranchée par simulation)** : **LFU par séquence** (+2 à 5 points sur LRU de C=12 à 24, sans connaissance du futur). Belady montre qu'il reste 10 à 15 points accessibles à un prédicteur ; un préchargement guidé par le routeur de la couche suivante est la piste naturelle.

## Non exécutés (batterie à 11 %) — scripts prêts

| Exp. | Script | Remarque |
|---|---|---|
| EXP-005, 006, 007 | `scripts/routing_sparsity_batch_timing.py`, puis `scripts/analyze_timing.py` ; `scripts/routing_overhead_micro.py` | première tentative plantée (bug d'enregistrement pendant le prefill, corrigé) ; seconde arrêtée volontairement après 1/5 répétitions |
| EXP-004 H4c | `scripts/expert_cache_ssd.py` | écrit 3,6 Go dans `data/experts.bin` |
| EXP-008 | `scripts/workload_interference.py` | — |
| Comparateur dense | `uv run python -m scripts.runtime_baseline models/OLMo-2-0425-1B-4bit` | — |
