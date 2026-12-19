# Pré-enregistrement des expériences EXP-001 à EXP-008

Rédigé **avant** toute mesure d'expérience (seuls les microbenchmarks roofline ont été exécutés).
Toute modification ultérieure de ce fichier passe par un commit séparé, avec sa justification.
Les chiffres prédits proviennent de `docs/roofline.md` et `docs/kernel_reading.md`.

Modèle : `mlx-community/OLMoE-1B-7B-0125-4bit`. Le papier OLMoE analyse la version **0924** : les identifiants d'experts ne sont pas comparables, seules les tendances le sont.
Machine : M3 Pro (6P+6E, GPU 18 cœurs), 18 Go, mlx 0.33.0, mlx-lm 0.32.2.

## Règles communes

- Préchauffage : 2 runs non mesurés par condition. Ordre des conditions **entrelacé et aléatoire** (graine fixée et consignée). **≥ 5 répétitions**.
- Statistique principale : médiane, IC 95 % par bootstrap (10 000 rééchantillonnages).
- Prefill et decode **toujours séparés**. Chaque token décodé est horodaté après `mx.eval`.
- Contexte système consigné à chaque run : alimentation (secteur ou batterie), `pmset -g therm`, utilisation GPU (`ioreg`). `powermetrics` (fréquence GPU, puissance) uniquement si `sudo -n` est disponible.
- Instrumentation : la perplexité doit être identique avec et sans hooks (|Δ| relatif < 1e-4) ; son surcoût est mesuré et rapporté.
- Contrôle comptable : somme des activations = tokens × 8 × 16, à chaque capture.
- Domaines (choix **provisoire**, à valider par l'utilisateur) : `code`, `arxiv`, `math`, `wiki_en`, `c4` (web générique), `wiki_fr`. Les données sont stockées par domaine ; toute pondération se fait a posteriori.

---

## EXP-001 — Baseline

- **H1a.** Le decode à batch 1 est limité par la bande passante mémoire. **Prédit** : 110 à 175 tok/s à un contexte de 128 (modèle qmv : 174) ; point central ≈ 140 tok/s. **Réfuté si** > 200 tok/s (dépasse le plafond physique, donc bug de mesure) ou < 87 tok/s (< 50 % du modèle : un autre facteur, dispatch ou CPU, domine).
- **H1b.** Le coût du contexte vient de la lecture du KV. **Prédit** : pente ≈ 1,0 µs par token de contexte (0,131 Mo / 136 Go/s). **Réfuté si** la pente dépasse 3 µs.
- **H1c.** Le prefill devient limité par le calcul au-delà d'environ 60 tokens. **Prédit** : le débit croît jusqu'à L ≈ 64-128 puis plafonne entre 800 et 2 100 tok/s. **Réfuté si** > 2 100 tok/s, ou si le débit croît encore de plus de 30 % entre L=512 et L=2048.

## EXP-002 — Activation des experts

- **H2a (réplication du papier §5.3).** Les domaines spécialisés concentrent davantage l'usage des experts que le web générique. **Prédit** : la spécialisation maximale par couche (fraction des tokens du domaine routés vers l'expert le plus sollicité) est plus élevée pour `code` et `arxiv` que pour `c4` dans ≥ 12 couches sur 16. **Réfuté si** < 9 couches.
- **H2b.** Au moins un couple (expert, couche) dépasse 50 % de spécialisation (4 × l'uniforme de 12,5 %) pour `code` ou `arxiv`.
- **H2c (contrôle).** Pour les mêmes tokens, le routage en prefill et en decode coïncide : recouvrement des ensembles top-8 ≥ 99 %.
- **H2d (réplication §5.2).** La co-activation est faible. **Prédit** : médiane de co-activation des paires ≈ uniforme (7/63 ≈ 11 %), et moins de 1 % des paires au-dessus de 50 %.
- **H2e (réplication §5.4).** La spécialisation par vocabulaire (k=1, token d'entrée) augmente avec la profondeur : ρ de Spearman(couche, spécialisation) > 0,5.

## EXP-003 — Déséquilibre de charge

- **H3a.** Sur `c4`, la perte d'équilibrage d'entraînement tient : ratio max/moyenne ≤ 2,0 dans ≥ 14 couches sur 16, entropie normalisée moyenne ≥ 0,95.
- **H3b.** Sur les domaines spécialisés (`code`, `math`, `arxiv`), le déséquilibre est plus fort : ratio max/moyenne ≥ 3 dans au moins 4 couches pour au moins un domaine.
- **H3c.** Le déséquilibre **à l'échelle d'une fenêtre** (64 tokens consécutifs) est bien plus fort que sur le corpus entier : Gini médian par fenêtre ≥ 2 × le Gini du corpus. C'est ce qui compte pour un cache.

## EXP-004 — Localité temporelle (livrable clé pour 422B)

- **H4a.** Les tokens consécutifs réutilisent leurs experts au-delà du hasard. **Prédit** : |S_t ∩ S_{t−1}| / 8 entre 25 % et 50 % (hasard : 12,5 %). **Réfuté si** ≤ 15 %.
- **H4b.** Courbes de taux de succès par couche, en fonction de la capacité C (en experts par couche) : à C=16 (25 %), LRU ≥ 40 % ; à C=32, LRU ≥ 65 %. Belady dépasse LRU d'au moins 10 points à C=16. LFU (fréquences cumulées) ≥ LRU aux petites capacités sur les flux mono-domaine.
- **H4c (validation du simulateur).** Un vrai cache (experts sur SSD lus sans cache de pages via `F_NOCACHE`, slots en mémoire unifiée) reproduit **exactement** le taux de succès simulé sur la même trace (rejeu déterministe), avec des logits identiques au modèle de référence. Le modèle de temps `t_token = t_base + misses × t_miss` (t_miss mesuré par microbenchmark de lecture SSD) prédit le temps mesuré à ±20 %.

## EXP-005 — Coût du routage

- **H5a.** Le routeur (matmul de gate, softmax, argpartition, take) coûte < 3 % du temps d'une étape de decode à batch 1. **Réfuté si** > 10 %.
- **H5b.** Le dispatch (tri, gather, scatter, pondération) coûte < 10 % à batch 1 (aucun tri : T < 8) et augmente à partir de T ≥ 8.
- **H5c.** En top-1 forcé, le temps d'étape tombe vers le plancher « partagé » : **prédit** ≈ 2,1 ms + overhead ≈ 3 à 4 ms (contre ≈ 7 ms en top-8). Le routage aléatoire à batch 1 coûte le même temps que le routage appris (±5 %), car le nombre d'experts lus est identique.

## EXP-006 — Sparsité computationnelle

- **H6a.** Avec les 64 experts actifs (variante dense), la lecture des experts est 8 × plus grande. **Prédit** : ≈ 34 ms par token (≈ 29 tok/s). La sparsité accélère donc le decode d'un facteur 4,5 à 6.
- **H6b.** Comparé au dense OLMo-2-1B (≈ 800 Mo lus par token, contre 663 Mo pour OLMoE), le ratio de débit decode OLMoE / OLMo-2 se situe entre 0,9 et 1,25 (rapport d'octets : 1,2 ; l'overhead MoE réduit l'avantage).
- **H6c.** Le gain de sparsité **disparaît** avec le batch, faute de déduplication par MLX en dessous de 32 tokens : le débit d'OLMoE gagne ≤ 1,6 × de B=1 à B=16, tandis que celui d'OLMo-2 gagne ≥ 4 ×.

## EXP-007 — Batching

- **H7a.** Pour T < 32, le temps d'étape suit le modèle « pairs » (linéaire en 8T) plutôt que « union ». **Prédit** : tok/s à B=16 dans ±30 % du modèle pairs (233 tok/s), et à moins de 60 % du modèle union (496 tok/s). Rupture de pente à B=32 : tok/s(B=32) ≥ 1,5 × tok/s(B=16).
- **H7b.** L'union réelle des experts touchés est inférieure à la prédiction uniforme pour un batch mono-domaine (spécialisation), et proche pour un batch mélangé.

## EXP-008 — Interférence

- **H8a.** Une charge GPU concurrente (autre processus MLX en matmul continu) réduit le débit decode de 40 à 60 % (partage temporel du GPU).
- **H8b.** Un « hog » de bande passante CPU (copies NumPy en flux sur 6 threads) réduit le débit decode d'au moins 15 % (DRAM partagée). **Réfuté si** < 5 %.
- **H8c.** Une charge CPU de calcul pur (boucles entières sans mémoire, 6 threads) réduit le débit de < 10 % (seul le dispatch Python est touché).
