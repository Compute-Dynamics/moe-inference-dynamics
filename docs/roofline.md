# Modèle roofline — OLMoE-1B-7B-0125-4bit sur M3 Pro 18 Go

Reproduire : `uv run python scripts/weight_bytes.py`, `scripts/bandwidth.py`, `scripts/flops.py`, `scripts/roofline.py`.
Toutes les valeurs ci-dessous sont **mesurées** (fichiers `results/*.json`), pas supposées.

## Entrées mesurées

| Grandeur | Valeur | Source |
|---|---|---|
| Octets par expert et par couche (gate+up+down, poids u32 + scales + biases fp16, groupe 64) | 3 538 944 o (3,54 Mo) | `weight_bytes_olmoe.json` |
| Experts, total (64 × 16) | 3 624 Mo (93 % du modèle) | idem |
| Attention (16 couches) | 151,1 Mo | idem |
| lm_head (non lié à l'embedding) | 57,95 Mo | idem |
| Routeur (16 × 2048 × 64, fp16) | 1,18 Mo | idem |
| Cache KV par token de contexte (16 couches × K,V × 2048 × fp16) | 131 072 o | config |
| Bande passante, lecture en flux (réduction sur 2 Gio) | **136,3 Go/s** | `bandwidth.json` |
| Bande passante, matvec 4 bits 8192×2048 | 129,0 Go/s | idem |
| Bande passante, matvec 4 bits à la forme d'un expert (1024×2048) | **111,2 Go/s** | idem |
| Calcul, matmul 4 bits 512×2048×8192 | **4,94 TFLOP/s** | `flops.json` |
| Calcul, matmul 4 bits à la forme d'un expert 512×2048×1024 | 3,56 TFLOP/s | idem |

Remarque : 136 Go/s représente 91 % des 150 Go/s annoncés par Apple. C'est le plafond retenu.

## Octets lus par token (decode, batch 1, contexte c)

```
octets = 210,4 Mo (attention + routeur + lm_head + normes)
       + 16 couches × 8 experts × 3,54 Mo = 453,0 Mo
       + c × 0,131 Mo (cache KV)
       ≈ 663 Mo + 0,131 Mo·c
```

| contexte | Mo/token | plafond (136 Go/s) | modèle « qmv » (experts à 111 Go/s) |
|---|---|---|---|
| 128 | 680 | 200 tok/s (5,0 ms) | 174 tok/s (5,7 ms) |
| 512 | 731 | 187 tok/s | 164 tok/s |
| 2048 | 932 | 146 tok/s | 132 tok/s |

## Decode à batch B : deux modèles concurrents (voir `kernel_reading.md`)

- **« pairs »** (ce que prédit la lecture du code MLX pour B < 32) : chaque paire (token, expert) relit l'expert → 8·B lectures d'expert par couche. Débit quasi plat : 200 → 286 tok/s de B=1 à B=32 (ctx 128).
- **« union »** (déduplication idéale, routage uniforme) : on lit l'union des experts touchés, E[|∪|] = 64·(1−(56/64)^B). Débit : 200 → 1010 tok/s à B=32.

L'écart entre ces deux courbes **est** la question d'EXP-006 et EXP-007.

## Prefill (une séquence de L tokens)

Point de bascule (ridge) mesure → calcul : **L ≈ 59 tokens**. Au-delà, le prefill est limité par le calcul : plafond ≈ 2 100 tok/s (2 × 1,18 G paramètres actifs × L / 4,94 TFLOP/s). Ce plafond est optimiste, car il exclut l'attention quadratique et la faible taille des matmuls par expert (≈ L/8 lignes chacun).

## Limites du modèle

- Ne compte ni le lancement des noyaux (≈ 20 noyaux × 16 couches par token) ni l'overhead Python.
- Suppose un routage uniforme pour le modèle « union » ; la spécialisation réelle réduit l'union (mesuré en EXP-007).
- Ne modélise pas le cache de dernier niveau (SLC) du GPU, qui peut absorber des relectures du même expert.
