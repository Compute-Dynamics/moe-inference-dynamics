# Ce que le noyau MoE de MLX lit réellement en mémoire

Versions : mlx 0.33.0, mlx-lm 0.32.2. Sources lues : `mlx_lm/models/olmoe.py`, `mlx_lm/models/switch_layers.py`,
`mlx/backend/metal/quantized.cpp` (tag v0.33.0, `GatherQMM::eval_gpu`, l. 2711+).

## Chemin d'exécution d'une couche MoE

`OlmoeSparseMoeBlock.__call__` :
1. `router_logits = gate(x_flat)` : matmul (T×2048)·(2048×64), fp16, non quantifié (1,18 Mo pour 16 couches).
2. `softmax(precise=True)` sur 64 logits, puis `argpartition(-p, kth=7)[:, :8]` : les 8 indices **ne sont pas triés par score**.
3. `scores = take_along_axis(p, indices)` ; `norm_topk_prob=False`, donc les scores ne sont **pas** renormalisés à 1.
4. `SwitchGLU(x, indices)` : up, gate, swiglu, down, chacun via `mx.gather_qmm`.
5. `(y * scores).sum(-2)`.

Dans `SwitchGLU`, `do_sort = indices.size >= 64`, soit T·8 ≥ 64, donc **T ≥ 8 tokens**. Le tri regroupe les paires (token, expert) par expert (`argsort` + gather de x, puis scatter inverse).

## Dispatch de `GatherQMM::eval_gpu`

Avec ici M = 1 (x est étendu en `(..., 1, 1, D)`) et B = nombre de paires (token, expert) = 8T :

| Condition | Noyau | Lecture des poids |
|---|---|---|
| `M==1 && B>=16 && right_sorted && B/E >= 4` (E=64 → **B ≥ 256 → T ≥ 32**) | `gather_qmm_rhs` | Les paires triées d'un même expert partagent une tuile : chaque expert touché est lu **une fois** (≈ union). |
| sinon, `M >= vector_limit` | `gather_qmm` | Non atteint ici (M=1). |
| sinon (transpose) | `gather_qmv` | **Un matvec par paire** : chaque paire lit la matrice complète de son expert. |

## Conséquences (hypothèses testées en EXP-006/007)

- **Decode batch 1** (T=1, 8 paires) : `gather_qmv` non trié ; 8 experts distincts lus une fois chacun. Lecture = 8 experts × 16 couches = 453 Mo. Aucun gaspillage.
- **Decode batch 2 à 7** : `gather_qmv` non trié ; si deux tokens choisissent le même expert, celui-ci est lu **deux fois** depuis la DRAM, sauf si le SLC absorbe la seconde lecture (l'expert pèse 3,5 Mo ; les 8T matvecs s'exécutent dans le même dispatch et peuvent se chevaucher).
- **Decode batch 8 à 31** : trié, mais toujours `gather_qmv` (B/E < 4) ; le tri rend les relectures du même expert **adjacentes dans le temps**, ce qui favorise les succès SLC, sans déduplication garantie.
- **Decode batch ≥ 32 et prefill ≥ 32 tokens** : `gather_qmm_rhs` ; l'expert est lu environ une fois par couche.

**Prédiction** : temps d'une étape ≈ linéaire en 8T pour T < 32 (modèle « pairs »), puis rupture de pente à T = 32. Le modèle « union » ne devrait être approché qu'à partir de T ≥ 32. Une forte influence du SLC donnerait une courbe entre les deux. EXP-007 tranche.

Pour un MoE 422B déchargé en mémoire secondaire, ceci signifie que la déduplication des experts entre requêtes doit être **explicite**, car le noyau ne la fait pas en dessous d'environ 4 tokens par expert.
