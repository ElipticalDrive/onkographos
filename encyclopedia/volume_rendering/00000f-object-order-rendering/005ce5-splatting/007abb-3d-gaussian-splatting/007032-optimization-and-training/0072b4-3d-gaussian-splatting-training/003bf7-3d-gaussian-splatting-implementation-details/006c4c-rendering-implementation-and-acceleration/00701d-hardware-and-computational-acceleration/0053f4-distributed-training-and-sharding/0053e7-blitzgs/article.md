# BlitzGS


## Overview
BlitzGS is a distributed 3D Gaussian Splatting framework that accelerates city-scale reconstruction by reducing the active Gaussian workload at system, model, and view levels [S1, unofficial]. It achieves near-order-of-magnitude training speedups over baselines like Momen.GS and CityGS-X while maintaining high reconstruction quality [S1, unofficial]. Unlike spatial block partitioning, BlitzGS uses index parity sharding to avoid cross-block redundancy and imbalanced shards without requiring a final merge step [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, a set of calibrated camera views, and $M$ GPUs [G].
*   **Output:** Rendered images for the training views and an optimized set of Gaussians [G].

**Data Structures:**
*   **Global Gaussian Set:** Partitioned into $M$ shards [S1, unofficial].
*   **Shard Storage:** Each GPU $m$ holds shard $\mathcal{G}^{(m)}$ containing approximately $N/M$ Gaussians [S1, unofficial].
*   **Tile Ownership:** The image plane is divided into tiles [S1, unofficial].
*   **Tile Assignment:** Each tile is assigned to a specific GPU owner [S1, unofficial].
*   **Importance Scores:** Per-Gaussian importance signals used for pruning, spawning gating, and view-level filtering [S1, unofficial].

**Numbered Steps:**

1.  **System-Level Sharding (Index Parity):**
    *   Partition the global index set $\{1, \dots, N\}$ into $M$ shards based on index parity [S1, unofficial]. Specifically, GPU $m$ stores Gaussians with indices $i$ such that $i \pmod M = m$.
    *   This ensures each GPU holds a balanced, scene-wide slice of the model, avoiding the spatial locality issues of block partitioning [S1, unofficial].
    *   Each GPU maintains its own optimizer state for its shard [S1, unofficial].

2.  **Model-Level Population Control:**
    *   **Importance Scoring:** Perform a lightweight pass to compute importance scores for each Gaussian [S1, unofficial]. This signal is used to prune redundant Gaussians that contribute negligibly to the loss [S1, unofficial].
    *   **Spawn Gating:** Before spawning new candidate Gaussians (e.g., from densification), evaluate a lightweight predictor [S1, unofficial]. If the candidate is predicted not to survive (low importance), withhold it from spawning [S1, unofficial]. This limits peak population [S1, unofficial].
    *   **Gradient Reweighting:** Use the importance signal to reweight density control gradients during optimization [S1, unofficial].

3.  **View-Level Filtering:**
    *   **Distance-Based LOD Gate:** For each camera, drop Gaussians that are too fine-grained (small covariance) for the current camera distance [S1, unofficial].
    *   **Importance-Based Mask:** Skip Gaussians with negligible cross-view contribution scores [S1, unofficial]. This trims the active set for each camera [S1, unofficial].

4.  **Distributed Rendering:**
    *   Each GPU $m$ projects only its local shard $\mathcal{G}^{(m)}$ to screen space [S1, unofficial].
    *   The image is tiled. Each tile is owned by a specific GPU.
    *   **Cross-GPU Exchange:** Perform a single all-to-all communication step [S1, unofficial]. Projected Gaussians are routed from their source GPU to the GPUs owning the tiles they cover [S1, unofficial].
    *   **Compositing:** Each GPU composites the pixels for its owned tiles using the received Gaussians and its local Gaussians [S1, unofficial].
    *   The final image is assembled from the tiles, identical to a single-GPU renderer on the full set [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blitzgs_train(gaussians, cameras, num_gpus, num_iterations):
    # 1. System-Level Sharding: Partition by index parity/modulo
    shards = {m: [g for i, g in enumerate(gaussians) if i % num_gpus == m] for m in range(num_gpus)}
    optimizers = {m: Optimizer(shards[m]) for m in range(num_gpus)}  # [G]

    for iteration in range(num_iterations):
        # 2. Model-Level Population Control
        # Importance scoring pass
        importance = {g.id: compute_importance(g, cameras) for g in gaussians}  # [G]
        # Prune redundant Gaussians
        gaussians = [g for g in gaussians if importance[g.id] > PRUNE_THRESH]
        # Spawn Gating
        candidates = generate_densification_candidates(gaussians)  # [G]
        valid = [c for c in candidates if predict_survival(c) > SPAWN_THRESH]  # [G]
        gaussians.extend(valid)
        # Reweight density control gradients
        grads = compute_gradients(gaussians, cameras)  # [G]
        grads = {k: v * importance.get(k, 1.0) for k, v in grads.items()}

        # 3. View-Level Filtering
        active_per_cam = {}
        for cam in cameras:
            # Distance-based LOD gate
            lod = [g for g in gaussians if g.covariance_scale > cam.distance * LOD_SCALE]
            # Importance-based mask
            active = [g for g in lod if importance[g.id] > CAM_IMPORTANCE_THRESH]
            active_per_cam[cam] = active

        # 4. Distributed Rendering
        projected = {m: project_to_screen(shards[m], cameras) for m in range(num_gpus)}  # [G]
        tiles = assign_tiles(cameras, num_gpus)  # [G]
        # Single all-to-all exchange
        received = {m: {t: [] for t in tiles[m]} for m in range(num_gpus)}
        for m in range(num_gpus):
            for pg in projected[m]:
                owner = tile_owner(pg, tiles)  # [G]
                received[owner][pg.tile].append(pg)

        images = {}
        for cam in cameras:
            img = zeros_like(cam.image)
            for tile in tiles[cam]:
                owner = tile.owner
                img[tile] = composite_tile(received[owner][tile], cam)  # [G]
            images[cam] = img

        # Update Gaussians
        for m in range(num_gpus):
            optimizers[m].step(grads, images)
```

**Parameters:**
*   **Hardware:** 4x NVIDIA A6000 GPUs [S1, unofficial].
*   **Sharding:** Index parity (even/odd) or modulo $M$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Importance scoring must be lightweight to avoid overhead [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Training time is significantly reduced. On the Rubble scene, BlitzGS trains in 39 minutes, compared to 5h 03min for Momen.GS and 4h 45min for CityGS-X [S1, unofficial].
*   **Memory Complexity:** Each GPU stores only $1/M$ of the Gaussians and optimizer state, reducing memory pressure [S1, unofficial].
*   **Measured Performance:**
    *   Residence scene: 38 minutes, PSNR 24.66 dB [S1, unofficial].
    *   Rubble scene: 39 minutes, PSNR 33.79 dB [S1, unofficial].
*   **Scaling:** Scales with GPU count $M$ as both storage and per-step compute are distributed [S1, unofficial].
*   **Strengths:** Near-order-of-magnitude speedup, high quality, no merge step required [S1, unofficial].
*   **Limitations:** Requires cross-GPU communication (all-to-all) per iteration. Relies on accurate importance scoring and survival prediction [S1, unofficial].

## Background
BlitzGS was introduced by Zhongtao Wang, Huishan Au, Yisong Chen, Meng Gai, Yilong Li, Fei Zhu, Mai Su, Haojie Jin, and Guoping Wang in 2026 [S1, unofficial]. It addresses the high cost of city-scale 3DGS training by unifying sharding, importance-based simplification, and LOD filtering [S1, unofficial].

## Sources
[S1] BlitzGS: City-Scale Gaussian Splatting at Lightning Speed, https://doi.org/10.48550/arXiv.2605.13794, fetched 2026-10-29 (unofficial)
