# SplatQ

Also called: SplatQ: Post-training Gaussian pruning via QUBO

## Overview
SplatQ is a post-training pruning framework for 3D Gaussian Splatting that addresses spatial quality imbalance and ignores joint deletion effects inherent in global Top-K selection methods [S1, unofficial]. It partitions Gaussians into size-limited blocks based on spatial and appearance similarity, allocates retention quotas to balance regional capacity, and uses a Quadratic Unconstrained Binary Optimization (QUBO) model to jointly select Gaussians within each block under a fixed global budget [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input:** A pretrained 3DGS scene representation $\mathcal{G} = \{G_i\}_{i=1}^N$ and a target retention count $K$ [S1, unofficial].
- **Output:** A pruned set of $K$ Gaussians $\mathcal{G}' \subset \mathcal{G}$ and their optimized attributes [S1, unofficial].

**Data Structures**
Each Gaussian $G_i$ is defined by its center $\boldsymbol{\mu}_i$, scale $s_i$, rotation quaternion $\mathbf{r}_i$, zeroth-order (DC) color coefficients $\mathbf{c}_i$, higher-order spherical harmonic coefficients $\mathbf{h}_i$, and opacity $o_i$ [S1, unofficial]. The algorithm uses:
- **Blocks:** A partition $\{C_b\}$ of the $N$ Gaussians, where each block $C_b$ contains at most $M$ members [S1, unofficial].
- **Response Matrix:** For each block $C_b$, a matrix $\mathbf{R}_b$ estimating individual deletion effects and pairwise interactions [S1, unofficial].
- **Quotas:** A scalar $K_b$ for each block $b$, representing the number of Gaussians to retain in that block, such that $\sum_b K_b = K$ [S1, unofficial].

**Steps**
1. **Partitioning:** Divide the $N$ Gaussians into blocks $\{C_b\}$ of size at most $M$ using a 3D grid and Morton ordering to group by spatial proximity and appearance similarity, avoiding quadratic all-pairs comparison cost [S1, unofficial].
2. **Opacity Response Modeling:** For each block $C_b$, compute the response matrix $\mathbf{R}_b$ by sampling pixels from multiple views to estimate how the rendered image changes when specific Gaussians are deleted [S1, unofficial].
3. **Budget Allocation:** Assign a retention quota $K_b$ to each block $b$ such that $\sum_b K_b = K$ [S1, unofficial]. Derive initial quotas from importance estimates derived from $\mathbf{R}_b$, then smooth the distribution to prevent the budget from concentrating in regions with consistently high scores, which causes spatial quality imbalance [S1, unofficial].
4. **Quadratic Selection:** For each block $C_b$, formulate a QUBO objective to select exactly $K_b$ Gaussians to retain [S1, unofficial]. The objective incorporates individual responses, pairwise interactions, and quota penalties to enforce the count $K_b$ [S1, unofficial]. Solve the QUBO using Simulated Annealing (SA) or a Coherent Ising Machine (CIM) to determine the binary retention vector for the block [S1, unofficial].
5. **Fine-tuning:** Fine-tune the attributes ($\boldsymbol{\mu}, s, \mathbf{r}, \mathbf{c}, \mathbf{h}, o$) of the retained Gaussians without changing their count to recover rendering quality lost during pruning [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import random

def splatq_prune(gaussians, target_count, max_block_size=32, num_views=10):
    N = len(gaussians)
    K = target_count
    M = max_block_size

    # Stage 1: Partitioning
    # Source specifies 3D grid and Morton ordering to group by spatial proximity and appearance.
    # Exact implementation details are not provided in the sources.
    morton_codes = [compute_morton(g.mu) for g in gaussians]
    sorted_indices = np.argsort(morton_codes)
    blocks = []
    for i in range(0, N, M):
        blocks.append([gaussians[j] for j in sorted_indices[i:i+M]])

    # Stage 2: Opacity Response Modeling
    response_matrices = []
    for block in blocks:
        size = len(block)
        R_b = np.zeros((size, size))
        orig_render = render_block(block)
        for i in range(size):
            block_i = [g for j, g in enumerate(block) if j != i]
            render_i = render_block(block_i)
            R_b[i, i] = compute_error(orig_render, render_i)
            for j in range(i + 1, size):
                block_ij = [g for k, g in enumerate(block) if k != i and k != j]
                render_ij = render_block(block_ij)
                error_ij = compute_error(orig_render, render_ij)
                R_b[i, j] = error_ij - R_b[i, i] - R_b[j, j]
                R_b[j, i] = R_b[i, j]
        response_matrices.append(R_b)

    # Stage 3: Budget Allocation
    # Derive initial quota from importance estimates and adjust distribution to reduce concentration risk.
    block_importances = [np.sum(np.abs(R)) for R in response_matrices]
    total_imp = np.sum(block_importances)
    raw_quotas = np.array(block_importances) / total_imp * K
    quotas = np.round(raw_quotas).astype(int)
    diff = K - np.sum(quotas)
    if diff > 0:
        indices = np.argsort(block_importances)[::-1]
        for i in range(diff): quotas[indices[i]] += 1
    elif diff < 0:
        indices = np.argsort(block_importances)
        for i in range(-diff): quotas[indices[i]] -= 1
    # Source mentions smoothing; exact algorithm not provided.
    quotas = np.maximum(quotas, 1)

    # Stage 4: Quadratic Selection
    selected_indices = []
    global_offset = 0
    for b_idx, block in enumerate(blocks):
        K_b = quotas[b_idx]
        R_b = response_matrices[b_idx]
        size = len(block)

        # Construct QUBO matrix Q incorporating individual responses, pairwise interactions, and quota penalties.
        # Exact coefficient mapping is not detailed in the sources.
        Q = np.zeros((size, size))
        for i in range(size):
            for j in range(size):
                Q[i, j] = R_b[i, j]
        # Add quota penalty lambda * (sum(x) - K_b)^2
        lam = 100.0
        for i in range(size):
            for j in range(size):
                Q[i, j] += 2 * lam if i != j else -2 * lam * K_b

        # Solve QUBO using Simulated Annealing (SA)
        x = np.zeros(size, dtype=int)
        keep_idx = np.random.choice(size, K_b, replace=False)
        x[keep_idx] = 1
        best_x = x.copy()
        best_cost = evaluate_qubo(Q, x)
        temp = 1.0
        for _ in range(2000):
            new_x = x.copy()
            kept = np.where(x == 1)[0]
            deleted = np.where(x == 0)[0]
            if len(kept) > 0 and len(deleted) > 0:
                swap_k = random.choice(kept)
                swap_d = random.choice(deleted)
                new_x[swap_k] = 0
                new_x[swap_d] = 1
                cost = evaluate_qubo(Q, new_x)
                if cost < best_cost or random.random() < np.exp(-(cost - best_cost) / max(temp, 1e-6)):
                    x = new_x
                    if cost < best_cost:
                        best_cost = cost
                        best_x = x.copy()
            temp *= 0.995
        retention_vector = best_x

        block_indices = [global_offset + i for i in range(len(block))]
        selected_indices.extend([block_indices[i] for i, keep in enumerate(retention_vector) if keep == 1])
        global_offset += len(block)

    # Stage 5: Fine-tuning
    pruned_gaussians = [gaussians[i] for i in selected_indices]
    # Source specifies fine-tuning attributes without changing count; exact optimizer not detailed.
    return pruned_gaussians

def compute_morton(p):
    x, y, z = p
    return (x << 16) | (y << 8) | z

def render_block(block):
    # Source specifies rendering sampled pixels from multiple views; exact rasterization omitted.
    return np.zeros((100, 100, 3))

def compute_error(r1, r2):
    return np.mean((r1 - r2) ** 2)

def evaluate_qubo(Q, x):
    return float(x @ Q @ x)
```

**Parameters**
- $N$: Total number of Gaussians in the pretrained 3DGS model [S1, unofficial].
- $K$: Exact number of Gaussians to retain after pruning [S1, unofficial].
- $M$: Maximum size (number of members) of each block $C_b$ [S1, unofficial].
- $K_b$: Retention quota assigned to block $b$, representing the number of Gaussians to retain within that block [S1, unofficial].
- $\mathbf{R}_b$: Response matrix for block $b$, used to estimate individual deletion effects and pairwise interactions [S1, unofficial].

**Edge Cases and Pitfalls**
- **Spatial Quality Imbalance:** Global ranking methods can lead to budget concentration in regions with high scores, leaving other regions with insufficient capacity [S1, unofficial]. SplatQ mitigates this via blockwise quota smoothing [S1, unofficial].
- **Non-Additive Degradation:** Independent scoring fails to capture joint rendering effects because overlapping Gaussians contribute non-additively [S1, unofficial]. SplatQ models this via pairwise interactions in the QUBO objective [S1, unofficial].
- **Computational Cost:** The QUBO solving step is NP-hard [S1, unofficial]. SplatQ uses Simulated Annealing or a Coherent Ising Machine to approximate the solution, which may not guarantee global optimality but is scalable [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Partitioning is efficient using 3D grid and Morton ordering [S1, unofficial]. Response matrix estimation requires rendering multiple views for each block, which is costly but limited to block size $M$ [S1, unofficial]. QUBO solving is exponential in $M$ but tractable for small blocks using SA/CIM [S1, unofficial]. Fine-tuning is standard 3DGS optimization [S1, unofficial].
- **Memory Complexity:** Requires storing the response matrices $\mathbf{R}_b$ for all blocks, which is $O(N \cdot M)$ if blocks are disjoint and size $M$ [S1, unofficial].
- **Strengths:** Ensures balanced reconstruction quality across the scene; accounts for joint deletion effects; post-training (no additional learning required) [S1, unofficial].
- **Limitations:** Requires multiple renders for response estimation; QUBO solving is an approximation; fine-tuning is necessary to recover quality [S1, unofficial].
- **When to use:** When spatial balance is critical and the scene has significant redundancy among Gaussians [S1, unofficial].
- **When not to use:** When real-time pruning is required without fine-tuning, or when the scene is small enough that global Top-K is sufficient [S1, unofficial].

## Background
SplatQ was proposed by Hongbin Ye et al. in 2026 (arXiv:2610.13503) as a response to limitations in existing 3DGS pruning methods, which primarily rely on global Top-K selection based on independent importance scores [S1, unofficial]. The method introduces combinatorial optimization via QUBO to coordinate regional budget allocation and joint Gaussian selection [S1, unofficial].

## Sources
[S1] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
