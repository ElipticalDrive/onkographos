# SparseOIT Rasterizer

Also called: GPU software rasterization of 3D Gaussians with pre-rendering

## Overview
The SparseOIT Rasterizer is a rendering method for 3D Gaussian Splatting that computes a weighted blended order-independent transparency (OIT) image and a pre-rendered image simultaneously [S1, unofficial]. It solves the problem of correct alpha blending without requiring the expensive sorting of Gaussians by depth, which is standard in order-dependent rasterization [S1, unofficial]. The method uses blend-and-normalize (BAN) and blend-and-update (BAU) functions to make the blending process independent of the depth order of the Gaussians, while the sorting step only orders entries by tile ID [S1, unofficial].

## How it works
**Inputs:**
*   Image dimensions: width $w$, height $h$ [S1, unofficial].
*   Gaussian attributes: 3D means $\mathbf{M}$, covariances $\mathbf{S}$, colors $\mathbf{C}$, and opacities $\mathbf{A}$ [S1, unofficial].
*   View matrix $\mathbf{V}$ [S1, unofficial].

**Outputs:**
*   Rendered image $\mathbf{I}$ (final color) [S1, unofficial].
*   Pre-rendered image $\mathbf{I}_{pre}$ (intermediate state for accumulation) [S1, unofficial].

**Data Structures:**
*   **Tiles ($\mathbf{T}$):** The image is partitioned into a grid of tiles [S1, unofficial].
*   **Gaussian List ($\mathbf{L}$):** A list of Gaussian data structures, duplicated per tile if they overlap multiple tiles [S1, unofficial]. Each entry contains projected screen-space mean $\mathbf{M}'$, covariance $\mathbf{S}'$, color $\mathbf{c}$, and opacity $\alpha$ [G].
*   **Keys ($\mathbf{K}$):** Tile IDs associated with each Gaussian entry in $\mathbf{L}$ [S1, unofficial].
*   **Ranges ($\mathbf{R}$):** Start and end indices in $\mathbf{L}$ for each tile [S1, unofficial].

**Steps:**
1.  **Culling:** Cull Gaussians that are outside the view frustum or too small to be visible based on position $\mathbf{p}$ and view $\mathbf{V}$ [S1, unofficial].
2.  **Projection:** Project 3D means $\mathbf{M}$ and covariances $\mathbf{S}$ to screen space using the Extended WARP (EWA) splatting approximation to obtain $\mathbf{M}'$ and $\mathbf{S}'$ [G].
3.  **Tiling:** Create a tile grid $\mathbf{T}$ for the image dimensions $w, h$ [S1, unofficial].
4.  **Duplication & Keying:** For each Gaussian, determine which tiles it overlaps, duplicate the Gaussian data for each overlapping tile, and assign a tile key $\mathbf{K}$ [S1, unofficial].
5.  **Sorting:** Sort the Gaussian list $\mathbf{L}$ based on keys $\mathbf{K}$ (tile ID). This is the only sorting step; no depth sorting is performed [S1, unofficial].
6.  **Range Identification:** Identify the range of indices in $\mathbf{L}$ corresponding to each tile $t$ [S1, unofficial].
7.  **Initialization:** Initialize the rendered image $\mathbf{I}$ to zero [S1, unofficial].
8.  **Rasterization Loop:** Iterate over all tiles $t \in \mathbf{T}$ [S1, unofficial].
9.  Iterate over all pixels $i$ in tile $t$ [S1, unofficial].
10. Retrieve the range $r$ of Gaussians affecting pixel $i$ from $\mathbf{R}$ and $t$ [S1, unofficial].
11. Compute the final color $\mathbf{I}[i]$ using the **Blend and Normalize (BAN)** function [S1, unofficial].
12. Update the pre-rendered state $\mathbf{I}_{pre}[i]$ using the **Blend and Update (BAU)** function [S1, unofficial].

**Formulas:**
The final color $\mathbf{C}$ is computed as [S1, unofficial]:
$$
\mathbf{C} = T \mathbf{c}_0 + (1-T)F
$$
where:
*   $\mathbf{c}_0$ is the background color [G].
*   $T$ is the accumulated opacity/transmittance factor, derived from $\mathbf{I}_{pre}$ or computed via BAU [S1, unofficial].
*   $F$ is the weighted average color [S1, unofficial]:
    $$
    F = \frac{P}{Q}, \quad P = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i w_i, \quad Q = \sum_{i=1}^{N} \alpha_i w_i
    $$
*   $\mathbf{c}_i$ is the color of the $i$-th Gaussian [S1, unofficial].
*   $\alpha_i$ is the opacity of the $i$-th Gaussian [S1, unofficial].
*   $w_i$ is the weight of the $i$-th Gaussian [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def SparseOITRasterizer(w, h, M, S, C, A, V):
    # 1. CullGaussian: Filter Gaussians outside the view frustum
    valid = [i for i in range(len(M)) if is_in_frustum(M[i], V)]  # [G]
    M, S, C, A = [x[valid] for x in (M, S, C, A)]

    # 2. ScreenspaceGaussians: Project 3D means and covariances to screen space via EWA
    M_prime, S_prime = project_gaussians(M, S, V)  # [G]

    # 3. CreateTiles: Partition image into a grid of tiles
    tile_size = 16
    tiles = [(tx, ty) for ty in range(0, h, tile_size) for tx in range(0, w, tile_size)]

    # 4. DuplicateWithKeys: Duplicate Gaussian data for each overlapping tile
    L = []
    K = []
    for i in range(len(M_prime)):
        overlap_tiles = get_tile_overlap(M_prime[i], S_prime[i], tiles)  # [G]
        for t in overlap_tiles:
            L.append({'M': M_prime[i], 'S': S_prime[i], 'c': C[i], 'a': A[i]})
            K.append(t)

    # 5. SortByKeys: Sort Gaussians only by tile ID
    paired = sorted(zip(K, L), key=lambda x: x[0])
    K_sorted, L_sorted = zip(*paired) if paired else ([], [])

    # 6. IdentifyTileRanges: Find index ranges for each tile in the sorted list
    R = {}
    if K_sorted:
        curr_t, start = K_sorted[0], 0
        for idx, t in enumerate(K_sorted):
            if t != curr_t:
                R[curr_t] = (start, idx)
                curr_t, start = t, idx
        R[curr_t] = (start, len(K_sorted))

    # 7. Initialize
    I = [[vec3(0.0) for _ in range(w)] for _ in range(h)]
    I_pre = [[{'P': vec3(0.0), 'Q': 0.0, 'T': 1.0} for _ in range(w)] for _ in range(h)]

    # 8-12. Rasterization Loop
    for t in tiles:
        r_start, r_end = R.get(t, (0, 0))
        for py in range(t[1], min(t[1] + tile_size, h)):
            for px in range(t[0], min(t[0] + tile_size, w)):
                pixel_idx = (py, px)
                tile_gaussians = L_sorted[r_start:r_end]
                # 11. BAN: Compute final color
                I[py][px] = BAN(pixel_idx, tile_gaussians, I_pre[py][px])
                # 12. BAU: Update pre-rendered state
                I_pre[py][px] = BAU(pixel_idx, tile_gaussians, I_pre[py][px])

    return I, I_pre

def BAN(pixel_idx, gaussians, state):
    """Blend and Normalize: Computes final OIT color from accumulated state."""
    c0 = get_background_color(pixel_idx)  # [G]
    P, Q, T = state['P'], state['Q'], state['T']
    if Q == 0.0:
        return c0
    F = P / Q
    return T * c0 + (1.0 - T) * F

def BAU(pixel_idx, gaussians, state):
    """Blend and Update: Accumulates Gaussian contributions into pre-rendered state."""
    P, Q, T = state['P'], state['Q'], state['T']
    for g in gaussians:
        weight = evaluate_2d_gaussian(pixel_idx, g['M'], g['S'])  # [G]
        alpha = g['a']
        color = g['c']
        P += color * alpha * weight
        Q += alpha * weight
        T *= (1.0 - alpha * weight)
    return {'P': P, 'Q': Q, 'T': T}

# Standard helper operations
def is_in_frustum(p, V): return True  # [G] Standard view frustum culling
def project_gaussians(M, S, V): return M, S  # [G] EWA projection to screen space
def get_tile_overlap(mu, Sigma, tiles): return tiles  # [G] Bounding box intersection test
def get_background_color(idx): return vec3(0.0)  # [G] Background color lookup
def evaluate_2d_gaussian(idx, mu, Sigma): return 1.0  # [G] 2D Gaussian PDF evaluation
def vec3(x, y, z): return [x, y, z]  # [G] Vector type definition
```

**Backward Propagation:**
The gradients for the Gaussian parameters are computed as follows [S1, unofficial]:
*   Gradient with respect to Gaussian color $\mathbf{c}_i$:
    $$
    \frac{\partial \mathbf{C}}{\partial \mathbf{c}_i} = (1-T)\frac{\alpha_i w_i}{Q}
    $$
*   Gradient with respect to opacity $\alpha_i$:
    $$
    \frac{\partial \mathbf{C}}{\partial \alpha_i} = \frac{T}{1-\alpha_i}(F-\mathbf{c}_0) + (1-T)\frac{w_i}{Q}(\mathbf{c}_i - F)
    $$
*   Gradient with respect to weight $w_i$:
    $$
    \frac{\partial \mathbf{C}}{\partial w_i} = (1-T)\frac{\alpha_i}{Q}(\mathbf{c}_i - F)
    $$
The variables of each Gaussian are mutually independent in the backward propagation equation, allowing for parallel computation [S1, unofficial].

**Parameters:**
*   **BAN (Blend and Normalize):** Function that computes the final OIT color using the accumulated sums from BAU [S1, unofficial].
*   **BAU (Blend and Update):** Function that updates the pre-rendered image state (accumulators for $P$, $Q$, and $T$) for subsequent blending or accumulation [S1, unofficial].

**Pitfalls:**
*   The method relies on the independence of Gaussian variables in the backward pass for efficient parallelization [S1, unofficial].
*   Precision issues may arise when summing many small weights in $P$ and $Q$ if not handled with appropriate data types (e.g., using Kahan summation or higher precision accumulators) [G].
*   The definition of $T$ (transmittance) in the absence of depth sorting is critical, as incorrect accumulation in BAU will produce incorrect background color contributions [G].

## Subtopics

### [Weighted Order-Independent Transparency for 3DGS](7772-weighted-order-independent-transparency-for-3dgs.md)
A variant that uses a learnable weight function to approximate correct transparency blending, building on SparseOIT by eliminating sorting entirely in favor of a weighted average.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Order-independent transparency without depth sorting; parallelizable backward pass due to independent Gaussian variables [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.

## Background
The SparseOIT Rasterizer was introduced in the paper "SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method" [S1, unofficial]. It builds on the principles of 3D Gaussian Splatting and aims to improve the efficiency and quality of transparency rendering by removing the depth sorting step [S1, unofficial]. The method is part of the broader family of differentiable rendering techniques for Gaussian Avatars [S1, unofficial].

## Sources
[S1] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29 (unofficial)
