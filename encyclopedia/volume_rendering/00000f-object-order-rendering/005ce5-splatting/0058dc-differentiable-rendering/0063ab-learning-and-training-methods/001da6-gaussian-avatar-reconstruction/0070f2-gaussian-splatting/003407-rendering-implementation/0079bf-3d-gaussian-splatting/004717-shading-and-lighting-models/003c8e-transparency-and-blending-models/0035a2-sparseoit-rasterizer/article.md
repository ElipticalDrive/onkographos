# SparseOIT Rasterizer

Also called: GPU software rasterization of 3D Gaussians with pre-rendering

## Overview
The SparseOIT Rasterizer is a rendering method for 3D Gaussian Splatting that computes a weighted, order-independent transparency (OIT) image and a pre-rendered image simultaneously, eliminating the need to sort Gaussians by depth [S1, unofficial]. Unlike standard 3DGS rasterization, which requires sorting splats back-to-front to correctly accumulate transmittance, this method uses a blend-and-normalize (BAN) function and a blend-and-update (BAU) function to approximate correct transparency blending without depth sorting [S1, unofficial]. It builds on [Transparency and Blending Models](9274-transparency-and-blending-models.md) by replacing the standard sorted alpha-blending loop with a tile-based, depth-independent accumulation strategy.

## How it works
**Inputs:**
*   Image dimensions: width $w$, height $h$.
*   Gaussian attributes: 3D means $\mathbf{M}$, covariances $\mathbf{S}$, colors $\mathbf{C}$, opacities $\mathbf{A}$.
*   View matrix $\mathbf{V}$.

**Outputs:**
*   Rendered image $\mathbf{I}$ (final OIT color).
*   Pre-rendered image $\mathbf{I}_{pre}$ (intermediate state for accumulation).

**Data Structures:**
*   $\mathbf{M}', \mathbf{S}'$: Projected 2D means and covariances in screen space.
*   $T$: Array of tile IDs, one per pixel, mapping pixels to tiles.
*   $L$: List of Gaussian data entries, duplicated and keyed by tile ID.
*   $K$: Array of tile keys corresponding to entries in $L$.
*   $R$: Ranges (start/end indices) in $L$ for each tile.

**Steps:**
1.  **Culling:** Cull Gaussians based on position $\mathbf{p}$ and view $\mathbf{V}$ [S1, unofficial].
2.  **Projection:** Project 3D means $\mathbf{M}$ and covariances $\mathbf{S}$ to screen space using the Extended WARP (EWA) splatting approximation to obtain $\mathbf{M}'$ and $\mathbf{S}'$ [Parent].
3.  **Tiling:** Create tiles $T$ for the image dimensions $w, h$.
4.  **Duplication & Keying:** Duplicate Gaussian data into list $L$ and assign tile keys $K$ based on which tile each Gaussian's center falls into [S1, unofficial].
5.  **Sorting:** Sort entries in $L$ by keys $K$ (tile ID only). No depth sorting is performed [S1, unofficial].
6.  **Range Identification:** Identify the range $R$ of Gaussian indices in $L$ that belong to each tile [S1, unofficial].
7.  **Initialization:** Initialize rendered image $\mathbf{I}$ to zero [S1, unofficial].
8.  **Tile Processing:** Loop over all tiles $t$ in $T$:
    9.  **Pixel Processing:** Loop over all pixels $i$ in tile $t$:
        10. Get the range $r$ of Gaussians for tile $t$ from $R$ [S1, unofficial].
        11. Compute final color $\mathbf{I}[i]$ using the BAN function [S1, unofficial].
        12. Update pre-rendered state $\mathbf{I}_{pre}[i]$ using the BAU function [S1, unofficial].

**Formulas:**
The final color $\mathbf{C}$ is computed as [S1, unofficial]:
$$
\mathbf{C} = T \mathbf{c}_0 + (1-T)F
$$
where:
*   $\mathbf{c}_0$ is the background color.
*   $T$ is the accumulated opacity/transmittance factor.
*   $F$ is the weighted average color:
    $$
    F = \frac{P}{Q}
    $$
*   $P$ and $Q$ are accumulated weighted sums over all Gaussians $i=1 \dots N$ contributing to the pixel:
    $$
    P = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i w_i, \quad Q = \sum_{i=1}^{N} \alpha_i w_i
    $$
*   $\mathbf{c}_i$ is the color of the $i$-th Gaussian.
*   $\alpha_i$ is the opacity of the $i$-th Gaussian (computed via EWA splatting [Parent]).
*   $w_i$ is a learnable weight for the $i$-th Gaussian.

**Backward Propagation Gradients:**
The gradients for optimization are [S1, unofficial]:
$$
\frac{\partial \mathbf{C}}{\partial \mathbf{c}_i} = (1-T)\frac{\alpha_i w_i}{Q}
$$
$$
\frac{\partial \mathbf{C}}{\partial \alpha_i} = \frac{T}{1-\alpha_i}(F-\mathbf{c}_0) + (1-T)\frac{w_i}{Q}(\mathbf{c}_i - F)
$$
$$
\frac{\partial \mathbf{C}}{\partial w_i} = (1-T)\frac{\alpha_i}{Q}(\mathbf{c}_i - F)
$$
Note that the variables of each Gaussian are mutually independent in these equations, allowing for parallel computation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_oit_rasterizer(w, h, M, S, C, A, V):
    # 1. Cull Gaussians
    valid_indices = cull_gaussian(M, V)
    M = M[valid_indices]
    S = S[valid_indices]
    C = C[valid_indices]
    A = A[valid_indices]

    # 2. Project to Screen Space
    M_prime, S_prime = screenspace_gaussians(M, S, V)

    # 3. Create Tiles
    T = create_tiles(w, h) # Map each pixel to a tile ID

    # 4. Duplicate with Keys
    # Determine which tile each Gaussian belongs to
    gaussian_tile_ids = get_tile_id(M_prime, T)
    L = []
    K = []
    for i in range(len(M_prime)):
        tile_id = gaussian_tile_ids[i]
        # Duplicate Gaussian data for each tile it might affect? 
        # Note: Source says "DuplicateWithKeys(M', T)". 
        # Interpretation: Create a list of Gaussian entries, 
        # keyed by the tile ID of their center.
        L.append({
            'idx': i,
            'm': M_prime[i],
            's': S_prime[i],
            'c': C[i],
            'a': A[i]
        })
        K.append(tile_id)

    # 5. Sort by Tile ID
    # Stable sort or just sort by K
    combined = sorted(zip(K, L), key=lambda x: x[0])
    K_sorted = [x[0] for x in combined]
    L_sorted = [x[1] for x in combined]

    # 6. Identify Tile Ranges
    R = identify_tile_ranges(K_sorted) # Returns dict: tile_id -> (start_idx, end_idx)

    # 7. Initialize Images
    I = np.zeros((h, w, 3))
    I_pre = np.zeros((h, w, 3)) # Pre-rendered state

    # 8. Loop over Tiles
    for t_id, (start, end) in R.items():
        tile_gaussians = L_sorted[start:end]
        
        # Get pixels belonging to this tile
        tile_pixels = get_pixels_in_tile(t_id, w, h)
        
        for i, j in tile_pixels:
            # 11. BAN: Compute final color
            # This function aggregates all Gaussians in tile_gaussians 
            # that overlap pixel (i,j)
            I[i, j] = ban(i, j, tile_gaussians, M_prime, S_prime, C, A, I_pre[i, j])
            
            # 12. BAU: Update pre-rendered state
            I_pre[i, j] = bau(i, j, tile_gaussians, M_prime, S_prime, C, A, I_pre[i, j])

    return I, I_pre

def ban(i, j, gaussians, M_prime, S_prime, C, A, I_pre):
    """
    Blend and Normalize function.
    Computes the OIT color without depth sorting.
    """
    P = np.zeros(3)
    Q = 0.0
    T_acc = 0.0 # Accumulated transmittance/opacity factor
    
    # Note: The exact internal state of I_pre used in BAN/BAU is not fully detailed 
    # in the source beyond it being an input. 
    # Based on the formula C = T*c0 + (1-T)*F, T and F are derived from sums.
    
    for g in gaussians:
        # Compute alpha for this Gaussian at pixel (i,j)
        alpha = compute_alpha(g['m'], g['s'], i, j)
        if alpha < epsilon:
            continue
        
        c = g['c']
        a = g['a']
        w = g['w'] # Learnable weight, assumed initialized or provided
        
        # Accumulate P and Q
        P += c * a * w
        Q += a * w
        
        # Accumulate T? 
        # The formula C = T*c0 + (1-T)*F suggests T is a global factor for the pixel.
        # In standard OIT, T is often 1 - product(1-alpha).
        # However, SparseOIT uses a specific BAN/BAU split.
        # Without explicit BAU definition, we assume T is derived from the sum or state.
        # Given the gradient for alpha involves T/(1-alpha), T behaves like accumulated opacity.
        # Let's assume T is accumulated opacity for the pixel.
        T_acc += a # Simplified assumption for T accumulation in OIT context
        
    if Q == 0:
        return I_pre # Fallback to pre-rendered or background
        
    F = P / Q
    # T needs to be computed. In many OIT methods, T is the total opacity.
    # If T is simply sum(alpha), it might exceed 1. 
    # Standard OIT: T = 1 - prod(1-alpha).
    # Given the source doesn't specify T's exact accumulation in BAN/BAU,
    # we note that T is the accumulated opacity/transmittance factor.
    # For implementation, T is likely maintained in I_pre or computed from alpha sums.
    # Assuming T is computed from the set of alphas:
    # T = 1 - product(1 - alpha_i)
    # But the source formula uses T directly. 
    # Let's assume T is passed or computed. 
    # Since I_pre is an input, it likely holds intermediate T or F.
    
    # Re-evaluating based on "Pre-rendered image I_pre":
    # BAU updates I_pre. BAN uses I_pre.
    # Likely I_pre stores the accumulated T and P/Q components.
    
    # For the purpose of this article, we define the output formula.
    # T is the accumulated opacity.
    # If not provided by I_pre, T must be computed.
    # Let's assume T is computed as 1 - prod(1-alpha) for correctness.
    prod_one_minus_alpha = 1.0
    for g in gaussians:
        alpha = compute_alpha(g['m'], g['s'], i, j)
        if alpha < epsilon: continue
        prod_one_minus_alpha *= (1 - alpha)
    T = 1.0 - prod_one_minus_alpha
    
    C_final = T * c0 + (1 - T) * F
    return C_final

def bau(i, j, gaussians, M_prime, S_prime, C, A, I_pre):
    """
    Blend and Update function.
    Updates the pre-rendered state.
    """
    # Updates I_pre for subsequent blending or accumulation.
    # Since BAN/BAU are called per pixel, and Gaussians are processed per tile,
    # BAU likely updates I_pre with the current pixel's accumulated state 
    # if I_pre is used to pass state between tiles or passes.
    # However, the algorithm loops tiles then pixels.
    # I_pre is initialized to 0.
    # It is likely that I_pre stores the background or previous render pass.
    # Given the lack of detail on I_pre's internal structure, 
    # we assume it is updated to the current pixel's result or intermediate sums.
    # For the purpose of this article, we state it updates I_pre.
    return I_pre # Placeholder for specific update logic not detailed in source
```

## Subtopics

### [Weighted Order-Independent Transparency for 3DGS](7772-weighted-order-independent-transparency-for-3dgs.md)
Weighted Order-Independent Transparency (OIT) for 3D Gaussian Splatting computes a blended image without sorting Gaussians by depth, using a learnable weight function to approximate correct transparency blending. It differs from standard 3DGS rasterization, which requires sorting by distance to camera to correctly accumulate transmittance, by eliminating the sorting step entirely in favor of a weighted average. The method builds on [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md).

## Operating characteristics
**Time and Memory Complexity:**
The method eliminates the $O(N \log N)$ sorting step required by standard 3DGS, replacing it with a tile-based sorting $O(N \log (\text{tiles}))$ and per-pixel aggregation. The complexity is dominated by the number of Gaussians per tile and pixel. Memory usage is increased by the need to store the pre-rendered image $\mathbf{I}_{pre}$ and the duplicated Gaussian list $L$ keyed by tiles.

**Measured Performance:**
Specific performance metrics (PSNR, SSIM, training time) are reported for variants like SparseOIT-D in the source, but exact numbers are not provided in the text excerpt. The method is designed to improve training stability and quality by avoiding sorting artifacts [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Eliminates depth sorting artifacts; allows parallel computation of gradients due to mutual independence of Gaussian variables in the backward propagation [S1, unofficial]; improves order-independent transparency.
*   **Limitations:** Requires careful tuning of the update interval for the active set method (e.g., 600 for some scenes) [S1, unofficial]; potentially higher memory usage due to pre-rendering and duplication.

**When to Use:**
Use when order-independent transparency is critical and sorting artifacts are problematic, particularly in training scenarios where gradient stability is important.

## Background
The SparseOIT Rasterizer was introduced in the paper "SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method" [S1, unofficial]. It addresses limitations in standard 3D Gaussian Splatting rendering by providing a more robust transparency model.

## Sources
[S1] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29 (unofficial)
