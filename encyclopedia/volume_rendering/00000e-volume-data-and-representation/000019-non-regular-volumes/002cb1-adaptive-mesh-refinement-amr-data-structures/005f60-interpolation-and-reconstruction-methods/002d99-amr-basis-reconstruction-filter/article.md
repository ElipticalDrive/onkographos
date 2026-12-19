# AMR Basis Reconstruction Filter

Also called: AMR Basis Function Interpolation, Basis Function Reconstruction, Basis function interpolation, Basis interpolation method, Reconstruction via Basis Functions, basis function approach, basis method

## Overview
The AMR Basis Reconstruction Filter is a continuous interpolation strategy for Berger-Colella (BC) Adaptive Mesh Refinement (AMR) data that remedies stitching artifacts at level boundaries without subdividing cells into non-rectilinear elements [S1, unofficial]. Unlike methods that rely on virtual inner cells or simplicial tets, this approach computes a weighted, renormalized sum of hat-shaped basis functions centered at the corners of the dual cell, ensuring smoothness and continuity across all contributing AMR levels [S1, unofficial]. It is implemented in OSPRay as one of four reconstruction options, offering higher image quality than the "Finest" method at the cost of increased computational expense [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\vec{P}$ in 3D space and the AMR dataset consisting of bricks on multiple levels [S1, unofficial].
*   **Output:** A single interpolated scalar value $V(\vec{P})$ [S1, unofficial].

**Data Structures:**
The method relies on the standard BC AMR data structure where bricks are aligned such that finer levels cover coarser cells in an $R \times R \times R$ pattern [S1, unofficial].

**Formulas:**
The reconstruction uses a 1D hat function $\hat{h}(t)$ defined as:
$$ \hat{h}(t) = \max(1 - t, 0) $$

The 3D basis function $\hat{H}_C(\vec{P})$ for a cell $C$ is the product of three 1D hat functions, one for each axis, normalized by the cell width $C_w$:
$$ \hat{H}_C(\vec{P}) = \hat{h}\left(\frac{|\vec{C_p,x} - \vec{P_x}|}{C_w}\right) \hat{h}\left(\frac{|\vec{C_p,y} - \vec{P_y}|}{C_w}\right) \hat{h}\left(\frac{|\vec{C_p,z} - \vec{P_z}|}{C_w}\right) $$

The final interpolated value is a renormalized weighted sum:
$$ \text{AMR}_{\text{basis}}(\vec{P}) = \frac{\sum_{C_i} \hat{H}_{C_i}(\vec{P}) C_{v_i}}{\sum_{C_i} \hat{H}_{C_i}(\vec{P})} $$
where the sum is over all leaf cells $C_i$ that have non-zero contribution at $\vec{P}$ [S1, unofficial].

**Algorithm Steps:**
1. Initialize `sum_weights` = 0 and `sum_weightedValues` = 0 [S1, unofficial].
2. Iterate through levels $l$ starting from 0 upwards (coarsest to finest) [S1, unofficial].
3. Find the dual cell $D$ for point $\vec{P}$ at level $l$ [S1, unofficial].
4. For each corner cell $C$ of the dual cell $D$: if $C$ is a leaf cell, compute $\hat{H}_C(\vec{P})$, add $\hat{H}_C(\vec{P})$ to `sum_weights`, and add $\hat{H}_C(\vec{P}) \times C.v$ to `sum_weightedValues` [S1, unofficial].
5. Check if any of the corner cells $C$ in the current dual cell $D$ are inner nodes [S1, unofficial].
6. If **none** of the corner cells are inner nodes, break the loop [S1, unofficial].
7. If there are inner nodes, continue to the next finer level $l+1$ [S1, unofficial].
8. Return `sum_weightedValues` / `sum_weights` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def AMR_basis(P, amr_data):
    sum_weights = 0.0
    sum_weighted_values = 0.0
    # Iterate levels from coarsest (0) to finest [G]
    for level in range(amr_data.num_levels):
        # Find the 8 corner cells of the dual cell at the given level containing P [G]
        D_corners = find_dual_cell_corners(P, level, amr_data)
        for corner_cell in D_corners:
            if corner_cell.is_leaf:
                basis_val = compute_hat_basis(P, corner_cell)
                sum_weights += basis_val
                sum_weighted_values += basis_val * corner_cell.value
        # Check if any corner is an inner (non-leaf) node
        has_inner = any(not c.is_leaf for c in D_corners)
        if not has_inner:
            break
    return sum_weighted_values / sum_weights if sum_weights > 0 else 0.0

def find_dual_cell_corners(P, level, amr_data):
    # Returns the 8 corner cells of the dual cell at the given level containing P.
    # Assumes level grids are structured with uniform cell width [G].
    cell_width = amr_data.level_widths[level]
    ix = int(P.x / cell_width)
    iy = int(P.y / cell_width)
    iz = int(P.z / cell_width)
    corners = []
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                corners.append(amr_data.get_cell(level, ix + dx, iy + dy, iz + dz))
    return corners

def compute_hat_basis(P, cell):
    dx = abs(cell.center.x - P.x) / cell.width
    dy = abs(cell.center.y - P.y) / cell.width
    dz = abs(cell.center.z - P.z) / cell.width
    return max(1.0 - dx, 0.0) * max(1.0 - dy, 0.0) * max(1.0 - dz, 0.0)
```

**Parameters and Edge Cases:**
*   **Refinement Factor ($R$):** Typically 2, meaning finer cells are $R \times R \times R$ per coarser cell [S1, unofficial].
*   **Brick Size:** Typically $16 \times 16 \times 16$ cells, though other sizes are possible [S1, unofficial].
*   **Precision:** The method is not strictly interpolating; values at cell centers may not exactly match input data if other levels contribute [S1, unofficial].
*   **Boundary Conditions:** The basis function support is not truncated at the first sample on the neighboring side, leading to larger support overlap between cells from neighboring blocks [S2].
*   **Deeply Refined Regions:** In regions with deep refinement, it is costly to determine the coarsest level that contributes, potentially requiring many dual-cell look-ups [S1, unofficial].

## Subtopics

### AMR Blend Method
A reconstruction strategy for AMR data used to render different AMR levels (e.g., Level 0-1, 0-2) as distinct layers or blended results [S1, unofficial]. It is used in the OSPRay implementation for rendering AMR data at varying levels, allowing users to visualize specific subsets of the hierarchy [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method requires finding the dual cell at multiple levels [S1, unofficial]. In deeply refined regions, the coarsest contributing level is not obvious, potentially requiring many dual-cell look-ups, making it costly [S1, unofficial].
*   **Performance:** It is more expensive than the Finest method, while Finest achieves the highest performance [S1, unofficial].
*   **Quality:** Produces smooth, continuous images without high-frequency transition artifacts at coarse cell boundaries, which are present in the Finest method [S1, unofficial]. It avoids ghosting artifacts associated with virtual or inner cells [S1, unofficial].
*   **Limitations:** It is no longer strictly interpolating, which makes implicit ray-isosurface intersection non-obvious [S1, unofficial]. The non-truncated support leads to larger overlap between neighboring blocks [S2].

## Background
The AMR Basis Reconstruction Filter was introduced by Ingo Wald, Carson Brownlee, Will Usher, and Aaron Knoll in 2017 as part of their work on CPU volume rendering of AMR data in the OSPRay framework [S1, unofficial]. It was designed to address the problem of stitching artifacts in Berger-Colella AMR data without relying on the subdivision of lower-resolution cells into stitch cells or simplicial elements, a technique used by Weber et al. and Moran and Ellsworth [S1, unofficial]. The method draws inspiration from Franke-style scattered data interpolation [S1, unofficial].

## Sources
[S1] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
[S2] PDF Ray Tracing Structured AMR Data Using ExaBricks, https://www.sci.utah.edu/~wald/Publications/2020/exabrick/exabrick.pdf, fetched 2026-10-30
