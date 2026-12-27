# Trainable 3D Saliency Grid


## Overview
A trainable 3D tensor data structure that stores learnable saliency values to guide the pruning of features in hashgrid-based neural radiance fields (NeRFs) [S1]. It addresses the problem of unnecessary feature storage in internal, occluded regions of 3D objects that do not contribute to visible surfaces, thereby reducing space complexity and improving accuracy by mitigating hash collisions [S1]. Unlike its sibling [Hybrid Representation - Dense Grid](25251-hybrid-representation-dense-grid.md), which uses a fully dense grid where all voxel corners store trainable features for interpolation, this method uses the grid specifically to learn a sparsity pattern for weighting and pruning existing features fetched from a separate hashgrid [S1].

## How it works
**Inputs and Outputs:**
*   Input: A 3D coordinate $x = (x, y, z)$, a resolution parameter $T$, and a pre-trained feature hashgrid $H$ [S1].
*   Output: A weighted feature vector $v$ and a smoothed saliency distribution $P$ [S1].

**Data Structures:**
*   **Saliency Grid ($G$):** A 3D tensor of size $T \times T \times T$ [S1].
    *   **Layout:** Dense array of trainable floating-point values [S1].
    *   **Initialization:** All-ones tensor ($G_{ijk} = 1.0$) [S1].

**Steps:**
1.  **Space Partitioning:** Coarsely split the 3D space into $T \times T \times T$ uniform grids [S1].
2.  **Voxel Location:** For an input coordinate $x$, locate the 8 surrounding voxels $x_1, \dots, x_8$ in grid $G$ [S1].
3.  **Quantization:** Quantize the coordinates of each surrounding voxel $x_i = (x_i, y_i, z_i)$ to integer indices $(\hat{x}_i, \hat{y}_i, \hat{z}_i)$ within the range $[0, T-1]$ [S1].
4.  **Saliency Fetch:** Retrieve the saliency value $g_i$ for each voxel using the quantized indices [S1].
5.  **Interpolation and Activation:** Calculate the saliency weight $p$ at coordinate $x$ by performing trilinear interpolation on the 8 fetched values $g_i$, followed by a sigmoid operator to ensure $0 < p < 1$ [S1].
6.  **Feature Fetch:** Fetch the raw feature vector $f$ from the multi-level hashgrid $H$ at coordinate $x$ [S1].
7.  **Weighting:** Compute the final weighted feature vector $v$ by multiplying the saliency weight $p$ with the feature vector $f$ [S1].

**Formulas:**
*   Saliency Value: $g_i = G(\hat{x}_i, \hat{y}_i, \hat{z}_i)$ [S1].
*   Saliency Weight: $p = \sigma(\text{TrilinearInterpolate}(g_1, \dots, g_8))$ [S1].
*   Weighted Feature: $v = p \cdot f$ [S1].

**Parameters:**
*   $T$: Grid resolution, typically much smaller than the resolution of the dense feature grid [S1].

**Edge Cases and Pitfalls:**
*   Boundary coordinates must clamp quantized indices to $[0, T-1]$ to prevent out-of-bounds tensor access [G].
*   The sigmoid activation guarantees the weight stays strictly within $(0, 1)$, preventing zero-division or negative feature scaling [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_weighted_feature(x, G, H, T):
    """
    x: 3D coordinate (float3)
    G: Trainable saliency grid (T x T x T tensor)
    H: Feature hashgrid (Instant-NGP structure)
    T: Grid resolution
    """
    x0, x1, x2 = x[0], x[1], x[2]
    fx, fy, fz = x0 - math.floor(x0), x1 - math.floor(x1), x2 - math.floor(x2)
    
    # 8 corner indices ordered for trilinear interpolation: 000, 100, 010, 110, 001, 101, 011, 111
    corners = [
        (math.floor(x0), math.floor(x1), math.floor(x2)),
        (math.ceil(x0), math.floor(x1), math.floor(x2)),
        (math.floor(x0), math.ceil(x1), math.floor(x2)),
        (math.ceil(x0), math.ceil(x1), math.floor(x2)),
        (math.floor(x0), math.floor(x1), math.ceil(x2)),
        (math.ceil(x0), math.floor(x1), math.ceil(x2)),
        (math.floor(x0), math.ceil(x1), math.ceil(x2)),
        (math.ceil(x0), math.ceil(x1), math.ceil(x2))
    ]
    
    # Clamp to valid grid range [0, T-1]
    indices = [(max(0, min(T-1, c[0])), max(0, min(T-1, c[1])), max(0, min(T-1, c[2]))) for c in corners]
    
    # Fetch saliency values
    g = [G[i[0], i[1], i[2]] for i in indices]
    
    # Trilinear interpolation weights
    w000 = (1-fx)*(1-fy)*(1-fz)
    w100 = fx*(1-fy)*(1-fz)
    w010 = (1-fx)*fy*(1-fz)
    w110 = fx*fy*(1-fz)
    w001 = (1-fx)*(1-fy)*fz
    w101 = fx*(1-fy)*fz
    w011 = (1-fx)*fy*fz
    w111 = fx*fy*fz
    
    # Interpolate raw saliency
    p_raw = w000*g[0] + w100*g[1] + w010*g[2] + w110*g[3] + w001*g[4] + w101*g[5] + w011*g[6] + w111*g[7]
    
    # Sigmoid activation
    p = 1.0 / (1.0 + math.exp(-p_raw))
    
    # Fetch feature from hashgrid and apply weight
    f = H.lookup(x)
    v = p * f
    
    return v, p
```

## Subtopics

### [Hybrid Representation - Dense Grid](25251-hybrid-representation-dense-grid.md)
A hybrid representation method for 3D objects that uses trainable feature points located at the corners of a dense 3D grid structure, interpolated to obtain occupancy or signed distance values, and processed by small multi-layer perceptrons (MLPs). It addresses the trade-off between the high storage costs of discrete grids and the long training/inference times of pure MLPs with positional encodings, offering a practical middle ground for 3D reconstruction. Unlike the Trainable 3D Saliency Grid which prunes features based on learned saliency, this method uses a fully dense grid where all voxel corners store trainable features.

## Operating characteristics
*   **Complexity:** Reduces space complexity by requiring fewer effective features, as regions with low saliency weights contribute less to the final output [S1]. Improves accuracy by reducing hash collisions in the underlying hashgrid $H$ [S1].
*   **Performance:** The method adds minimal computational overhead during inference due to the small size of $G$ ($T \times T \times T$) and the efficiency of trilinear interpolation [S1].
*   **Limitations:** Requires training to learn the sparsity pattern; cannot precisely locate invisible regions without prior knowledge of the object's shape, relying instead on gradient-based learning [S1].

## Background
Introduced in HollowNeRF to reclaim capacity spent on internal occluded regions that have non-zero densities but do not contribute to visible surfaces [S1]. The method utilizes the hashgrid-based positional encoding from Instant-NGP and extends it by introducing the trainable saliency grid $G$ [S1]. It enables differentiable model compression techniques [S1].

## Sources
[S1] HollowNeRF: Pruning Hashgrid-Based NeRFs with Trainable Collision Mitigation, https://doi.org/10.1109/iccv51070.2023.00322, fetched 2026-10-26
