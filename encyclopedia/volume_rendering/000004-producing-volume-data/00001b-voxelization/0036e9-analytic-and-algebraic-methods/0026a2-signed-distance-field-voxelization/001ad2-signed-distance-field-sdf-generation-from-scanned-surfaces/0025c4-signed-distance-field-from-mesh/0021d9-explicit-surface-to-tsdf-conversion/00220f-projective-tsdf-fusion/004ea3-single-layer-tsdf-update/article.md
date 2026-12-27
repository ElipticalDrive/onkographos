# Single Layer TSDF Update

Also called: Incremental map update, TSDF integration

## Overview
Single Layer TSDF Update is the core integration step in Projective TSDF Fusion that computes a signed distance field (SDF) sample for a specific voxel from a new depth measurement and merges it into the global map using a weighted average [S1]. It differs from static TSDF integration by supporting dynamic scale allocation within a multi-resolution octree, ensuring that distant voxels are not allocated as contiguous blocks and that the voxel size remains proportional to the camera distance [S1].

## How it works
**Inputs:**
*   $D_k$: Depth map at frame $k$ [S1].
*   $T_{cw}$: Transformation matrix mapping world coordinates to camera coordinates [S1].
*   $p^l_w$: Position of the voxel in world frame at scale $l$ [S1].
*   $F^l_{k-1}$: Global map function value at scale $l$ and previous time step (or down-propagated value) [S1].
*   $y^l_{k-1}$: Accumulated weight at scale $l$ and previous time step [S1].
*   $\mu$: Truncation region parameter for TSDF [S1].
*   $y_{max}$: Maximum weight clamping value (typical: 100) [S1].
*   $\lambda$: Factor transforming z-axis distance to range distance [S1].
*   $\Delta y^l_{k-1}$: Previous weight increment for down-propagation [S1].

**Outputs:**
*   $F^l_k$: Updated global map function value at scale $l$ and time $k$ [S1].
*   $y^l_k$: Updated accumulated weight at scale $l$ and time $k$ [S1].
*   $\Delta y^l_k$: Increment of weight for down-propagation [S1].

**Data Structures:**
The method operates on voxels indexed by integer coordinates $x^l_w$ at the finest resolution possible [S1]. A scale parameter $l$ determines the factor $s = 2^{d-l}$ applied to retrieve entries in coarser grids, where $d$ is the maximum depth of the tree and $d - \log_2(8) \le l \le d$ [S1]. Voxels are cell-centred, meaning the sampling location is at the centre of its enclosing octant, allowing parent voxels to be exact linear combinations of their children [S1].

**Steps:**
1.  **Projection:** Transform the voxel world position $p^l_w$ to the camera frame using $T_{cw}$ [S1]. Project the 3D camera coordinates to 2D pixel coordinates using $\pi(\cdot)$ [S1].
2.  **Depth Sampling:** Retrieve the depth value $D_k$ at the projected pixel location [S1].
3.  **Distance Calculation:** Compute the signed distance $d$ along the z-axis in the camera frame, then transform to range distance using $\lambda$ [S1].
4.  **TSDF Sample:** Compute the local TSDF sample $f^l_k$ by clamping the normalized distance to $[-1, 1]$ [S1].
5.  **Integration:** Update the global map value $F^l_k$ and accumulated weight $y^l_k$ using the weighted average formula [S1].
6.  **Weight Tracking:** Update the weight increment $\Delta y^l_k$ for subsequent down-propagation [S1].

**Formulas:**
The signed distance $d$ is computed as:
$$ d = \lambda(D_k[\pi(T_{cw} p^l_w)] - p^l_{cz}) $$
where $p^l_{cz}$ is the z-component of the voxel position expressed in the camera coordinate frame [S1].

The TSDF sample $f^l_k$ is:
$$ f^l_k = \min\left(1, \frac{d}{\mu}\right) $$
The source omits the lower bound explicitly but the integration step enforces clamping to $[-1, 1]$ [S1].

The global map function value $F^l_k$ is updated as:
$$ F^l_k = \max\left(-1, \min\left(1, \frac{F^l_{k-1} + w f^l_k}{y^l_{k-1} + w}\right)\right) $$
where $w$ is the weight of the new sample, which the source formula structure implies as $w=1$ [S1].

The accumulated weight $y^l_k$ is:
$$ y^l_k = \min(y_{max}, y^l_{k-1} + 1) $$
where $y_{max}$ is the maximum weight (typically 100) [S1].

The weight increment $\Delta y^l_k$ is:
$$ \Delta y^l_k = \Delta y^l_{k-1} + 1 $$
This value is tracked for down-propagation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def single_layer_tsdf_update(
    depth_map: list,
    T_cw: list,
    voxel_pos_w: list,
    F_prev: float,
    y_prev: float,
    delta_y_prev: int,
    y_max: float = 100.0,
    mu: float = 0.05,
    lambda_factor: float = 1.0,
    fx: float = 1.0, fy: float = 1.0, cx: float = 0.0, cy: float = 0.0
) -> tuple:
    # 1. Transform voxel to camera frame [G]
    voxel_pos_c = [
        T_cw[0][0]*voxel_pos_w[0] + T_cw[0][1]*voxel_pos_w[1] + T_cw[0][2]*voxel_pos_w[2] + T_cw[0][3],
        T_cw[1][0]*voxel_pos_w[0] + T_cw[1][1]*voxel_pos_w[1] + T_cw[1][2]*voxel_pos_w[2] + T_cw[1][3],
        T_cw[2][0]*voxel_pos_w[0] + T_cw[2][1]*voxel_pos_w[1] + T_cw[2][2]*voxel_pos_w[2] + T_cw[2][3]
    ]
    # 2. Project to pixel coordinates using standard pinhole model [G]
    u = int(round(voxel_pos_c[0] / voxel_pos_c[2] * fx + cx))
    v = int(round(voxel_pos_c[1] / voxel_pos_c[2] * fy + cy))
    # 3. Retrieve depth measurement [S1]
    depth_z = depth_map[v][u]
    # 4. Compute signed distance d along z-axis in camera frame [S1]
    p_cz = voxel_pos_c[2]
    d = lambda_factor * (depth_z - p_cz)
    # 5. Compute TSDF sample f^l_k [S1]
    f_k = min(1.0, d / mu)
    # 6. Integrate into global map F^l_k [S1]
    w = 1.0
    numerator = F_prev + w * f_k
    denominator = y_prev + w
    F_new = numerator / denominator
    # Clamp to [-1, 1] [S1]
    if F_new > 1.0:
        F_new = 1.0
    elif F_new < -1.0:
        F_new = -1.0
    # 7. Update accumulated weight y^l_k [S1]
    y_new = y_prev + w
    if y_new > y_max:
        y_new = y_max
    # 8. Track weight increment Δy^l_k for down-propagation [S1]
    delta_y_new = delta_y_prev + 1
    return F_new, y_new, delta_y_new
```

**Edge Cases and Pitfalls:**
*   **Boundaries:** The TSDF sample is clamped to $[-1, 1]$ and the integrated value is explicitly clamped to $[-1, 1]$ [S1].
*   **Scale Selection:** Each block is assigned a uniform scale to simplify iteration and up-propagation, avoiding the overhead of per-voxel scale selection [S1].
*   **Dynamic Allocation:** Voxels are allocated via ray-casting around the truncation region $\pm \mu$ [S1]. Distant voxels are not allocated as contiguous blocks to save memory [S1].

**Subtopics:**
*   **Multi-resolution Octree Structure:** Hierarchical storage where voxels at any scale are accessed via integer coordinates and a scaling factor $s=2^{d-l}$ [S1]. Cell-centred voxels enable exact linear combinations of children for parent voxels, which sets it apart from standard octrees and is chosen when efficient multi-resolution data exchange is required [S1]. [Multi-resolution Octree](multi-resolution-octree.md)
*   **Down-propagation:** Propagates information from finer to coarser scales using tracked weight increments $\Delta y^l_k$ [S1]. It is chosen when maintaining consistency across resolution levels is necessary [S1]. [Down-propagation](down-propagation.md)
*   **Up-propagation:** Simplified by assigning each block a uniform scale, enabling uniform iteration over the mipmapped grid [S1]. It is chosen when computational overhead must be minimized during scale transitions [S1]. [Up-propagation](up-propagation.md)

## Operating characteristics
*   **Time Complexity:** The update is $O(1)$ per voxel per frame, assuming constant-time depth map access and projection [S1].
*   **Memory Complexity:** Memory usage is dynamic [S1]. Voxels are allocated only within the truncation region $\pm \mu$ of observed depth [S1]. The multi-resolution structure avoids allocating contiguous blocks for distant voxels, reducing memory footprint compared to uniform grids [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficient integration of new depth frames; dynamic scale selection keeps voxel size proportional to camera distance, maintaining resolution relevance; cell-centred voxels enable efficient multi-resolution operations [S1].
*   **Limitations:** Requires careful handling of depth map indexing and coordinate transformations; dynamic allocation adds complexity to memory management [S1].

## Background
The method is part of the Adaptive-resolution octree-based volumetric SLAM system presented by Luiten et al. in 2019 [S1]. It builds upon previous work [21] by introducing dynamic scale allocation and cell-centred voxels for improved local consistency and efficient multi-resolution handling [S1].

## Sources
[S1] Adaptive-resolution octree-based volumetric SLAM, https://www.doc.ic.ac.uk/~sleutene/publications/Vespa_3DV19.pdf, fetched 2026-10-29
