# Structure-Aware Containment Aggregation
## Overview
Structure-Aware Containment Aggregation (SACA) is a topology-aware module that modulates coarser-level and finer-level feature aggregations in Hierarchical Anchor Coupling (HAC) by distinguishing anchors participating in valid octree parent-child containment relations from spatially isolated anchors [S1, unofficial]. It reduces the influence of topologically isolated anchors using a binary containment mask or a soft-weighting scheme, complementing the cross-level gradient pathways of HAC [S1, unofficial].

## How it works
SACA operates on the anchor features $\{\hat{f}_i\}_{i \in V}$ enhanced by the level-wise feature adjustment $\delta_l$ from HAC, where $\hat{f}_i = f_i + \delta_{l_i}$ for visible anchors $i$ at level $l_i$ [S1, unofficial]. It computes a containment mask for each anchor to determine its topological validity relative to adjacent levels and applies this mask to weight the aggregation contributions [S1, unofficial].

**Inputs and Outputs**
*   **Inputs**: Anchor positions $\{p_i\}$, anchor levels $\{l_i\}$, octree origin $o$, voxel side lengths $\{v_l\}$ for each level $l$, and the soft-weighting hyperparameter $\alpha$ [S1, unofficial].
*   **Outputs**: A weight factor $w_i$ for each anchor $i$, used to modulate the aggregation operators $A_{par}$ (parent) and $A_{chi}$ (child) [S1, unofficial].

**Data Structures**
*   **Containment Mask ($m_i$)**: A binary value for each anchor $i$. $m_i = 1$ if the anchor has a valid parent or child in the octree hierarchy; $m_i = 0$ if the anchor is topologically isolated (no valid parent or child) [S1, unofficial].

**Steps**
1.  **Grid Coordinate Computation**: For an anchor $a_i$ at level $l_i$ with position $p_i$, compute its grid coordinate at the adjacent coarser level $l_i - 1$ [S1, unofficial]:
    $$ g_{i}^{par} = \text{round}\left(\frac{p_i - o}{v_{l_i - 1}}\right) \in \mathbb{Z}^3 $$
    where $v_{l_i - 1}$ is the voxel side length at level $l_i - 1$ and $o$ is the octree origin [S1, unofficial].
2.  **Hash-Based Matching**: Use the computed grid coordinates to perform hash-based matching to identify valid parent-child containment relations between anchors at adjacent levels [S1, unofficial].
3.  **Mask Construction**: Determine the binary containment mask $m_i$ for each anchor [S1, unofficial]. If anchor $i$ participates in a valid containment relation (i.e., a corresponding anchor exists at the parent or child level within the hash grid), set $m_i = 1$ [S1, unofficial]. Otherwise, set $m_i = 0$ [S1, unofficial].
4.  **Soft-Weighting Calculation**: Compute the weight $w_i$ using the soft-weighting scheme [S1, unofficial]:
    $$ w_i = m_i + \alpha(1 - m_i) $$
    where $\alpha$ is the soft-weighting hyperparameter [S1, unofficial].
5.  **Aggregation Modulation**: Apply the weight $w_i$ to the aggregation operators $A_{par}$ and $A_{chi}$ to modulate the contribution of anchors in valid relations versus isolated anchors [S1, unofficial].

**Parameters**
*   **$\alpha$**: The soft-weighting hyperparameter. Swept over $\{0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0\}$ [S1, unofficial]. Default $\alpha = 0.3$ across all tested scenes [S1, unofficial].
*   **$v_l$**: Voxel side length at level $l$ [S1, unofficial].
*   **$o$**: Octree origin [S1, unofficial].
*   SACA is parameter-free aside from $\alpha$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   Level 0 anchors lack a coarser parent level, so containment can only be checked against finer levels [G].
*   Precision in grid coordinate rounding may cause boundary mismatches; using standard nearest-integer rounding is sufficient for typical voxel sizes [G].
*   The hash-based matching step requires efficient spatial indexing to avoid $O(N^2)$ comparisons [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_saca_weights(anchors, octree_origin, voxel_side_lengths, alpha):
    """
    Compute SACA weights for anchors.
    
    Args:
        anchors: List of dicts with keys 'pos' (array-like [3]), 'level' (int)
        octree_origin: array-like [3]
        voxel_side_lengths: dict mapping level int to float side length
        alpha: float, soft-weighting hyperparameter
        
    Returns:
        weights: list of float weights corresponding to each anchor
    """
    # Build lookup tables for adjacent levels to enable O(1) containment checks
    # Key: (level, grid_coord_tuple), Value: anchor index
    level_coords = {}
    for idx, anchor in enumerate(anchors):
        l = anchor['level']
        p = anchor['pos']
        # Compute grid coordinate at this level's resolution
        v = voxel_side_lengths[l]
        grid = tuple(round((p - octree_origin) / v))
        level_coords.setdefault(l, {})
        level_coords[l][grid] = idx

    weights = []
    for idx, anchor in enumerate(anchors):
        p = anchor['pos']
        l = anchor['level']
        m_i = 0

        # Check parent level (l-1)
        if l > 0:
            v_coarser = voxel_side_lengths[l - 1]
            grid_coarser = tuple(round((p - octree_origin) / v_coarser))
            if grid_coarser in level_coords.get(l - 1, {}):
                m_i = 1

        # Check child level (l+1) if not already matched
        if m_i == 0 and l + 1 in voxel_side_lengths:
            v_finer = voxel_side_lengths[l + 1]
            grid_finer = tuple(round((p - octree_origin) / v_finer))
            if grid_finer in level_coords.get(l + 1, {}):
                m_i = 1

        # Soft-weighting formula
        w_i = m_i + alpha * (1 - m_i)
        weights.append(w_i)

    return weights
```

## Operating characteristics
*   **Time Complexity**: SACA is parameter-free and adds minimal computational overhead [S1, unofficial]. The feature aggregation introduces a small per-view computation, but the lower number of decoded and rasterized Neural Gaussians yields a net improvement in end-to-end rendering speed [S1, unofficial].
*   **Memory Complexity**: SACA adds no parameters (parameter-free) [S1, unofficial].
*   **Performance**: On the Mill19-Building scene, adding the binary containment mask provides an additional +0.56 dB PSNR [S1, unofficial]. Replacing the binary mask with the soft-weighting scheme brings an additional +0.20 dB PSNR [S1, unofficial]. The total improvement of +2.67 dB over the baseline demonstrates that HAC and SACA contribute complementarily [S1, unofficial].
*   **Strengths**: Reduces the influence of topologically isolated anchors, alleviating feature isolation [S1, unofficial]. Adapts to topological sparsity variation across scenes and levels via soft-weighting [S1, unofficial].
*   **Limitations**: Requires hash-based matching to identify containment relations, which may add implementation complexity [S1, unofficial].
*   **When to use**: Applied at the anchor-feature aggregation stage alongside HAC on structured 3DGS backbones like CityGS-X, Octree-GS, and Proxy-GS [S1, unofficial].

## Background
SACA is part of the TopoGS method, introduced in "TopoGS: Topology-Aware Anchor Feature Aggregation for Large-Scale 3D Gaussian Splatting" [S1, unofficial]. It was developed to address feature isolation in large-scale 3D Gaussian Splatting by incorporating octree containment into the aggregation process [S1, unofficial].

## Sources
[S1] TopoGS: Topology-Aware Anchor Feature Aggregation for Large-Scale 3D Gaussian Splatting, https://arxiv.org/abs/2609.27868, fetched 2026-10-30 (unofficial)
