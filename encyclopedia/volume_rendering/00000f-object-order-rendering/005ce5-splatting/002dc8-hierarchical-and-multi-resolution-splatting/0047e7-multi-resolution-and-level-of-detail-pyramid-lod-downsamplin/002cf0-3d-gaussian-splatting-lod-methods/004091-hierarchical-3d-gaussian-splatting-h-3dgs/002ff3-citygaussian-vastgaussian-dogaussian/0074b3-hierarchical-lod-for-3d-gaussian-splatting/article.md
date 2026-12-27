# Hierarchical LOD for 3D Gaussian Splatting

Also called: 3DGS Hierarchy, 3DGS LOD, Hierarchical LOD for 3D Gaussian Splitting

## Overview
Hierarchical LOD for 3D Gaussian Splatting constructs a tree-based hierarchy of 3D Gaussian primitives to enable real-time rendering of large-scale scenes by providing Level-of-Detail (LOD) solutions [S1, S2]. It differs from flat rasterization by merging child Gaussians into intermediate nodes that retain the full attribute set of a primitive (mean, covariance, SH coefficients, and a modified opacity/falloff), allowing the renderer to swap high-resolution leaf nodes for lower-resolution interior nodes based on screen-space granularity [S1, S2].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of optimized 3D Gaussian primitives $\mathcal{G} = \{g_i\}$, where each $g_i$ has mean $\mu_i$, covariance $\Sigma_i$, spherical harmonic coefficients $SH_i$, and opacity $o_i$ [S1, S2].
*   A camera view $V$ defined by projection matrices [S1, S2].

**Outputs:**
*   A Bounding Volume Hierarchy (BVH) tree where every node (leaf or interior) is associated with a 3D Gaussian [S1, S2].
*   A set of active nodes (the "cut") for the current view $V$ [S1, S2].

### Data Structures

**Node Structure:**
Each node in the hierarchy stores the attributes of a single 3D Gaussian:
*   `mean`: 3D vector $\mu \in \mathbb{R}^3$ [S1, S2].
*   `covariance`: 3x3 symmetric matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ [S1, S2].
*   `sh_coeffs`: Spherical Harmonic coefficients [S1, S2].
*   `falloff`: A scalar value replacing standard opacity for interior nodes [S1, S2].
*   `children`: List of child nodes (empty for leaves) [S1, S2].
*   `aabb`: Axis-Aligned Bounding Box enclosing the node's spatial extent [S1, S2].

**Leaf Nodes:**
*   Correspond directly to the original optimized Gaussians from the training process [S1, S2].
*   `falloff` equals the original opacity $o_i$ [S1, S2].

**Interior Nodes:**
*   Created by merging children [S1, S2].
*   `falloff` is computed as $\frac{\sum w'_i}{S_p}$, where $S_p$ is the surface area of the parent's ellipsoid [S1, S2]. This value may exceed 1 [S1, S2].

### Steps

1.  **Hierarchy Generation (BVH Construction):**
    1.  Compute the initial root AABB enclosing all primitives. The extent is calculated as 3 times the stored size of the Gaussians to capture their projected cutoff [S2].
    2.  Recursively split nodes using a binary median split:
        *   Identify the longest axis of the current node's AABB [S1, S2].
        *   Project the means $\mu_i$ of all Gaussians in the node onto this axis [S1, S2].
        *   Partition the primitives into two groups based on the median of these projections [S1, S2].

2.  **Merging Attributes (Bottom-Up):**
    For each interior node, compute its Gaussian attributes from its children $i=1 \dots N$ starting from the leaves [S1, S2].

    2.1. **Compute Unnormalized Weights:**
    Calculate the contribution weight $w'_i$ for each child. The sources derive this from the integral of the projected 2D Gaussian, assuming isotropy and low overlap [S1, S2]:
    $$ w'_i = o_i \sqrt{|\Sigma'_i|} $$
    where $\Sigma'_i$ is the projected 2D covariance matrix [S1, S2]. In practice, the surface area $S_i$ of the 3D ellipsoid is used instead of $\sqrt{|\Sigma'_i|}$ [S1, S2]:
    $$ w'_i = o_i S_i $$
    [S1, S2]

    2.2. **Normalize Weights:**
    $$ w_i = \frac{w'_i}{\sum_{j=1}^N w'_j} $$
    [S1, S2]

    2.3. **Merge Mean:**
    $$ \mu^{(parent)} = \sum_{i=1}^N w_i \mu_i^{(child)} $$
    [S1, S2]

    2.4. **Merge Covariance:**
    $$ \Sigma^{(parent)} = \sum_{i=1}^N w_i \left( \Sigma_i^{(child)} + (\mu_i^{(child)} - \mu^{(parent)})(\mu_i^{(child)} - \mu^{(parent)})^T \right) $$
    [S1, S2]

    2.5. **Merge SH Coefficients:**
    $$ SH^{(parent)} = \sum_{i=1}^N w_i SH_i^{(child)} $$
    [S1, S2]

    2.6. **Compute Falloff:**
    Calculate the surface area $S_p$ of the parent's merged ellipsoid (derived from $\Sigma^{(parent)}$) [S1, S2].
    $$ \text{falloff} = \frac{\sum_{i=1}^N w'_i}{S_p} $$
    [S1, S2]

3.  **Hierarchy Cut Selection:**
    Given a view $V$, select a set of nodes to render such that screen-space detail is preserved while minimizing draw calls [S1, S2].

    3.1. **Define Granularity:**
    For a node $n$, compute its projected screen-space bounding box. The granularity $\epsilon(n)$ is defined as the largest dimension (length) of this projected bounding box [S2].

    3.2. **Select Cut:**
    Identify all nodes $n$ such that $\epsilon(n) \le \tau_\epsilon$, where $\tau_\epsilon$ is the target granularity threshold (typically 1 pixel or less) [S2].
    *   If a node satisfies the condition, it is included in the cut [S2].
    *   If a node does not satisfy the condition, its children are evaluated [S2].
    *   The cut is found in linear time, as the AABB of a parent can never appear smaller than one of its children [S2].

4.  **Smooth Transition (Interpolation):**
    To avoid popping artifacts when switching between LOD levels, interpolate between the selected node $n$ and its parent $p$ (or children) [S1, S2].

    4.1. **Calculate Interpolation Weight:**
    Evaluate $\epsilon(n)$ and $\epsilon(p)$ [S1, S2]. The interpolation weight $t_n$ is derived from the ratio of these granularities [S1, S2]. (Exact formula for $t_n$ is not fully explicit in the provided text snippets, but it depends on $\epsilon(n)$ and $\epsilon(p)$) [S1, S2].

    4.2. **Handle Rotation Ambiguity:**
    When interpolating, directly interpolating rotation matrices can cause undesired rotations [S2]. The method handles this by rendering the two children with the same parameters as the parent and progressively interpolating towards their separate values [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Node:
    def __init__(self, aabb=None, children=None, gaussian=None):
        self.aabb = aabb
        self.children = children if children else []
        self.gaussian = gaussian

def compute_ellipsoid_surface(cov_matrix):
    # Approximates surface area S_i proportional to sqrt(det(cov)) [G]
    det = np.linalg.det(cov_matrix)
    return np.sqrt(max(det, 1e-10))

def merge_gaussians(children):
    if not children:
        return None, None, None, 0.0
    unnormalized_weights = []
    for child in children:
        S_i = compute_ellipsoid_surface(child['cov'])
        unnormalized_weights.append(child['opacity'] * S_i)
    sum_w_prime = sum(unnormalized_weights)
    if sum_w_prime == 0:
        return children[0]['mean'], children[0]['cov'], children[0]['sh'], 0.0
    weights = [w / sum_w_prime for w in unnormalized_weights]
    merged_mean = sum(w * c['mean'] for w, c in zip(weights, children))
    merged_cov = sum(w * (c['cov'] + np.outer(c['mean'] - merged_mean, c['mean'] - merged_mean)) for w, c in zip(weights, children))
    merged_sh = sum(w * c['sh'] for w, c in zip(weights, children))
    S_p = compute_ellipsoid_surface(merged_cov)
    falloff = sum_w_prime / S_p if S_p > 0 else 0.0
    return merged_mean, merged_cov, merged_sh, falloff

def build_bvh(gaussians):
    def compute_aabb(gs):
        means = np.array([g['mean'] for g in gs])
        covs = np.array([g['cov'] for g in gs])
        # 3x stored size to capture extent [S2]
        extents = np.sqrt(np.diag(covs)) * 3.0
        mins = means - extents
        maxs = means + extents
        return np.vstack([mins, maxs]).min(axis=0), np.vstack([mins, maxs]).max(axis=0)

    def split(node, gs):
        if len(gs) <= 1:
            node.gaussian = gs[0] if gs else None
            return
        mins, maxs = node.aabb
        extents = maxs - mins
        axis_idx = np.argmax(extents)
        projections = [g['mean'][axis_idx] for g in gs]
        median_val = np.median(projections)
        left_gs = [g for g, p in zip(gs, projections) if p < median_val]
        right_gs = [g for g, p in zip(gs, projections) if p >= median_val]
        if not left_gs or not right_gs:
            node.gaussian = gs[0]
            return
        left_node = Node(aabb=compute_aabb(left_gs))
        right_node = Node(aabb=compute_aabb(right_gs))
        node.children = [left_node, right_node]
        split(left_node, left_gs)
        split(right_node, right_gs)
        left_g = left_node.gaussian if left_node.gaussian else {'mean': np.zeros(3), 'cov': np.eye(3)*0.01, 'sh': np.zeros(10), 'opacity': 0}
        right_g = right_node.gaussian if right_node.gaussian else {'mean': np.zeros(3), 'cov': np.eye(3)*0.01, 'sh': np.zeros(10), 'opacity': 0}
        merged_mean, merged_cov, merged_sh, falloff = merge_gaussians([left_g, right_g])
        node.gaussian = {'mean': merged_mean, 'cov': merged_cov, 'sh': merged_sh, 'opacity': falloff}

    root_aabb = compute_aabb(gaussians)
    root = Node(aabb=root_aabb)
    split(root, gaussians)
    return root

def get_hierarchy_cut(root, camera_proj, target_granularity=1.0):
    active_nodes = []
    def traverse(node):
        mins, maxs = node.aabb
        corners = np.array([[mins[0], mins[1], mins[2]], [maxs[0], maxs[1], maxs[2]]])
        homo = np.hstack([corners, np.ones((2, 1))])
        projected = (camera_proj @ homo.T).T
        xy = projected[:, :2] / projected[:, 2:3]
        width = np.max(xy[:, 0]) - np.min(xy[:, 0])
        height = np.max(xy[:, 1]) - np.min(xy[:, 1])
        epsilon = max(width, height)
        if epsilon <= target_granularity:
            active_nodes.append(node)
        else:
            for child in node.children:
                traverse(child)
    traverse(root)
    return active_nodes

def rasterize_gaussian(g, camera_proj):
    # Standard 3DGS rasterization: project mean, compute 2D covariance, evaluate alpha [G]
    return 0.5
```

### Parameters
*   **Bounding Box Expansion Factor:** 3x the stored size of Gaussians [S1, S2].
*   **Target Granularity ($\tau_\epsilon$):** Threshold for projected AABB axis lengths, typically 1 pixel or less [S1, S2].

### Edge Cases and Pitfalls
*   **Falloff > 1:** The calculated falloff value for intermediate nodes can exceed 1. This is handled by clamping the resulting $\alpha$ values to 1 during $\alpha$-blending [S1].
*   **Rotation Ambiguity:** Interpolating between nodes with different rotation axes can cause undesired rotations. The method handles this by rendering the two children with the same parameters as the parent and progressively interpolating towards their separate values [S2].
*   **Isotropy Assumption:** The weight derivation assumes Gaussians are nearly isotropic with little overlap and low perspective distortion. Typical scenes may violate this, requiring additional measures (not detailed in the provided snippets) to improve quality at higher LOD levels [S1].

## Operating characteristics

*   **Time Complexity:** Time complexity for hierarchy generation is not given in the sources. Cut selection runs in linear time, or constant time per node in a massively parallel setting [S2].
*   **Memory Complexity:** Memory complexity is not given in the sources.
*   **Performance:** Enables real-time rendering of very large scenes by reducing the number of primitives rendered at a distance [S1, S2].
*   **Strengths:** Maintains visual quality at high LODs by accurately merging attributes; supports smooth transitions [S1, S2].
*   **Limitations:** Increased memory overhead; potential artifacts if isotropy assumption is violated [S1, S2].

## Background

*   **Origin:** The method was introduced in the paper "A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets" [S1, S2].
*   **History:** It builds upon the original 3D Gaussian Splatting method [Kerbl et al. 2023] by adding a hierarchical structure to handle large-scale scenes [S1, S2].
*   **Usage:** Used for real-time rendering of large-scale 3D scenes, particularly in the context of CityGaussian, VastGaussian, and DoGaussian [S1, S2].

## Sources

[S1] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://inria.hal.science/hal-04568786v1, fetched 2026-10-27
[S2] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31
