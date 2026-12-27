# Binary Gaussian Hierarchy Construction
Also called: Binary Tree Gaussian Hierarchy
## Overview
Binary Gaussian Hierarchy Construction organizes a set of 3D Gaussians into a binary tree structure to enable Level-of-Detail (LoD) rendering and efficient memory management for ultra-large-scale scenes [S1, unofficial]. It differs from flat Gaussian lists by aggregating primitives into internal nodes, allowing the renderer to update only the parameters of the cut set chosen for each training view [S1, unofficial].
## How it works
**Inputs:** A set of $N$ 3D Gaussians, each defined by position $\mathbf{p}$, covariance matrix $\mathbf{\Sigma}$ (or scale $\mathbf{s}$ and rotation $\mathbf{q}$), spherical harmonic coefficients $\mathbf{c}$, and base color $\mathbf{c}_0$ [G].
**Outputs:** A binary tree where leaf nodes contain the original Gaussian parameters and internal nodes contain merged approximations of their children [S1, unofficial].

**Data Structures:**
The hierarchy is a binary tree. Each node $u$ contains:
- `is_leaf`: Boolean flag indicating leaf status [G].
- `params`: Gaussian parameters (list of primitives for leaves, single merged primitive for internal nodes) [G].
- `left`, `right`: Pointers to child nodes [G].

**Merged Parameters:**
Internal nodes store a single merged Gaussian that approximates the union of its children [S1, unofficial]. The exact aggregation formula is not provided in the sources [G].

**Construction Steps:**
1. **Leaf Initialization:** Create leaf nodes for each input Gaussian, storing full parameters: position $\mathbf{p}$, covariance $\mathbf{\Sigma}$, SH coefficients $\mathbf{c}$, and color $\mathbf{c}_0$ [S1, unofficial].
2. **Tree Building:** Recursively pair adjacent leaf nodes (or subtrees) to form internal nodes. Internal nodes store merged approximations of their two child nodes [S1, unofficial].
3. **Optimization:** During training, Gaussian properties are optimized using standard loss propagation [S1, unofficial]. The method updates only the parameters of the cut set chosen for each training view [S1, unofficial]. Gradients may propagate to Gaussians in the middle of the hierarchy, diffusing over the entire hierarchy over the course of training and leading to smooth transitions from the highest to the lowest LoD [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Gaussian:
    def __init__(self, p, cov, sh, color):
        self.p = p
        self.cov = cov
        self.sh = sh
        self.color = color

class GaussianNode:
    def __init__(self, is_leaf, params=None):
        self.is_leaf = is_leaf
        self.params = params
        self.left = None
        self.right = None

def merge_gaussians(g1, g2):
    # Exact aggregation formula is not provided in the sources [G]
    # Standard weighted average used as implementation placeholder [G]
    p = (g1.p + g2.p) / 2.0
    color = (g1.color + g2.color) / 2.0
    cov = (g1.cov + g2.cov) / 2.0
    sh = (g1.sh + g2.sh) / 2.0
    return Gaussian(p, cov, sh, color)

def build_hierarchy(gaussians):
    if len(gaussians) == 1:
        return GaussianNode(is_leaf=True, params=gaussians[0])
    # Pairing strategy (e.g., spatial or arbitrary) is not specified in the sources [G]
    mid = len(gaussians) // 2
    left_child = build_hierarchy(gaussians[:mid])
    right_child = build_hierarchy(gaussians[mid:])
    merged_params = merge_gaussians(left_child.params, right_child.params)
    return GaussianNode(is_leaf=False, params=merged_params, left=left_child, right=right_child)
```

**Parameters:**
Typical values for tree depth, merge weights, or LoD thresholds are Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
Precision, boundaries, and degenerate input handling are Not given in the sources [S1, unofficial].
## Subtopics

### [Gaussian Octree LOD Generation](24854-gaussian-octree-lod-generation.md)
A method to generate Level-of-Detail (LOD) representations of 3D Gaussian Splatting models from point clouds by building an octree where each node contains a single aggregated Gaussian parameter set, allowing efficient traversal and sampling at different depths. It differs from sibling methods by aggregating multiple input points into a single Gaussian primitive per octree node, rather than storing individual splats or using fixed-grid voxelization.

### [Hierarchical Gaussian Rendering with Adaptive Thresholding](24876-hierarchical-gaussian-rendering-with-adaptive-thresholding.md)
A rendering technique that uses a hierarchy of Gaussians (nodes) to selectively render subsets of the scene based on a spatial threshold relative to the camera's field of view, reducing computational cost by only processing relevant nodes.

## Operating characteristics
**Time Complexity:** Construction and traversal complexity are Not given in the sources [S1, unofficial].
**Memory Complexity:** The hierarchy stores $O(N)$ Gaussians in leaves and $O(N)$ merged Gaussians in internal nodes (assuming a full binary tree) [S1, unofficial]. This doubles the memory usage compared to a flat list but enables efficient culling [S1, unofficial].
**Performance:** The method addresses tight memory requirements by updating only the parameters of the cut set chosen for each training view [S1, unofficial]. Rendering performance shows approximately 21.8 FPS for 1000 frames on test scenes, with view selection reducing the active node count from 290,572 to 89,451 [S1, unofficial].
**Strengths:** Efficient memory management, support for LoD, smooth transitions between detail levels [S1, unofficial].
**Limitations:** Increased memory overhead due to internal nodes, complexity in merging Gaussian parameters accurately [S1, unofficial].
## Background
The method is introduced in "A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory" [S1, unofficial]. It addresses the challenge of rendering massive 3D Gaussian Splatting models that exceed GPU memory limits by organizing Gaussians into a hierarchy that can be streamed or sampled at different levels of detail [S1, unofficial].
## Sources
[S1] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
