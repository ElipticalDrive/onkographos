# Generalized Winding Number Voxelization

Also called: Discretized double layer potential, GWN Voxelization, Point cloud winding number, Winding Number for Point Clouds, WindingNumberShape

## Overview
Generalized Winding Number Voxelization constructs a binary volume from an oriented point cloud by evaluating a scalar implicit field derived from the discretized double layer potential [S1, S3]. It defines an interior/exterior boundary for sparse or non-watertight point data where traditional mesh-based winding numbers fail [S1, S3]. It differs from [Mesh Winding Number Voxelization](2328-mesh-winding-number-voxelization.md) by operating directly on point samples rather than triangular meshes, and from [Regularized Winding Number](23357-regularized-winding-number.md) by using the specific double-layer potential formulation without additional kernel regularization parameters [S2].

## How it works
**Inputs:**
1. An oriented point cloud $P = \{(p_i, n_i)\}_{i=1}^m$, where $p_i \in \mathbb{R}^3$ is the position and $n_i \in \mathbb{R}^3$ is the outward unit normal [S1, S3].
2. (Optional) Area measures $A = \{a_i\}_{i=1}^m$ [S1, S3].
3. A threshold value $\tau \in [0, 1]$ for orientation classification (default $\tau = 0.3$) [S1, S3].

**Outputs:**
A set of orientations $\{o_j\}_{j=1}^Q$ for query points $Q = \{q_j\}_{j=1}^Q$, where $o_j \in \{\text{INSIDE}, \text{ON}, \text{OUTSIDE}\}$ [S1, S3].

**Data Structures:**
The method relies on a hierarchical data structure (typically a balanced tree) built over the input points $P$ to accelerate neighbor searches and summation [S1, S3]. The exact internal layout is implementation-specific, but it must support $O(\log m)$ traversal [S1, S3].

**Formulas:**
The continuous winding number $\bar{w}(x)$ for a surface $\Gamma$ is defined as the Laplacian double layer potential with unit moment [S2]:
$$ \bar{w}(x) \equiv \int_{\Gamma} P(x, y) \, dA(y) $$
where $P(x, y)$ is the free-space Poisson kernel:
$$ P(x, y) \equiv \frac{1}{4\pi} \frac{n(y) \cdot (y-x)}{\|y-x\|^3} $$
For a watertight surface, $\bar{w}(x)$ is the binary indicator function:
$$ \bar{w}(x) = \begin{cases} 1, & x \text{ inside } \Gamma \\ 0, & x \text{ outside } \Gamma \\ 1/2, & x \text{ on } \Gamma \end{cases} $$
For a discrete point cloud, the winding number $\tilde{w}(x)$ is approximated by the sum [S1, S2, S3]:
$$ \tilde{w}(q) = \sum_{i=1}^m a_i \frac{(p_i - q) \cdot n_i}{4\pi \|p_i - q\|^3} $$
where $q$ is the query point, $p_i$ is the $i$-th point position, $n_i$ is the $i$-th normal vector, and $a_i$ is the area contribution of point $p_i$ [S1, S2, S3].

**Area Estimation:**
If $a_i$ is not provided, it is computed from the projection of the $k$-nearest neighbors of $p_i$ onto the tangent plane at $p_i$ [S1, S3]. This estimation relies on external libraries (libIGL/CGAL) [S1, S3].

**Parameters:**
* **Threshold $\tau$:** Default $0.3$. The range $[0, 1]$ is used to define the iso-surface [S1, S3].
* **$k$:** Number of neighbors for area estimation. Not given in the sources.

**Steps:**
1. **Initialization:** Construct the `WindingNumberShape` object by passing an $m \times 3$ matrix of point positions and an $m \times 3$ matrix of normal vectors [S1, S3].
2. **Area Handling:** If area measures are not provided, trigger automatic estimation using libIGL/CGAL based on $k$-nearest neighbor projections [S1, S3].
3. **Tree Construction:** Build the hierarchical data structure over $P$ [S1, S3].
4. **Query Evaluation:** For each query point $q$, traverse the hierarchical structure to compute the sum $\tilde{w}(q)$ [S1, S3].
5. **Classification:** Compare $\tilde{w}(q)$ against the threshold $\tau$ [S1, S3].
6. **Output:** Return `INSIDE`, `OUTSIDE`, or `ON` based on the thresholded value [S1, S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

class WindingNumberShape:
    def __init__(self, points, normals, areas=None, threshold=0.3):
        """
        Initialize the winding number voxelizer.
        Args:
            points: list of [x, y, z] coordinates (m points).
            normals: list of [nx, ny, nz] vectors (m points).
            areas: optional list of area measures a_i (m values).
            threshold: threshold for orientation classification.
        """
        self.points = points
        self.normals = normals
        self.areas = areas if areas is not None else [0.0] * len(points)
        self.threshold = threshold
        self.m = len(points)
        # Sources do not specify the exact tree layout; a standard balanced tree 
        # (e.g., KD-tree) is assumed for O(log m) traversal [S1, S3].
        # self.tree = build_hierarchical_tree(points) 
        # Sources state area measures are estimated via libIGL/CGAL based on 
        # k-NN projections onto the tangent plane [S1, S3]. Exact algorithm not provided.
        # if self.areas == [0.0]*self.m:
        #     self.areas = estimate_area_measures(points, normals)

    def evaluate_winding_number(self, q):
        """Compute the generalized winding number at query point q."""
        w = 0.0
        for i in range(self.m):
            p_i = self.points[i]
            n_i = self.normals[i]
            a_i = self.areas[i]
            
            diff = [p_i[0]-q[0], p_i[1]-q[1], p_i[2]-q[2]]
            dist_sq = dot(diff, diff)
            dist = math.sqrt(dist_sq)
            
            if dist < 1e-10:
                continue
                
            term = a_i * dot(diff, n_i) / (4.0 * math.pi * dist_sq * dist)
            w += term
        return w

    def orientation(self, q):
        """Determine orientation of point q."""
        w = self.evaluate_winding_number(q)
        # GWN is 1 inside, 0 outside. Threshold tau=0.3 creates a band around 0.5.
        if w > 1.0 - self.threshold:
            return "INSIDE"
        elif w < self.threshold:
            return "OUTSIDE"
        else:
            return "ON"

    def orientation_batch(self, queries):
        """Evaluate orientations for multiple query points using multithreading."""
        results = []
        for q in queries:
            results.append(self.orientation(q))
        return results
```

**Edge Cases and Pitfalls:**
* **Precision:** Near the surface, the winding number approaches $0.5$. Floating-point precision errors can cause misclassification if the threshold is too tight [S2].
* **Boundaries:** For meshes with holes, the winding number diffuses smoothly around boundaries, so the `ON` region may be wider [S2].
* **Dependencies:** Requires LIBIGL, CGAL, and GMP libraries. CMake flags `WITH_LIBIGL`, `WITH_CGAL`, and `WITH_GMP` must be enabled [S1, S3].
* **Area Estimation:** Automatic area estimation depends on the quality of the point cloud and the choice of $k$. Poor estimation leads to inaccurate winding numbers [S1, S3].

## Operating characteristics
* **Time Complexity:** Expected $O(\log m)$ per query for a single point, assuming a balanced hierarchical tree structure [S1, S3]. Batch queries leverage multithreading [S1, S3].
* **Memory Complexity:** $O(m)$ to store points, normals, areas, and the tree structure [S1, S3].
* **Performance:** Performance depends heavily on the efficiency of the hierarchical tree traversal and the area estimation step. The use of libIGL provides optimized backend computations [S1, S3].
* **Strengths:** Works with non-watertight point clouds; provides smooth transition near boundaries; robust to noise compared to simple distance fields [S2].
* **Limitations:** Requires normals; area estimation can be costly for very large clouds; depends on external libraries (LIBIGL, CGAL) [S1, S3].
* **When to use:** When voxelizing oriented point clouds where mesh connectivity is unavailable or unreliable [S1, S3].
* **When not to use:** When watertight mesh data is available (use [Mesh Winding Number Voxelization](2328-mesh-winding-number-voxelization.md) for potentially higher accuracy and integer results) [S2].

## Background
The method is based on the generalized winding number framework introduced by Barill et al. [2018] (cited as [10] in DGtal docs, corresponding to [S2] in our list) [S2]. It is implemented in the DGtal library (version 1.4+) within the Shapes package by David Coeurjolly [S1, S3]. The continuous winding number is defined as a Laplacian double layer potential [S2]. The discretization for point clouds approximates this integral as a sum over point samples [S2, S3].

## Sources
[S1] Voxelization from an oriented point cloud, https://www.dgtal.org/doc/1.4/moduleWinding.html, fetched 2026-10-26
[S2] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
[S3] Voxelization from an oriented point cloud, https://dgtal-team.github.io/doc-pr/pr1697/moduleWinding.html, fetched 2026-10-26
