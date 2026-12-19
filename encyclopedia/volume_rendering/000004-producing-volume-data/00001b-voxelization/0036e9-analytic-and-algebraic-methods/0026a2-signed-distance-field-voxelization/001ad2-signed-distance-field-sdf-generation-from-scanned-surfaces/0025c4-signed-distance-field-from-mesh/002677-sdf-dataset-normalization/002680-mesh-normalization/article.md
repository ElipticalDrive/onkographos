# Mesh Normalization

Also called: Mesh Normalization and Voxelization, Mesh Scaling and Normalization

## Overview
Mesh Normalization transforms a raw 3D mesh into a canonical coordinate space by centering it at the origin and scaling it to fit within a unit cube or a target volume range [S2, S3, unofficial]. It solves the problem of inconsistent mesh scales and positions prior to discretization [S3, unofficial]. It differs from [SDF Grid Resampling from File](4878-sdf-grid-resampling-from-file.md) and [SDF Training Data Resampling](13279-sdf-training-data-resampling.md) by operating on continuous mesh geometry rather than discrete grid data [S3, unofficial]. It differs from [Mesh Loading and Normalization](7069-mesh-loading-and-normalization.md) by focusing specifically on the geometric transformation logic without including file I/O or acceleration structure construction [S1, unofficial].

## How it works
**Inputs:** A 3D mesh defined by a set of vertices $V \in \mathbb{R}^{N \times 3}$ and optionally faces/edges [G].
**Outputs:** A normalized mesh with vertices $V' \in \mathbb{R}^{N \times 3}$ transformed to a canonical space [G].

### Data Structures
*   **Vertices:** Array of shape $(N, 3)$ containing $(x, y, z)$ coordinates [G].
*   **AABB (Axis-Aligned Bounding Box):** Defined by two 3D vectors: `min_bound` and `max_bound` [S1, unofficial].

### Steps (Axis-Aligned Bounding Box Method)
1.  **Compute Bounds:** Calculate the minimum and maximum coordinates along each axis for all vertices [S1, unofficial].
    $$ \text{min\_bound} = \min_{v \in V} v $$
    $$ \text{max\_bound} = \max_{v \in V} v $$
2.  **Compute Center:** Calculate the centroid of the bounding box [S1, unofficial].
    $$ \text{center} = \frac{\text{min\_bound} + \text{max\_bound}}{2} $$
3.  **Compute Scale:** Determine the maximum extent of the bounding box [S1, unofficial].
    $$ \text{extent} = \text{max\_bound} - \text{min\_bound} $$
    $$ \text{scale} = \max(\text{extent}) $$
4.  **Translate and Scale:** Transform each vertex $v$ to $v'$ [S1, unofficial].
    $$ v' = \frac{v - \text{center}}{\text{scale}} $$
    This maps the mesh into the range $[-0.5, 0.5]^3$ [S3, unofficial].
5.  **Clip:** Clip the normalized vertices slightly inside the unit cube to avoid boundary issues [S1, unofficial].
    $$ v' = \text{clip}(v', -0.5 + \epsilon, 0.5 - \epsilon) $$
    Where $\epsilon$ is a small epsilon, e.g., $10^{-6}$ [S1, unofficial].

### Steps (Variance Normalization Method)
An alternative approach that normalizes based on the distribution of points rather than the bounding box [S4, unofficial].
1.  **Compute Center of Mass (COM):**
    $$ \text{com} = \frac{1}{N} \sum_{i=1}^{N} v_i $$
2.  **Translate to Origin:**
    $$ v_{\text{temp}} = v_i - \text{com} $$
3.  **Compute Covariance Matrix:**
    $$ C = \frac{1}{N} \sum_{i=1}^{N} v_{\text{temp}, i} v_{\text{temp}, i}^T $$
4.  **Compute Scale Factor:**
    $$ s = \frac{1}{\sqrt{\text{tr}(C)}} = \frac{1}{\sqrt{C_{00} + C_{11} + C_{22}}} $$
5.  **Scale and Translate Back:**
    $$ v' = (v_{\text{temp}} \times s) + \text{com} $$
    The method translates back to the original COM after scaling, preserving the original position but normalizing the spread [S4, unofficial].

### Pseudocode (AABB Method)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def normalize_mesh_aabb(vertices: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """
    Normalize mesh vertices to [-0.5 + epsilon, 0.5 - epsilon]^3.
    
    Args:
        vertices: Array of shape (N, 3) containing vertex coordinates.
        epsilon: Small value to clip boundaries.
        
    Returns:
        Normalized vertices array of shape (N, 3).
    """
    if vertices.size == 0:
        return vertices

    # 1. Compute AABB
    min_bound = np.min(vertices, axis=0)
    max_bound = np.max(vertices, axis=0)
    
    # 2. Compute Center
    center = (min_bound + max_bound) / 2.0
    
    # 3. Compute Scale
    max_extent = np.max(max_bound - min_bound)
    
    # Guard against division by zero for degenerate meshes (points or lines) [G]
    if max_extent == 0:
        return vertices
        
    scale = max_extent
    
    # 4. Translate and Scale
    normalized_vertices = (vertices - center) / scale
    
    # 5. Clip to avoid boundary issues
    return np.clip(normalized_vertices, -0.5 + epsilon, 0.5 - epsilon)
```

### Parameters
*   **Target Range:** Typically $[-0.5, 0.5]^3$ [S1, S3, unofficial] or scaled to $[0, H] \times [0, W] \times [0, D]$ for voxelization [S3, unofficial].
*   **Epsilon:** $10^{-6}$ is used to prevent vertices from lying exactly on voxel boundaries, which can cause ambiguity in voxelization [S1, unofficial].
*   **Voxel Size:** A specific `voxel_size` is used to create the grid within the bounds $(-0.5, -0.5, -0.5)$ to $(0.5, 0.5, 0.5)$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Degenerate Meshes:** If the mesh consists of a single point or a line, `max_extent` is 0, leading to division by zero; a guard must check for this [G].
*   **Reversibility:** If original coordinates are needed later for inverse transformation or color interpolation, the `center` and `scale` must be stored [S1, unofficial]. The inverse transformation is $v = \frac{v'}{\text{scale}} + \text{center}$ [S1, unofficial].

## Subtopics

### [Mesh Loading and Normalization](7069-mesh-loading-and-normalization.md)
This method loads a 3D mesh from a file, extracts its geometric primitives, normalizes the geometry to a canonical space, and constructs an acceleration structure for ray tracing. It solves the problem of converting raw asset files into a format suitable for analytic voxelization or SDF generation. It differs from [Mesh Normalization](3796-mesh-normalization.md) by including file I/O and acceleration structure construction steps, and from [SDF Generation from Scanned Surfaces](3795-sdf-generation-from-scanned-surfaces.md) by stopping at the mesh representation rather than computing the distance field.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] GAP-LAB-CUHK-SZ/gaustudio, https://github.com/GAP-LAB-CUHK-SZ/gaustudio, fetched 2026-10-26 (unofficial)
[S2] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S3] mesh-voxelization/README.md at master, https://github.com/davidstutz/mesh-voxelization/blob/master/README.md, fetched 2026-10-26 (unofficial)
[S4] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
