# Regular-Grid Mesh Intersection

Also called: Ray-Mesh Quadrature

## Overview
Regular-Grid Mesh Intersection computes intersections between a ray and a regular-grid mesh $M$ of size $P \times P \times P$ with $O(P)$ complexity [S1]. It differs from general ray-mesh intersection algorithms by exploiting the structured topology of the regular grid to restrict the search space to a linear number of voxels and faces, enabling efficient quadrature for neural field rendering [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [S1].
- Regular-grid mesh $M$ defined on a grid of size $P \times P \times P$ [S1].
- Acceleration grid $G \in \mathbb{R}^{P \times P \times P}$, where each element indicates geometry likelihood [S1].
- Training progress fraction to determine pruning aggressiveness [S1].
- Scene type flag (e.g., unbounded 360°) [S1].

**Outputs:**
- A set of quadrature points (intersection points) between the ray and the mesh faces [S1].

**Data Structures:**
- **Acceleration Grid $G$**: A 3D array of size $P \times P \times P$ [S1]. Each element is a real number used as a threshold filter with $\tau_G = 0.1$ [S1].
- **Mesh $M$**: Implicitly defined by the regular grid vertices, consisting of faces incident to voxel vertices [S1].

**Numbered Steps:**
1. **Compute Intersected Voxels:** Solve $3P$ ray-plane intersections to determine the set of voxels intersected by the ray [S1]. Using these intersection points, identify at most $3P$ intersected voxels [S1].
2. **Prune Empty Voxels (Conditional):** Use the acceleration grid $G$ to prune voxels unlikely to contain geometry based on threshold $\tau_G = 0.1$ [S1].
   - **Training Stage 1 (First Quarter):** Do not use $G$ for pruning [S1]. Keep all $3P$ intersected voxels and all $3P$ intersection points [S1].
   - **Training Stage 2 (Second Quarter):** Use $G$ to remove empty voxels [S1]. Keep at most $3P/2$ non-empty voxels and the $3P/2$ intersection points closest to the camera [S1].
   - **Training Stage 3 (Rest of Training):** Use $G$ to remove empty voxels [S1]. Keep at most $3P/4$ intersection points [S1].
   - **Batch Size Adjustment:** Double the training batch size each time the number of intersections is halved [S1].
3. **Compute Quadrature Points:** For each kept voxel, compute intersections between the ray and the faces of $M$ that are incident to the voxel’s vertex [S1]. This yields the final set of quadrature points [S1].
4. **Special Case for Unbounded 360° Scenes:** For concentric boxes in unbounded 360° scenes, compute their intersections and keep all of them, bypassing the pruning steps above [S1].

**Formulas:**
- The exact mathematical formulation for the ray-plane intersection parameter and voxel indexing is not given in the sources [S1]. Standard implementations compute the ray parameter $t = (c - \mathbf{o}_i) / \mathbf{d}_i$ for grid planes at $c = i/P$, and map the resulting point to voxel indices via $\lfloor \mathbf{p} P \rfloor$ [G].

**Parameters:**
- $\tau_G = 0.1$: Threshold for pruning voxels in the acceleration grid [S1].
- $P$: Grid resolution (dimension of the regular grid) [S1].

**Edge Cases and Pitfalls:**
- **Precision:** Division by zero occurs when $\mathbf{d}_i = 0$; a small epsilon guard ($10^{-8}$) is required [G].
- **Boundaries:** Intersection points must be clamped to voxel face bounds to avoid duplicate or out-of-mesh quadrature points [G].
- **Degenerate Input:** Unbounded 360° scenes with concentric boxes require bypassing pruning to retain all intersections [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regular_grid_mesh_intersection(ray_origin, ray_direction, accel_grid, P, training_progress, is_unbounded_360):
    """
    Compute intersections between a ray and a regular-grid mesh.
    
    Args:
        ray_origin: 3D vector, origin of the ray.
        ray_direction: 3D vector, direction of the ray.
        accel_grid: 3D array of size P x P x P, values indicate geometry likelihood.
        P: Integer, grid resolution.
        training_progress: Float in [0, 1], normalized training progress.
        is_unbounded_360: Boolean, true for unbounded 360 degree scenes.
        
    Returns:
        list of intersection points (quadrature points).
    """
    EPS = 1e-8
    intersected_voxels = []
    voxel_distances = []
    
    # Step 1: Solve 3P ray-plane intersections to find intersected voxels
    for axis in range(3):
        for i in range(P):
            plane_coord = i / P
            denom = ray_direction[axis]
            if abs(denom) > EPS:
                t = (plane_coord - ray_origin[axis]) / denom
                if t > 0:
                    point = ray_origin + t * ray_direction
                    # Compute voxel index from intersection point
                    voxel_idx = tuple(min(int(point[d] * P), P - 1) for d in range(3))
                    if voxel_idx not in intersected_voxels:
                        intersected_voxels.append(voxel_idx)
                        voxel_distances.append(t)
                        
    kept_voxels = []
    kept_distances = []
    
    if is_unbounded_360 or training_progress < 0.25:
        kept_voxels = intersected_voxels
        kept_distances = voxel_distances
    else:
        # Filter by acceleration grid threshold
        filtered = [(v, d) for v, d in zip(intersected_voxels, voxel_distances) if accel_grid[v] >= 0.1]
        # Sort by distance along ray to keep closest points
        filtered.sort(key=lambda x: x[1])
        # Limit based on training stage
        limit = int(1.5 * P) if training_progress < 0.5 else int(0.75 * P)
        kept_voxels = [v for v, d in filtered[:limit]]
        kept_distances = [d for v, d in filtered[:limit]]
        
    # Step 3: Compute quadrature points by intersecting ray with voxel faces
    quadrature_points = []
    for voxel in kept_voxels:
        # Intersect ray with faces of M incident to the voxel's vertex
        # Sources do not specify exact face enumeration; standard approach iterates over voxel boundaries
        for axis in range(3):
            for boundary in (0, 1):
                plane_coord = (voxel[axis] + boundary) / P
                denom = ray_direction[axis]
                if abs(denom) > EPS:
                    t = (plane_coord - ray_origin[axis]) / denom
                    if t > 0:
                        point = ray_origin + t * ray_direction
                        # Check if point lies within voxel bounds on other axes
                        valid = True
                        for d in range(3):
                            if d != axis:
                                if not (voxel[d] / P <= point[d] <= (voxel[d] + 1) / P):
                                    valid = False
                                    break
                        if valid:
                            quadrature_points.append(point)
    return quadrature_points
```

## Operating characteristics
- **Time Complexity:** $O(P)$ for computing intersections [S1].
- **Memory Complexity:** Requires storage for the acceleration grid $G \in \mathbb{R}^{P \times P \times P}$ [S1].
- **Performance:** The method reduces the number of intersection tests, enabling efficient neural field rendering [S1].
- **Strengths:** Linear complexity with respect to grid resolution $P$; efficient pruning via acceleration grid [S1].
- **Limitations:** Accuracy of the acceleration grid $G$ is low in the first quarter of training, necessitating full voxel retention initially [S1].

## Background
The method is described in the context of MobileNeRF, which exploits the polygon rasterization pipeline for efficient neural field rendering [S1]. It was introduced to address the computational cost of ray-mesh intersections in neural rendering [S1].

## Sources
[S1] MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures, https://doi.org/10.1109/cvpr52729.2023.01590, fetched 2026-10-26
