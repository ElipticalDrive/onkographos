# Projected Mesh Filtering

Also called: Multi-Plane Mesh Cutting

## Overview
Projected Mesh Filtering is a post-processing technique that removes mesh geometry lying outside the spatial extent of a ground-truth reference by projecting vertices onto the XY, XZ, and YZ planes and iteratively cutting the mesh based on 2D containment [S1, unofficial]. It differs from general simplification methods by relying on external reference data for spatial culling rather than intrinsic geometric metrics, and from vertex optimization by modifying topology (removing vertices/triangles) rather than adjusting positions [S1, unofficial].

## How it works
**Inputs:**
- Prediction mesh $M_{pred}$: Vertices $V_{pred}$, Triangles $T_{pred}$ [S1, unofficial].
- Ground-truth mesh $M_{gt}$: Vertices $V_{gt}$ (used to define the valid region) [S1, unofficial].
- `kernel_size`: Size of the kernel used in the projected mesh cutting operation. Typical value: 15 [S1, unofficial].

**Outputs:**
- Filtered mesh $M_{filtered}$: Subset of $V_{pred}$ and $T_{pred}$ where all vertices lie within the projected bounds of $M_{gt}$ [S1, unofficial].

**Data Structures:**
- `contour_points`: List of 2D points defining the boundary of the projected ground-truth shape [S1, unofficial].
- `old_to_new_indices`: Map from original vertex index to new contiguous index [S1, unofficial].
- `valid_mask`: Boolean array indicating which vertices are retained [S1, unofficial].

**Steps:**
1. **Projection and Contour Generation:**
   For each axis-aligned plane ($P \in \{XY, XZ, YZ\}$):
   a. Project $V_{gt}$ onto $P$ to obtain 2D points [S1, unofficial].
   b. Compute contours from the projected ground-truth vertices to form `contour_points` [S1, unofficial].
   c. Dilate `contour_points` using a kernel of size `kernel_size` to create a tolerance buffer [S1, unofficial].
2. **Vertex Filtering:**
   For each plane $P$:
   a. Project all vertices $v \in V_{pred}$ onto $P$ [S1, unofficial].
   b. Determine if each projected prediction vertex is inside any of the ground-truth contours using a point-in-polygon test [S1, unofficial].
   c. Update `valid_mask`: a vertex is valid only if it passed the containment test for all three planes (XY, XZ, and YZ) [S1, unofficial].
3. **Mesh Reconstruction:**
   a. Create `old_to_new_indices` map for vertices where `valid_mask` is true [S1, unofficial].
   b. Update triangle indices: if a vertex index is in `old_to_new_indices`, replace it; otherwise, set it to -1 [S1, unofficial].
   c. Filter triangles to keep only those where all three indices are valid (not -1) [S1, unofficial].
   d. Construct a new mesh object with the filtered vertices and triangles [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def projected_mesh_filtering(v_pred, t_pred, v_gt, kernel_size=15):
    # Initialize validity mask for all prediction vertices
    valid = [True] * len(v_pred)
    
    # Define projection planes: indices to keep, index to drop
    planes = [
        ([0, 1], 2),  # XY plane
        ([0, 2], 1),  # XZ plane
        ([1, 2], 0)   # YZ plane
    ]
    
    for keep_idx, drop_idx in planes:
        # 1. Project Ground Truth vertices to 2D
        v_gt_proj = [(v[keep_idx[0]], v[keep_idx[1]]) for v in v_gt]
        
        # 2. Compute convex hull of projected ground-truth points
        hull_indices = compute_2d_convex_hull(v_gt_proj)
        contour = [v_gt_proj[i] for i in hull_indices]
        
        # 3. Dilate contour by kernel_size
        dilated_contour = dilate_polygon(contour, kernel_size)
        
        # 4. Project Prediction vertices to 2D
        v_pred_proj = [(v[keep_idx[0]], v[keep_idx[1]]) for v in v_pred]
        
        # 5. Point-in-polygon test for each projected vertex
        inside = [is_point_in_polygon(p, dilated_contour) for p in v_pred_proj]
        
        # 6. Update validity mask (intersection across all planes)
        valid = [valid[i] and inside[i] for i in range(len(valid))]
        
    # 7. Filter vertices
    v_filtered = [v_pred[i] for i in range(len(v_pred)) if valid[i]]
    
    # 8. Map old indices to new indices
    old_to_new = {}
    new_idx = 0
    for i in range(len(valid)):
        if valid[i]:
            old_to_new[i] = new_idx
            new_idx += 1
            
    # 9. Filter triangles
    t_filtered = []
    for tri in t_pred:
        if all(idx in old_to_new for idx in tri):
            t_filtered.append(tuple(old_to_new[idx] for idx in tri))
            
    return v_filtered, t_filtered

def compute_2d_convex_hull(points):
    # Standard convex hull algorithm (Monotone Chain) [G]
    sorted_pts = sorted(enumerate(points), key=lambda x: (x[1][0], x[1][1]))
    if len(sorted_pts) <= 2:
        return [i for i, _ in sorted_pts]
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower = []
    for p in sorted_pts:
        while len(lower) >= 2 and cross(lower[-2][1], lower[-1][1], p[1]) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(sorted_pts):
        while len(upper) >= 2 and cross(upper[-2][1], upper[-1][1], p[1]) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return [i for i, _ in hull]

def dilate_polygon(contour, radius):
    # Standard convex hull dilation: compute centroid and scale outward by radius [G]
    if not contour:
        return []
    cx = sum(p[0] for p in contour) / len(contour)
    cy = sum(p[1] for p in contour) / len(contour)
    dilated = []
    for p in contour:
        dx = p[0] - cx
        dy = p[1] - cy
        dist = (dx**2 + dy**2)**0.5
        if dist > 0:
            dilated.append((p[0] + dx * radius / dist, p[1] + dy * radius / dist))
        else:
            dilated.append(p)
    return dilated

def is_point_in_polygon(point, polygon):
    # Standard ray-casting algorithm for point-in-polygon test [G]
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside
```

**Parameters:**
- `kernel_size`: Size of the kernel used in the projected mesh cutting operation. Typical value: 15 [S1, unofficial].

**Edge Cases:**
- **Degenerate Ground Truth:** If $M_{gt}$ has no volume or is empty, the contour is undefined [G]. Handle by returning the original mesh or raising an error.
- **Precision:** Point-in-polygon tests are sensitive to floating-point errors near boundaries [G]. The dilation step mitigates this by providing a margin.
- **Non-Manifold Input:** If $M_{pred}$ is non-manifold, the triangle filtering step may produce isolated vertices or degenerate triangles [G]. Post-process to remove degenerate triangles (area < $\epsilon$).

## Subtopics

### [Mesh Simplification and Optimization](8588-mesh-post-processing-and-simplification.md)
Reduces triangle count via edge collapse; choose when memory is constrained, not when spatial accuracy relative to a reference is needed [G].

### [Vertex Position Optimization and Error Minimization](10991-vertex-position-optimization-and-error-minimization.md)
Adjusts vertex positions to fit the isosurface; choose when geometric fidelity is critical, not when topology removal is required [G].

### [Marching Cubes Boundary Cap](13166-marching-cubes-boundary-cap.md)
Closes open boundaries; choose when the mesh is incomplete, not when filtering external noise [G].

### [Voxel-based Object Simplification via Multi-layered Marching Cubes](19772-voxel-based-object-simplification-via-multi-layered-marching.md)
Simplifies via voxel coarsening; choose for hierarchical simplification, not for reference-based culling [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
Originated in the context of neural surface reconstruction evaluation, specifically within the `dn-splatter` framework for filtering meshes extracted from 2D Gaussian Splatting or similar implicit representations [S1, unofficial]. It addresses the issue of noisy or extended geometry in predicted meshes that exceeds the bounds of the ground-truth object [S1, unofficial].

## Sources
[S1] maturk/dn-splatter, https://github.com/maturk/dn-splatter, fetched 2026-10-27 (unofficial)
