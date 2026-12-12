# Visible Zone Algorithm

Also called: ComputeVisibilityMask, Hall-Holt and Rusinkiewicz Visible Zone Algorithm, Visibility Mask Computation

## Overview
The Visible Zone Algorithm is a conservative visibility computation method that determines which elements of a scene are potentially visible from a set of viewpoints by projecting them into screen space and selecting the front-most elements within a specified thickness [S2, unofficial]. It sets itself apart from its siblings, such as [Probabilistic Culling](2833-probabilistic-culling.md) and [Occlusion-Aware Visibility Filter](17171-occlusion-aware-visibility-filter.md), by providing a deterministic, exact visibility mask based on geometric projection rather than statistical estimates or screen-space feedback, ensuring no visible detail is incorrectly culled [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ points $P = \{p_1, \dots, p_N\}$ (typically Gaussian centroids or geometric vertices), a set of $K$ viewpoints $V = \{v_1, \dots, v_K\}$, and a thickness parameter $\tau$ [S1].
*   **Output:** An $N \times K$ binary visibility matrix $O$, where $O[i, j] = 1$ if point $p_i$ is visible from viewpoint $v_j$, and $0$ otherwise [S1].

**Data Structures:**
*   **Visibility Matrix $O$:** A 2D array of size $N \times K$ [S1].
*   **Projection Map $M$:** A dictionary or hash map mapping pixel coordinates $(u, v)$ to a list of points projected to that pixel [S1].
*   **Point List:** The input points $P$ are accessed by index $i$ [S1].

**Steps:**
1.  Initialize the output visibility matrix $O$ with zeros [S1].
2.  Iterate through each viewpoint $j$ from $1$ to $K$:
    a.  Let $c = V[j]$ be the current viewpoint [S1].
    b.  Retrieve the extrinsic matrix $d$ and intrinsic matrix $K_{int}$ for viewpoint $c$ [S1].
    c.  Initialize an empty list/map $M$ to store points projected to the same pixel [S1].
    d.  For each point $i$ from $1$ to $N$:
        i.  Let $p = P[i]$ be the current point [S1].
        ii. Compute the 2D screen coordinates $(u, v)$ by forward projecting $p$ using $d$ and $K_{int}$ [S1].
        iii. Add $p$ to the list associated with pixel $(u, v)$ in $M$ [S1].
    e.  Initialize an empty set $M^*$ to store the visible points for this viewpoint [S1].
    f.  For each list $L_{u,v}$ in $M$ (representing points at pixel $(u, v)$):
        i.  Sort $L_{u,v}$ by depth $z$ (distance from camera) in ascending order [S1].
        ii. Select the first $\tau$ points from the sorted list and add them to $M^*$ [S1].
    g.  For each point $i$ from $1$ to $N$:
        i.  If $P[i]$ is in $M^*$, set $O[i, j] = 1$ [S1].
3.  Return $O$ [S1].

**Formulas:**
*   **Forward Projection:** $(u, v) = \text{Project}(p, d, K_{int})$ [S1].
*   **Visibility Condition:** $O[i, j] = 1 \iff P[i] \in \bigcup_{(u,v)} \text{TopK}(L_{u,v}, \tau)$ [S1].

**Parameters:**
*   $\tau$ (Thickness): The number of front-most points considered visible per pixel. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Precision:** The algorithm relies on accurate depth sorting and guarantees less than one pixel of screen-space deviation [S2, unofficial]. Floating-point precision errors in projection or depth comparison can lead to incorrect visibility assignments [G].
*   **Boundaries:** Points exactly on the boundary of the view frustum must be handled consistently to avoid flickering or missing data [G].
*   **Degenerate Input:** If multiple points project to the exact same pixel with identical depth, the sort order is arbitrary. This is acceptable for conservative visibility as long as the count $\tau$ is respected [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ComputeVisibilityMask(P, V, tau):
    """
    Compute visibility mask for points P from viewpoints V.
    P: List of N points, each with x, y, z attributes.
    V: List of K viewpoints, each with extrinsic (4x4) and intrinsic (3x3) matrices.
    tau: Integer, number of front-most points per pixel to mark as visible.
    Returns: N x K matrix O.
    """
    N = len(P)
    K = len(V)
    O = [[0] * K for _ in range(N)]

    for j in range(K):
        viewpoint = V[j]
        extrinsic = viewpoint.extrinsic_matrix
        intrinsic = viewpoint.intrinsic_matrix
        
        # Map from pixel (u,v) to list of points
        pixel_map = {}
        
        for i in range(N):
            point = P[i]
            # Project 3D point to 2D screen coordinates
            u, v = forward_project(point, extrinsic, intrinsic)
            
            if (u, v) not in pixel_map:
                pixel_map[(u, v)] = []
            pixel_map[(u, v)].append(point)
            
        # Set of points visible in this view (M*)
        visible_points = set()
        
        for points_at_pixel in pixel_map.values():
            # Sort by depth (z-coordinate) ascending
            points_at_pixel.sort(key=lambda p: p.z)
            
            # Take the first tau points
            for k in range(min(tau, len(points_at_pixel))):
                visible_points.add(points_at_pixel[k])
                
        # Update visibility matrix
        for i in range(N):
            if P[i] in visible_points:
                O[i][j] = 1
                    
    return O

def forward_project(point, extrinsic, intrinsic):
    """
    Projects a 3D point to 2D screen coordinates using standard pinhole camera model.
    Assumes extrinsic is 4x4 transformation matrix and intrinsic is 3x3 camera matrix.
    """
    # Transform to camera space (homogeneous coordinates)
    cam_x = extrinsic[0][0]*point.x + extrinsic[0][1]*point.y + extrinsic[0][2]*point.z + extrinsic[0][3]
    cam_y = extrinsic[1][0]*point.x + extrinsic[1][1]*point.y + extrinsic[1][2]*point.z + extrinsic[1][3]
    cam_z = extrinsic[2][0]*point.x + extrinsic[2][1]*point.y + extrinsic[2][2]*point.z + extrinsic[2][3]
    
    # Project to normalized device coordinates
    ndc_x = cam_x / cam_z
    ndc_y = cam_y / cam_z
    
    # Apply intrinsic matrix (simplified for 2D projection)
    # Assuming intrinsic[0][0] is fx, intrinsic[1][1] is fy, intrinsic[0][2] is cx, intrinsic[1][2] is cy
    u = ndc_x * intrinsic[0][0] + intrinsic[0][2]
    v = ndc_y * intrinsic[1][1] + intrinsic[1][2]
    
    return u, v
```

## Subtopics

### [Approximate Visibility Algorithm](13128-approximate-visibility-algorithm.md)
A method to compute approximate visibility for line drawings from volume data by reducing the number of vertices checked for occlusion, trading accuracy for performance. It sets itself apart from the exact visibility algorithm [Visible Zone Algorithm](9086-visible-zone-algorithm.md) by sacrificing worst-case correctness for a predictable speedup factor, making it suitable for large datasets where interactive frame rates are prioritized over perfect occlusion handling.

### [Window-Closing Visibility Detection](21435-window-closing-visibility-detection.md)
Window-Closing Visibility Detection is a conservative visibility culling method designed for perspective navigation within large, tubular datasets, specifically virtual colonoscopy. It solves the problem of efficiently identifying which subvolumes (represented as boxes) lie within the current viewing frustum without performing expensive per-box frustum intersection tests for all candidates. It sets itself apart from its parent, the [Visible Zone Algorithm](9086-visible-zone-algorithm.md), by utilizing a 2D screen-space projection approach that iteratively shrinks a culling window, and from its sibling, the [Approximate Visibility Algorithm](13128-approximate-visibility-algorithm.md), by relying on the geometric "twisted" nature of the colon to guarantee that occlusion is handled via window degeneration rather than approximate distance bounds.

## Operating characteristics
The algorithm achieves real-time frame rates for 2D and 2.5D datasets [S2, unofficial]. For a model with 13 million triangles on a cluster of 16 PCs, the accuracy guarantee costs 128 hours of precomputation [S2, unofficial]. The method guarantees less than one pixel of screen-space deviation and correct visibility [S2, unofficial].

## Background
The Visible Zone Algorithm was developed by Hall-Holt and Rusinkiewicz [58] for conservative visibility computation with incremental updates [S2, unofficial].

## Sources
[S1] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
[S2] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
