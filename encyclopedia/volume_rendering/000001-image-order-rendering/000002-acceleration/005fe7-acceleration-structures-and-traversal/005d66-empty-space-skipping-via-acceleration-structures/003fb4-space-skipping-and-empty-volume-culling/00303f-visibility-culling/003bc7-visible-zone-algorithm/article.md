# Visible Zone Algorithm
Also called: ComputeVisibilityMask, Hall-Holt and Rusinkiewicz Visible Zone Algorithm, Visibility Mask Computation

## Overview
The Visible Zone Algorithm is a conservative visibility computation method that determines which elements of a scene are visible from a set of viewpoints by projecting them onto a 2D screen and selecting the front-most elements within a specified thickness [S1][S2, unofficial]. It solves the problem of efficiently culling occluded geometry or volume samples by precomputing a visibility mask, enabling real-time frame rates for large datasets [S2, unofficial].

## How it works
The algorithm computes a binary visibility matrix $O$ of size $N \times K$, where $N$ is the number of input points (e.g., Gaussian centroids) and $K$ is the number of viewpoints [S1].

**Inputs:**
*   $P$: A set of $N$ 3D points, $P = \{p_1, \dots, p_N\}$ [S1].
*   $V$: A set of $K$ viewpoints, $V = \{v_1, \dots, v_K\}$ [S1].
*   $\tau$: The visibility thickness, an integer specifying how many front-most points per pixel are considered visible [S1].

**Outputs:**
*   $O$: An $N \times K$ matrix where $O[i, j] = 1$ if point $p_i$ is visible from viewpoint $v_j$, and $0$ otherwise [S1].

**Data Structures:**
*   $M$: A dictionary mapping pixel coordinates $(u, v)$ to a list of points projected to that pixel [S1].
*   $M^*$: A set of points identified as visible for the current viewpoint [S1].

**Steps:**
1.  Initialize the output matrix $O$ with zeros [S1].
2.  For each viewpoint $j$ from $0$ to $K-1$:
    a.  Let $c = V[j]$ be the current camera [S1].
    b.  Retrieve the extrinsic matrix $d$ and intrinsic matrix $K_{\text{int}}$ for camera $c$ [S1].
    c.  Initialize an empty dictionary $M$ to store points grouped by pixel [S1].
    d.  For each point $i$ from $0$ to $N-1$:
        i.  Let $p = P[i]$ [S1].
        ii. Compute the 2D projection $x_c = (u, v)$ and depth $z$ using $\text{ForwardProjection}(p, d, K_{\text{int}})$ [S1].
        iii. Append $p$ to the list $M_{u,v}$ associated with pixel $(u, v)$ in $M$ [S1].
    e.  Initialize an empty set $M^*$ [S1].
    f.  For each pixel $(u, v)$ in $M$:
        i.  Let $L = M_{u,v}$ be the list of points projected to $(u, v)$ [S1].
        ii. Sort $L$ in ascending order of depth $z$ (distance from camera) [S1].
        iii. For $k$ from $0$ to $\tau-1$:
            1.  If $k < |L|$, add $L[k]$ to $M^*$ [S1].
    g.  For each point $i$ from $0$ to $N-1$:
        i.  If $P[i] \in M^*$, set $O[i, j] = 1$ [S1].
3.  Return $O$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ComputeVisibilityMask(P, V, tau):
    """
    Compute visibility mask for points P from viewpoints V.
    
    Args:
        P: List of N 3D points (vectors).
        V: List of K camera objects. Each camera has 'extrinsic' (4x4 matrix) 
           and 'intrinsic' (3x3 matrix) attributes.
        tau: Integer, number of front-most points per pixel to mark as visible.
        
    Returns:
        O: 2D list (N x K) of integers (0 or 1).
    """
    N = len(P)
    K = len(V)
    O = [[0] * K for _ in range(N)]
    
    for j in range(K):
        camera = V[j]
        d = camera.extrinsic
        K_intr = camera.intrinsic
        
        M = {}
        
        for i in range(N):
            p = P[i]
            u, v, z = ForwardProjection(p, d, K_intr)
            
            if (u, v) not in M:
                M[(u, v)] = []
            M[(u, v)].append((p, z))
            
        M_star = set()
        
        for (u, v), point_list in M.items():
            point_list.sort(key=lambda item: item[1])
            
            for k in range(tau):
                if k < len(point_list):
                    M_star.add(point_list[k][0])
                    
        for i in range(N):
            if P[i] in M_star:
                O[i][j] = 1
                
    return O

def ForwardProjection(p, d, K_intr):
    """Projects a 3D point to 2D pixel coordinates and returns depth."""
    p_hom = [p[0], p[1], p[2], 1.0]
    p_cam_hom = MatrixVectorMultiply(d, p_hom)
    x_cam, y_cam, z_cam = p_cam_hom[0], p_cam_hom[1], p_cam_hom[2]
    
    p_proj_hom = MatrixVectorMultiply(K_intr, [x_cam, y_cam, z_cam])
    u = p_proj_hom[0] / p_proj_hom[2]
    v = p_proj_hom[1] / p_proj_hom[2]
    
    return (u, v, z_cam)

def MatrixVectorMultiply(M, v):
    """Standard matrix-vector multiplication."""
    res = [0.0] * len(M)
    for i in range(len(M)):
        for j in range(len(M[0])):
            res[i] += M[i][j] * v[j]
    return res
```

**Parameters:**
*   $\tau$: The thickness parameter. A typical value is not explicitly given in the sources, but it controls the trade-off between visibility accuracy and culling aggressiveness [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The algorithm is described as conservative with less than one pixel of screen-space deviation [S2, unofficial]. Floating-point precision in projection and sorting may affect which points are considered front-most [G].
*   **Boundaries:** Points projected outside the image bounds are implicitly ignored by the pixel grid [G].
*   **Degenerate Input:** If $\tau$ is larger than the number of points projected to a pixel, only the available points are added to $M^*$ [S1].

## Subtopics

### [Approximate Visibility Algorithm](13128-approximate-visibility-algorithm.md)
A method to compute approximate visibility for line drawings from volume data by reducing the number of vertices checked for occlusion, trading accuracy for performance. It sets itself apart from the exact visibility algorithm [Visible Zone Algorithm](9086-visible-zone-algorithm.md) by sacrificing worst-case correctness for a predictable speedup factor, making it suitable for large datasets where interactive frame rates are prioritized over perfect occlusion handling.

### [Window-Closing Visibility Detection](21435-window-closing-visibility-detection.md)
Window-Closing Visibility Detection is a conservative visibility culling method designed for perspective navigation within large, tubular datasets, specifically virtual colonoscopy. It solves the problem of efficiently identifying which subvolumes (represented as boxes) lie within the current viewing frustum without performing expensive per-box frustum intersection tests for all candidates. It sets itself apart from its parent, the [Visible Zone Algorithm](9086-visible-zone-algorithm.md), by utilizing a 2D screen-space projection approach that iteratively shrinks a culling window, and from its sibling, the [Approximate Visibility Algorithm](13128-approximate-visibility-algorithm.md), by relying on the geometric twisted nature of the colon to guarantee that occlusion is handled via window degeneration rather than approximate distance bounds.

## Operating characteristics
The algorithm is capable of achieving real-time frame rates for 2D and 2.5D datasets [S2, unofficial]. However, the precomputation cost can be significant; for a model with 13 million triangles, the accuracy guarantee costs 128 hours of precomputation on a cluster of 16 PCs [S2, unofficial]. The time complexity is dominated by the projection and sorting steps: $O(K \cdot N \log N)$ in the worst case if sorting is performed per pixel, or $O(K \cdot N)$ if bucket sort is used for pixel mapping [G]. Memory complexity is $O(N \cdot K)$ for the output matrix and $O(N)$ for the intermediate structures per viewpoint [G].

## Background
The Visible Zone Algorithm was developed by Hall-Holt and Rusinkiewicz [S2, unofficial]. It is cited in the context of out-of-core visualization techniques for large datasets [S2, unofficial]. The algorithm is also referenced in the context of visibility-based geometry pruning for neural plenoptic scene representations, specifically PlenOctrees [S1].

## Sources
[S1] Visibility-Based Geometry Pruning of Neural Plenoptic Scene Representations, https://doi.org/10.1109/tmm.2025.3618548, fetched 2026-10-26
[S2] New Techniques for Out-Of-Core Visualization of Large Datasets, https://ctsilva.github.io/thesis/wagner-correa-thesis.pdf, fetched 2026-10-30 (unofficial)
