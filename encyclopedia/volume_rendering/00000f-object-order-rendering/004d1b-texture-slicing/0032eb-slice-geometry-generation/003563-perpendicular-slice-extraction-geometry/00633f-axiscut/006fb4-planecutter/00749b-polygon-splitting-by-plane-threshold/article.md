# Polygon Splitting by Plane Threshold

Also called: Polygon Clipping by Plane, Polygon Splitting, SPLITPOLYGON

## Overview
Polygon Splitting by Plane Threshold partitions a 2D polygon (typically a triangle) into two sub-polygons based on a 3D plane threshold [S2]. It solves the problem of determining which parts of a polygon lie on either side of a cutting plane, returning the vertices of the resulting "below" and "above" polygons [S2]. It is distinguished from general polygon clipping algorithms by operating directly in barycentric coordinates relative to a reference simplex, avoiding explicit conversion to Cartesian space for the input vertices, and using a Sutherland-Hodgman style single-pass iteration [S2].

## How it works
**Inputs:**
*   $\mathbf{P}$: A list of vertices representing the input polygon in barycentric coordinates relative to a reference triangle (simplex) [S2].
*   $\mathbf{V}_\sigma \in \mathbb{R}^{3 \times 3}$: The vertices of the reference simplex, where each row $\mathbf{V}_{\sigma, i}$ is a 3D Cartesian coordinate vector [S2].
*   $t$: The scalar threshold value for the cutting plane [S2].
*   $\ell$: The index of the axis (0, 1, or 2) along which the plane is defined (i.e., the plane is $x_\ell = t$) [S2].

**Outputs:**
*   $\mathbf{P}_{below}$: A list of barycentric vertices for the polygonal region where the Cartesian coordinate $x_\ell \leq t$ [S2].
*   $\mathbf{P}_{above}$: A list of barycentric vertices for the polygonal region where the Cartesian coordinate $x_\ell > t$ [S2].

**Data Structures:**
*   Vertices are stored as lists of tuples or arrays [S2].
*   Barycentric coordinates $\mathbf{b} = (w_0, w_1, w_2)$ satisfy $\sum w_i = 1$ [G].
*   Cartesian conversion is implicit via dot product with the simplex's axis-specific coordinates [S2].

**Steps:**
1.  Initialize two empty lists: $\mathbf{P}_{below} \leftarrow []$ and $\mathbf{P}_{above} \leftarrow []$ [S2].
2.  Extract the $\ell$-th Cartesian coordinate for each vertex of the reference simplex $\mathbf{V}_\sigma$ [S2]. Let $\mathbf{c}^\ell$ be the vector containing these values: $\mathbf{c}^\ell_i = \mathbf{V}_{\sigma, i, \ell}$ for $i \in \{0, 1, 2\}$ [S2].
3.  Iterate through each edge of the polygon $\mathbf{P}$, defined by consecutive vertices $\mathbf{b}_{curr}$ and $\mathbf{b}_{next}$ [S2]. The loop runs for $i$ from $0$ to $|\mathbf{P}| - 1$, where $\mathbf{b}_{curr} = \mathbf{P}[i]$ and $\mathbf{b}_{next} = \mathbf{P}[(i+1) \bmod |\mathbf{P}|]$ [S2].
4.  Compute the Cartesian coordinate $x$ along axis $\ell$ for the current and next vertices using barycentric interpolation:
    $$x_{curr} = \mathbf{b}_{curr} \cdot \mathbf{c}^\ell = \sum_{j=0}^{2} \mathbf{b}_{curr, j} \cdot \mathbf{V}_{\sigma, j, \ell}$$
    $$x_{next} = \mathbf{b}_{next} \cdot \mathbf{c}^\ell = \sum_{j=0}^{2} \mathbf{b}_{next, j} \cdot \mathbf{V}_{\sigma, j, \ell}$$ [S2].
5.  Classify the current vertex $\mathbf{b}_{curr}$:
    *   If $x_{curr} \leq t$, append $\mathbf{b}_{curr}$ to $\mathbf{P}_{below}$ [S2].
    *   Otherwise, append $\mathbf{b}_{curr}$ to $\mathbf{P}_{above}$ [S2].
6.  Check if the edge $(\mathbf{b}_{curr}, \mathbf{b}_{next})$ crosses the plane threshold [S2]. This occurs if one endpoint is below or on the plane and the other is strictly above:
    $$\text{crosses} = (x_{curr} \leq t) \neq (x_{next} \leq t)$$ [S2].
7.  If the edge crosses the plane:
    *   Compute the intersection parameter $\alpha$:
        $$\alpha = \frac{t - x_{curr}}{x_{next} - x_{curr}}$$ [S2].
    *   Compute the barycentric coordinates of the intersection point $\mathbf{b}_{int}$ by linearly interpolating between $\mathbf{b}_{curr}$ and $\mathbf{b}_{next}$:
        $$\mathbf{b}_{int} = (1 - \alpha) \cdot \mathbf{b}_{curr} + \alpha \cdot \mathbf{b}_{next}$$ [S2].
    *   Append $\mathbf{b}_{int}$ to both $\mathbf{P}_{below}$ and $\mathbf{P}_{above}$ [S2].
8.  After processing all edges, return the pair $(\mathbf{P}_{below}, \mathbf{P}_{above})$ [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def split_polygon_by_plane_threshold(P, V_sigma, t, l):
    """
    Split a polygon P in barycentric coords by a plane x_l = t.
    
    Args:
        P: List of barycentric vertices (tuples/lists of length 3).
        V_sigma: 3x3 array of simplex vertices (rows are vertices, cols are x,y,z).
        t: Threshold value.
        l: Axis index (0, 1, or 2).
        
    Returns:
        (P_below, P_above): Lists of barycentric vertices.
    """
    P_below = []
    P_above = []
    
    # Extract the l-th coordinate of each simplex vertex
    c_l = [V_sigma[i][l] for i in range(3)]
    
    n = len(P)
    for i in range(n):
        b_curr = P[i]
        b_next = P[(i + 1) % n]
        
        # Compute Cartesian coordinates along axis l
        x_curr = sum(b_curr[j] * c_l[j] for j in range(3))
        x_next = sum(b_next[j] * c_l[j] for j in range(3))
        
        # Classify current vertex
        if x_curr <= t:
            P_below.append(b_curr)
        else:
            P_above.append(b_curr)
            
        # Check for edge crossing
        curr_below = (x_curr <= t)
        next_below = (x_next <= t)
        
        if curr_below != next_below:
            # Compute intersection parameter
            denom = x_next - x_curr
            alpha = (t - x_curr) / denom
            
            # Compute intersection point in barycentric coords
            b_int = [
                (1 - alpha) * b_curr[j] + alpha * b_next[j]
                for j in range(3)
            ]
            
            P_below.append(b_int)
            P_above.append(b_int)
            
    return (P_below, P_above)
```

**Parameters and Edge Cases:**
*   **Threshold $t$**: Determines the plane position. Vertices with $x_\ell = t$ are included in $\mathbf{P}_{below}$ [S2].
*   **Degenerate Edges**: If $x_{curr} = x_{next}$, the edge is parallel to the plane [S2]. The condition $(x_{curr} \leq t) \neq (x_{next} \leq t)$ will be false, so no intersection is computed [S2].
*   **Precision**: Floating-point comparisons for $x_{curr} \leq t$ should be consistent. The sources use strict inequality for the "above" set implicitly by the complement of $\leq$ [S2].

## Subtopics

### [2D Polygon Subtraction for Occlusion Culling](23790-2d-polygon-subtraction-for-occlusion-culling.md)
A method to compute the visible portion of a subject polygon by subtracting convex occluder polygons, used for 2D occlusion culling or silhouette generation. It treats earlier faces as solid and subtracts them from later faces using a grid spatial index and AABB broad-phase culling. Unlike [Polygon Splitting by Plane Threshold](23041-polygon-splitting-by-plane-threshold.md), which splits a polygon by a single plane, this method iteratively clips a polygon against the edges of a convex occluder to remove fully occluded regions.

## Operating characteristics
*   **Time Complexity**: $O(N)$, where $N$ is the number of vertices in the input polygon $\mathbf{P}$ [G]. Each vertex and edge is processed exactly once [S2].
*   **Memory Complexity**: $O(N)$ for the output lists, as the total number of vertices in $\mathbf{P}_{below}$ and $\mathbf{P}_{above}$ is at most $N + 2$ (each crossing adds one vertex to each list) [S2].
*   **Strengths**: Efficient single-pass algorithm [S2]. Avoids explicit 3D-to-2D projection or coordinate transformation overhead by working in barycentric space relative to the simplex [G]. Suitable for differentiable rendering pipelines as it is composed of differentiable operations (linear interpolation, comparisons) [S2].
*   **Limitations**: Assumes the input polygon is defined relative to a specific simplex $\mathbf{V}_\sigma$ [S2]. The output polygons are in barycentric coordinates, which may require conversion back to Cartesian space for further geometric processing [S2].

## Background
The method is presented as Algorithm 6: SPLITPOLYGON in the context of differentiable voxelization of surface representations [S2]. It is used to split polygons by plane thresholds during geometric processing steps [S2].

## Sources
[S1] Accelerating the ray tracing of height fields, https://doi.org/10.1145/988834.988878, fetched 2026-10-30
[S2] Differentiable Voxelization of Surface Representations, https://doi.org/10.1145/3799902.3811203, fetched 2026-10-27
