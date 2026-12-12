# Multi-resolution Surface Feature Encoding

Also called: Per-face LOD feature encoding

## Overview
Multi-resolution Surface Feature Encoding increases feature density in regions requiring high-frequency detail by creating virtual vertices within mesh faces, controlled by a per-face Level of Detail (LOD) factor $k_i$, without modifying the actual mesh topology [S1, unofficial]. It sets itself apart from standard neural vertex features by allowing adaptive refinement of sparse meshes to capture high-frequency illumination details, and differs from static multi-resolution grids by concentrating computation only on actual scene geometry rather than unnecessary space [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A mesh $M$ with a set of faces $F$. For each face $i \in F$, the method requires the original vertex features $\{g_v\}$, the face geometry (vertices and edges), and a per-face LOD factor $k_i$ [S1, unofficial].
*   **Output:** A continuous feature field defined over the mesh surface, allowing interpolation at any query point $x$ using virtual vertices generated within the faces [S1, unofficial].

**Data Structures:**
*   **Original Vertices:** Store trainable neural features $g_v$ [S1, unofficial].
*   **Virtual Vertices:** For each face $i$, a set of virtual vertices is generated on a regular triangular grid [S1, unofficial]. The number of vertices $N(i)$ associated with the subdivided mesh $M_i$ is given by $N(i) = (k_i + 1)^2 (k_i + 2)$ [S1, unofficial]. Each virtual vertex stores a trainable neural feature [S1, unofficial].
*   **LOD Factors:** A scalar $k_i$ for each face $i$, specifying the number of segments each edge is divided into [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set all per-face LOD factors to $k_i = 1$ [S1, unofficial]. This means no virtual vertices are added initially, and the method behaves like standard neural vertex features [S1, unofficial].
2.  **Adaptive Refinement (Training):** During training, adaptively increase $k_i$ based on loss statistics to allocate higher spatial resolution to challenging regions [S1, unofficial]. When a face is refined (i.e., $k_i$ increases), generate new virtual vertices [S1, unofficial]. Initialize their features via interpolation from the existing representation (original or previously virtual vertices) [S1, unofficial]. These new features replace the originals in the active set for that face, allowing the network to refine its capacity [S1, unofficial].
3.  **Query Processing:** For a spatial query point $x$ within an original triangle face $i$, with barycentric coordinates $(u, v)$ relative to the original triangle vertices:
    a. Compute integer grid coordinates and remainders:
    $$ \bar{u} = \lfloor k_i u \rfloor, \quad \tilde{u} = k_i u - \bar{u} $$
    $$ \bar{v} = \lfloor k_i v \rfloor, \quad \tilde{v} = k_i v - \bar{v} $$
    b. Identify the virtual sub-triangle containing $x$ using the integer grid coordinates $(\bar{u}, \bar{v})$ [S1, unofficial].
    c. Determine local barycentric coordinates $(u', v')$ within the virtual sub-triangle based on the sum of remainders:
    $$ (u', v') = \begin{cases} (\tilde{u}, \tilde{v}) & \text{if } \tilde{u} + \tilde{v} \le 1 \\ (1 - \tilde{u}, 1 - \tilde{v}) & \text{otherwise} \end{cases} $$
    d. Perform barycentric interpolation using the features of the three corresponding virtual vertices to get the final feature $f_x$:
    $$ f_x = (1 - u' - v') \cdot g_a + u' \cdot g_b + v' \cdot g_c $$
    where $\{g_a, g_b, g_c\}$ are the features of the three virtual vertices defining the identified sub-triangle [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_feature(u, v, k_i, virtual_features):
    """
    Get feature for query point x within face i.
    u, v: float, barycentric coordinates in original triangle.
    k_i: int, LOD factor for this face.
    virtual_features: dict mapping (grid_u, grid_v) tuples to feature vectors [G].
    """
    u_bar = int(k_i * u)
    u_tilde = k_i * u - u_bar
    v_bar = int(k_i * v)
    v_tilde = k_i * v - v_bar

    if u_tilde + v_tilde <= 1.0:
        u_prime = u_tilde
        v_prime = v_tilde
        g_a = virtual_features[(u_bar, v_bar)]
        g_b = virtual_features[(u_bar + 1, v_bar)]
        g_c = virtual_features[(u_bar, v_bar + 1)]
    else:
        u_prime = 1.0 - u_tilde
        v_prime = 1.0 - v_tilde
        g_a = virtual_features[(u_bar + 1, v_bar)]
        g_b = virtual_features[(u_bar, v_bar + 1)]
        g_c = virtual_features[(u_bar + 1, v_bar + 1)]

    return (1.0 - u_prime - v_prime) * g_a + u_prime * g_b + v_prime * g_c
```

**Parameters:**
*   $k_i$: Per-face LOD factor for triangle $i$. Initial value is 1. Specifies the number of segments each edge is divided into [S1, unofficial].
*   $\alpha$: A factor controlling the weighted combination of area-based and vertex-based sampling probabilities for loss computation (used in training updates) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision in computing $\lfloor k_i u \rfloor$ and remainders can cause discontinuities at grid boundaries if not handled carefully [G].
*   **Boundaries:** Points on edges or vertices should be handled consistently with the original mesh interpolation or by assigning them to a specific face [G].
*   **Degenerate Input:** If $k_i$ is very large, the number of virtual vertices grows quadratically, potentially causing memory issues [S1, unofficial]. The sources do not specify a maximum $k_i$ [G].

## Subtopics

### [Adaptive Multi-resolution LOD for Vertex Features](12898-adaptive-multi-resolution-lod-for-vertex-features.md)
This method dynamically refines mesh-based surface features during training by allocating virtual vertices in regions with high reconstruction loss, enabling the capture of high-frequency illumination details in initially sparse mesh areas. It sets itself apart from manual subdivision by achieving superior detail preservation using the original sparse mesh as input while requiring less memory, and differs from static multi-resolution grids by concentrating computation only on actual scene geometry rather than unnecessary space.

### [Multi-resolution Triangle Texture](20521-multi-resolution-triangle-texture.md)
Multi-resolution Triangle Texture is a parameterization for per-triangle textures using learnable feature vectors at the vertices of a recursively subdivided triangle grid, supporting multi-resolution optimization without requiring a 2D texture atlas. It builds on [Multi-resolution Surface Feature Encoding](12891-multi-resolution-surface-feature-encoding.md) by applying learnable features directly to the triangle soup. It sets itself apart from [Adaptive Multi-resolution LOD for Vertex Features](12898-adaptive-multi-resolution-lod-for-vertex-features.md) by maintaining explicit lower-resolution grids during training to improve optimization stability, while storing only the finest resolution at runtime.

## Operating characteristics
*   **Time Complexity:** Query time is $O(1)$ per point, involving basic arithmetic and interpolation [G]. The cost of adaptive refinement depends on the frequency of $k_i$ updates and the number of virtual vertices generated [G].
*   **Memory Complexity:** Memory usage scales with the total number of virtual vertices, which is $\sum_{i \in F} (k_i + 1)^2 (k_i + 2)$ [S1, unofficial]. This can be significantly larger than the original mesh vertex count if $k_i$ is large in many faces [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Scaling:** The method scales with the number of faces and the LOD factors [G]. Adaptive refinement allows focusing resources on complex regions [S1, unofficial].
*   **Strengths:** Adaptive detail allocation, no topology modification, efficient for sparse meshes [S1, unofficial].
*   **Limitations:** Memory overhead for high $k_i$, potential discontinuities at grid boundaries, requires training-time adaptation [G].
*   **When to use:** When rendering scenes with sparse meshes that require high-frequency illumination details, and adaptive refinement is beneficial [S1, unofficial].
*   **When not to use:** When memory is constrained and high LOD factors are needed, or when static resolution is sufficient [G].

## Background
The method was proposed in "Vertex Features for Neural Global Illumination" by Rui Su et al. [S1, unofficial]. It addresses the issue that sparse distribution of vertices in meshes may hinder the representation of high-frequency illumination details, leading to artifacts or degraded rendering quality [S1, unofficial]. The method introduces a per-face LOD factor to increase feature density without modifying the actual mesh topology [S1, unofficial].

## Sources
[S1] [2508.07852] Vertex Features for Neural Global Illumination, https://arxiv.org/abs/2508.07852, fetched 2026-10-27 (unofficial)
