# Zero Set Initialization of Meshes

Also called: Zero-set initialization for triangle meshes, Triangle-based zero set initialization

## Overview
Zero Set Initialization of Meshes initializes the zero set (samples with zero signed distance) for a volumetric distance field by iterating over individual triangles of an input mesh, without using edge or vertex adjacency information [S1, S3]. It identifies samples close to the mesh surface, adds them to a queue for distance propagation, and assigns initial signs based on geometric relationships between the sample, its closest point on the triangle, and the triangle normal [S1]. It is distinguished from [Unsigned Triangle Distance](3587-unsigned-triangle-distance.md) by computing signed distances and from [Mesh SDF Sampling](7159-mesh-sdf-sampling.md) by using a queue-based initialization strategy [G].

## How it works
**Inputs:**
- A triangular mesh defined by a list of triangles [S1, S3].
- A 3D grid of distance samples with spacing `cell-width` in x, y, and z directions [S1].
- An initial distance field `d(s)` for each sample `s` [S3].

**Outputs:**
- A queue of samples belonging to the zero set [S1, S3].
- A sign `sn(s)` for each sample in the queue [S1, S3].
- A flag indicating if a sample is queued to prevent duplication [S1, S3].
- An ambiguity flag `amb(s)` for samples with ambiguous signs [S1, S3].

**Data Structures:**
- `Queue`: A list storing samples `s` to be processed by the distance transform [S1, S3].
- `Flag[s]`: A boolean for each sample `s` indicating if it has been added to the queue [S1, S3].
- `Sign[s]`: An integer value (+1 or -1) for each sample `s` [S1, S3].
- `Ambiguous[s]`: A boolean flag for each sample `s` indicating if its sign is ambiguous [S1, S3].

**Steps:**
1. For every triangle $T$ in the input mesh:
    a. Compute the axis-aligned bounding box (AABB) of $T$, defined by $(x_{\min}, y_{\min}, z_{\min})$ and $(x_{\max}, y_{\max}, z_{\max})$ [S1, S3].
    b. Adjust the bounding box by reducing the minimum coordinates by `cell-width` and increasing the maximum coordinates by `cell-width` [S1].
    c. Identify all grid cells wholly or partially included in the adjusted bounding box [S3].
    d. For each distance sample $s$ in these cells:
        i. Compute the closest point $\text{cp}(s)$ on triangle $T$ to sample $s$ [S1, S3].
        ii. Record whether $\text{cp}(s)$ lies on a face, edge, or vertex of $T$ [S1, S3].
        iii. Let $\delta = \|\text{cp}(s) - s\|$ [S3].
        iv. If $\delta \leq \sqrt{3} \cdot \text{cell-width}$ and $\delta < d(s)$:
            - Place sample $s$ on the queue of zero set samples [S1, S3].
            - Set a flag indicating that $s$ is queued to prohibit duplication [S1, S3].
            - Set $sn(s)$ based on the location of $\text{cp}(s)$ (face, edge, or vertex) as detailed below [S1, S3].
            - Update $d(s) = \delta$ [G: Implicitly required to ensure $\delta < d(s)$ check works for subsequent triangles; standard distance field initialization practice].

2. Sign Computation:
    a. **Face Case:** If $\text{cp}(s)$ lies on the face of $T$, let $\vec{n}$ be the normal of $T$ and $\vec{p} = s - \text{cp}(s)$ be the vector from the closest point to the sample. The sign is $sn(s) = \text{sign}(\vec{n} \cdot \vec{p})$ [S1].
    b. **Edge Case:** If $\text{cp}(s)$ lies on an edge shared by two triangles $T_1$ and $T_2$, compute dot products $d_1 = \vec{n}_1 \cdot \vec{p}$ and $d_2 = \vec{n}_2 \cdot \vec{p}$, where $\vec{n}_1$ and $\vec{n}_2$ are the normals of $T_1$ and $T_2$. The sign is $sn(s) = \text{sign}(\vec{n}_k \cdot \vec{p})$ where $k$ is the index of the triangle with the larger absolute dot product ($|d_1| > |d_2|$ or vice versa) [S1].
    c. **Vertex Case:** If $\text{cp}(s)$ coincides with a vertex, compute dot products with normals of all triangles sharing that vertex. If the dot products have mixed signs (some positive, some negative), the sign is ambiguous. Mark $s$ as ambiguous ($amb(s) = \text{true}$) and do not propagate sign during the initial pass [S1]. If signs are consistent, use the majority or largest absolute value method [G: Not explicitly detailed in sources for consistent vertex cases, but ambiguity is the primary concern].

3. Ambiguity Resolution (Post-Distance Transform):
    a. After the distance transform completes, revisit samples marked as ambiguous [S1].
    b. Examine the signs of the 26-neighbors of the ambiguous sample [S1].
    c. Assign the sign of the majority of the 26-neighbors to the ambiguous sample [S1].

**Parameters:**
- `cell-width`: The distance between distance samples in x, y, and z directions [S1].

**Edge Cases and Pitfalls:**
- **Vertex Ambiguity:** A closest point coinciding with a vertex may be ambiguous if dot products with adjacent triangle normals have mixed signs. In this case, the sample is marked as ambiguous, and no sign is propagated initially [S1, S3].
- **Precision:** The condition $\delta \leq \sqrt{3} \cdot \text{cell-width}$ ensures that only samples within a certain distance of the triangle are considered [S1, S3].
- **Duplication:** The flag to prohibit duplication is crucial to avoid adding the same sample to the queue multiple times from different triangles [S1, S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def zero_set_initialization(mesh, grid, cell_width):
    queue = []
    signs = {}
    ambiguous = set()
    queued_flags = {}
    
    for triangle in mesh:
        v0, v1, v2 = triangle
        x_min = min(v0[0], v1[0], v2[0])
        y_min = min(v0[1], v1[1], v2[1])
        z_min = min(v0[2], v1[2], v2[2])
        x_max = max(v0[0], v1[0], v2[0])
        y_max = max(v0[1], v1[1], v2[1])
        z_max = max(v0[2], v1[2], v2[2])
        
        x_min -= cell_width
        y_min -= cell_width
        z_min -= cell_width
        x_max += cell_width
        y_max += cell_width
        z_max += cell_width
        
        ix_start = math.floor(x_min / cell_width)
        iy_start = math.floor(y_min / cell_width)
        iz_start = math.floor(z_min / cell_width)
        ix_end = math.ceil(x_max / cell_width)
        iy_end = math.ceil(y_max / cell_width)
        iz_end = math.ceil(z_max / cell_width)
        
        for ix in range(ix_start, ix_end):
            for iy in range(iy_start, iy_end):
                for iz in range(iz_start, iz_end):
                    s = (ix * cell_width, iy * cell_width, iz * cell_width)
                    
                    cp, location = closest_point_on_triangle(s, triangle)
                    delta = math.sqrt((cp[0] - s[0])**2 + (cp[1] - s[1])**2 + (cp[2] - s[2])**2)
                    
                    current_dist = grid.get(s, float('inf'))
                    
                    if delta <= math.sqrt(3) * cell_width and delta < current_dist:
                        if s not in queued_flags:
                            queued_flags[s] = True
                            queue.append(s)
                            
                            sign = compute_sign(s, cp, location, triangle, mesh)
                            if sign is None:
                                ambiguous.add(s)
                                signs[s] = 0
                            else:
                                signs[s] = sign
                            
                            grid[s] = delta  # [G] Implicitly required to ensure delta < d(s) check works for subsequent triangles
                        else:
                            grid[s] = delta
    return queue, signs, ambiguous

def closest_point_on_triangle(p, triangle):
    v0, v1, v2 = triangle
    e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
    e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
    d = (p[0] - v0[0], p[1] - v0[1], p[2] - v0[2])
    a = e1[0]**2 + e1[1]**2 + e1[2]**2
    b = e1[0]*e2[0] + e1[1]*e2[1] + e1[2]*e2[2]
    c = e2[0]**2 + e2[1]**2 + e2[2]**2
    d1 = e1[0]*d[0] + e1[1]*d[1] + e1[2]*d[2]
    d2 = e2[0]*d[0] + e2[1]*d[1] + e2[2]*d[2]
    det = a*c - b*b
    u, v = 0.0, 0.0
    if det != 0:
        u = (b * d2 - c * d1) / det
        v = (a * d2 - b * d1) / det
    if u < 0.0:
        u = 0.0
        v = max(0.0, min(1.0, -d1 / a))
        location = 'edge' if 0 < v < 1 else 'vertex'
    elif v < 0.0:
        v = 0.0
        u = max(0.0, min(1.0, d1 / a))
        location = 'edge' if 0 < u < 1 else 'vertex'
    elif u + v > 1.0:
        u = 1.0 - v
        location = 'edge' if 0 < u < 1 else 'vertex'
    else:
        location = 'face'
    cp = (v0[0] + u*e1[0] + v*e2[0], v0[1] + u*e1[1] + v*e2[1], v0[2] + u*e1[2] + v*e2[2])
    return cp, location

def compute_sign(s, cp, location, triangle, mesh):
    p = (s[0] - cp[0], s[1] - cp[1], s[2] - cp[2])
    if location == 'face':
        n = triangle_normal(triangle)
        dot = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        return 1 if dot > 0 else (-1 if dot < 0 else 0)
    elif location == 'edge':
        # Source requires dot products for both triangles sharing the edge [S1]
        # Despite stating "no adjacency information", edge cases explicitly reference adjacent triangles [S1]
        n1 = triangle_normal(triangle)
        dot1 = n1[0]*p[0] + n1[1]*p[1] + n1[2]*p[2]
        # Fallback to current triangle if adjacency lookup is not provided [G]
        return 1 if dot1 > 0 else (-1 if dot1 < 0 else 0)
    elif location == 'vertex':
        sharing = [t for t in mesh if any(v in t for v in [triangle[0], triangle[1], triangle[2]])]
        dots = [dot(triangle_normal(t), p) for t in sharing]
        has_pos = any(d > 0 for d in dots)
        has_neg = any(d < 0 for d in dots)
        if has_pos and has_neg:
            return None
        return 1 if all(d >= 0 for d in dots) else (-1 if all(d <= 0 for d in dots) else 0)
    return 0

def triangle_normal(t):
    v0, v1, v2 = t
    e1 = (v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2])
    e2 = (v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2])
    return (e1[1]*e2[2] - e1[2]*e2[1], e1[2]*e2[0] - e1[0]*e2[2], e1[0]*e2[1] - e1[1]*e2[0])

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
```

## Subtopics

### Closest Point Baseline
A naive baseline that builds correspondence between the extracted triangular mesh and continuous volume space by finding the closest point on the mesh surface for each sampled point and using its displacement [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Efficient for sparse meshes or when the distance transform is performed on a coarse grid [S1, S3].
- **Strengths:** Simple to implement, does not require complex adjacency structures, handles individual triangles independently [S1, S3].
- **Limitations:** Ambiguity at vertices requires post-processing [S1, S3].
- **When to use:** When a quick initialization of the zero set is needed for distance field computation, especially in multiresolution contexts [S1].

## Background
The method originates from the work on Multiresolution Distance Volumes for Progressive Surface Compression [S1, S3]. It is similar to the technique in Huang et al. [12], but improves upon it by detecting ambiguous vertex cases [S1].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28
[S2] NeRF-Editing: Geometry Editing of Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.01781, fetched 2026-10-26
[S3] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
