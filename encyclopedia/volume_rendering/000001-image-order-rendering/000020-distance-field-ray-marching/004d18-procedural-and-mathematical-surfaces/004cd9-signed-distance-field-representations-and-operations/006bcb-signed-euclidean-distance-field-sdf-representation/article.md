# Signed Euclidean Distance Field (SDF) Representation

Also called: Signed Distance Field (SDF), Signed Distance Function (SDF)

## Overview
A Signed Euclidean Distance Field (SDF) is a continuous implicit representation that maps any 3D point to a scalar value representing the shortest Euclidean distance to the nearest surface, with a sign indicating whether the point lies inside or outside the watertight boundary [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D query point $\mathbf{p} \in \mathbb{R}^3$ and, in neural implementations, an observation context $\mathbf{x} \in \mathcal{X}$ [S1].
*   **Output:** A scalar value $s \in \mathbb{R}$ representing the signed distance [S1].

**Data Structures:**
*   **Grid-based:** A 3D voxel grid where each voxel stores a single floating-point value [S2]. The value is $-d$ for voxels outside the object boundary and $+d$ for voxels inside, where $d$ is the Euclidean distance to the nearest boundary [S2].
*   **Neural Implicit:** A parameterized function $f_\theta$ that approximates the mapping [S1].

**Formulas:**
The fundamental mapping is defined as:
$$ s : \mathbb{R}^3 \rightarrow \mathbb{R} \quad [S1] $$
In the context of neural implicit representations conditioned on observations $\mathbf{x}$, the function is expressed as:
$$ f_\theta : \mathbb{R}^3 \times \mathcal{X} \rightarrow \mathbb{R} \quad [S1] $$

**Steps to Compute/Store:**
1.  **Define Boundary:** Identify the watertight surface boundary of the object [S1, S2].
2.  **Compute Distance:** For every point (voxel center or query location), calculate the Euclidean distance $d$ to the nearest point on the boundary [S2].
3.  **Assign Sign:** If the point is **outside** the boundary, assign value $-d$; if **inside**, assign value $+d$ [S2].

**Parameters:**
*   **Resolution:** For grid-based SDFs, the voxel grid resolution determines the precision of the distance approximation [S2].
*   **Neural Parameters:** $\theta$ represents the weights and biases of the neural network approximating the field [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** In grid-based representations, the distance is only exact at voxel centers or interpolated values; aliasing can occur at high frequencies [S2].
*   **Non-Watertight Surfaces:** The definition assumes a watertight surface to define a clear inside/outside region [S1].

**Pseudocode (Grid-based Construction):**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_sdf_grid(mesh_triangles, grid_resolution, bounds):
    nx, ny, nz = grid_resolution
    min_x, min_y, min_z, max_x, max_y, max_z = bounds
    dx = (max_x - min_x) / nx
    dy = (max_y - min_y) / ny
    dz = (max_z - min_z) / nz
    sdf_grid = [[0.0] * nz for _ in range(nx * ny)]

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = min_x + (i + 0.5) * dx
                y = min_y + (j + 0.5) * dy
                z = min_z + (k + 0.5) * dz
                point = (x, y, z)

                # [G] Compute Euclidean distance to mesh boundary
                min_dist = float('inf')
                for v0, v1, v2 in mesh_triangles:
                    dist_tri = point_to_triangle_dist(point, v0, v1, v2)
                    if dist_tri < min_dist:
                        min_dist = dist_tri

                # [G] Determine inside/outside via ray casting
                ray_dir = (1.0, 0.0, 0.0)
                intersections = 0
                for v0, v1, v2 in mesh_triangles:
                    if ray_triangle_intersect(point, ray_dir, v0, v1, v2):
                        intersections += 1

                if intersections % 2 == 1:
                    sdf_grid[i * ny + j][k] = min_dist
                else:
                    sdf_grid[i * ny + j][k] = -min_dist
    return sdf_grid

def point_to_triangle_dist(p, v0, v1, v2):
    # [G] Standard point-to-triangle distance using barycentric coordinates
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    d = (p[0]-v0[0], p[1]-v0[1], p[2]-v0[2])
    dot00 = e1[0]**2 + e1[1]**2 + e1[2]**2
    dot01 = e1[0]*e2[0] + e1[1]*e2[1] + e1[2]*e2[2]
    dot02 = e1[0]*d[0] + e1[1]*d[1] + e1[2]*d[2]
    dot11 = e2[0]**2 + e2[1]**2 + e2[2]**2
    dot12 = e2[0]*d[0] + e2[1]*d[1] + e2[2]*d[2]
    inv_det = 1.0 / (dot00 * dot11 - dot01 * dot01)
    u = (dot11 * dot02 - dot01 * dot12) * inv_det
    v = (dot00 * dot12 - dot01 * dot02) * inv_det
    if u < 0.0:
        w = -(d[0]*e1[0] + d[1]*e1[1] + d[2]*e1[2]) / dot00
        return math.sqrt((d[0]+w*e1[0])**2 + (d[1]+w*e1[1])**2 + (d[2]+w*e1[2])**2)
    elif v < 0.0:
        w = -(d[0]*e2[0] + d[1]*e2[1] + d[2]*e2[2]) / dot11
        return math.sqrt((d[0]+w*e2[0])**2 + (d[1]+w*e2[1])**2 + (d[2]+w*e2[2])**2)
    elif u + v > 1.0:
        w = -(d[0]*(e1[0]+e2[0]) + d[1]*(e1[1]+e2[1]) + d[2]*(e1[2]+e2[2])) / (dot00 + 2*dot01 + dot11)
        return math.sqrt((d[0]+w*(e1[0]+e2[0]))**2 + (d[1]+w*(e1[1]+e2[1]))**2 + (d[2]+w*(e1[2]+e2[2]))**2)
    return math.sqrt(d[0]**2 + d[1]**2 + d[2]**2 - (u*e1[0]+v*e2[0]+d[0])**2 - (u*e1[1]+v*e2[1]+d[1])**2 - (u*e1[2]+v*e2[2]+d[2])**2)

def ray_triangle_intersect(origin, dir, v0, v1, v2):
    # [G] Möller–Trumbore ray-triangle intersection
    e1 = (v1[0]-v0[0], v1[1]-v0[1], v1[2]-v0[2])
    e2 = (v2[0]-v0[0], v2[1]-v0[1], v2[2]-v0[2])
    h = (dir[1]*e2[2]-dir[2]*e2[1], dir[2]*e2[0]-dir[0]*e2[2], dir[0]*e2[1]-dir[1]*e2[0])
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if -0.0000001 < a < 0.0000001: return False
    f = 1.0 / a
    d = (origin[0]-v0[0], origin[1]-v0[1], origin[2]-v0[2])
    u = f * (d[0]*h[0] + d[1]*h[1] + d[2]*h[2])
    if u < 0.0 or u > 1.0: return False
    q = (d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0])
    v = f * (dir[0]*q[0] + dir[1]*q[1] + dir[2]*q[2])
    if v < 0.0 or u + v > 1.0: return False
    t = f * (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])
    return t > 0.0000001
```

## Subtopics

### SDF Primitive Definitions
Defines analytical SDFs for basic shapes (spheres, boxes, cylinders) which serve as building blocks for complex scenes. Choose when procedural geometry is preferred over mesh-based SDFs. [SDF Primitive Definitions](1578-sdf-primitive-definitions.md)

### Distance Field Representations and Sampling
Discusses various ways to store and sample distance fields (e.g., sparse grids, hash tables) beyond dense voxel grids. Choose when memory efficiency is critical for large scenes. [Distance Field Representations and Sampling](8725-distance-field-representations-and-sampling.md)

### SDF Transformations
Details how to apply affine transformations (rotation, translation, scaling) to SDFs by transforming the query point. Choose when objects need to move or deform. [SDF Transformations](11027-sdf-transformations.md)

### Global Distance Query via Local-Global Blending
Addresses the challenge of computing accurate SDFs for large scenes by blending local high-resolution SDFs with a global low-resolution field. Choose for large-scale outdoor environments. [Global Distance Query via Local-Global Blending](14434-global-distance-query-via-local-global-blending.md)

### SDF Text Rendering
Specializes in generating SDFs from vector fonts for efficient text rendering. Choose when rendering text with smooth scaling and anti-aliasing. [SDF Text Rendering](18123-sdf-text-rendering.md)

### Implicit Surface Taxonomy
Classifies different types of implicit surfaces, including SDFs, occupancy fields, and level sets. Choose for understanding the broader context of implicit representations. [Implicit Surface Taxonomy](20200-implicit-surface-taxonomy.md)

## Operating characteristics
Not given in the sources.

## Background
The Signed Distance Field was introduced as a continuous implicit representation mapping 3D points to signed distances, where the sign indicates inside/outside status and the amplitude represents distance from the watertight surface [S1]. It is widely used in non-linear registration techniques and shape skeletonization algorithms [S2]. In recent years, it has become a fundamental component in Implicit Neural Representations (INR) for 3D avatar modeling and human body reconstruction, often denoted as $f_\theta$ [S1].

## Sources
[S1] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
[S2] Virtual mastoidectomy performance evaluation through multi-volume analysis., https://doi.org/10.1007/s11548-012-0687-4, fetched 2026-11-08
