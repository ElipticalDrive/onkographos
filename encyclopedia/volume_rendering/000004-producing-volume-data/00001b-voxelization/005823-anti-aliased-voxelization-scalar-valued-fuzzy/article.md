# Anti-aliased Voxelization (Scalar-valued/Fuzzy)

Also called: De-binarization, Fuzzy set voxelization, Object-space pre-filtering

## Overview
Anti-aliased voxelization generates scalar-valued voxels that represent the percentage of spatial occupancy within a voxel, creating a fuzzy set where the boundary between inclusion and exclusion is smooth [S1, book]. Unlike binary voxelization, which classifies voxels into a discrete {0,1} set and suffers from object-space aliasing (jagged surfaces) that propagates to image-space aliasing during rendering, this method employs object-space pre-filtering to suppress these artifacts [S1, book].

## How it works
**Inputs:** A triangle mesh (or parametric surface) and a 3D voxel grid defined by a bounding box and resolution $(N_x, N_y, N_z)$ [G].
**Outputs:** A 3D array of scalar values where each voxel stores a value in $[0, 1]$ representing occupancy probability or fuzzy membership [S1, book].

**Data Structures:**
*   **Voxel Grid:** A 3D array `grid[N_x][N_y][N_z]` of floating-point numbers, initialized to 0.0 [G].
*   **Triangle:** Defined by vertices $V_0, V_1, V_2$ in world or voxel coordinates [G].

**Algorithm Steps:**
1.  **Bounding Box Calculation:** Compute the axis-aligned bounding box (AABB) of the triangle in voxel coordinates to determine the iteration range $[x_{min}, x_{max}]$, $[y_{min}, y_{max}]$, $[z_{min}, z_{max}]$ [G].
2.  **Voxel Iteration:** Iterate through each voxel $(i, j, k)$ within the bounding box [S1, book].
3.  **Distance Evaluation:** For each voxel, calculate the signed distance $d$ from the voxel center $C_{ijk}$ to the triangle surface [S1, book].
4.  **Filter Application:** Apply a filter equation to the distance, which is a linear function of $d$ [S1, book].
5.  **Fuzzy Union:** Update the voxel value using the fuzzy algebraic union operator, which is the maximum operator [S1, book].

**Formulas:**
Let $d$ be the distance from the voxel center to the triangle surface [S1, book]. The value $v$ assigned to the voxel is determined by the filter function $F(d)$ [S1, book].
$$ v = F(d) $$
$$ \text{grid}[i][j][k] = \max(\text{grid}[i][j][k], v) $$

**Parameters:**
*   **Filter Width:** 1 voxel unit [S1, book].
*   **Filter Orientation:** Perpendicular to the surface [S1, book].

**Pitfalls:**
*   **Binary Classification Errors:** Avoiding the binary {0,1} classification is critical; using hard thresholds reintroduces object-space aliasing [S1, book].
*   **Gradient Estimation:** The method is optimized for central difference gradient estimation [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def anti_aliased_voxelization(triangle_vertices, grid, voxel_size):
    """
    Voxelizes a triangle into a scalar-valued fuzzy grid.
    """
    def to_voxel(v):
        return (v[0] / voxel_size, v[1] / voxel_size, v[2] / voxel_size)

    def sub(a, b):
        return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def cross(a, b):
        return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

    def normalize(a):
        l = math.sqrt(a[0]**2 + a[1]**2 + a[2]**2)
        if l == 0: return (0, 0, 0)
        return (a[0]/l, a[1]/l, a[2]/l)

    v0 = to_voxel(triangle_vertices[0])
    v1 = to_voxel(triangle_vertices[1])
    v2 = to_voxel(triangle_vertices[2])

    # Use floor to correctly handle negative coordinates
    x_min = math.floor(min(v0[0], v1[0], v2[0]))
    x_max = math.floor(max(v0[0], v1[0], v2[0]))
    y_min = math.floor(min(v0[1], v1[1], v2[1]))
    y_max = math.floor(max(v0[1], v1[1], v2[1]))
    z_min = math.floor(min(v0[2], v1[2], v2[2]))
    z_max = math.floor(max(v0[2], v1[2], v2[2]))

    e1 = sub(v1, v0)
    e2 = sub(v2, v0)
    normal = normalize(cross(e1, e2))

    for i in range(x_min, x_max + 1):
        for j in range(y_min, y_max + 1):
            for k in range(z_min, z_max + 1):
                center = (i + 0.5, j + 0.5, k + 0.5)
                dist = dot(normal, sub(center, v0))
                abs_dist = abs(dist)
                # Linear function of distance with width 1 voxel unit
                value = max(0.0, 1.0 - abs_dist) if abs_dist <= 1.0 else 0.0
                if value > grid[i][j][k]:
                    grid[i][j][k] = value
```

## Subtopics

### [Object Voxelization by Filtering](23034-object-voxelization-by-filtering.md)
Treats 3D scan conversion as a sampling process applying low-pass filtering to suppress aliasing before discretization. It differs by explicitly framing the scalar-valued output as a result of spatial occupancy representation to avoid surface normal estimation errors. Choose when smooth gradients are required for rendering without jagged edges.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Eliminates object-space aliasing (jagged surfaces) and subsequent image-space aliasing. Provides smooth gradients suitable for central difference estimation in volume rendering [S1, book].
*   **Limitations:** Produces scalar values rather than binary occupancy. Binary parametric surfaces and curves require slower 3D splatting techniques for equivalent anti-aliasing [S1, book].
*   **When to use:** Not given in the sources.

## Background
The method was devised to address the limitations of binary voxelization, which exhibits object-space aliasing due to the binary classification of voxels into the {0,1} set [S1, book]. It extends the two-dimensional line anti-aliasing method of Gupta and Sproull [103] to 3D [S1, book]. Sramek and Kaufman [308][309] demonstrated that a one-dimensional box filter of width 1 voxel unit, oriented perpendicular to the surface, is optimal for central difference gradient estimation in low-curvature areas [S1, book]. This approach allows for direct visualization from a fuzzy set, avoiding image aliasing [S1, book].

## Sources
[S1] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
