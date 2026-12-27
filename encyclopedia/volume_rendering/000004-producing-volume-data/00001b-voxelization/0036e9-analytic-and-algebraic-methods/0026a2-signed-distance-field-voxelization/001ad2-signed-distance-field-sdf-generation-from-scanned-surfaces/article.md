# Signed Distance Field (SDF) Generation from Scanned Surfaces

Also called: 3D Texture Distance Field for Implicit Surfaces, Mesh SDF Generation, Mesh to SDF Voxelization, MeshDistance conversion, SDF Texture Generation from Mesh, SDF Voxelization, Signed distance to triangulated surface

## Overview
This method converts a triangulated surface mesh (typically from a 3D scanner) into a scalar field based on signed distances, enabling the mesh to be rendered as an implicit surface via ray marching [S1]. Unlike [Slice-based SDF Voxelization](1736-slice-based-sdf-voxelization.md), which processes the mesh slice-by-slice, this method typically computes the distance for every voxel in a volume texture by querying the mesh geometry directly, often using GPU-accelerated ray tracing or brute-force triangle iteration [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangulated surface mesh, typically in PLY format containing vertices and triangles [S1]. The mesh must be closed (holes sealed) to ensure correct distance representation [S3, unofficial].
*   **Output:** A 3D texture where each texel stores the signed distance to the mesh surface. In GPU implementations, this is often stored in the red channel of a fragment shader output [S2, unofficial].

**Data Structures:**
*   **Mesh:** Stored as a 1D array of vertices with a stride (e.g., 16384 bytes per vertex in some GPU implementations) [S2, unofficial].
*   **Grid/Texture:** A 3D texture with resolution derived from the output info (e.g., `res`) [S2, unofficial]. The domain is bounded by texture coordinates in the $[0, 1]$ range, representing a $1 \times 1 \times 1$ cube centered at the origin [S3, unofficial].
*   **Parameters:**
    *   `textureBoundary`: Defines the box centered at origin bounded by $|x| \le (0.5, 0.5, 0.5)$, representing the full cube containing the texture [S3, unofficial].
    *   `textureShell`: A small value (e.g., $0.05$) defining a boundary region around the texture where distance values might be invalid [S3, unofficial].

**Algorithm Steps:**
1.  **Pre-processing:** Close any holes in the input mesh to ensure correct distance representation [S3, unofficial].
2.  **Distance Computation:** For each grid point (voxel center) in the 3D texture:
    *   Compute the minimum Euclidean distance from the grid point to the triangulated surface by iterating over all triangles in the mesh [S2, unofficial].
    *   Determine the sign: negative if the point is inside the surface, positive if outside [S1].
    *   Store the signed distance in the texture [S2, unofficial].
3.  **Boundary Handling (Runtime Lookup):** When querying the SDF texture during rendering, handle points outside the valid texture bounds using the following logic [S3, unofficial]:
    *   Let $x$ be the query point in the range $[-0.5, 0.5]^3$.
    *   Calculate `di` = $|x| - \text{textureBoundary} + \text{textureShell}$ [S3, unofficial].
    *   If the point is outside the 3D texture space (determined by `di`), calculate the distance as the L2 norm of the positive components: $\text{res} = ||\max(\text{di} + \text{textureShell}, 0)||_2$ [S3, unofficial].
    *   Otherwise, calculate $c = \max(\text{di}_x, \max(\text{di}_y, \text{di}_z))$ [S3, unofficial].
    *   If $c < 0$ (point is inside the texture space), adjust coordinate $x = x + \text{textureBoundary}$ and lookup the distance from the 3D texture: $\text{res} = \text{lookupTexture}(\text{texture}, x)$ [S3, unofficial].
    *   Return $\text{res}$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def min_distance_point_to_triangle(p, a, b, c):
    """Computes the Euclidean distance from point p to triangle abc [G]."""
    ab = [b[i] - a[i] for i in range(3)]
    ac = [c[i] - a[i] for i in range(3)]
    ap = [p[i] - a[i] for i in range(3)]
    d1 = sum(ab[i]*ap[i] for i in range(3))
    d2 = sum(ac[i]*ap[i] for i in range(3))
    if d1 <= 0.0 and d2 <= 0.0:
        return math.sqrt(sum(x*x for x in ap))
    bp = [p[i] - b[i] for i in range(3)]
    d3 = sum(ab[i]*bp[i] for i in range(3))
    d4 = sum(ab[i]*ab[i] for i in range(3))
    if d3 >= 0.0 and d3 >= d4:
        return math.sqrt(sum(x*x for x in bp))
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d2 >= 0.0 and d3 <= d4:
        t = d1 / d4
        closest = [a[i] + t * ab[i] for i in range(3)]
        return math.sqrt(sum((p[i]-closest[i])**2 for i in range(3)))
    cp = [p[i] - c[i] for i in range(3)]
    d5 = sum(ac[i]*cp[i] for i in range(3))
    d6 = sum(ac[i]*ac[i] for i in range(3))
    if d5 >= 0.0 and d6 <= d2:
        return math.sqrt(sum(x*x for x in cp))
    vb = d5 * d4 - d3 * d6
    if vb <= 0.0 and d1 >= 0.0 and d3 <= d4:
        t = d5 / d6
        closest = [a[i] + t * ac[i] for i in range(3)]
        return math.sqrt(sum((p[i]-closest[i])**2 for i in range(3)))
    denom = d1 * d6 - d5 * d3
    if denom == 0.0:
        return 0.0
    t = (d6 * d3 - d5 * d4) / denom
    closest = [a[i] + t * (ab[i] + ac[i]) for i in range(3)]
    return math.sqrt(sum((p[i]-closest[i])**2 for i in range(3)))

def ray_cast_parity(origin, direction, triangles):
    """Counts ray-triangle intersections to determine inside/outside parity [G]."""
    count = 0
    for i in range(0, len(triangles), 3):
        a, b, c = triangles[i], triangles[i+1], triangles[i+2]
        edge1 = [b[j]-a[j] for j in range(3)]
        edge2 = [c[j]-a[j] for j in range(3)]
        h = [direction[j]*direction[k] - direction[k]*direction[j] for j,k in [(0,1),(1,2),(2,0)]]
        det = sum(edge1[j]*h[j] for j in range(3))
        if det > -1e-8 and det < 1e-8:
            continue
        inv_det = 1.0 / det
        t0 = [origin[j]-a[j] for j in range(3)]
        u = inv_det * sum(t0[j]*h[j] for j in range(3))
        if u < 0.0 or u > 1.0:
            continue
        q = [t0[j]*direction[k] - t0[k]*direction[j] for j,k in [(0,1),(1,2),(2,0)]]
        v = inv_det * sum(edge2[j]*q[j] for j in range(3))
        if v < 0.0 or u + v > 1.0:
            continue
        t = sum(edge2[j]*q[j] for j in range(3)) * inv_det
        if t > 1e-8:
            count += 1
    return count

def compute_signed_distance(voxel_pos, mesh_triangles):
    min_dist = float('inf')
    for i in range(0, len(mesh_triangles), 3):
        a = mesh_triangles[i]
        b = mesh_triangles[i+1]
        c = mesh_triangles[i+2]
        d = min_distance_point_to_triangle(voxel_pos, a, b, c)
        if d < min_dist:
            min_dist = d
    is_inside = ray_cast_parity(voxel_pos, (1.0, 0.0, 0.0), mesh_triangles) % 2 == 1
    return -min_dist if is_inside else min_dist

def lookup_sdf(x, texture, texture_boundary, texture_shell):
    # x is in range [-0.5, 0.5]^3
    di = [abs(x[i]) for i in range(3)]
    di = [di[i] - texture_boundary[i] + texture_shell[i] for i in range(3)]
    if any(d > 0 for d in di):
        pos_comp = [max(di[i] + texture_shell[i], 0.0) for i in range(3)]
        res = math.sqrt(sum(v*v for v in pos_comp))
        return res
    c = max(di[0], max(di[1], di[2]))
    if c < 0:
        x_adjusted = [x[i] + texture_boundary[i] for i in range(3)]
        res = texture[x_adjusted]
        return res
    return 0.0
```

**Edge Cases and Pitfalls:**
*   **Holes:** Open meshes lead to incorrect distance representation. Holes must be closed before generation [S3, unofficial].
*   **Boundary Values:** The `textureShell` value is not universal; it must be adjusted for different textures to balance between avoiding invalid boundary data and maximizing the valid lookup area [S3, unofficial].
*   **Accuracy:** The accuracy of the extraction depends on the surface scanner quality and the precision of the signed distance computation [S1].
*   **Resolution:** Low resolution leads to loss of detail. For complex meshes, higher resolutions (e.g., $N=128$) may be required [S1].

## Subtopics

### [Signed Distance Field from Mesh](1327-signed-distance-field-from-mesh.md)
This method converts a triangulated surface mesh into a volumetric Signed Distance Field (SDF) texture, enabling the mesh to be rendered as an implicit surface via ray marching. It solves the problem of rendering complex static geometry with robust shading features like dynamic ambient occlusion and soft shadows without runtime generation overhead. Unlike [Slice-based SDF Voxelization](1736-slice-based-sdf-voxelization.md), which processes the mesh slice-by-slice, this method typically computes the distance for every voxel in a volume texture by querying the mesh geometry directly, often using GPU-accelerated ray tracing or brute-force triangle iteration.

### Shell SDF
An unsigned distance field minus a shell half-thickness [S4, unofficial]. Negative within `shell_voxels` of any triangle, positive beyond [S4, unofficial]. Works on open, non-manifold, self-intersecting, and inconsistently wound meshes [S4, unofficial]. Extracts a thin solid around every triangle: two walls around an open sheet, and an outer surface plus an inner one for a closed solid [S4, unofficial].
*   **Parameter:** `shell_voxels`: The shell half-thickness in voxels. Default value is 1.5f. Must be $\ge \sqrt{3}/2$ (0.866) to prevent holes between voxels. Must be $<$ `trunc_dist` [S4, unofficial].
*   **History:** This is the unsigned offset field from Xu & Barbic, 'Signed Distance Fields for Polygon Soup Meshes' (GI 2014), before their interior-component removal step [S4, unofficial].

### [Slice-based SDF Voxelization](1736-slice-based-sdf-voxelization.md)
Slice-based SDF Voxelization computes a Signed Distance Field (SDF) for a triangulated surface mesh by iterating over a 3D grid, determining inside/outside status via ray-casting parity on 2D slices, and sampling the exact mesh distance at each voxel center. It differs from [Signed Distance Field from Mesh](1327-signed-distance-field-from-mesh.md) by explicitly using 2D slice intersections to determine topological containment rather than relying on global distance field propagation or hierarchical structures for sign determination.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method iterates over all triangles for every voxel, which is computationally intensive for high-resolution grids and complex meshes [S2, unofficial].
*   **Memory Complexity:** Not given in the sources. The method stores distance values in a 3D texture grid [S3, unofficial].
*   **Performance:** Measured on standard GPUs, brute-force iteration over triangles is feasible for meshes with up to ~100k triangles at resolutions up to $128^3$ [S1][S2, unofficial]. For larger meshes, acceleration structures (BVH) are required [G].
*   **Strengths:** Robust shading features (AO, shadows); handles complex geometry; no runtime generation overhead.
*   **Limitations:** High memory usage for high resolutions; slow generation time for large meshes; sensitive to mesh quality (holes, normals) [S1][S3, unofficial].
*   **When to Use:** Static geometry with high visual fidelity requirements; scenes with complex lighting effects [G].
*   **When Not to Use:** Dynamic geometry; real-time generation on low-end hardware; very large open meshes where sign determination is ambiguous [S3, unofficial].

## Background
The method originates from the need to render complex scanned surfaces as implicit surfaces for ray marching [S1][S3, unofficial]. The Stanford Bunny mesh (35,947 vertices, 69,451 triangles) and an aluminum alloy A413 automobile part (156,229 vertices, 312,458 triangles) are common test cases [S1]. The technique was popularized by tools like MeshDistance from the GEL (GEometry and Linear algebra) framework [S3, unofficial] and has been implemented in various GPU-based ray marching systems [S2, unofficial]. The accuracy of the method depends heavily on the quality of the scanned surface and the precision of the distance computation [S1].

## Sources
[S1] A new isosurface extraction method on arbitrary grids, https://doi.org/10.1016/j.jcp.2021.110579, fetched 2026-10-26
[S2] yeataro/TD-Raymarching-System, https://github.com/yeataro/TD-Raymarching-System, fetched 2026-10-27 (unofficial)
[S3] GPU Ray Marching of Distance Fields, https://www2.compute.dtu.dk/pubdb/edoc/imm6392.pdf, fetched 2026-10-27 (unofficial)
[S4] taojin-6/volumetric_kit_grid, https://github.com/taojin-6/volumetric_kit_grid, fetched 2026-10-28 (unofficial)
