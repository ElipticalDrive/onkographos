# Face Normal Computation

Also called: Face Normal Accumulation for Smooth Normals, Face Normal Calculation, computeFaceNormal, getShadingFaceNormal

## Overview
Face normal computation determines the geometric orientation of a surface element to enable correct lighting calculations and surface orientation detection in rendering pipelines [S1, S2, S3, S4, unofficial]. It solves the problem of defining a consistent vector perpendicular to a planar surface defined by discrete vertices [G]. The method exists in two primary forms depending on the rendering context: geometric face normal computation for explicit meshes and axis-aligned normal selection for signed distance field ray marching [S3, S1, unofficial].

## How it works
### Inputs and Outputs
**Geometric Mesh Variant:**
*   **Input:** A mesh defined by a vertex position array $V \in \mathbb{R}^{N \times 3}$ and a face index array $F \in \mathbb{Z}^{M \times 3}$, where $N$ is the number of vertices and $M$ is the number of triangles [S2, S5, S6, unofficial].
*   **Output:** A face normal array $N_f \in \mathbb{R}^{M \times 3}$ containing the unnormalized or normalized normal for each triangle, and optionally a vertex normal array $N_v \in \mathbb{R}^{N \times 3}$ if per-vertex shading is required [S2, S5, S6, unofficial].

**SDF Ray Marching Variant:**
*   **Input:** The hit position on the SDF surface, the ray direction $d$, and the axis of intersection $k \in \{0, 1, 2\}$ [S1, unofficial].
*   **Output:** A 3D vector representing the surface normal pointing back toward the ray origin [S1, unofficial].

### Data Structures
1.  **Vertex Positions:** Array of size $N$, each element is a 3-component floating-point vector $(x, y, z)$ [S5, S6, unofficial].
2.  **Face Indices:** Array of size $M$, each element is a 3-component integer tuple $(i_0, i_1, i_2)$ indexing into the vertex array [S5, S6, unofficial].
3.  **Normal Arrays:** Arrays of size $M$ (face normals) or $N$ (vertex normals), each element is a 3-component floating-point vector [S5, S6, unofficial].

### Geometric Face Normal Computation (Mesh)
This method computes the normal for each triangle using the cross product of two edge vectors [S3, S4, S6, unofficial].

1.  **Extract Vertices:** For each face $f$ with indices $(i_0, i_1, i_2)$, retrieve vertex positions $v_0 = V[i_0]$, $v_1 = V[i_1]$, and $v_2 = V[i_2]$ [S3, S5, S6, unofficial].
2.  **Compute Edge Vectors:** Calculate two edge vectors originating from the same vertex, typically $e_1 = v_1 - v_0$ and $e_2 = v_2 - v_0$ [S3, S4, S6, unofficial].
3.  **Cross Product:** Compute the geometric normal $n_f$ as the cross product of the edge vectors:
    $$ n_f = e_1 \times e_2 = (v_1 - v_0) \times (v_2 - v_0) $$
    [S3, S4, S6, unofficial].
4.  **Normalization (Optional):** If normalized face normals are required, divide $n_f$ by its magnitude $\|n_f\|$ [S4, unofficial].

### Vertex Normal Accumulation (Mesh)
To achieve smooth shading, face normals are accumulated into vertex normals [S2, S5, S6, unofficial].

1.  **Initialize:** Create a zero-filled vertex normal array $N_v$ of size $N$ [S5, S6, unofficial].
2.  **Accumulate:** For each face $f$ with computed geometric normal $n_f$ and vertex indices $(i_0, i_1, i_2)$, add $n_f$ to the corresponding entries in $N_v$:
    $$ N_v[i_0] \leftarrow N_v[i_0] + n_f $$
    $$ N_v[i_1] \leftarrow N_v[i_1] + n_f $$
    $$ N_v[i_2] \leftarrow N_v[i_2] + n_f $$
    [S5, S6, unofficial].
3.  **Handle Degeneracy:** Check for degenerate normals (zero length) which occur if the triangle has zero area. If $\|N_v[i]\|^2 < 10^{-20}$, replace $N_v[i]$ with a default up vector $(0, 0, 1)$ [S5, unofficial].
4.  **Normalize:** Normalize all non-degenerate vertex normals:
    $$ n_i = \frac{N_v[i]}{\|N_v[i]\|} $$
    [S5, S6, unofficial].
    The final normal for vertex $i$ is given by:
    $$ n_i = \frac{\sum_{f \ni i} (v_{f,1} - v_{f,0}) \times (v_{f,2} - v_{f,0})}{\|\sum_{f \ni i} (v_{f,1} - v_{f,0}) \times (v_{f,2} - v_{f,0})\|} $$
    where the sum runs over all faces $f$ sharing vertex $i$ [S6, unofficial].

### Shading-Based Face Normal (Interpolated)
An alternative shading approach averages the vertex normals of a face [S3, unofficial].

1.  **Retrieve Vertex Normals:** Get the pre-computed vertex normals $n_0, n_1, n_2$ for the face vertices [S3, unofficial].
2.  **Average:** Compute the average normal:
    $$ n_{avg} = \frac{n_0 + n_1 + n_2}{3.0} $$
    [S3, unofficial].
3.  **Normalize:** Normalize $n_{avg}$ to obtain the shading face normal [S3, unofficial].

### SDF Axis-Aligned Normal Selection
For ray marching through a signed distance field, the normal is derived from the axis of intersection to ensure it points back toward the ray [S1, unofficial].

1.  **Determine Axis:** Identify the axis $k$ along which the ray intersected the surface (0 for X, 1 for Y, 2 for Z) [S1, unofficial].
2.  **Select Direction:** Return a normal vector aligned with the axis, with sign determined by the ray direction component $d_k$:
    *   If $k=0$: $n = (\text{select}(-1, 1, d_x < 0.0), 0, 0)$ [S1, unofficial].
    *   If $k=1$: $n = (0, \text{select}(-1, 1, d_y < 0.0), 0)$ [S1, unofficial].
    *   If $k=2$: $n = (0, 0, \text{select}(-1, 1, d_z < 0.0))$ [S1, unofficial].
    Here, $\text{select}(a, b, \text{cond})$ returns $a$ if $\text{cond}$ is true, else $b$ [G]. This ensures the normal points opposite to the ray direction component along the hit axis [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_face_normals(vertices, faces):
    """
    Computes geometric face normals and accumulated vertex normals.
    
    Args:
        vertices: List of [x, y, z] floats, shape (N, 3)
        faces: List of [i0, i1, i2] integers, shape (M, 3)
        
    Returns:
        face_normals: List of [nx, ny, nz] floats, shape (M, 3)
        vertex_normals: List of [nx, ny, nz] floats, shape (N, 3)
    """
    num_vertices = len(vertices)
    num_faces = len(faces)
    
    # Step 1: Compute geometric face normals
    face_normals = []
    for f in faces:
        i0, i1, i2 = f
        v0 = vertices[i0]
        v1 = vertices[i1]
        v2 = vertices[i2]
        
        # Edge vectors
        e1 = [v1[j] - v0[j] for j in range(3)]
        e2 = [v2[j] - v0[j] for j in range(3)]
        
        # Cross product
        nx = e1[1] * e2[2] - e1[2] * e2[1]
        ny = e1[2] * e2[0] - e1[0] * e2[2]
        nz = e1[0] * e2[1] - e1[1] * e2[0]
        
        face_normals.append([nx, ny, nz])
        
    # Step 2: Accumulate into vertex normals
    vertex_normals = [[0.0, 0.0, 0.0] for _ in range(num_vertices)]
    
    for idx, f in enumerate(faces):
        i0, i1, i2 = f
        n = face_normals[idx]
        
        # Scatter-add
        vertex_normals[i0][0] += n[0]
        vertex_normals[i0][1] += n[1]
        vertex_normals[i0][2] += n[2]
        
        vertex_normals[i1][0] += n[0]
        vertex_normals[i1][1] += n[1]
        vertex_normals[i1][2] += n[2]
        
        vertex_normals[i2][0] += n[0]
        vertex_normals[i2][1] += n[1]
        vertex_normals[i2][2] += n[2]
        
    # Step 3: Normalize vertex normals
    epsilon = 1e-20
    default_up = [0.0, 0.0, 1.0]
    
    for i in range(num_vertices):
        vn = vertex_normals[i]
        mag_sq = vn[0]**2 + vn[1]**2 + vn[2]**2
        
        if mag_sq < epsilon:
            vertex_normals[i] = default_up
        else:
            mag = math.sqrt(mag_sq)
            vertex_normals[i] = [vn[0]/mag, vn[1]/mag, vn[2]/mag]
            
    return face_normals, vertex_normals

def compute_sdf_normal(ray_direction, hit_axis):
    """
    Computes normal for SDF ray marching based on hit axis.
    
    Args:
        ray_direction: [dx, dy, dz] floats
        hit_axis: 0, 1, or 2
        
    Returns:
        normal: [nx, ny, nz] floats
    """
    if hit_axis == 0:
        sign = -1 if ray_direction[0] < 0.0 else 1
        return [sign, 0.0, 0.0]
    elif hit_axis == 1:
        sign = -1 if ray_direction[1] < 0.0 else 1
        return [0.0, sign, 0.0]
    elif hit_axis == 2:
        sign = -1 if ray_direction[2] < 0.0 else 1
        return [0.0, 0.0, sign]
    else:
        raise ValueError("Invalid hit axis")
```

### Parameters and Edge Cases
*   **Degeneracy Threshold:** The threshold for zero-area triangles is $10^{-20}$ for squared magnitude checks [S5, unofficial].
*   **Default Normal:** When a vertex normal is degenerate, a default up vector $(0, 0, 1)$ is used [S5, unofficial].

## Subtopics

### [Vertex Normal Averaging for Shading](3735-vertex-normal-averaging-for-shading.md)
Vertex Normal Averaging for Shading computes smooth surface normals for a mesh by averaging the geometric normals of all adjacent triangles sharing a vertex, then normalizing the result. It reduces the faceting artifact inherent in flat shading by providing interpolated normals for rendering. Unlike its sibling [Face Normal Computation](2042-face-normal-computation.md), which computes a single normal per face, this method produces per-vertex normals that vary across the surface, enabling smooth lighting transitions.

### [Pseudonormal Calculation](15311-pseudonormal-calculation.md)
Pseudonormal calculation is a technique to ensure the accuracy of the sign in a mesh-based signed distance field (SDF) by computing a weighted sum of normals from incident faces. It addresses the breakdown of single face normals near mesh edges or vertices, which is critical for correct inside/outside determination. It differs from standard face normal computation by aggregating directional information from multiple surrounding triangles rather than relying on a single geometric face normal.

### Camera-Aligned Normal Fixing
Camera-Aligned Normal Fixing interpolates face normals to pixel space using fragment attributes and identity weights [S7, unofficial]. It computes pixel positions in world coordinates from the depth buffer and camera intrinsics/extrinsics [S7, unofficial]. It calculates direction vectors from each pixel to the camera and normalizes them [S7, unofficial]. It computes the dot product between pixel normals and directions to the camera to assess alignment [S7, unofficial].

## Operating characteristics
*   **Time Complexity:** Geometric face normal computation and accumulation is $O(M)$ where $M$ is the number of faces [S5, S6, unofficial]. Vertex normalization is $O(N)$ where $N$ is the number of vertices [S5, S6, unofficial].
*   **Memory Complexity:** $O(N + M)$ to store vertex positions, face indices, and normal arrays [S5, S6, unofficial].
*   **Limitations:** Does not account for curvature or higher-order surface properties; degenerate faces require explicit handling [S5, unofficial].

## Background
The method is implemented in libraries such as zmesh for pre-existing mesh processing [S2, unofficial]. It has been widely used in rendering pipelines for decades to enable lighting calculations and shading [S2, S3, S4, unofficial]. The method is a core component of many rendering engines and mesh processing algorithms [S1, S2, S3, S4, S5, S6, S7, unofficial].

## Sources
[S1] mstampfli/voxelG, https://github.com/mstampfli/voxelG, fetched 2026-10-24 (unofficial)
[S2] seung-lab/zmesh, https://github.com/seung-lab/zmesh, fetched 2026-10-26 (unofficial)
[S3] leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, https://github.com/leonzheng2/INF584-High_Resolution_Sparse_Voxel_DAGs, fetched 2026-10-26 (unofficial)
[S4] prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, https://github.com/prateekchandan/Advanced-CG-High-Resolution-Sparse-Voxel-DAGs, fetched 2026-10-26 (unofficial)
[S5] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S6] elyssov/prometheus-engine, https://github.com/elyssov/prometheus-engine, fetched 2026-10-28 (unofficial)
[S7] GAP-LAB-CUHK-SZ/gaustudio, https://github.com/GAP-LAB-CUHK-SZ/gaustudio, fetched 2026-10-26 (unofficial)
