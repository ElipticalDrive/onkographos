# Mesh Voxelization
Also called: Mesh Voxelisation

## Overview
Mesh Voxelization converts a 3D polygon mesh (typically STL or OBJ) into a discrete 3D grid of voxels, determining the occupancy of each voxel by the mesh volume [S2][S4, unofficial][S5, unofficial][S6, unofficial]. It solves the problem of representing complex, continuous boundary representations (BREP) or Constructive Solid Geometry (CSG) as a uniform or adaptive volumetric dataset suitable for simulation, rendering, or 3D printing [S2][S5, unofficial]. Unlike [Template-based Voxelization](7964-template-based-voxelization.md) which relies on pre-defined shapes, or [Mesh to Voxel Generation via AABB-Triangle Intersection](3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md) which uses spatial acceleration structures for intersection tests, Mesh Voxelization typically employs either GPU rasterization (building on [Mesh Rasterization and Triangle Intersection](11783-mesh-rasterization-and-triangle-intersection.md)) or explicit ray-casting to determine voxel status [S4, unofficial][S6, unofficial][G].

## How it works
The method generally follows one of two primary approaches: GPU-based rasterization or CPU/GPU-based ray-casting. Both require defining a grid resolution and bounding box.

### Inputs and Outputs
*   **Input**: A triangular mesh (vertices and indices) in formats such as STL or OBJ [S2][S4, unofficial][S5, unofficial][S6, unofficial].
*   **Parameters**:
    *   `resolution` (or `voxel_size`): The physical size of a voxel edge. Must be finite and $> 10^{-6}$ to prevent division by zero or excessive memory usage [S6, unofficial]. Default values vary by implementation (e.g., 3.0 in GUI tools, 0.5 in CLI tools) [S5, unofficial][S6, unofficial].
    *   `fill_interior` (bool): If true, enclosed empty voxels are filled to create a solid volume [S5, unofficial]. Default is True [S5, unofficial].
    *   `surface_only` (bool): If true, only voxels intersecting the mesh surface are retained; otherwise, the interior is filled [S6, unofficial].
    *   `narrow_band` (float): A distance threshold. If provided, only voxels with a Signed Distance Field (SDF) magnitude $\le$ `narrow_band` are kept, and the evaluation bounds are expanded by this value [S6, unofficial].
    *   `samples` (int): Number of sample rays per voxel for handling open meshes or double-thick surfaces. Default -1 implies 1 sample/direction [S4, unofficial].
    *   `double_thick` (bool): Boolean flag for processing double-thick meshes. If true, occupancy is determined by `(num_intersections / 2) % 2 == 1` [S4, unofficial].
*   **Output**: A voxel grid (binary occupancy, SDF, or particle cloud) exported as OBJ, BINVOX, CSV, NPY, or TXT [S4, unofficial][S5, unofficial][S6, unofficial].

### Data Structures
*   **Voxel Grid**: A 3D array of dimensions $N_x \times N_y \times N_z$.
    *   $N_x = \lceil \text{size}_x / \text{resolution} \rceil$, similarly for $N_y, N_z$ [S6, unofficial].
    *   Grid origin is often shifted by $-0.5 \times \text{spacing}$ to center the grid relative to the mesh bounding box [S4, unofficial].
*   **Mesh Representation**: List of triangles, where each triangle is defined by three vertices $V_1, V_2, V_3$ [S4, unofficial].
*   **Ray Structure**: Origin $(O_x, O_y, O_z)$ and Direction $(D_x, D_y, D_z)$ [S4, unofficial][S6, unofficial].

### Algorithm: Ray-Casting Approach (Solid & Surface)
This method determines occupancy by casting rays from voxel centers and counting intersections with mesh triangles [S4, unofficial][S6, unofficial].

1.  **Validation and Bounds**:
    *   Validate inputs: `resolution` finite and $> 10^{-6}$; `narrow_band` finite and $\ge 0$ [S6, unofficial].
    *   Compute mesh bounding box $(bbMin, bbMax)$ [S4, unofficial][S6, unofficial].
    *   If `narrow_band` is provided, expand bounds: $bbMin -= \text{band}$, $bbMax += \text{band}$ for all axes [S6, unofficial].
    *   Compute grid dimensions $N_x, N_y, N_z$ based on expanded bounds and resolution [S6, unofficial].

2.  **Grid Iteration**:
    *   Iterate over Y and Z indices in parallel (e.g., using Rayon `into_par_iter`) [S6, unofficial].
    *   For each $(i_y, i_z)$, compute voxel center coordinates:
        $$y = bbMin.y + (i_y \times \text{resolution}) + (\text{resolution} \times 0.5)$$
        $$z = bbMin.z + (i_z \times \text{resolution}) + (\text{resolution} \times 0.5)$$
        [S6, unofficial].

3.  **Ray Casting (X-axis)**:
    *   Define ray origin: $start_x = bbMin.x - 1.0$ [S6, unofficial].
    *   Define ray direction: $D = (1, 0, 0)$ (along +X) [S6, unofficial].
    *   Define max distance: $max\_dist = (bbMax.x - start_x) + 1.0$ [S6, unofficial].
    *   Cast ray and collect intersection X-coordinates ($hit\_xs$):
        *   For each triangle, compute intersection distance $t$ using Möller–Trumbore algorithm [S4, unofficial][S6, unofficial].
        *   If intersection exists and $t < max\_dist$, add $start_x + t$ to list.
        *   **Precision Guard**: After each hit, advance ray origin by $10^{-4}$ along direction to prevent re-hitting the same face due to floating-point errors [S6, unofficial].
        *   Limit hits to 100,000 to prevent infinite loops on malformed geometry [S6, unofficial].
    *   Sort $hit\_xs$ to correct precision-induced ordering errors [S6, unofficial].

4.  **Occupancy Determination**:
    *   Iterate over X indices $i_x$.
    *   Compute voxel center $x = bbMin.x + (i_x \times \text{resolution}) + (\text{resolution} \times 0.5)$ [S6, unofficial].
    *   Count intersections to the right of $x$:
        $$intersections\_to\_right = hit\_xs.len() - hit\_xs.partition\_point(|\&hx| hx \le x)$$
        [S6, unofficial].
    *   Determine inside status using parity rule:
        $$is\_inside = (intersections\_to\_right \% 2) \neq 0$$
        [S6, unofficial].
    *   **Double-Thickness Handling**: For meshes with double-sided geometry (e.g., 2D surfaces with thickness), standard parity fails. Check if $(num\_intersections / 2) \% 2 == 1$ [S4, unofficial].
    *   **Open Mesh Handling**: If `samples > 1`, cast rays in multiple random directions (generated from spherical coordinates) and vote for the majority result (inside/outside) [S4, unofficial].

5.  **Signed Distance Field (SDF) and Filtering**:
    *   Compute distance to mesh surface: $distance = \text{mesh.distance\_to\_local\_point}(point)$ [S6, unofficial].
    *   Compute SDF:
        $$sdf = \begin{cases} -distance & \text{if } is\_inside \\ distance & \text{otherwise} \end{cases}$$
        [S6, unofficial].
    *   Apply `narrow_band` filter: Keep voxel if $|sdf| \le \text{band}$, or always keep if `surface_only` is true and no band is set [S6, unofficial].

### Algorithm: GPU Rasterization Approach
This method builds on [Mesh Rasterization and Triangle Intersection](11783-mesh-rasterization-and-triangle-intersection.md) by mapping 3D geometry to a 3D grid using the GPU's fixed-function rasterizer or programmable shaders [G].

1.  **Projection and Rasterization**: Triangles are transformed into clip space and rasterized onto 2D slices or a 3D texture volume [G]. The rasterizer determines which voxels are covered [G].
2.  **Grid Mapping**: Fragment shader outputs (clip-space coordinates) are scaled and converted into integer grid indices $(i, j, k)$ by mapping normalized device coordinates (NDC) to the voxel grid resolution [G].
3.  **Depth Handling**: To ensure all voxels intersected by a triangle along the depth axis are marked, conservative rasterization or explicit Z-axis intersection tests are used, as standard rasterization may miss voxels behind the front-most surface [G].
4.  **Interior Filling**: If `fill_interior` is enabled, the `voxel_grid.fill()` method is called to fill enclosed empty voxels [S5, unofficial]. Note: this method may raise exceptions on certain meshes and should be handled [S5, unofficial].

### Pseudocode (Ray-Casting Core)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import bisect

def voxelize_mesh(mesh, resolution, narrow_band=0.0, surface_only=False):
    # 1. Validation
    if not math.isfinite(resolution) or resolution <= 1e-6:
        raise ValueError("Resolution must be finite and > 1e-6")
    if not math.isfinite(narrow_band) or narrow_band < 0:
        raise ValueError("Narrow band must be finite and >= 0")

    # 2. Bounds and Grid Setup
    bb_min, bb_max = mesh.compute_bounding_box()
    
    if narrow_band > 0:
        bb_min = (bb_min[0] - narrow_band, bb_min[1] - narrow_band, bb_min[2] - narrow_band)
        bb_max = (bb_max[0] + narrow_band, bb_max[1] + narrow_band, bb_max[2] + narrow_band)

    size = (bb_max[0] - bb_min[0], bb_max[1] - bb_min[1], bb_max[2] - bb_min[2])
    nx = math.ceil(size[0] / resolution)
    ny = math.ceil(size[1] / resolution)
    nz = math.ceil(size[2] / resolution)

    # 3. Grid Initialization
    results = [[[None for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]

    # 4. Iteration over Y and Z (parallel execution is typical in implementations [G])
    for iy in range(ny):
        for iz in range(nz):
            y = bb_min[1] + (iy * resolution) + (resolution * 0.5)
            z = bb_min[2] + (iz * resolution) + (resolution * 0.5)

            ray_origin_x = bb_min[0] - 1.0
            ray_dir = (1.0, 0.0, 0.0)
            max_dist = (bb_max[0] - ray_origin_x) + 1.0
            
            hit_xs = []
            current_x = ray_origin_x
            
            # Cast ray, collecting intersections
            for _ in range(100000):
                hit_t = find_closest_intersection(mesh, (current_x, y, z), ray_dir, max_dist)
                
                if hit_t is None:
                    break
                
                hit_xs.append(ray_origin_x + hit_t)
                current_x += hit_t + 1e-4

            hit_xs.sort()

            # 5. Determine Occupancy for each X voxel
            for ix in range(nx):
                x = bb_min[0] + (ix * resolution) + (resolution * 0.5)
                
                idx = bisect.bisect_right(hit_xs, x)
                intersections_to_right = len(hit_xs) - idx
                
                is_inside = (intersections_to_right % 2) != 0
                
                dist = mesh.distance_to_point((x, y, z))
                sdf = -dist if is_inside else dist
                
                keep = False
                if surface_only:
                    keep = True  # Retains all voxels that intersect the mesh surface [G]
                else:
                    if narrow_band > 0:
                        keep = abs(sdf) <= narrow_band
                    else:
                        keep = is_inside 
                
                results[ix][iy][iz] = sdf if keep else None

    return results

def find_closest_intersection(mesh, origin, direction, max_dist):
    closest_t = None
    for tri in mesh.triangles:
        t = moller_trumbore_intersection(origin, direction, tri)
        if t is not None and (closest_t is None or t < closest_t):
            closest_t = t
    return closest_t if (closest_t is not None and closest_t < max_dist) else None

def moller_trumbore_intersection(origin, direction, tri):
    # tri is (v1, v2, v3)
    e1 = (tri[1][0]-tri[0][0], tri[1][1]-tri[0][1], tri[1][2]-tri[0][2])
    e2 = (tri[2][0]-tri[0][0], tri[2][1]-tri[0][1], tri[2][2]-tri[0][2])
    h = cross(direction, e2)
    det = dot(e1, h)
    if abs(det) < 1e-8:
        return None
    inv_det = 1.0 / det
    s = (origin[0]-tri[0][0], origin[1]-tri[0][1], origin[2]-tri[0][2])
    u = dot(s, h) * inv_det
    if u < 0.0 or u > 1.0:
        return None
    q = cross(s, e1)
    v = dot(direction, q) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None
    t = dot(e2, q) * inv_det
    if t > 1e-8:
        return t
    return None

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
```

## Subtopics

### [Solid Voxelization based on Octree](2062-solid-voxelization-based-on-octree.md)
Solid Voxelization based on Octree converts a polygon mesh (specifically OBJ format) into a voxelized octree representation by recursively partitioning space and checking for intersections with triangles. It builds on [Mesh Voxelization](6514-mesh-voxelization.md) by using an adaptive octree structure instead of a fixed grid, allowing for efficient handling of sparse scenes and varying detail levels. It uses axis-aligned bounding box (AABB) overlap tests during subdivision and ray casting for sign determination and empty leaf classification.

### Solid Voxelization via 3D Scan-Fill
An extension of surface voxelization for closed objects that fills the inner region of the object using a 3D scan-filling operation [S8, unofficial]. It traverses the volume slice by slice and line by line, maintaining an inside/outside flag for each scan line that toggles when the line spans a voxel intersecting the object boundary [S8, unofficial]. To eliminate errors from singular points, scan-filling is performed along all three axis directions, and the common voxels across all three results are retained [S8, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N_v \cdot N_t)$ for naive ray-casting, where $N_v$ is the number of voxels and $N_t$ is the number of triangles [G].
*   **Memory Complexity**: $O(N_x \cdot N_y \cdot N_z)$ for the voxel grid [G].
*   **Performance**: GPU acceleration provides massive speedups (400–2750x) over CPU implementations [S4, unofficial].
    *   Example: A teapot mesh (2464 triangles) at 512x512x512 resolution with 3 samples took 15.64 seconds on an NVIDIA GTX970 [S4, unofficial].
    *   High resolutions generate large files: 256x256x256 resolution can produce a 4.7 GB OBJ file with over 67 million vertices [S4, unofficial].
*   **Accuracy**: Volume deviation between voxelized geometry models (VGM) and direct geometry models (DGM) is typically $\le 0.6\%$ [S2]. 3D gamma passing rates are $\ge 97.0\%$ with a 1%–1 mm criterion [S2].
*   **Strengths**: Handles complex, arbitrary geometries that are difficult to represent with CSG or BREP [S2]. Compatible with simulation tools like FLUKA [S2].
*   **Limitations**:
    *   **Resolution Dependency**: Smaller voxel volumes increase resolution and enhance surface detail reproduction [S2]. Memory and computation time scale with the number of voxels [G].
    *   **Precision Issues**: Floating-point errors can cause ray re-hitting or out-of-order intersections, requiring sorting and origin advancement [S6, unofficial].
    *   **Open Meshes**: Single-ray casting fails on open meshes; requires multiple sampling or voting [S4, unofficial].
    *   **Double-Thickness**: Standard parity rule fails for double-sided surfaces; requires specific handling [S4, unofficial].
    *   **STL Artifacts**: STL export introduces surface and angle deviations, which are primary sources of volume difference between original CAD and voxelized models [S2].

## Background
Mesh Voxelization originated as a method to import CAD mesh models into simulation environments like FLUKA, which traditionally relied on Constructive Solid Geometry (CSG) or Boundary Representation (BREP) [S2]. CSG is limited to predefined basic geometries and Boolean operations, making it unsuitable for complex, free-form shapes [S2]. By converting tessellated STL polygons into voxel arrays, this method allows for the flexible fabrication of almost any complex finite geometry [S2]. It is widely used in radiation therapy for simulating beam-modulated equipment, such as ridge filters and proton/carbon ion beam modulators [S2]. The technique has also been adapted for 3D printing validation and computational fabrication [S4, unofficial][S7, unofficial].

## Sources
[S1] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
[S2] A simple method to import CAD mesh format models in FLUKA., https://doi.org/10.1002/acm2.14107, fetched 2026-10-26
[S3] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S4] kctess5/voxelizer, https://github.com/kctess5/voxelizer, fetched 2026-10-26 (unofficial)
[S5] Guda108/3D-Voxelization-GUI, https://github.com/Guda108/3D-Voxelization-GUI, fetched 2026-10-27 (unofficial)
[S6] voxelizer-rs, https://github.com/lhemerly/voxelizer-rs, fetched 2026-10-28 (unofficial)
[S7] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S8] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
