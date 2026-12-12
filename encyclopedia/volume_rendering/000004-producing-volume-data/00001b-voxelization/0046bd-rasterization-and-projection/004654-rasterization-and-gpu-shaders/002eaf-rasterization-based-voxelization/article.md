# Rasterization-based Voxelization

Also called: Cube Mesh Generation, Hash-based Surface Voxelization, SLA to Voxel Conversion, Sparse Voxelization with PositionMap Hashing, Voxelization via Polygon Scan-Conversion, Voxelizing a Triangle Mesh, madcad Voxelization

## Overview
Rasterization-based Voxelization converts a continuous triangle mesh into a discrete volumetric representation, typically a sparse set of occupied voxel coordinates or a derived cube mesh [S1][S2, S4, unofficial]. It solves the problem of discretizing surface geometry for applications like stereolithography (SLA) or voxel art by mapping geometric primitives to a grid [S5, unofficial]. Unlike [Conservative Voxelization](3247-conservative-voxelization.md), which guarantees exact geometric containment via hardware extensions, this method relies on standard rasterization coverage or scan-conversion logic, potentially introducing minor artifacts at polygon boundaries [S1][S5, unofficial]. It differs from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by often utilizing hash-based sparse storage rather than dense 3D textures, and from [3D Grid Rasterization](903-3d-grid-rasterization.md) by focusing on surface shell generation rather than full volume projection [S3, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by vertices $V$ and faces $F$ (indices), a voxel size $s = (s_x, s_y, s_z)$, an origin $O$ (bottom-left-back corner of voxel $(0,0,0)$), and a precision factor $p$ [S1][S2, S4, unofficial].
*   **Output:** A sparse set of voxel coordinates (integer triplets $ijk$) or a derived mesh (cube vertices and indices) representing the surface shell [S1][S2, S4, unofficial].

**Data Structures:**
1.  **Voxel Hash Table:** A hash map or set storing occupied voxel keys. In C implementations, this is often a linked-list based hash table with buckets [S4, unofficial]. In Python, a `set` of tuples is used [S3, unofficial].
2.  **Voxel Data:** Each entry in the hash table stores the voxel center position and optionally a color or normal [S4, unofficial].
3.  **Output Mesh Layout (Cube Mesh):**
    *   `vertices`: Array of size $N_{voxels} \times 8$, storing the 8 corners of each cube [S4, unofficial].
    *   `normals`: Array of size 6, storing predefined face normals for the 6 cube faces [S4, unofficial].
    *   `indices`: Array of size $N_{voxels} \times 36$ (assuming 12 triangles per cube, $VOXELIZER_INDICES_SIZE=36$) [S4, unofficial].
    *   `colors`: Optional array of size $N_{voxels} \times 8$ [S4, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Compute half-voxel sizes $hvs = s \times 0.5$ [S4, unofficial]. Allocate the hash table and output structures [S4, unofficial].
2.  **Rasterization/Scan-Conversion:** For each triangle face in the mesh:
    *   Determine the bounding box of the triangle in voxel space.
    *   Identify the occupied voxel cells. This can be done via:
        *   **Hash-based Projection:** Mapping triangle vertices/points to voxel grid keys using a position hasher [S3, unofficial].
        *   **Scan-Conversion:** Using a 3D line algorithm (e.g., 6-connected Bresenham) to draw the triangle edges and fill the interior [S5, unofficial].
    *   Insert the resulting voxel coordinates into the hash table to ensure uniqueness [S4, unofficial].
3.  **Geometry Generation (Optional):** If a cube mesh is required:
    *   Iterate through the hash table.
    *   For each occupied voxel at center $C$, generate 8 cube corners: $C \pm hvs$ [S4, unofficial].
    *   Assign predefined normals to the cube faces [S4, unofficial].
    *   Generate indices to form 12 triangles (or 36 indices) per cube [S4, unofficial].
4.  **Finalization:** Free temporary hash structures and return the output mesh or point cloud [S4, unofficial].

**Formulas:**
*   **Voxel Definition:** A voxel for continuous point $(x, y, z)$ is the region where $x-0.5 < u \le x+0.5$, $y-0.5 < v \le y+0.5$, $z-0.5 < w \le z+0.5$ [S5, unofficial].
*   **Half-Voxel Size:** $hvs = \frac{s}{2}$ [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterization_based_voxelization(vertices, faces, voxel_size, origin, precision=0.01):
    """
    Voxelize a triangle mesh into a set of occupied voxel coordinates.
    
    Args:
        vertices: List of [x, y, z] coordinates.
        faces: List of [i, j, k] indices.
        voxel_size: Float or tuple (sx, sy, sz).
        origin: Tuple (ox, oy, oz) for voxel (0,0,0).
        precision: Float for intersection tolerance.
        
    Returns:
        set: A set of (i, j, k) integer tuples representing occupied voxels.
    """
    occupied_voxels = set()
    
    # Precompute half voxel size for centering
    if isinstance(voxel_size, tuple):
        hvs = tuple(s * 0.5 for s in voxel_size)
    else:
        hvs = (voxel_size * 0.5, voxel_size * 0.5, voxel_size * 0.5)
        
    for face in faces:
        # Get triangle vertices
        v0 = vertices[face[0]]
        v1 = vertices[face[1]]
        v2 = vertices[face[2]]
        
        # Determine bounding box in voxel space
        # Convert world coords to voxel grid indices
        # i = floor((x - origin_x) / voxel_size_x)
        min_i = min(floor((v0[0]-origin[0])/voxel_size[0]), 
                    floor((v1[0]-origin[0])/voxel_size[0]), 
                    floor((v2[0]-origin[0])/voxel_size[0]))
        max_i = max(floor((v0[0]-origin[0])/voxel_size[0]), 
                    floor((v1[0]-origin[0])/voxel_size[0]), 
                    floor((v2[0]-origin[0])/voxel_size[0]))
        
        min_j = min(floor((v0[1]-origin[1])/voxel_size[1]), 
                    floor((v1[1]-origin[1])/voxel_size[1]), 
                    floor((v2[1]-origin[1])/voxel_size[1]))
        max_j = max(floor((v0[1]-origin[1])/voxel_size[1]), 
                    floor((v1[1]-origin[1])/voxel_size[1]), 
                    floor((v2[1]-origin[1])/voxel_size[1]))
        
        min_k = min(floor((v0[2]-origin[2])/voxel_size[2]), 
                    floor((v1[2]-origin[2])/voxel_size[2]), 
                    floor((v2[2]-origin[2])/voxel_size[2]))
        max_k = max(floor((v0[2]-origin[2])/voxel_size[2]), 
                    floor((v1[1]-origin[2])/voxel_size[2]), 
                    floor((v2[2]-origin[2])/voxel_size[2]))
        
        # Iterate over bounding box voxels
        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                for k in range(min_k, max_k + 1):
                    # Check if the triangle intersects this voxel
                    # This requires a geometric intersection test (e.g., AABB-Triangle)
                    # or rasterization coverage check.
                    # For a simple implementation, we check if the voxel center 
                    # is close to the triangle plane within precision.
                    
                    voxel_center = (
                        origin[0] + (i + 0.5) * voxel_size[0],
                        origin[1] + (j + 0.5) * voxel_size[1],
                        origin[2] + (k + 0.5) * voxel_size[2]
                    )
                    
                    if triangle_intersects_voxel(v0, v1, v2, voxel_center, hvs, precision):
                        occupied_voxels.add((i, j, k))
                        
    return occupied_voxels

def triangle_intersects_voxel(v0, v1, v2, center, hvs, precision):
    """
    Simple check: distance from voxel center to triangle plane < hvs + precision.
    Note: A robust implementation would use separating axis theorem or 
    conservative rasterization logic.
    """
    # Compute normal
    e1 = [v1[k]-v0[k] for k in range(3)]
    e2 = [v2[k]-v0[k] for k in range(3)]
    normal = cross(e1, e2)
    len_normal = sqrt(sum(n*n for n in normal))
    if len_normal == 0: return False
    normal = [n/len_normal for n in normal]
    
    # Distance from center to plane
    vec = [center[k]-v0[k] for k in range(3)]
    dist = abs(dot(vec, normal))
    
    # Check if center is within the triangle's projected bounds (simplified)
    # A full implementation requires barycentric coordinate check or 
    # conservative rasterization coverage.
    # For this pseudocode, we assume a bounding box check is sufficient 
    # if the voxel is in the triangle's AABB.
    return dist < (sum(hvs) / 3 + precision)

def cross(a, b):
    return [a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0]]

def dot(a, b):
    return sum(a[i]*b[i] for i in range(3))

def floor(x):
    import math
    return math.floor(x)
```

## Subtopics

### [3D Grid Rasterization](903-3d-grid-rasterization.md)
Converts a mesh to a 3D occupancy grid by projecting onto orthogonal planes and rasterizing slices. It uses standard GPU rasterization coverage rather than exact geometric containment.

### [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md)
Accelerates voxelization by parallelizing the 2D XY plane iteration over a GPU compute shader. It retains explicit triangle-voxel intersection logic but distributes it across threads, achieving significant speedups for high-resolution grids.

### [GPU Voxelization via Compute Shaders](2549-gpu-voxelization-via-compute-shaders.md)
Offloads intersection logic to parallel compute kernels, separating surface generation and interior filling into distinct dispatches for precise control.

### [GPU Voxelization](2633-gpu-voxelization.md)
Maps rasterized fragments to a 3D texture (UAV/SSBO) using standard orthographic projection. It differs from compute shader methods by relying on the fixed-function rasterizer.

### [CPU Mesh Voxelization](3137-cpu-mesh-voxelization.md)
Iterates over triangle bounding boxes and tests voxel centers against plane/edge constraints. It uses exact geometric overlap tests rather than simple containment.

### [Voxel Rasterization](3204-voxel-rasterization.md)
Iterates over the voxel grid itself, assigning thread blocks to tiles and accumulating primitive contributions. It uses tile-based shared memory optimizations.

### [Conservative Voxelization](3247-conservative-voxelization.md)
Guarantees that every intersecting voxel is recognized by computing exact depth ranges. It differs from standard rasterization by avoiding missed voxels due to single-depth values.

### [Conservative Rasterization via Triangle Expansion](3531-conservative-rasterization-via-triangle-expansion.md)
Repairs holes by expanding triangles in clip space within a geometry shader, then culling overestimated coverage in the fragment shader.

### [Single-Pass Voxelization](4730-single-pass-voxelization.md)
Converts meshes to sparse voxels in a single pass using geometry shaders for axis selection and conservative rasterization.

### [Multi-view projection](5937-multi-view-projection.md)
Aggregates fragments from multiple camera viewpoints to solve occlusion gaps [G].

### [Position Map and Image-Space Transfer](6237-position-map-and-image-space-transfer.md)
Transfers world-space positions from a 2D texture (position map) into a 3D volume texture [G].

#### Rasterization-based Volume Modeling
Builds volume data voxel-by-voxel by instancing primitives, bounding them, and sampling density functions at each overlapping voxel [S6, unofficial]. It "pulls" values into voxels, unlike instantiation-based modeling which "pushes" values [S6, unofficial].

#### Duarte and Gomes Mesh Voxelization
Creates a 3D mesh from particles, applies rasterization-based voxelization, computes distance fields/noise, and illuminates via raymarching with multiple scattering [S7].

## Operating characteristics
*   **Time Complexity:** Linear in the number of voxels written to the Cubic Frame Buffer (CFB) for scan-conversion methods [S5, unofficial]. Hash-based methods depend on the number of triangles and the average number of voxels per triangle.
*   **Memory Complexity:** Sparse hash tables scale with the number of surface voxels, not the total volume [S3, S4, unofficial]. This is more memory-efficient for sparse meshes than dense 3D arrays [S3, unofficial].
*   **Performance:** GPU-based variants (Compute Shaders, Kernel Voxelization) offer significant speedups (e.g., 50x) over CPU methods for high-resolution grids [S1].
*   **Strengths:** Efficient for sparse surface data; leverages standard rasterization hardware; simple to implement using hash sets [S3, unofficial].
*   **Limitations:** Output mesh vertex/face count scales with voxel density, impacting rendering performance [S2, unofficial]. Artifacts like "hanging" voxels may occur at polygon edges due to floating-point vs. integer arithmetic discrepancies in scan-lines [S5, unofficial].
*   **When to Use:** When a surface shell representation is sufficient (e.g., voxel art, SLA preprocessing) and memory efficiency is required [S2, S3, unofficial].
*   **When Not to Use:** When exact geometric containment is critical (use Conservative Voxelization) or when deep volume data is needed [S2, unofficial][S1].

## Background
The method originates from early CAD and stereolithography (SLA) applications, where tessellated polygon models (STL/SLA files) needed conversion to discrete 3D voxel representations for manufacturing [S5, unofficial]. Kaufman and Shimony (1986) discussed algorithms for scan-converting 3D geometric objects into voxel representations within a Cubic Frame Buffer (CFB) [S5, unofficial]. The technique has been implemented in various libraries, such as Point-Cloud-Utils [S1], the header-only C library by Karim Naaji [S4, unofficial], and madcad [S3, unofficial]. It is also used in advanced rendering pipelines, such as Duarte and Gomes' cloud simulation, where rasterization-based voxelization is applied to particle-generated meshes [S7].

## Sources
[S1] Voxelizing a Triangle Mesh - Point Cloud Utils, https://fwilliams.info/point-cloud-utils/sections/voxelizing_a_triangle_mesh/, fetched 2026-10-26
[S2] Mesh Voxelization - Geeks3D, https://www.geeks3d.com/20160531/mesh-voxelization/, fetched 2026-10-26 (unofficial)
[S3] In Python, how do I voxelize a 3D mesh - Stack Overflow, https://stackoverflow.com/questions/11851342/in-python-how-do-i-voxelize-a-3d-mesh, fetched 2026-10-26 (unofficial)
[S4] mesh voxelizer library, https://github.com/karimnaaji/voxelizer, fetched 2026-10-26 (unofficial)
[S5] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S6] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S7] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
