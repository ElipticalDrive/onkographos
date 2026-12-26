# Rasterization-based Voxelization

Also called: Cube Mesh Generation, Hash-based Surface Voxelization, SLA to Voxel Conversion, Sparse Voxelization with PositionMap Hashing, Voxelization via Polygon Scan-Conversion, Voxelizing a Triangle Mesh, madcad Voxelization

## Overview
Rasterization-based Voxelization converts a triangle mesh into a discrete 3D voxel representation by projecting the geometry onto a grid and determining occupancy via rasterization primitives [S1][S2, unofficial][S4, unofficial][S5, unofficial]. It solves the problem of generating a volumetric or surface mesh from a tessellated polygon model (e.g., STL, OBJ) efficiently, avoiding the computational cost of serial ray-tracing or complex geometric intersection tests [S6, unofficial][S3, unofficial]. It differs from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization coverage rather than exact geometric containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by using hash tables or direct mesh generation rather than parallel grid iteration kernels [S4, unofficial][S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh defined by vertices $V$ and faces $F$ (indices), typically from formats like STL or OBJ [S1][S5, unofficial].
*   **Parameters:** Voxel size $vs = (vs_x, vs_y, vs_z)$, voxel origin $vo$ (bottom-left-back corner of the $[0,0,0]$ voxel), and precision $p$ (tolerance for hole reduction) [S1][S2, unofficial][S4, unofficial].
*   **Output:** A set of occupied voxel coordinates (integer indices $ijk$), or a generated cube mesh representing the voxelized surface [S1][S4, unofficial].

**Data Structures:**
*   **Hash Table:** A sparse data structure (e.g., hash set or hash table with linked lists) stores occupied voxel coordinates to avoid dense 3D arrays [S3, unofficial][S4, unofficial].
    *   **Key:** Voxel coordinates $(i, j, k)$.
    *   **Value:** Voxel data (position, optional color) [S4, unofficial].
*   **Output Mesh (`vx_mesh_t`):**
    *   `vertices`: Array of size $N_{voxels} \times 8$ (8 corners per cube) [S4, unofficial].
    *   `normals`: Array of size 6 (predefined face normals) [S4, unofficial].
    *   `colors`: Array of size $N_{voxels} \times 8$ (optional) [S4, unofficial].
    *   `indices`: Array of size $N_{voxels} \times \text{VOXELIZER\_INDICES\_SIZE}$ [S4, unofficial].
    *   `normalindices`: Array of size $N_{voxels} \times \text{VOXELIZER\_INDICES\_SIZE}$ [S4, unofficial].

**Steps:**
1.  **Load Mesh:** Read vertices $v$ and faces $f$ from the input file [S1][S2, unofficial].
2.  **Initialize Parameters:** Define voxel size $vs$ and origin $vo$ [S1]. Compute half-voxel size $hvs = vs \times 0.5$ [S4, unofficial].
3.  **Rasterize/Scan-Convert:**
    *   Iterate through each face (triangle) in the mesh [S3, unofficial][S4, unofficial].
    *   Determine the bounding box (envelope) of the triangle along X, Y, and Z axes [S5, unofficial].
    *   Rasterize the triangle into voxel coordinates [S4, unofficial]. This can be done via:
        *   **Hash-based Projection:** Using a `PositionMap` hasher to map triangle points to voxel grid keys [S3, unofficial].
        *   **Polygon Scan-Conversion:** Identifying the major ($U$) and minor ($W$) axes of the bounding box [S5, unofficial]. Iterating planes parallel to the $UW$ plane, computing intersections with polygon edges to get $U$ and $W$ values, and drawing 3D lines between endpoints [S5, unofficial].
        *   **Internal/Software Rasterization:** Using an internal rasterizer or scan-conversion algorithm to determine covered voxels [S4, unofficial][S5, unofficial].
    *   Insert occupied voxel coordinates into the hash table [S3, unofficial][S4, unofficial].
4.  **Generate Cube Mesh:** Iterate the hash table [S4, unofficial]. For each occupied voxel, extract position and color [S4, unofficial]. Generate 8 cube vertices using offsets relative to the voxel center:
    $$
    \text{vertices}[24] = \{ \pm hvs_x, \pm hvs_y, \pm hvs_z \}
    $$
    Specifically:
    $$
    \begin{aligned}
    &(-hvs_x, hvs_y, hvs_z), (-hvs_x, -hvs_y, hvs_z), (hvs_x, -hvs_y, hvs_z), (hvs_x, hvs_y, hvs_z), \\
    &(-hvs_x, hvs_y, -hvs_z), (-hvs_x, -hvs_y, -hvs_z), (hvs_x, -hvs_y, -hvs_z), (hvs_x, hvs_y, -hvs_z)
    \end{aligned}
    $$
    Populate the `vertices`, `normals`, `colors`, and `indices` arrays of the output mesh [S4, unofficial].
5.  **Cleanup:** Free the hash table and intermediate structures [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterization_based_voxelization(mesh, voxel_size, voxel_origin, precision=0.01):
    """
    Voxelize a triangle mesh using rasterization principles.
    
    Args:
        mesh: Object with vertices (V) and faces (F).
        voxel_size: Tuple (vs_x, vs_y, vs_z).
        voxel_origin: Tuple (ox, oy, oz).
        precision: Float for hole reduction tolerance.
        
    Returns:
        output_mesh: Dict containing vertices, normals, colors, indices.
    """
    # 1. Initialize Hash Table for sparse storage
    occupied_voxels = {} # Hash map: (i, j, k) -> color (optional)
    
    # 2. Precompute half-voxel size for cube generation
    hvs = [s * 0.5 for s in voxel_size]
    
    # 3. Rasterize each triangle
    for face in mesh.faces:
        # Get triangle vertices
        v0, v1, v2 = mesh.vertices[face[0]], mesh.vertices[face[1]], mesh.vertices[face[2]]
        
        # Core rasterization logic (e.g., GPU fragment shader, CPU scanline, or hash projection) is implementation-specific and varies by variant [S3, unofficial][S4, unofficial][S5, unofficial].
        covered_indices = [] # Implementation-specific rasterization step
        
        for idx in covered_indices:
            # Insert into hash table (atomic if parallel)
            if idx not in occupied_voxels:
                occupied_voxels[idx] = None # Default color
                
    # 4. Generate Cube Mesh from Occupied Voxels
    output_vertices = []
    output_normals = []
    output_colors = []
    output_indices = []
    
    # Predefined face normals for a cube (6 faces, 3 vertices each, normalized)
    cube_normals = [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1]
    ]
    
    vertex_offset = 0
    
    for (i, j, k), color in occupied_voxels.items():
        # Calculate center of the voxel in world space
        center_x = voxel_origin[0] + (i + 0.5) * voxel_size[0]
        center_y = voxel_origin[1] + (j + 0.5) * voxel_size[1]
        center_z = voxel_origin[2] + (k + 0.5) * voxel_size[2]
        
        # Generate 8 corners of the cube
        corners = []
        for dx in [-hvs[0], hvs[0]]:
            for dy in [-hvs[1], hvs[1]]:
                for dz in [-hvs[2], hvs[2]]:
                    corners.append([center_x + dx, center_y + dy, center_z + dz])
                    output_colors.append(color if color else [1.0, 1.0, 1.0])
                        
        output_vertices.extend(corners)
        
        # Define indices for the 6 faces of the cube
        face_indices = [
            [0, 1, 2, 3], # Bottom (z-)
            [4, 5, 6, 7], # Top (z+)
            [0, 1, 5, 4], # Back (y-)
            [2, 3, 7, 6], # Front (y+)
            [3, 2, 6, 7], # Right (x+)
            [0, 4, 5, 1]  # Left (x-)
        ]
        
        # Add indices for each face (2 triangles per quad)
        for face in face_indices:
            output_indices.extend([
                vertex_offset + face[0],
                vertex_offset + face[1],
                vertex_offset + face[2],
                vertex_offset + face[0],
                vertex_offset + face[2],
                vertex_offset + face[3]
            ])
            
        # Add normals (6 unique normals for the whole mesh)
        if not output_normals:
            output_normals.extend(cube_normals)
            
        vertex_offset += 8
        
    # Construct output mesh structure
    output_mesh = {
        'vertices': output_vertices,
        'normals': output_normals,
        'colors': output_colors,
        'indices': output_indices
    }
    
    return output_mesh
```

**Edge Cases and Pitfalls:**
*   **Holes:** Standard rasterization may miss voxels behind the front-most surface or due to floating-point precision. A precision parameter (e.g., 0.01) is used to reduce these artifacts [S2, unofficial][S4, unofficial].
*   **Hanging Voxels:** Artifacts such as "hanging" voxels may appear at edges connecting polygons because scan lines between adjacent polygons are not identical due to floating-point intersection calculations versus integer scan-line voxel calculations [S5, unofficial].
*   **Memory Usage:** The output mesh has significantly more vertices and faces than the input, scaling with voxel density [S2, unofficial].
*   **Connectivity:** The algorithm typically uses 6-connected lines, where voxels are 6-adjacent if they share a face [S5, unofficial].

## Subtopics

### [3D Grid Rasterization](903-3d-grid-rasterization.md)
3D Grid Rasterization converts a triangle mesh into a binary or colored 3D occupancy grid by projecting the mesh onto orthogonal planes and rasterizing the resulting slices into a fixed-resolution 3D texture or buffer. It solves the problem of efficiently determining which voxels in a regular grid are intersected by a mesh surface using standard GPU hardware rasterization pipelines. It differs from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization coverage rather than exact geometric containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by using multiple render passes with adjusted near/far planes instead of a single kernel launch.

### [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md)
GPU Volume Kernel Voxelization is a technique that accelerates the voxelization of triangle meshes by parallelizing the iteration over the 2D XY plane of the voxel grid using a GPU compute shader. It solves the performance bottleneck of CPU-based voxelization, where nested loops over X and Y coordinates are executed sequentially. Unlike [Rasterization-based Voxelization](908-rasterization-based-voxelization.md) and [3D Grid Rasterization](903-3d-grid-rasterization.md) which project geometry into 3D textures, this method retains the explicit triangle-voxel intersection logic of CPU implementations but distributes the workload across GPU threads, achieving significant speedups for high-resolution grids.

### [GPU Voxelization via Compute Shaders](2549-gpu-voxelization-via-compute-shaders.md)
GPU Voxelization via Compute Shaders converts a triangle mesh into a voxel grid by offloading geometric intersection and occupancy logic to parallel compute kernels. It distinguishes itself from [GPU Voxelization](2633-gpu-voxelization.md) by separating surface generation (front/back facing) and interior filling into distinct compute dispatches, allowing for precise control over surface attributes and solid filling.

### [GPU Voxelization](2633-gpu-voxelization.md)
GPU Voxelization converts a triangle mesh into a regular voxel grid representation by leveraging the GPU's hardware rasterization pipeline. It maps each fragment generated by the rasterizer to a specific cell in the voxel grid and writes data into that cell, typically using a 3D texture bound as an Unordered Access View (UAV) or a Shader Storage Buffer Object (SSBO). Unlike CPU-based ray-tracing methods which are slow due to serial intersection tests, this method parallelizes the conversion across the GPU. It distinguishes itself from its sibling [3D Grid Rasterization](903-3d-grid-rasterization.md) by using standard orthographic projection and viewport mapping rather than explicit 3D grid traversal, and from [GPU Voxelization via Compute Shaders](2549-gpu-voxelization-via-compute-shaders.md) by relying on the fixed-function rasterizer rather than manual thread dispatch.

### [CPU Mesh Voxelization](3137-cpu-mesh-voxelization.md)
CPU Mesh Voxelization converts a triangle mesh into a 3D grid of voxels by iterating over the bounding box of each triangle and testing each voxel center against the triangle's plane and edge constraints. It differs from its parent [Rasterization-based Voxelization](908-rasterization-based-voxelization.md) by rasterizing triangles into a hash table or bit array of voxel centers and colors, rather than immediately generating a cube mesh for each occupied voxel. It differs from [3D Grid Rasterization](903-3d-grid-rasterization.md) by using exact geometric overlap tests (plane and edge constraints) rather than simple grid cell containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by executing sequentially on the CPU without parallel compute shaders.

### [Voxel Rasterization](3204-voxel-rasterization.md)
Voxel Rasterization is a GPU-accelerated method for converting a set of 3D primitives (typically Gaussians or triangle meshes) into a dense 3D voxel grid volume. It solves the problem of efficiently computing the occupancy, color, or density contribution of complex geometry within a discrete volumetric space by leveraging the parallelism of CUDA thread blocks. Unlike ray-marching approaches that traverse voxels per-camera, this method iterates over the voxel grid itself, assigning each thread block a tile of voxels and accumulating contributions from all relevant primitives. It differs from [3D Grid Rasterization](903-3d-grid-rasterization.md) by using a tile-based shared memory optimization for Gaussian splatting, and from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization logic rather than boundary-expansion to guarantee coverage.

### [Conservative Voxelization](3247-conservative-voxelization.md)
Conservative voxelization is a hardware-accelerated algorithm for polygonal models that guarantees conservative correctness: every voxel intersecting the input model is correctly recognized. It differs from standard rasterization-based voxelization [Rasterization-based Voxelization] by computing the exact depth range of the intersection between the triangle and the voxel column, rather than using a single depth value which leads to missed voxels.

### [Conservative Rasterization via Triangle Expansion](3531-conservative-rasterization-via-triangle-expansion.md)
This method repairs holes in voxelized meshes caused by standard fixed-function rasterization, which only emits fragments for pixels whose centers lie inside the projected triangle. It expands the triangle in clip space within a geometry shader to ensure all potentially covered pixels are rasterized, then culls the overestimated coverage in the fragment shader. It is distinguished from exact bounding polygon methods by using a simple triangle expansion and fragment-shader culling, which is faster in practice despite higher fragment shader workload.

### [Single-Pass Voxelization](4730-single-pass-voxelization.md)
Single-Pass Voxelization is a GPU-based method that converts triangle meshes into a sparse voxel representation in a single rendering pass by leveraging the geometry shader for axis selection and conservative rasterization for coverage. It distinguishes itself from sibling methods by eliminating the need for multiple draw calls per object (via geometry shaders) and avoiding plain grid allocations (via sparse structures), making it suitable for dynamic scenes where objects are added at runtime.

### [Multi-view projection](5937-multi-view-projection.md)
Multi-view projection methods generate a 3D voxelized representation of a scene by rasterizing geometry or registering depth data from multiple camera viewpoints [G]. This family solves the problem of occlusion gaps and perspective distortion inherent in single-view rasterization by aggregating fragments or depth estimates from orthogonal or calibrated views [G]. It differs from single-view techniques by ensuring complete volumetric coverage through redundancy across axes, and from pure stereo methods by explicitly constructing a discrete voxel grid rather than just a surface mesh or cost volume [G].

### [Position Map and Image-Space Transfer](6237-position-map-and-image-space-transfer.md)
This family converts 2D rasterized surface data into 3D voxel grids by transferring world-space positions from a 2D texture (the "position map") into a 3D volume texture [G]. It solves the problem of efficiently populating a 3D grid from 2D rasterization outputs, avoiding the computational cost of geometric intersection tests in 3D space [G]. It differs from sibling methods by decoupling the rasterization of geometry (or instances) from the voxelization of the resulting surface points, using image-space coordinates as the bridge [G].

### Rasterization-based Volume Modeling
Rasterization is the process of building volume data voxel-by-voxel [S6, unofficial]. It involves instancing the primitive representation, bounding it to find the region of voxels it overlaps, and sampling its density function at each voxel in the overlapping region [S6, unofficial]. The main rasterization loop iterates over voxels in the discrete bounding box, transforms voxel position to world space, samples the primitive, and adds the value to the buffer if positive [S6, unofficial]. Rasterization-based modeling pulls values into a voxel (similar to raytracing), whereas instantiation-based modeling pushes values into voxels (similar to micropolygon rendering) [S6, unofficial].

### Duarte and Gomes Mesh Voxelization
This method creates a 3D mesh from particles and then applies rasterization-based voxelization to the mesh [S7]. It computes a distance field and some noise parameters from the voxelization, illuminates these values by raymarching through the volume density, and accounts for multiple scattering of light in the clouds during raymarching [S7].

## Operating characteristics
*   **Time Complexity:** Linear in the number of voxels written to the Cubic Frame Buffer (CFB) for scan-conversion algorithms [S5, unofficial]. For hash-based methods, complexity depends on the number of triangles and the average number of voxels per triangle [S3, unofficial][S4, unofficial].
*   **Memory Complexity:** Sparse voxelization (using hash tables) is more memory-efficient for sparse meshes than dense 3D boolean arrays [S3, unofficial]. The output mesh size scales with voxel density; for a torus with radius 20, a voxel size of 0.75 results in ~61k vertices, while 0.5 results in ~145k vertices [S2, unofficial].
*   **Strengths:** Efficient use of GPU hardware rasterization; simple implementation; good for surface voxelization (shell voxelization) [S2, unofficial][S4, unofficial].
*   **Limitations:** Standard rasterization may miss voxels (holes) due to precision or depth handling; output mesh can be very large; artifacts like "hanging" voxels may occur at polygon edges [S2, unofficial][S5, unofficial].
*   **When to Use:** When a surface representation (cube mesh) is needed from a triangle mesh; when GPU acceleration is available; for sparse meshes where hash tables are efficient [S2, unofficial][S3, unofficial].
*   **When Not to Use:** When exact geometric containment is required (use [Conservative Voxelization](3247-conservative-voxelization.md)); when deep voxelization (interior) is needed without additional logic; when memory is extremely constrained and the mesh is dense [S2, unofficial][S5, unofficial].

## Background
Rasterization-based voxelization has roots in early 3D scan-conversion algorithms for Cubic Frame Buffers (CFB) [S5, unofficial]. Kaufman and Shimony (1986) discussed algorithms for scan-converting 3D geometric objects into discrete voxel representations, including 3D lines, polygons, and polyhedra [S5, unofficial]. The method is widely used in stereolithography (SLA) and STL file processing [S5, unofficial]. Modern implementations leverage GPU shaders and hash tables for efficiency, as seen in libraries like Point-Cloud-Utils [S1], the C++ voxelizer library [S4, unofficial], and madcad [S3, unofficial]. It is also applied in volume rendering pipelines, such as the Duarte and Gomes method for cloud rendering [S7].

## Sources
[S1] Voxelizing a Triangle Mesh - Point Cloud Utils, https://fwilliams.info/point-cloud-utils/sections/voxelizing_a_triangle_mesh/, fetched 2026-10-26
[S2] Mesh Voxelization - Geeks3D, https://www.geeks3d.com/20160531/mesh-voxelization/, fetched 2026-10-26 (unofficial)
[S3] In Python, how do I voxelize a 3D mesh - Stack Overflow, https://stackoverflow.com/questions/11851342/in-python-how-do-i-voxelize-a-3d-mesh, fetched 2026-10-26 (unofficial)
[S4] mesh voxelizer library, https://github.com/karimnaaji/voxelizer, fetched 2026-10-26 (unofficial)
[S5] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S6] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S7] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
