# 3D Grid Rasterization

Also called: 3D Voxel Grid Rasterization, Grid-Snapped Voxelization

## Overview
3D Grid Rasterization converts a triangle mesh into a binary or colored 3D occupancy grid by projecting the mesh onto orthogonal planes and rasterizing the resulting slices into a fixed-resolution 3D texture or buffer [S4, unofficial]. It solves the problem of efficiently determining which voxels in a regular grid are intersected by a mesh surface using standard GPU hardware rasterization pipelines [S4, unofficial]. It differs from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization coverage rather than exact geometric containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxelization.md) by using multiple render passes with adjusted near/far planes instead of a single kernel launch [S4, unofficial].

## How it works
**Inputs:** A triangle mesh (vertices, indices, optional colors/normals), target grid resolution (integer), and grid bounds (min/max coordinates) [S6][S5, unofficial].
**Outputs:** A 3D occupancy grid (binary or colored) representing voxel occupancy [S6][S5, unofficial].

**Data Structures:**
*   **Voxel Grid Storage:** A compact 1-bit-per-voxel format is often used for occupancy. For a grid of dimensions $(N_x, N_y, N_z)$, the storage is a `std::vector<uint32_t>` of size $\lceil (N_x \cdot N_y \cdot N_z) / 32 \rceil$ [S4, unofficial]. Memory order is linear in X, then Y, then Z [S4, unofficial].
*   **Projection Textures:** Intermediate 3D textures (e.g., `xProjTextureId`, `yProjTextureId`, `zProjTextureId`) store the rasterized slices. Dimensions are typically $(N_y, N_z, N_x/32)$, $(N_x, N_z, N_y/32)$, and $(N_x, N_y, N_z/32)$ respectively, where the last dimension is divided by 32 to pack bits [S4, unofficial].
*   **Voxel Coordinate:** A struct `VoxelCoord` with fields `int x, y, z` [S1, unofficial].

**Steps:**

1.  **Grid Initialization:**
    *   Compute the mesh bounding box $(min_x, min_y, min_z)$ and $(max_x, max_y, max_z)$ [S4, unofficial].
    *   Calculate voxel size: $v_{size} = \frac{\min(\Delta x, \Delta y, \Delta z)}{resolution}$ [S4, unofficial].
    *   Determine grid dimensions $(N_x, N_y, N_z)$ by dividing bounding box extents by $v_{size}$ and rounding up to the nearest multiple of 32 [S4, unofficial].
    *   Calculate the grid origin (min corner): $origin = center - 0.5 \cdot (N \cdot v_{size})$ [S4, unofficial].

2.  **Projection Passes:**
    The mesh is rasterized three times, once for each axis (X, Y, Z), projecting onto the plane perpendicular to that axis [S1, unofficial]. For each axis $A \in \{X, Y, Z\}$:
    *   **Slice Iteration:** Iterate through the grid along axis $A$ in chunks of 32 voxels (slabs) [S4, unofficial]. Let $S$ be the current slab index.
    *   **Camera Setup:** Configure an orthographic camera to view the mesh from infinity along axis $A$ [S5, unofficial]. The view frustum is set to cover the full extent of the other two axes and a depth range of $[z_{start}, z_{start} + 32 \cdot v_{size}]$ corresponding to the current slab [S4, unofficial].
        *   For X-projection: View frustum covers $Y \in [min_y, max_y]$, $Z \in [min_z, max_z]$, $X \in [z_{start}, z_{start} + 32 \cdot v_{size}]$ [S4, unofficial].
        *   Rotation matrices are applied to align the mesh correctly for the specific projection plane [S4, unofficial].
    *   **Rasterization:**
        *   Bind the corresponding slice of the projection texture (e.g., `xProjTextureId` slice $S/32$) to the framebuffer [S4, unofficial].
        *   Disable depth testing and face culling [S4, unofficial].
        *   Enable color logic operation `GL_OR` to accumulate bits [S4, unofficial].
        *   Render the mesh triangles. The vertex shader transforms vertices from local space to world space, then maps them to normalized device coordinates (NDC) based on the grid bounds [S3, unofficial]. The fragment shader calculates the integer voxel coordinates corresponding to the fragment's position and writes to the 3D image buffer using OpenGL image store operations [S3, unofficial]. Alternative implementations use hardware rasterization with color logic operations (`GL_OR`) or additive blending to accumulate occupancy bits [S4, unofficial][S5, unofficial].
        *   *Note:* Some implementations use a 2D texture per slab with additive blending to accumulate bit masks, assuming opaque mesh fragments [S5, unofficial].

3.  **Compilation (Optional):**
    *   If separate X, Y, and Z projections are stored, a final pass combines them [S4, unofficial]. A shader reads from the X and Y projection textures and writes to the Z projection texture (or final grid) using a triangle strip covering the 2D slice [S4, unofficial]. This ensures a voxel is marked only if it is intersected in all three projections (or as required by the specific variant) [S4, unofficial].

**Formulas:**
*   **Voxel Size:** $v_{size} = \frac{\min(\text{boundingBoxSize}_x, \text{boundingBoxSize}_y, \text{boundingBoxSize}_z)}{\text{resolution}}$ [S4, unofficial].
*   **NDC Mapping:** Fragments map world space $[GridMin, GridMax]$ to NDC $[-1, 1]$ via: $ndc = \frac{2(value - rangeMin)}{rangeMax - rangeMin} - 1$ [S3, unofficial].
*   **Voxel Coordinate:** $idx = \lfloor coord / v_{size} \rfloor$ [S1, unofficial].

**Parameters:**
*   `resolution`: Target grid resolution along the smallest dimension. Typical values: 64, 128, 256, 512 [S4, unofficial].
*   `surface_only`: Boolean flag. If true, only surface voxels are generated; if false, interior is filled (requires additional solidification step) [S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision Glitches:** On some hardware (e.g., Intel HD 4400 on Linux), rasterization may suffer from glitches or lower max resolution compared to Windows [S4, unofficial].
*   **Triangles Outside Grid:** Triangles outside the $[GridMin, GridMax]$ region are not voxelized as they map outside the valid NDC range [S3, unofficial].
*   **Degenerate Triangles:** Triangles with collinear or duplicate vertices should be filtered out [S12, unofficial].
*   **Bit Packing:** Using additive blending (`GL_ONE, GL_ONE`) assumes an opaque mesh and that overlapping fragments write to distinct bit positions; if exact single-bit setting is required or the mesh has transparency, this accumulation method may produce incorrect occupancy masks [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rasterize_mesh_to_grid(mesh_vertices, mesh_faces, resolution):
    # 1. Grid Initialization
    bbox_min = [min(v[i] for v in mesh_vertices) for i in range(3)]
    bbox_max = [max(v[i] for v in mesh_vertices) for i in range(3)]
    bbox_size = [bbox_max[i] - bbox_min[i] for i in range(3)]
    voxel_size = min(bbox_size) / resolution
    grid_dims = [int((bbox_size[i] / voxel_size) + 0.999999) for i in range(3)]
    grid_dims = [((d + 31) // 32) * 32 for d in grid_dims]
    origin = [(bbox_min[i] + bbox_max[i]) / 2.0 - 0.5 * grid_dims[i] * voxel_size for i in range(3)]

    # Storage: 1-bit per voxel, packed into uint32. Size = ceil(Nx*Ny*Nz / 32)
    total_voxels = grid_dims[0] * grid_dims[1] * grid_dims[2]
    grid = [0] * ((total_voxels + 31) // 32)

    axes = ['x', 'y', 'z']
    for ax in axes:
        ax_idx = axes.index(ax)
        for slab_start in range(0, grid_dims[ax_idx], 32):
            slab_end = min(slab_start + 32, grid_dims[ax_idx])
            near_plane = origin[ax_idx] + slab_start * voxel_size
            far_plane = origin[ax_idx] + slab_end * voxel_size
            rasterize_slab(mesh_vertices, mesh_faces, ax_idx, near_plane, far_plane, voxel_size, origin, grid, grid_dims, slab_start)
    return grid

def rasterize_slab(vertices, faces, axis, near, far, voxel_size, origin, grid, grid_dims, slab_start):
    for i in range(0, len(faces), 3):
        p0 = vertices[faces[i]]
        p1 = vertices[faces[i+1]]
        p2 = vertices[faces[i+2]]
        tri_min = [min(p0[j], p1[j], p2[j]) for j in range(3)]
        tri_max = [max(p0[j], p1[j], p2[j]) for j in range(3)]
        if tri_max[axis] < near or tri_min[axis] > far:
            continue
        vox_min = [max(0, int((tri_min[j] - origin[j]) / voxel_size)) for j in range(3)]
        vox_max = [min(grid_dims[j] - 1, int((tri_max[j] - origin[j]) / voxel_size)) for j in range(3)]
        for x in range(vox_min[0], vox_max[0] + 1):
            for y in range(vox_min[1], vox_max[1] + 1):
                for z in range(vox_min[2], vox_max[2] + 1):
                    if is_voxel_covered(x, y, z, p0, p1, p2, axis, voxel_size, origin):
                        set_voxel_bit(grid, grid_dims, x, y, z)

def is_voxel_covered(x, y, z, p0, p1, p2, axis, voxel_size, origin):
    proj_p0 = [p0[j] for j in range(3) if j != axis]
    proj_p1 = [p1[j] for j in range(3) if j != axis]
    proj_p2 = [p2[j] for j in range(3) if j != axis]
    center = [(x + 0.5) * voxel_size + origin[0], (y + 0.5) * voxel_size + origin[1]]
    denom = (proj_p1[0] - proj_p0[0]) * (proj_p2[1] - proj_p0[1]) - (proj_p1[1] - proj_p0[1]) * (proj_p2[0] - proj_p0[0])
    if denom == 0: return False
    w1 = ((center[0] - proj_p0[0]) * (proj_p2[1] - proj_p0[1]) - (center[1] - proj_p0[1]) * (proj_p2[0] - proj_p0[0])) / denom
    w2 = ((center[1] - proj_p0[1]) * (proj_p2[0] - proj_p0[0]) - (center[0] - proj_p0[0]) * (proj_p2[1] - proj_p0[1])) / denom
    w3 = 1.0 - w1 - w2
    return 0.0 <= w1 <= 1.0 and 0.0 <= w2 <= 1.0 and 0.0 <= w3 <= 1.0

def set_voxel_bit(grid, grid_dims, x, y, z):
    idx = x + grid_dims[0] * (y + grid_dims[1] * z)
    grid[idx // 32] |= (1 << (idx % 32))
```

## Subtopics

### [A-Buffer Solid Voxelization](1189-a-buffer-solid-voxelization.md)
A-Buffer Solid Voxelization is a GPU-based technique that voxelize a watertight mesh by rasterizing it into a fixed-width, height, and depth 3D grid and resolving multiple depth intersections per pixel using an A-buffer linked list structure. It differs from standard depth-buffer rasterization by retaining all fragment depth information rather than discarding occluded fragments, allowing it to output a linked list of starting and ending voxels for each row and column in the grid.

### [Adaptive Sparse Voxelization with Bounding Box Thickness Cases](1686-adaptive-sparse-voxelization-with-bounding-box-thickness-cas.md)
This method rasterizes triangle meshes into a Morton-ordered sparse voxel grid by classifying each triangle into one of nine cases based on the thickness of its axis-aligned bounding box (AABB) in grid coordinates. It solves the problem of efficiently determining intersected voxels while minimizing redundant depth tests, setting itself apart from general 3D grid rasterization by explicitly handling "thin" (1-voxel thick) triangles via 2D projection and "thick" triangles via 3D plane and projection tests.

### [Geometry Shader Voxelization](2566-geometry-shader-voxelization.md)
Geometry Shader Voxelization rasterizes polygonal meshes directly into a 3D voxel grid by leveraging the GPU's geometry shader stage to project triangles onto axis-aligned planes and iterate through their bounding boxes. It differs from [A-Buffer Solid Voxelization](1189-a-buffer-solid-voxelization.md) and [Image-space Voxelization](14395-image-space-voxelization.md) by writing directly to 3D textures (UAVs) from the geometry shader rather than using fragment shaders with depth buffering or atomic operations on 2D projections. Unlike [GPU Mesh Voxelization via AABB-Triangle Intersection](2541-gpu-mesh-voxelization-via-aabb-triangle-intersection.md), it relies on hardware rasterization logic for coverage determination rather than explicit geometric intersection tests.

### [GPU Mesh Voxelizer (Grid Generation)](11413-gpu-mesh-voxelizer-grid-generation.md)
This method generates a dense 3D voxel grid by computing the center coordinates of each voxel cell directly on the GPU using a compute shader. It converts a mesh's spatial extent into a fixed-width, height, and depth 3D grid structure, returning a flat array of voxel centers. Unlike rasterization-based approaches that project geometry onto slices, this method calculates grid dimensions from the mesh's bounding box and fills the grid with uniform cells. It builds on [3D Grid Rasterization](903-3d-grid-rasterization.md) by providing the specific grid generation mechanism [G].

### [Derived Grid Rasterization](11477-derived-grid-rasterization.md)
Derived Grid Rasterization converts an unstructured 3D volume mesh (e.g., tetrahedra, hexahedra) into a dense, regular 3D voxel grid spanning the mesh's Axis-Aligned Bounding Box (AABB). It maps each voxel to its owning unstructured cell and local tetrahedron index, enabling direct structured lookup for volume ray-marching and axis-aligned slice planes.

### [Unstructured Mesh Pixelization via Convex Element Containment](11479-unstructured-mesh-pixelization-via-convex-element-containmen.md)
This method transforms variable-resolution unstructured mesh values into a fixed-resolution 2D image buffer by depositing values through nearest-neighbor interpolation with anti-aliasing, decoupling the pixelization step from the underlying data model. It converts a flattened array of adaptive data points (positions and widths) into a displayable image, accounting for coordinate system misalignment via area ratios. Unlike sibling methods that may rely on uniform grid structures or complex raycasting, this approach uses a geometric containment test based on dot product signs relative to element centroids, allowing it to handle arbitrary convex mesh types (hex, tet, wedge, etc.) without requiring consistent vertex ordering or uniform field sizes.

### [Fast Solid Voxelization via Planar Raycasting](13748-fast-solid-voxelization-via-planar-raycasting.md)
Fast Solid Voxelization via Planar Raycasting is a rasterization-based method that generates a solid voxel mesh from an arbitrary polyhedron by casting rays along the three world coordinate planes (XY, YZ, XZ). It solves the problem of converting polygonal meshes into dense 3D grids by determining voxel occupancy through intersection parity, prioritizing raw computational speed over memory efficiency. It differs from the '--safe' rasterizer by being optimized for pure speed but being less memory efficient and less accurate for complex internal structures.

### [Image-space Voxelization](14395-image-space-voxelization.md)
Image-space voxelization projects the vertices of a triangular mesh into a 2D image stored in a Frame Buffer Object (FBO) to determine voxel locations and colors. It solves the problem of converting boundary models into volumetric representations by leveraging GPU rasterization hardware, specifically using a single render pass and a single buffer to preserve original vertex colors, unlike methods requiring multiple passes or z-buffer stacks.

### Projection Voxelization Shader
A vertex shader that generates a full-screen quad to process each voxel slice, outputting non-normalized voxel coordinates for the fragment shader [S4, unofficial].
*   **Step:** Define quad corners: `const vec2 corners[4] = vec2[](vec2(0,0), vec2(1,0), vec2(0,1), vec2(1,1));` [S4, unofficial].
*   **Step:** Calculate voxel coordinate: `texelCoord = vec3(corner * gridSize.xy, slice);` where `corner` is selected by `gl_VertexID` [S4, unofficial].
*   **Step:** Set clip space position: `gl_Position = vec4(corner*2-1, 0, 1);` [S4, unofficial].
*   **Layout:** Input: `uniform uint slice` defining the current Z-slice index being processed. Input: `uniform vec3 gridSize` defining the voxel grid dimensions [S4, unofficial].

### 3D Rasterization Algorithm
*   **Step:** Compute the minimal bounding box and the centroid of the polygon/solid [S13, unofficial].
*   **Step:** Construct a tetrahedron (in 3D) or triangle (in 2D) between the origin vertex (centroid) and one edge (or face) of the polygon/solid [S13, unofficial].
*   **Step:** Rasterize the simplex in the P-Buffer (Presence Buffer), flipping all positions (bits) covered by it [S13, unofficial].
*   **Step:** Repeat steps 2-3 for all edges/faces until no edges are left [S13, unofficial].
*   **Step:** Transfer all positions from the P-Buffer within the minimal bounding box that have a presence value of 1 to the framebuffer, applying the corresponding color [S13, unofficial].
*   **Layout:** P-Buffer: A 3D buffer where each position stores a single bit representing the presence value of a voxel (1 if inside, 0 if outside) [S13, unofficial].

## Operating characteristics
**Time Complexity:** $O(N \cdot V)$ where $N$ is the number of triangles in the mesh and $V$ is the number of slices (proportional to grid resolution). Each slice renders the entire mesh [S4, unofficial].

**Measured Performance:**
*   On an Intel HD 4400 with a Suzanne model (31,000 vertices): 64³ grid takes 2 ms; 128³ takes 9 ms; 256³ takes 10 ms; 512³ takes 120 ms [S4, unofficial].
*   A 1,000,000 vertex model at 128³ takes 45 ms [S4, unofficial].
*   On a PegInsertionSide-v1 mesh (281K verts, 561K faces) at 1024³ resolution, CPU takes 1.35s, GPU (A100) takes 0.56s. GPU is 3x faster with 99.99% IoU [S1, unofficial].

**Strengths:**
*   Leverages highly optimized GPU hardware rasterization pipelines [S4, unofficial].
*   Simple to implement using standard OpenGL/DirectX features [S4, unofficial].
*   Fast for high-resolution grids on capable GPUs [S4, unofficial].

**Limitations:**
*   Precision glitches on some integrated GPUs [S4, unofficial].
*   Requires multiple passes (one per axis/slab) which can be slower than single-pass compute approaches for very large meshes [S4, unofficial].
*   Memory usage scales with grid volume, especially if storing full 3D textures for intermediate projections [S4, unofficial].

## Background
Originating from GPU-based voxelization techniques for global illumination (VXGI) and real-time rendering, this method adapts standard hardware rasterization to populate 3D textures [S3, unofficial][S4, unofficial]. It is a core component of pipelines like o-voxel, where it serves as the initial step to determine occupied voxels before surface reconstruction [S1, unofficial].

## Sources
[S1] yuyujunjun/mesh-voxelize, https://github.com/yuyujunjun/mesh-voxelize, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] BoyBaykiller/IDKEngine, https://github.com/BoyBaykiller/IDKEngine, fetched 2026-10-26 (unofficial)
[S4] piellardj/voxelizer-gpu, https://github.com/piellardj/voxelizer-gpu, fetched 2026-10-26 (unofficial)
[S5] 3D-Mesh-Voxelizer - GitHub, https://github.com/Talkative-Banana/3D-Mesh-Voxelizer, fetched 2026-10-26 (unofficial)
[S6] Voxelization — Open3D 0.12.0 documentation, https://www.open3d.org/docs/0.12.0/tutorial/geometry/voxelization.html, fetched 2026-10-26
[S7] latencyhiding/voxel_cone_tracing, https://github.com/latencyhiding/voxel_cone_tracing, fetched 2026-10-26 (unofficial)
[S8] mesh voxelizer library, https://github.com/karimnaaji/voxelizer, fetched 2026-10-26 (unofficial)
[S9] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S10] Real-Time GPU-Based Voxelizer - GitHub Pages, https://freder.github.io/UnityGraphicsProgrammingBook1/html-translated/vol2/Chapter%201%20_%20Real-Time%20GPU-Based%20Voxelizer.html, fetched 2026-10-27
[S11] voxelizer-rs, https://github.com/lhemerly/voxelizer-rs, fetched 2026-10-28 (unofficial)
[S12] GitHub - Septaris/mesh_vox: Convert 3D models to voxels, https://github.com/Septaris/mesh_vox, fetched 2026-10-30 (unofficial)
[S13] Voxelization of solids using simplicial coverings, http://wscg.zcu.cz/wscg2004/Papers_2004_Short/J53.pdf, fetched 2026-10-26 (unofficial)
