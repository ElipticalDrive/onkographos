# Geometry Shader Voxelization

Also called: GS Voxelization, OpenGL Geometry Shader Voxelization

## Overview
Geometry Shader Voxelization rasterizes polygonal meshes directly into a 3D voxel grid by leveraging the GPU's geometry shader stage to project triangles onto axis-aligned planes and iterate through their bounding boxes [S4, unofficial]. It differs from [A-Buffer Solid Voxelization](1189-a-buffer-solid-voxelization.md) and [Image-space Voxelization](14395-image-space-voxelization.md) by writing directly to 3D textures (UAVs) from the geometry shader rather than using fragment shaders with depth buffering or atomic operations on 2D projections [S2, unofficial][S4, unofficial]. Unlike [GPU Mesh Voxelization via AABB-Triangle Intersection](2541-gpu-mesh-voxelization-via-aabb-triangle-intersection.md), it relies on hardware rasterization logic for coverage determination rather than explicit geometric intersection tests [S2, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh (vertices and indices) and a voxel grid resolution `dim` (typically cubic, e.g., $64 \times 64 \times 64$) [S4, unofficial].
*   **Output:** A 3D occupancy grid (e.g., `GL_R8UI`) and optionally a 3D color grid (e.g., `GL_RGBA8`) [S4, unofficial].

**Data Structures:**
*   **Mesh Data:** Vertices $V$ (3xN floats) and Faces $F$ (3xM uint32s) [S4, unofficial].
*   **Voxel Grid:** Two 3D images bound via OpenGL Image Pipeline:
    *   `voxelOccupancy`: `layout(r8ui, binding = 0) uniform uimage3D` storing occupancy flags (uint8) [S4, unofficial].
    *   `voxelColor`: `layout(rgba8, binding = 1) uniform image3D` storing color data (rgba8) [S4, unofficial].
*   **Uniforms:** `voxelResolution` (ivec3) specifying grid dimensions [S4, unofficial].

**Steps:**

1.  **Preprocessing:**
    *   Load mesh vertices $V$ and faces $F$ [S4, unofficial].
    *   Compute the AABB of the mesh: $xmin, xmax, ymin, ymax, zmin, zmax$ [S4, unofficial].
    *   Calculate dimensions $dx, dy, dz$ and $dmax = \max(dx, dy, dz)$ [S4, unofficial].
    *   Normalize vertex coordinates to $[0, 1]$ range: $V_{norm} = (V - min) / dmax$ [S4, unofficial].
    *   Set `voxelResolution` to the desired grid dimension (e.g., 64) for all axes [S4, unofficial].

2.  **Pipeline Setup:**
    *   Bind the voxelization pipeline with Vertex Shader, Geometry Shader, and Fragment Shader (or just GS if no FS output is needed) [S4, unofficial].
    *   Bind the 3D textures as images at bindings 0 and 1 [S4, unofficial].
    *   Set primitive topology to `TRIANGLELIST` [S3, unofficial].

3.  **Rasterization (Geometry Shader Execution):**
    For each input triangle $(v_0, v_1, v_2)$:
    *   **Swizzling:** Calculate the triangle normal $n = \text{cross}(v_1 - v_0, v_2 - v_1)$. Determine the dominant axis of the normal (max component of $|n|$). Permute vertex coordinates and normal to align the dominant plane with the XY plane. Store the permutation matrix `unswizzle` to reverse the transformation later [S4, unofficial].
    *   **Edge Normals:** For each edge ($e_0=v_1-v_0, e_1=v_2-v_1, e_2=v_0-v_2$), compute inward-facing 2D edge normals for the XY, YZ, and ZX planes. The direction depends on the sign of the normal component perpendicular to the plane. For the XY plane:
        $$n_{e0,xy} = (n_z \ge 0) ? \text{vec2}(-e_{0,y}, e_{0,x}) : \text{vec2}(e_{0,y}, -e_{0,x})$$
        Similar logic applies to YZ and ZX planes [S4, unofficial].
    *   **Bounding Box:** Compute the AABB of the triangle vertices in voxel space. Convert to voxel indices:
        $$minVoxIndex = \text{clamp}(\lfloor AABB_{min} \rfloor, 0, voxelResolution)$$
        $$maxVoxIndex = \text{clamp}(\lceil AABB_{max} \rceil, 0, voxelResolution)$$
        [S4, unofficial].
    *   **Edge Distances (Initial):** Calculate initial edge distances for the projected plane.
        *   **Thin Voxelization:**
            $$d_e = \text{dot}(n_e, 0.5 - v_{proj}) + 0.5 \times \max(|n_{e,x}|, |n_{e,y}|)$$
        *   **Fat Voxelization:**
            $$d_e = -\text{dot}(n_e, v_{proj}) + \max(0, n_{e,x}) + \max(0, n_{e,y})$$
        These are computed for all 3 edges and 3 planes (XY, YZ, ZX) [S4, unofficial].
    *   **Triangle Plane Distance:**
        *   **Thin:** $d_{Tri} = \text{dot}(n_{proj}, v_0) - \text{dot}(n_{proj,xy}, 0.5)$
        *   **Fat:** $d_{Tri, min} = \text{dot}(n_{proj}, v_0) - \max(n_{proj,x}, 0) - \max(n_{proj,y}, 0)$ and $d_{Tri, max} = \text{dot}(n_{proj}, v_0) - \min(n_{proj,x}, 0) - \min(n_{proj,y}, 0)$
        [S4, unofficial].
    *   **X-Y Loop:** Iterate $p.x$ from $minVoxIndex.x$ to $maxVoxIndex.x$ and $p.y$ from $minVoxIndex.y$ to $maxVoxIndex.y$.
        *   Update edge distances: $dd_e = d_e + \text{dot}(n_e, p_{proj})$.
        *   Check XY overlap: $xy\_overlap = (dd_{e0,xy} \ge 0) \land (dd_{e1,xy} \ge 0) \land (dd_{e2,xy} \ge 0)$ [S4, unofficial].
    *   **Z-Range Calculation (if XY overlap):**
        *   **Thin:** $z_{min} = (-\text{dot}(n_{proj,xy}, p_{xy}) + d_{Tri}) / n_{proj,z}$. Apply floor/ceil boundary handling: $zMin = \text{int}(zMinFloor) - \text{int}(zMinFloor == zMinInt)$ and $zMax = \text{int}(zMaxCeil) + \text{int}(zMaxCeil == zMaxInt)$ [S4, unofficial].
        *   **Fat:** $z_{min} = (-\text{dot}(n_{proj,xy}, p_{xy}) + d_{Tri, fat, min}) / n_{proj,z}$ and $z_{max} = (-\text{dot}(n_{proj,xy}, p_{xy}) + d_{Tri, fat, max}) / n_{proj,z}$. Apply similar boundary handling [S4, unofficial].
    *   **Z-Loop:** Iterate $p.z$ from $zMin$ to $zMax$ (clamped to grid bounds).
        *   Update edge distances for YZ and ZX planes: $dd_e = d_e + \text{dot}(n_e, p_{proj})$.
        *   Check overlaps: $yz\_overlap = (dd_{e0,yz} \ge 0) \land \dots$ and $zx\_overlap = (dd_{e0,zx} \ge 0) \land \dots$ [S4, unofficial].
    *   **Write Voxel:** If $yz\_overlap$ and $zx\_overlap$ are true, the voxel is occupied.
        *   Write occupancy: `imageStore(voxelOccupancy, ivec3(unswizzle*p), uvec4(1))` [S4, unofficial].
        *   Write color: `imageStore(voxelColor, ivec3(unswizzle*p), vec4(unswizzle*p/voxelResolution, 1))` [S4, unofficial].

4.  **Synchronization:**
    *   Call `glMemoryBarrier(GL_ALL_BARRIER_BITS)` to ensure the 3D texture write is complete before reading [S4, unofficial].

**Parameters:**
*   `dim`: Voxel resolution (e.g., 64) [S4, unofficial].
*   `THICKNESS`: Compile-time constant (`THIN 0` or `FAT 1`) selecting voxel thickness [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Clamping:** Voxel indices must be clamped to $[0, voxelResolution]$ to prevent out-of-bounds memory access [S4, unofficial].
*   **Overwrite Order:** Multiple fragments mapping to the same voxel will overwrite previous values. The final value depends on rasterization depth and draw order [S2, unofficial].
*   **Degenerate Triangles:** Triangles with zero area or collinear vertices may produce undefined edge normals or distances. [G] Ensure input meshes do not contain degenerate triangles or handle them by skipping.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def geometry_shader_voxelization(mesh, voxel_resolution, thickness_mode):
    """
    Voxelize a mesh using Geometry Shader logic.
    :param mesh: Object with V (3xN floats) and F (3xM uint32s)
    :param voxel_resolution: int, dimension of the cubic grid
    :param thickness_mode: 'THIN' or 'FAT'
    """
    V = mesh.V
    F = mesh.F
    
    # 1. Preprocessing
    xmin, xmax = min(V[0]), max(V[0])
    ymin, ymax = min(V[1]), max(V[1])
    zmin, zmax = min(V[2]), max(V[2])
    dx, dy, dz = xmax - xmin, ymax - ymin, zmax - zmin
    dmax = max(dx, dy, dz)
    V_norm = (V - [xmin, ymin, zmin]) / dmax
    
    # Initialize output buffers
    voxel_occupancy = [0] * (voxel_resolution ** 3)
    voxel_color = [0.0] * (voxel_resolution ** 3 * 4)
    
    # 2. Rasterization (per triangle)
    for face in F:
        v0, v1, v2 = V_norm[face[0]], V_norm[face[1]], V_norm[face[2]]
        
        # Swizzling
        n = cross(v1 - v0, v2 - v1)
        dominant_axis = argmax(abs(n))
        v0, v1, v2, n = swizzle(v0, v1, v2, n, dominant_axis)
        unswizzle = get_unswizzle_matrix(dominant_axis)
        
        # Edge Normals
        e0, e1, e2 = v1 - v0, v2 - v1, v0 - v2
        n_e0_xy, n_e1_xy, n_e2_xy = compute_2d_edge_normals(e0, e1, e2, n, 'XY')
        n_e0_yz, n_e1_yz, n_e2_yz = compute_2d_edge_normals(e0, e1, e2, n, 'YZ')
        n_e0_zx, n_e1_zx, n_e2_zx = compute_2d_edge_normals(e0, e1, e2, n, 'ZX')
        
        # Bounding Box
        minVoxIndex = clamp(floor(min(v0, v1, v2)), 0, voxel_resolution - 1)
        maxVoxIndex = clamp(ceil(max(v0, v1, v2)), 0, voxel_resolution - 1)
        
        # Initial Edge Distances
        if thickness_mode == 'THIN':
            d_e0_xy = dot(n_e0_xy, 0.5 - v0[:2]) + 0.5 * max(abs(n_e0_xy[0]), abs(n_e0_xy[1]))
            d_e1_xy = dot(n_e1_xy, 0.5 - v1[:2]) + 0.5 * max(abs(n_e1_xy[0]), abs(n_e1_xy[1]))
            d_e2_xy = dot(n_e2_xy, 0.5 - v2[:2]) + 0.5 * max(abs(n_e2_xy[0]), abs(n_e2_xy[1]))
            d_e0_yz = dot(n_e0_yz, 0.5 - v0[1:]) + 0.5 * max(abs(n_e0_yz[0]), abs(n_e0_yz[1]))
            d_e1_yz = dot(n_e1_yz, 0.5 - v1[1:]) + 0.5 * max(abs(n_e1_yz[0]), abs(n_e1_yz[1]))
            d_e2_yz = dot(n_e2_yz, 0.5 - v2[1:]) + 0.5 * max(abs(n_e2_yz[0]), abs(n_e2_yz[1]))
            d_e0_zx = dot(n_e0_zx, 0.5 - v0[::2]) + 0.5 * max(abs(n_e0_zx[0]), abs(n_e0_zx[1]))
            d_e1_zx = dot(n_e1_zx, 0.5 - v1[::2]) + 0.5 * max(abs(n_e1_zx[0]), abs(n_e1_zx[1]))
            d_e2_zx = dot(n_e2_zx, 0.5 - v2[::2]) + 0.5 * max(abs(n_e2_zx[0]), abs(n_e2_zx[1]))
        else: # FAT
            d_e0_xy = -dot(n_e0_xy, v0[:2]) + max(0, n_e0_xy[0]) + max(0, n_e0_xy[1])
            d_e1_xy = -dot(n_e1_xy, v1[:2]) + max(0, n_e1_xy[0]) + max(0, n_e1_xy[1])
            d_e2_xy = -dot(n_e2_xy, v2[:2]) + max(0, n_e2_xy[0]) + max(0, n_e2_xy[1])
            d_e0_yz = -dot(n_e0_yz, v0[1:]) + max(0, n_e0_yz[0]) + max(0, n_e0_yz[1])
            d_e1_yz = -dot(n_e1_yz, v1[1:]) + max(0, n_e1_yz[0]) + max(0, n_e1_yz[1])
            d_e2_yz = -dot(n_e2_yz, v2[1:]) + max(0, n_e2_yz[0]) + max(0, n_e2_yz[1])
            d_e0_zx = -dot(n_e0_zx, v0[::2]) + max(0, n_e0_zx[0]) + max(0, n_e0_zx[1])
            d_e1_zx = -dot(n_e1_zx, v1[::2]) + max(0, n_e1_zx[0]) + max(0, n_e1_zx[1])
            d_e2_zx = -dot(n_e2_zx, v2[::2]) + max(0, n_e2_zx[0]) + max(0, n_e2_zx[1])
            
        # Triangle Plane Distance
        if thickness_mode == 'THIN':
            d_tri = dot(n, v0) - dot(n[:2], 0.5)
        else:
            d_tri_min = dot(n, v0) - max(n[0], 0) - max(n[1], 0)
            d_tri_max = dot(n, v0) - min(n[0], 0) - min(n[1], 0)
            
        # X-Y Loop
        for p_x in range(minVoxIndex[0], maxVoxIndex[0] + 1):
            for p_y in range(minVoxIndex[1], maxVoxIndex[1] + 1):
                p_proj = [p_x, p_y]
                
                # Update Edge Distances
                dd_e0_xy = d_e0_xy + dot(n_e0_xy, p_proj)
                dd_e1_xy = d_e1_xy + dot(n_e1_xy, p_proj)
                dd_e2_xy = d_e2_xy + dot(n_e2_xy, p_proj)
                
                if (dd_e0_xy >= 0) and (dd_e1_xy >= 0) and (dd_e2_xy >= 0):
                    # Z-Range Calculation
                    if thickness_mode == 'THIN':
                        z_min = (-dot(n[:2], p_proj) + d_tri) / n[2]
                        z_max = z_min # Simplified for example, actual logic involves floor/ceil
                    else:
                        z_min = (-dot(n[:2], p_proj) + d_tri_min) / n[2]
                        z_max = (-dot(n[:2], p_proj) + d_tri_max) / n[2]
                        
                    z_min_int = int(z_min)
                    z_max_int = int(z_max)
                    # Boundary handling
                    z_min_final = z_min_int - int(z_min_int == z_min)
                    z_max_final = z_max_int + int(z_max_int == z_max)
                    
                    # Z-Loop
                    for p_z in range(z_min_final, z_max_final + 1):
                        p_proj_yz = [p_y, p_z]
                        p_proj_zx = [p_z, p_x]
                        
                        # Update Edge Distances for YZ and ZX
                        dd_e0_yz = d_e0_yz + dot(n_e0_yz, p_proj_yz)
                        dd_e1_yz = d_e1_yz + dot(n_e1_yz, p_proj_yz)
                        dd_e2_yz = d_e2_yz + dot(n_e2_yz, p_proj_yz)
                        
                        dd_e0_zx = d_e0_zx + dot(n_e0_zx, p_proj_zx)
                        dd_e1_zx = d_e1_zx + dot(n_e1_zx, p_proj_zx)
                        dd_e2_zx = d_e2_zx + dot(n_e2_zx, p_proj_zx)
                        
                        if (dd_e0_yz >= 0) and (dd_e1_yz >= 0) and (dd_e2_yz >= 0) and \
                           (dd_e0_zx >= 0) and (dd_e1_zx >= 0) and (dd_e2_zx >= 0):
                            # Write Voxel
                            voxel_pos = unswizzle * [p_x, p_y, p_z]
                            image_store(voxel_occupancy, voxel_pos, 1)
                            image_store(voxel_color, voxel_pos, [p_x/voxel_resolution, p_y/voxel_resolution, p_z/voxel_resolution, 1.0])

    # 3. Synchronization
    barrier_all()

def swizzle(v0, v1, v2, n, axis):
    # Permute coordinates to align dominant axis with Z (XY plane projection)
    if axis == 0: # X dominant
        return [v0[1], v1[1], v2[1]], [v0[2], v1[2], v2[2]], [v0[0], v1[0], v2[0]], [n[1], n[2], n[0]]
    elif axis == 1: # Y dominant
        return [v0[0], v1[0], v2[0]], [v0[2], v1[2], v2[2]], [v0[1], v1[1], v2[1]], [n[0], n[2], n[1]]
    else: # Z dominant
        return v0, v1, v2, n

def get_unswizzle_matrix(axis):
    # Returns permutation matrix to reverse swizzle
    if axis == 0: return [[0,0,1],[1,0,0],[0,1,0]]
    elif axis == 1: return [[1,0,0],[0,0,1],[0,1,0]]
    else: return [[1,0,0],[0,1,0],[0,0,1]]

def compute_2d_edge_normals(e0, e1, e2, n, plane):
    # Compute inward-facing 2D edge normals based on plane and normal sign
    if plane == 'XY':
        sign = 1 if n[2] >= 0 else -1
        return [sign * vec2(-e0[1], e0[0]), sign * vec2(-e1[1], e1[0]), sign * vec2(-e2[1], e2[0])]
    elif plane == 'YZ':
        sign = 1 if n[0] >= 0 else -1
        return [sign * vec2(-e0[2], e0[1]), sign * vec2(-e1[2], e1[1]), sign * vec2(-e2[2], e2[1])]
    else: # ZX
        sign = 1 if n[1] >= 0 else -1
        return [sign * vec2(-e0[0], e0[2]), sign * vec2(-e1[0], e1[2]), sign * vec2(-e2[0], e2[2])]

def image_store(buffer, pos, value):
    idx = pos[0] + pos[1] * voxel_resolution + pos[2] * voxel_resolution * voxel_resolution
    buffer[idx] = value

def barrier_all():
    # GPU memory barrier to ensure writes are visible
    pass
```

## Subtopics

### [GPU Mesh Voxelization via AABB-Triangle Intersection](2541-gpu-mesh-voxelization-via-aabb-triangle-intersection.md)
This method voxelizes a polygonal mesh by dispatching one compute shader thread per voxel grid cell, which then tests its Axis-Aligned Bounding Box (AABB) against every triangle in the mesh using the Separating Axis Theorem (SAT). It differs from [Geometry Shader Voxelization](2566-geometry-shader-voxelization.md) by avoiding the overhead of generating geometry primitives and from [GPU Voxelization Using OpenGL Image Atomics](2544-gpu-voxelization-using-opengl-image-atomics.md) by relying on explicit geometric intersection tests rather than rasterization coverage. It is a brute-force approach that does not use spatial acceleration structures.

### [GPU Voxelization Using OpenGL Image Atomics](2544-gpu-voxelization-using-opengl-image-atomics.md)
GPU Voxelization Using OpenGL Image Atomics transforms continuous 3D polygonal meshes into a discrete, regular volumetric grid stored in GPU memory by projecting geometry along its dominant axis, rasterizing fragments without a traditional framebuffer, and utilizing fragment-stage image atomic operations to write directly into 3D textures. It solves the problems of projection loss (degenerate triangles perpendicular to the view plane) and race conditions (concurrent writes to the same voxel) inherent in standard rasterization pipelines. Unlike standard rasterization which projects onto a 2D viewport, this method decouples rasterization from the framebuffer, converting complex geometric meshes into solid or shell voxel structures in a single render pass. It differs from [Geometry Shader Voxelization](2566-geometry-shader-voxelization.md) by explicitly handling concurrency via hardware atomics and dominant-axis projection to ensure watertightness, and from [GPU Mesh Voxelization via AABB-Triangle Intersection](2541-gpu-mesh-voxelization-via-aabb-triangle-intersection.md) by relying on rasterization primitives rather than explicit geometric intersection tests [G].

### [GPU Mesh Voxelization via Axis-Aligned Projection](2561-gpu-mesh-voxelization-via-axis-aligned-projection.md)
GPU Mesh Voxelization via Axis-Aligned Projection converts a triangle mesh into a 3D voxel grid (typically a 3D texture or structured buffer) by projecting each triangle onto a 2D plane aligned with its dominant normal axis, rasterizing it, and writing the resulting fragments into the 3D volume. This method solves the "missing voxel" artifacts common in single-direction rasterization by ensuring that every triangle is viewed from the orientation that maximizes its projected surface area, thereby minimizing gaps caused by edge-on or thin polygons. It differs from [GPU Mesh Voxelization via AABB-Triangle Intersection](2541-gpu-mesh-voxelization-via-aabb-triangle-intersection.md) by relying on hardware rasterization rather than explicit geometric intersection tests, and from [GPU Voxelization Using OpenGL Image Atomics](2544-gpu-voxelization-using-opengl-image-atomics.md) by using a geometry shader to determine projection axes rather than a single fixed view or pure compute shaders.

### [Single-Pass GPU Voxelization](14396-single-pass-gpu-voxelization.md)
Single-Pass GPU Voxelization is a technique that maps 3D mesh vertices directly to a 3D grid (voxel space) in a single rasterization pass using a Frame Buffer Object (FBO), avoiding the multiple passes required by methods like Karabassi et al.. It sets itself apart from its sibling [Geometry Shader Voxelization](2566-geometry-shader-voxelization.md) by encoding voxel indices into vertex attributes and the FBO alpha channel during the vertex shader stage, rather than rasterizing triangles into a 3D texture via a geometry shader. It is distinct from [GPU Voxelization Using OpenGL Image Atomics](2544-gpu-voxelization-using-opengl-image-atomics.md) by relying on standard rasterization depth testing and FBO downloads rather than atomic operations on 3D textures.

### Imperfect Volume Creation
Imperfect Volume Creation is a fast one-pass algorithm to create a rough approximation of the scene by converting geometry into a dense point cloud and rasterizing points into a 3D volume texture to mark occupancy and store lighting data [S6, unofficial]. The geometry shader takes the triangle as input and emits $N$ random points [S6, unofficial]. For each emitted point, the appropriate slice of the 3D volume is calculated and the point is directly rendered to that slice, marking the corresponding voxel as occupied [S6, unofficial]. Direct illumination is calculated using the interpolated normal from the input triangle and stored in the volume using a spherical harmonics representation [S6, unofficial]. The parameter $N$ controls the number of random points generated per triangle, but performance drops quickly as $N$ increases due to geometry shader data amplification costs [S6, unofficial]. There is no guarantee that every occupied voxel will receive a random point, but as the density of generated points increases, the probability that an occupied voxel does not receive a point tends to zero [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(T \cdot B)$, where $T$ is the number of triangles and $B$ is the average number of voxels in the triangle's bounding box. The inner loops iterate over the bounding box, checking overlap with the triangle in 3D [S4, unofficial].
*   **Memory Complexity:** $O(R^3)$ for the 3D voxel grid, where $R$ is the resolution [S4, unofficial].
*   **Performance:** Efficient for dense meshes and moderate resolutions. The method relies on the GPU's rasterization pipeline to determine which voxels are covered, rather than explicitly iterating over a bounding box, making it simpler to implement but potentially less efficient for sparse triangles or large grids [S2, unofficial].
*   **Strengths:** Simple implementation using standard graphics pipeline; no need for explicit intersection tests or complex data structures [S2, unofficial][S4, unofficial].
*   **Limitations:** Overwrites voxel values if multiple fragments map to the same voxel; order depends on rasterization depth and draw order [S2, unofficial]. May produce artifacts for thin or edge-on triangles if not handled with "fat" voxelization [S4, unofficial].
*   **When to Use:** When a simple, GPU-accelerated voxelization method is needed and the mesh is not extremely sparse.
*   **When Not to Use:** When exact watertightness is critical without post-processing, or when the mesh is very sparse and the bounding box iteration is too costly [S2, unofficial].

## Background
Implementations such as the one by skanti use OpenGL Geometry Shaders to rasterize triangles directly into a 3D texture [S4, unofficial]. It builds on the concept of using the GPU's rasterization pipeline for volume generation, avoiding the need for CPU-side traversal or complex compute shader logic [S2, unofficial][S4, unofficial]. The method differs from compute shader-based voxelization by relying on the GPU's rasterization pipeline to determine which voxels are covered, rather than explicitly iterating over a bounding box [S2, unofficial].

## Sources
[S1] ivandrodri/gpu-voxelizer, https://github.com/ivandrodri/gpu-voxelizer, fetched 2026-10-26 (unofficial)
[S2] Oshanath/Voxel-Cone-Tracing, https://github.com/Oshanath/Voxel-Cone-Tracing, fetched 2026-10-26 (unofficial)
[S3] StarsX/VoxelizerX12, https://github.com/StarsX/VoxelizerX12, fetched 2026-10-27 (unofficial)
[S4] skanti/Mesh-Voxelization-OpenGL-Geometry-Shader, https://github.com/skanti/Mesh-Voxelization-OpenGL-Geometry-Shader, fetched 2026-10-27 (unofficial)
[S5] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S6] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2011/33186/, fetched 2026-10-29 (unofficial)
