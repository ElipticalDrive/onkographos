# Orthographic Multi-View Voxelization

Also called: 3-Direction Rasterization, 3-View Voxelization, Directional Sheet Buffer Voxelization, Orthogonal Voxelization Camera Setup, Orthographic 3D Texture Rasterization, Voxelization via Orthographic Projection, Worksheet Voxelization

## Overview
Orthographic Multi-View Voxelization converts 3D polygonal geometry into a discrete volumetric representation by rasterizing the scene from three orthogonal viewpoints aligned with the principal axes (X, Y, Z) [S1, S2, S3, unofficial]. It solves the problem of hardware-accelerated voxelization by avoiding the performance penalties of 3D texture rendering or CPU-side depth sorting [S3, unofficial]. It sets itself apart from [Single 2D Projection Voxelization](3482-single-2d-projection-voxelization.md) by using three views to capture full 3D occupancy without depth ambiguity, and from [3-Pass Voxelization](5300-3-pass-voxelization.md) by utilizing an intermediate "worksheet" synthesis stage to pack 3D data into 2D textures for efficient storage and subsequent volume rendering [S3, unofficial].

## How it works
The method operates in two primary variants: the **Direct Method** (writing directly to a 3D texture) and the **Indirect Method** (synthesizing a 2D worksheet from intermediate sheet buffers) [S2, S3, unofficial]. The Indirect Method is preferred for performance on consumer hardware [S3, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Scene geometry (triangles) [S1, S2, S3, unofficial].
    *   Scene Axis-Aligned Bounding Box (AABB) defined by `bb_min` and `bb_max` [S2, S3, unofficial].
    *   Target voxel grid resolution $R = (R_x, R_y, R_z)$, typically powers of two [S2, S3, unofficial].
    *   Camera offset distance `offset` (typically 0.2f) [S2, unofficial].
    *   Frustum expansion factor `projection_scale` (typically 1.02f) [S2, unofficial].
*   **Outputs:**
    *   **Direct Method:** A 3D texture (`texture3D`) of size $R_x \times R_y \times R_z$ containing RGBA8 voxel data [S2, unofficial].
    *   **Indirect Method:** A 2D "Worksheet" texture of resolution $2^W \times 2^H$ encoding the 3D volume [S3, unofficial].

### Data Structures

#### Direct Method: 3D Texture
*   **Layout:** A contiguous array of 4-byte unsigned integers representing RGBA8.
*   **Size:** $4 \times R_x \times R_y \times R_z$ bytes [S2, unofficial].
*   **Initialization:** All values set to 0 [S2, unofficial].
*   **Access:** Written directly via shader storage image buffers bound with `GL_READ_WRITE` access mode [S2, unofficial].

#### Indirect Method: Worksheet and Sheet Buffers
*   **Sheet Buffers:** Three 2D intermediate buffers, one for each axis direction (X, Y, Z), representing partial discrete voxel space [S3, unofficial].
*   **Worksheet:** A 2D texture of resolution $2^W \times 2^H$ [S3, unofficial].
*   **Encoding Formula:** The worksheet encodes the discrete voxel space ($2^L \times 2^M \times 2^N$) such that:
    $$ 2^L \times 2^M \times 2^N = 2^W \times 2^H \times C $$
    Where $C$ is the number of voxels encoded per texel. For binary voxelization with 4 components per texel, $C=32$ (using 8 bits per component) [S3, unofficial].
*   **Voxel Access Logic:** To access a voxel at discrete coordinates $(p_x, p_y, p_z)$:
    1.  Determine the patch index: $patch\_index = \lfloor p_z / C \rfloor$ [S3, unofficial].
    2.  Access the texel at $(p_x, p_y)$ within the worksheet [S3, unofficial].
    3.  Determine the bit offset within the texel components based on $p_z \pmod C$ and $C$ [S3, unofficial].
    4.  Use a lookup table to extract the specific bit [S3, unofficial].

### Numbered Steps (Indirect Method: Worksheet Synthesis)

1.  **Compute Bounding Box and Extents:**
    Calculate the scene's AABB min/max. Compute the max extent:
    $$ \text{max\_extent} = \max(m_{\text{Extent}}.x, \max(m_{\text{Extent}}.y, m_{\text{Extent}}.z)) $$
    [S1, S2, unofficial]

2.  **Configure Orthographic Cameras:**
    Position three orthographic cameras at the scene center, offset by `max_extent` + `offset` along each principal axis.
    *   **Down (Y-axis):** Position $C + (0, \text{max\_extent} + \text{offset}, 0)$, Look $(0, -1, 0)$, Up $(0, 0, 1)$ [S1, unofficial].
    *   **Left (X-axis):** Position $C + (\text{max\_extent} + \text{offset}, 0, 0)$, Look $(-1, 0, 0)$, Up $(0, 1, 0)$ [S1, unofficial].
    *   **Forward (Z-axis):** Position $C + (0, 0, -(\text{max\_extent} + \text{offset}))$, Look $(0, 0, 1)$, Up $(0, 1, 0)$ [S1, unofficial].
    *   **Frustum Bounds:** Set orthographic frustum half-width/height to $0.51 \times \text{range} \times \text{projection\_scale}$ (where `projection_scale` = 1.02f) [S2, unofficial]. Near plane at 0.1f, far plane at $1.2 \times \text{range} + \text{offset}$ [S2, unofficial].

3.  **Stage 1: Rasterization (Sheet Buffer Creation):**
    For each of the three camera views:
    *   Disable depth testing and face culling [S2, unofficial].
    *   Bind the corresponding 2D sheet buffer as a render target.
    *   Pass the view-projection matrix to the shader [S2, unofficial].
    *   **Triangle Selection:** For each triangle, determine the axis direction (X, Y, or Z) along which it has the maximum projection area [S3, unofficial].
    *   **Rasterization:** Rasterize the triangle onto the sheet buffer aligned with that axis.
    *   **Degeneracy Guard:** If a triangle is parallel to the rasterization direction, 2D linear interpolation results in a degenerate line segment. The algorithm must rasterize along the direction most parallel to the triangle's normal/orientation to avoid this [S3, unofficial].

4.  **Stage 2: Texelization (Coordinate Transformation):**
    *   Transform the 3D voxel positions (derived from the rasterized fragments) into 3D volume coordinates [S3, unofficial].
    *   Map these coordinates to the corresponding location in the intermediate sheet buffers [S3, unofficial].
    *   Perform a blending operation (e.g., OR for binary, addition for density) to add voxels to the sheet buffers [S3, unofficial].

5.  **Stage 3: Synthesis (Worksheet Transcoding):**
    *   Transcode the three directional sheet buffers into the final 2D Worksheet texture [S3, unofficial].
    *   For each element in the sheet buffers:
        1.  Transform to discrete voxel space $(p_x, p_y, p_z)$ [S3, unofficial].
        2.  Calculate the worksheet texel coordinates $(p_x, p_y)$ and the patch index $\lfloor p_z / C \rfloor$ [S3, unofficial].
        3.  Encode the voxel data into the appropriate bit/component of the worksheet texel using the lookup logic defined in Data Structures [S3, unofficial].

### Pseudocode (Indirect Method)

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_view_matrix(position, target, up):
    # Standard graphics API view matrix computation [G]
    forward = normalize(target - position)
    right = normalize(cross(forward, up))
    up = cross(right, forward)
    return [right.x, up.x, -forward.x, 0,
            right.y, up.y, -forward.y, 0,
            right.z, up.z, -forward.z, 0,
            -dot(right, position), -dot(up, position), dot(forward, position), 1]

def orthographic_multi_view_voxelization(scene_triangles, voxel_res, offset=0.2, projection_scale=1.02):
    # 1. Compute Bounding Box
    bb_min = min(tri.min for tri in scene_triangles)
    bb_max = max(tri.max for tri in scene_triangles)
    range_vec = bb_max - bb_min
    max_extent = max(range_vec.x, max(range_vec.y, range_vec.z))
    center = (bb_min + bb_max) / 2.0
    
    # 2. Configure Cameras
    cam_offset = max_extent + offset
    half_range = 0.5 * max(range_vec.x, range_vec.y, range_vec.z) * projection_scale
    
    view_down = compute_view_matrix(center + (0, cam_offset, 0), center, (0, 0, 1))
    view_left = compute_view_matrix(center + (cam_offset, 0, 0), center, (0, 1, 0))
    view_forward = compute_view_matrix(center + (0, 0, -cam_offset), center, (0, 1, 0))
    
    # 3. Stage 1: Rasterization to Sheet Buffers
    sheet_buffers = [[], [], []]
    views = [view_down, view_left, view_forward]
    
    for i, view_matrix in enumerate(views):
        for triangle in scene_triangles:
            # Determine rasterization direction based on max projection area
            # Axis with smallest normal component magnitude [S3, unofficial]
            nx, ny, nz = triangle.normal
            if abs(nx) <= abs(ny) and abs(nx) <= abs(nz):
                raster_axis = 0
            elif abs(ny) <= abs(nz):
                raster_axis = 1
            else:
                raster_axis = 2
            
            # Rasterize triangle onto sheet_buffer (simulated fragment generation)
            fragments = rasterize_triangle_to_fragments(triangle, view_matrix, raster_axis)
            for frag in fragments:
                sheet_buffers[i].append(frag)
                
    # 4. Stage 2 & 3: Synthesis to Worksheet
    # C is voxels per texel. For 32-bit texel with 8-bit components, C=32 [S3, unofficial]
    C = 32 
    L, M, N = voxel_res
    W = math.ceil(math.log2(L))
    H = math.ceil(math.log2(M))
    worksheet_width = 2**W
    worksheet_height = 2**H
    worksheet = [0] * (worksheet_width * worksheet_height)
    
    # Iterate through all voxels implied by the sheet buffers
    for sheet in sheet_buffers:
        for (px, py, pz) in sheet:
            # Calculate worksheet coordinates
            patch_index = pz // C
            texel_x = px
            texel_y = py
            
            # Determine bit/component offset
            component_offset = (pz % C) // 8
            bit_offset = (pz % C) % 8
            
            # Read existing texel value
            idx = texel_y * worksheet_width + texel_x
            existing_val = worksheet[idx]
            
            # Set the specific bit
            new_val = existing_val | (1 << (component_offset * 8 + bit_offset))
            
            # Write back
            worksheet[idx] = new_val
            
    return worksheet

def rasterize_triangle_to_fragments(triangle, view_matrix, raster_axis):
    # Standard 2D rasterization producing discrete voxel coordinates [G]
    # Returns list of (px, py, pz) tuples
    return [(0, 0, 0)] # Placeholder for standard rasterizer output [G]
```

### Edge Cases and Pitfalls
*   **Degenerate Rasterization:** If a triangle is parallel to the rasterization direction, 2D linear interpolation produces a line segment instead of a filled area. The solution is to rasterize along the axis most parallel to the triangle's orientation (i.e., the axis with the smallest normal component) [S3, unofficial].
*   **Precision:** Floating-point precision in coordinate mapping can cause gaps or overlaps in the voxel grid. Using integer arithmetic for discrete voxel indices during synthesis helps mitigate this [S3, unofficial].
*   **Boundary Conditions:** The camera offset and frustum expansion must be sufficient to cover the entire bounding box, including any geometry extending slightly beyond the computed AABB [S2, unofficial].

## Subtopics

### [Shadow Volume Voxelization](5629-shadow-volume-voxelization.md)
Shadow Volume Voxelization extends Orthographic Multi-View Voxelization by storing an 8-bit occlusion mask per coarse voxel instead of a single occupancy bit. This allows for fine-grained shadow information (representing which of the 8 constituent sub-voxels are occluded) for subsequent volume rendering.

### Slicing-based voxelization
A variant that rasterizes the model once for each slice along the Z-direction, rendering directly to 3D textures [S3, unofficial]. It is significantly slower than the worksheet method (e.g., ~5 seconds vs ~100ms for a 256^3 Blade model) and was historically unsupported on consumer PC hardware [S3, unofficial].

### Voxelization via SRP Render Context
An implementation variant using Unity's Scriptable Render Pipeline (SRP) [S4, unofficial]. It creates a hidden orthographic camera with specific parameters (aspect 1.0, MSAA enabled, far/near clip planes set to $\pm 0.5 \times \text{bound}$) and uses a memoryless R8 render texture for temporary dummy buffers [S4, unofficial].

### Single-View Orthographic Voxelization
A simpler variant that renders the scene into a single 2D texture where each pixel represents a column of voxels along the view ray [S5, unofficial]. It uses a bit mask texture indexed by depth to set bits in a 32-bit output texture (RGBA8) via OR blending [S5, unofficial]. It is limited to single-view occupancy and is used for applications like transmittance shadow maps and shadow volume culling [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot V)$, where $N$ is the number of triangles and $V$ is the number of voxels (or sheet buffer pixels). The synthesis step is $O(V)$ [S3, unofficial].
*   **Memory Complexity:** $O(R_x R_y R_z)$ for the direct method, or $O(2^W 2^H)$ for the worksheet method, where $2^W 2^H \approx R_x R_y R_z / C$ [S2, S3, unofficial].
*   **Measured Performance:** For a 256^3 resolution, the worksheet method takes ~100ms, compared to ~5 seconds for slicing-based voxelization [S3, unofficial].
*   **Strengths:** Hardware-accelerated, real-time capable, avoids CPU-side depth sorting, efficient storage via 2D textures [S3, unofficial].
*   **Limitations:** Requires post-processing synthesis step (Indirect Method), potential for aliasing if resolution is low, degenerate triangle handling required [S3, unofficial].
*   **When to Use:** Real-time volume rendering, shadow mapping, when hardware 3D texture rendering is unavailable or slow [S3, S5, unofficial].
*   **When Not to Use:** When single-view occupancy is sufficient (use Single-View), or when high-fidelity sub-voxel shadow detail is needed (use Shadow Volume Voxelization) [S5, S1, unofficial].

## Background
The method was developed to enable real-time voxelization for complex models on programmable graphics hardware [S3, unofficial]. It addresses the limitations of earlier methods like slicing-based voxelization (which required 3D texture support not available on consumer hardware at the time) and LDI extraction (which was view-dependent and CPU-bound) [S3, unofficial]. The "worksheet" concept allows the 3D volume to be represented as a 2D texture, facilitating efficient storage and rendering [S3, unofficial].

## Sources
[S1] MangoSister/HarshLight, https://github.com/MangoSister/HarshLight, fetched 2026-10-26 (unofficial)
[S2] KyrieWei/VoxelConeTracing, https://github.com/KyrieWei/VoxelConeTracing, fetched 2026-10-26 (unofficial)
[S3] (PDF) Real-time Voxelization for Complex Models, https://www.researchgate.net/publication/252533918_Real-time_Voxelization_for_Complex_Models, fetched 2026-11-03 (unofficial)
[S4] Looooong/Unity-SRP-VXGI, https://github.com/Looooong/Unity-SRP-VXGI, fetched 2026-10-28 (unofficial)
[S5] May | 2007 | Level of Detail, https://levelofdetail.wordpress.com/2007/05/, fetched 2026-10-30 (unofficial)
