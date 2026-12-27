# GPU-based Eraser and Digger Tools

Also called: Painting paradigm clipping, Sculpting tools

## Overview
GPU-based eraser and digger tools are interactive visualization methods that allow users to selectively remove voxels from a volume rendering using a "painting" paradigm [S1]. They solve the problem of intuitive, real-time data manipulation by mapping 2D screen interactions to 3D voxel selection via line-of-sight projection [S1]. Unlike the parent [Convex VOI Clipping via Weighted Sweep Graph](15939-convex-voi-clipping-via-weighted-sweep-graph.md), which defines a static convex boundary for the entire Volume of Interest (VOI), these tools define dynamic, user-controlled removal zones that persist across multiple interaction strokes [S1].

## How it works

### Inputs and Outputs
*   **Inputs:**
    *   `ClippedImage`: The resampled 3D volume data defined by the parent clipper [S1].
    *   `Sight-Reference-Point (SRP)`: A 2D point $(u, v)$ on the screen selected by the user via mouse input [S1].
    *   `Circle-of-Interest Radius ($R$)`: A scalar parameter defining the extent of the selection area on the projection plane [S1].
    *   `Digging Depth ($D_{dig}$)`: A scalar parameter (for Digger tool only) defining the maximum depth from the surface along the viewing direction [S1].
*   **Outputs:**
    *   `SculptBuffer`: A 3D texture buffer storing visibility/distance information [S1].
    *   Final rendered image where selected voxels are invisible [S1].

### Data Structures

**SculptBuffer**
*   **Type:** 3D Texture Buffer.
*   **Layout:** Scalar values.
*   **Content:** Stores the minimum screen-coordinate distance between any previously set SRP and the voxel's projection on the screen [S1].
*   **Initialization:** All voxels initialized to the largest representable number, indicating all voxels are visible [S1].
*   **Update Logic:** For a new SRP, if the new projected distance $d_{new}$ for a voxel is less than the stored value $d_{old}$, update $d_{old} \leftarrow d_{new}$ [S1]. Otherwise, leave unchanged [S1]. This ensures the buffer tracks the closest SRP encountered for each voxel [S1].

**ClippedImage**
*   **Type:** 3D Volume Texture.
*   **Content:** The original 3D image resampled by the parent convex clipper [S1].

**2DSculptBuffer**
*   **Type:** 2D Texture Array / Side-by-side slices.
*   **Purpose:** Intermediate representation used to bypass hardware limitations regarding 3D texture writes from fragment shaders [S1].

### Algorithm Steps

1.  **SRP Acquisition:** The user places a 2D point (SRP) on the screen [S1].
2.  **Line-of-Sight Calculation:** Apply the inverse viewing transformation to the SRP to obtain the line of projective equivalent points in 3D space [S1].
    *   For perspective projection, this defines a cone [S1].
    *   For parallel projection, this defines a cylinder [S1].
3.  **Voxel Projection:** For every voxel in the `ClippedImage`:
    *   Project the voxel center onto the 2D projection plane (screen) [S1].
    *   Compute the 2D Euclidean distance $d$ between the projected voxel center and the SRP [S1].
4.  **SculptBuffer Update:**
    *   Calculate the new distance $d_{new}$ for the current SRP [S1].
    *   If $d_{new} < \text{SculptBuffer}[voxel]$, update $\text{SculptBuffer}[voxel] \leftarrow d_{new}$ [S1].
5.  **Visibility Determination (Eraser):**
    *   A voxel is considered for removal if $\text{SculptBuffer}[voxel] \le R$ [S1].
    *   Voxels satisfying this condition are marked invisible in the final rendering [S1].
6.  **Visibility Determination (Digger):**
    *   First, identify voxels selected by the Eraser criteria ($\text{SculptBuffer}[voxel] \le R$) [S1].
    *   For these selected voxels, determine the depth along the viewing direction from the first point of intersection with the volume [S1].
    *   If the depth is less than the `Digging Depth` ($D_{dig}$), write a specific value to the `SculptBuffer` that forces the voxel to be invisible [S1].
    *   Voxels with depth $\ge D_{dig}$ are not forced invisible by the digger tool and retain their previous visibility state based on the distance check [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_sculpt_buffer(sculpt_buffer, voxel_centers, srp_2d, radius, digging_depth, is_digger_mode, view_matrix_inv, proj_matrix):
    # 1. Compute ray from SRP using inverse viewing transformation [S1]
    ray_origin = unproject_2d_to_3d(srp_2d, view_matrix_inv, proj_matrix, 0.0)
    ray_end = unproject_2d_to_3d(srp_2d, view_matrix_inv, proj_matrix, 1.0)
    ray_direction = [ray_end[0] - ray_origin[0], ray_end[1] - ray_origin[1], ray_end[2] - ray_origin[2]]
    ray_direction = normalize_3d(ray_direction)

    for i, center in enumerate(voxel_centers):
        # 2. Project voxel center to projection plane (screen) [S1]
        projected_center = project_3d_to_2d(center, proj_matrix)

        # 3. Compute 2D Euclidean distance to SRP [S1]
        dx = projected_center[0] - srp_2d[0]
        dy = projected_center[1] - srp_2d[1]
        dist_2d = (dx * dx + dy * dy) ** 0.5

        # 4. Update SculptBuffer with minimum distance [S1]
        if dist_2d < sculpt_buffer[i]:
            sculpt_buffer[i] = dist_2d

        # 5. Visibility Determination
        is_in_circle = dist_2d <= radius

        if is_digger_mode:
            # Digger Logic: Check depth along viewing direction [S1]
            depth_to_surface = ray_box_intersection(center, ray_origin, ray_direction)

            # Voxels with depth < digging_depth are written to SculptBuffer to force invisibility [S1]
            if is_in_circle and depth_to_surface < digging_depth:
                sculpt_buffer[i] = 0.0  # Any value <= radius forces invisibility during rendering [S1]
        else:
            # Eraser Logic: Simple radius check [S1]
            if is_in_circle:
                sculpt_buffer[i] = 0.0  # Any value <= radius forces invisibility during rendering [S1]

def render(clipped_image, sculpt_buffer, radius):
    # Renders the volume using the SculptBuffer for visibility [S1]
    for i, voxel in enumerate(clipped_image.voxels):
        if sculpt_buffer[i] <= radius:
            continue  # Skip rendering (invisible) [S1]
        else:
            render_voxel(voxel, clipped_image[i])

def generate_2d_sculpt_buffer(sculpt_buffer_3d):
    # Generates a 2D representation of the 3D SculptBuffer to bypass hardware limitations on 3D texture writes [S1]
    width = sculpt_buffer_3d.width
    height = sculpt_buffer_3d.height
    depth = sculpt_buffer_3d.depth
    buffer_2d = [0.0] * (height * width * depth)
    for z in range(depth):
        for y in range(height):
            for x in range(width):
                buffer_2d[(z * height + y) * width + x] = sculpt_buffer_3d[x, y, z]
    return buffer_2d

def load_3d_sculpt_buffer(buffer_2d, sculpt_buffer_3d):
    # Reads back the 2D buffer to CPU and reconstructs the 3D buffer on GPU [S1]
    width = sculpt_buffer_3d.width
    height = sculpt_buffer_3d.height
    depth = sculpt_buffer_3d.depth
    for z in range(depth):
        for y in range(height):
            for x in range(width):
                sculpt_buffer_3d[x, y, z] = buffer_2d[(z * height + y) * width + x]

# Standard helper operations (self-contained) [G]
def unproject_2d_to_3d(screen_coord, view_inv, proj, z_near):
    # Standard inverse projection: maps 2D screen coords to 3D ray point at given depth [G]
    clip = [screen_coord[0], screen_coord[1], z_near, 1.0]
    # Matrix-vector multiplication [G]
    return [
        view_inv[0][0]*clip[0] + view_inv[0][1]*clip[1] + view_inv[0][2]*clip[2] + view_inv[0][3]*clip[3],
        view_inv[1][0]*clip[0] + view_inv[1][1]*clip[1] + view_inv[1][2]*clip[2] + view_inv[1][3]*clip[3],
        view_inv[2][0]*clip[0] + view_inv[2][1]*clip[1] + view_inv[2][2]*clip[2] + view_inv[2][3]*clip[3],
        view_inv[3][0]*clip[0] + view_inv[3][1]*clip[1] + view_inv[3][2]*clip[2] + view_inv[3][3]*clip[3]
    ]

def project_3d_to_2d(center, proj):
    # Standard projection: transforms 3D center to 2D screen coords [G]
    clip = [
        proj[0][0]*center[0] + proj[0][1]*center[1] + proj[0][2]*center[2] + proj[0][3],
        proj[1][0]*center[0] + proj[1][1]*center[1] + proj[1][2]*center[2] + proj[1][3],
        proj[2][0]*center[0] + proj[2][1]*center[1] + proj[2][2]*center[2] + proj[2][3],
        proj[3][0]*center[0] + proj[3][1]*center[1] + proj[3][2]*center[2] + proj[3][3]
    ]
    return [clip[0] / clip[3], clip[1] / clip[3]]

def normalize_3d(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2) ** 0.5
    return [v[0]/length, v[1]/length, v[2]/length]

def ray_box_intersection(center, origin, direction):
    # Standard slab method computes distance to first volume boundary hit [G]
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if center[i] < origin[i] - 0.5 or center[i] > origin[i] + 0.5:
                return float('inf')
        else:
            t1 = (center[i] - 0.5 - origin[i]) / direction[i]
            t2 = (center[i] + 0.5 - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_max if t_max > t_min else float('inf')

def render_voxel(voxel, data):
    # Standard rasterization/shading step [G]
    pass
```

### Parameters
*   **SRP:** 2D point $(u, v)$ on the screen [S1].
*   **Circle-of-Interest Radius ($R$):** Controls the extents of the imaginary volume on the projection plane. Defined by a slider [S1].
*   **Digging Depth ($D_{dig}$):** Specifies the depth from the first point of intersection with the volume along the viewing direction. Defined by a slider [S1].

### Edge Cases and Pitfalls
*   **Hardware Limitation:** Current graphics hardware prevents 3D textures from being written as the output of fragment processing [S1].
    *   *Solution:* Generate a 2D representation (`2DSculptBuffer`) using several slices stored side-by-side, read back to CPU, then pass pointer to GPU to create 3D `SculptBuffer` without further processing [S1].
*   **Precision:** The distance calculation is performed in screen coordinates (2D Euclidean distance) [S1].
*   **Degenerate Input:** If the SRP is outside the volume bounds, no voxels may be selected depending on the projection geometry [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Real-time interactive performance is achieved by offloading the selection logic to the GPU [S1].
*   **Strengths:** Intuitive "painting" interaction; supports persistent selection (accumulation of SRPs) via the `SculptBuffer` [S1].
*   **Limitations:** Dependent on hardware capabilities for 3D texture writes, requiring a CPU-GPU round-trip workaround [S1]. The "Digger" tool requires additional depth calculations [S1].

## Background
*   **Origin:** The method was introduced in the paper "Real-time interactive visualization and manipulation of the volumetric data using GPU-based methods" [S1].
*   **Context:** It is part of a suite of interactive tools for volumetric data, including a convex VOI clipper using Weighted Sweep Graphs (WSG) [S1].
*   **Usage:** Used for real-time interactive visualization and manipulation of volumetric data [S1].

## Sources

[S1] Real-time interactive visualization and manipulation of the volumetric data using GPU-based methods, https://doi.org/10.1117/12.536578, fetched 2026-10-26
