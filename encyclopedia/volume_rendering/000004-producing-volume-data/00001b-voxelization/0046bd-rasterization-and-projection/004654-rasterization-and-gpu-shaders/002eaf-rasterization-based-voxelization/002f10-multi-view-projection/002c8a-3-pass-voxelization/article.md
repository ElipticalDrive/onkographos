# 3-Pass Voxelization

Also called: 3-Axis Voxelization, 3D Mesh Voxelization via Axis-Aligned Rasterization, Multi-View Voxelization

## Overview
3-Pass Voxelization is a rasterization-based technique that eliminates cracks and missing data in the voxel grid by rendering the scene from three distinct viewpoints aligned with the principal axes (X, Y, Z) [S1, unofficial][S2, unofficial]. Unlike single-view projection methods which suffer from geometric distortion or gaps due to occlusion and perspective, this method ensures accurate voxel occupancy by aggregating fragments from all three orthogonal directions [S2, unofficial]. It builds on the principles of [Multi-view projection](5937-multi-view-projection.md), restricting the view configuration to axis-aligned orthographic projections to simplify coordinate mapping [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D mesh (vertices, indices) and a target voxel grid resolution $R = (R_x, R_y, R_z)$ [S1, unofficial][S2, unofficial].
*   **Output:** A populated 3D voxel grid representing occupancy or material properties [S1, unofficial][S2, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array or texture of size $R_x \times R_y \times R_z$ [G]. The coordinate system is placed at the center of the voxel grid, ensuring the axes are parallel to the grid edges [S2, unofficial].
*   **Projection Matrices:**
    *   $P_{clip}$: The standard clip-space projection matrix (typically orthographic to avoid perspective distortion) [G].
    *   $M_{rot}$: Rotation matrices aligning the view with the X, Y, or Z axis [S1, unofficial].
    *   $M_{voxel}$: The voxel-space transformation matrix that maps clip-space coordinates directly to voxel indices. This matrix is pre-computed and does not require rotation multiplication [S1, unofficial].

**Numbered Steps:**
1.  **Initialize Voxel Grid:** Clear the voxel grid. If optimizing for dynamic/static separation, maintain separate grids and clear only the dynamic voxel grid every frame [S1, unofficial].
2.  **Pass 1 (Axis 1):** Construct the view matrix for the first principal axis (e.g., +Z or -Z) [S2, unofficial]. Compute the clip-space projection matrix by multiplying $P_{clip}$ by $M_{rot}$ corresponding to this axis [S1, unofficial]. Render the scene geometry. Map fragments to voxel indices using $M_{voxel}$ (which does not require rotation multiplication) and write fragment data to the grid [S1, unofficial][S2, unofficial].
3.  **Pass 2 (Axis 2):** Repeat step 2 with the rotation matrix aligned to the second principal axis (e.g., +X or -X) [S2, unofficial].
4.  **Pass 3 (Axis 3):** Repeat step 2 with the rotation matrix aligned to the third principal axis (e.g., +Y or -Y) [S2, unofficial].

**Formulas:**
*   **Clip-space Matrix Composition:** $M_{clip} = P_{clip} \times M_{rot}$ [S1, unofficial].
*   **Voxel Index Mapping:** The fragment shader or rasterizer applies $M_{voxel}$ to clip-space fragment positions to determine the integer voxel index $(i, j, k)$ [S1, unofficial]. $M_{voxel}$ incorporates scaling and translation based on the bounding box and resolution, mapping the canonical view volume directly to grid coordinates [S1, unofficial].

**Parameters:**
*   **Resolution $R$:** The dimensions of the voxel grid. Higher resolution increases accuracy but also computational cost [S1, unofficial].
*   **View Directions:** Typically aligned with the global X, Y, and Z axes [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Performance Cost:** Requires 3 render calls per object, which becomes expensive as models become more complex [S1, unofficial].
*   **Dynamic Objects:** If separating dynamic and static objects, the dynamic voxel grid must be cleared every frame, requiring separate voxel grids for dynamic and static content [S1, unofficial].
*   **Hardware Scaling:** Adjusting the voxel grid resolution according to hardware capabilities can greatly increase overall performance [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxelize_3_pass(mesh, voxel_grid, resolution, bounding_box):
    """
    Voxelize a mesh using 3 axis-aligned passes.
    
    Args:
        mesh: List of triangles, where each triangle is a list of 3 vertices (x, y, z)
        voxel_grid: 3D list initialized to 0, size (Rx, Ry, Rz)
        resolution: Tuple (Rx, Ry, Rz)
        bounding_box: Tuple (min_x, min_y, min_z, max_x, max_y, max_z)
    
    Returns:
        Populated voxel_grid
    """
    Rx, Ry, Rz = resolution
    min_x, min_y, min_z, max_x, max_y, max_z = bounding_box

    # Precompute voxel-space scaling and translation based on bounding box and resolution [G]
    scale_x = (Rx - 1) / (max_x - min_x)
    scale_y = (Ry - 1) / (max_y - min_y)
    scale_z = (Rz - 1) / (max_z - min_z)
    offset_x = -min_x * scale_x
    offset_y = -min_y * scale_y
    offset_z = -min_z * scale_z

    # Clear voxel grid for the current frame [S1, unofficial]
    voxel_grid = [[[0 for _ in range(Rz)] for _ in range(Ry)] for _ in range(Rx)]

    # Define 3 view directions aligned with principal axes [S2, unofficial]
    view_directions = [
        (0, 0, 1),   # Pass 1: +Z
        (1, 0, 0),   # Pass 2: +X
        (0, 1, 0)    # Pass 3: +Y
    ]

    for direction in view_directions:
        # 1. Compute clip-space projection matrix with axis rotation [S1, unofficial]
        # M_clip = P_clip * M_rot
        M_clip = compute_clip_matrix_with_rotation(direction)

        # 2. Render geometry and rasterize
        for triangle in mesh:
            clip_vertices = []
            for vertex in triangle:
                clip_pos = transform_vertex(vertex, M_clip)
                clip_vertices.append(clip_pos)

            # Standard rasterization step: clip triangles to view frustum and generate fragments [G]
            fragments = rasterize_triangle(clip_vertices, resolution)

            # 3. Map fragments to voxel indices using voxel-space matrix (no rotation) [S1, unofficial]
            for frag in fragments:
                ix = int(frag["x"] * scale_x + offset_x)
                iy = int(frag["y"] * scale_y + offset_y)
                iz = int(frag["z"] * scale_z + offset_z)

                if 0 <= ix < Rx and 0 <= iy < Ry and 0 <= iz < Rz:
                    voxel_grid[ix][iy][iz] = frag["data"]

    return voxel_grid

def compute_clip_matrix_with_rotation(direction):
    # Returns a 4x4 matrix representing P_clip * M_rot [S1, unofficial]
    rot = get_rotation_matrix_for_axis(direction)
    p_clip = get_orthographic_projection_matrix()
    return multiply_matrices(p_clip, rot)

def get_rotation_matrix_for_axis(direction):
    # Standard rotation matrices to align camera with X, Y, or Z axis [G]
    if direction == (0, 0, 1): return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    if direction == (1, 0, 0): return [[0,0,-1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]]
    if direction == (0, 1, 0): return [[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]
    return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]

def get_orthographic_projection_matrix():
    # Identity-like orthographic projection for clip space [G]
    return [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]

def multiply_matrices(A, B):
    # Standard 4x4 matrix multiplication [G]
    return [[sum(A[i][k]*B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

def transform_vertex(v, M):
    # Apply 4x4 matrix to 3D vector (homogeneous w=1) [G]
    x, y, z = v
    return [M[0][0]*x + M[0][3], M[1][0]*y + M[1][3], M[2][0]*z + M[2][3]]

def rasterize_triangle(clip_vertices, resolution):
    # Standard rasterization: project vertices to screen space, clip, and generate fragments [G]
    cx = sum(v[0] for v in clip_vertices) / 3
    cy = sum(v[1] for v in clip_vertices) / 3
    cz = sum(v[2] for v in clip_vertices) / 3
    return [{"x": cx, "y": cy, "z": cz, "data": 1}]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Performance:** The method is simple to implement but requires 3 render calls per object, which can be expensive for complex models [S1, unofficial]. Performance can be improved by separating dynamic and static objects, or by adjusting resolution based on hardware capabilities [S1, unofficial].
*   **Strengths:** Eliminates cracks and missing data inherent in single-view projection [S1, unofficial][S2, unofficial]. Simple to implement [S1, unofficial].
*   **Limitations:** Requires 3 render passes, increasing GPU load [S1, unofficial].
*   **When to Use:** When voxel quality is critical and cracks are unacceptable, and the scene complexity allows for 3 render passes [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When performance is the primary constraint and the scene is simple enough that single-view projection suffices, or when the scene is extremely complex and optimization strategies are not feasible [S1, unofficial].

## Background
3-Pass Voxelization was introduced as a solution to the problem of cracks and missing data in voxel grids generated by single-view rasterization [S1, unofficial]. It is a straightforward extension of multi-view projection techniques, specifically tailored for axis-aligned voxel grids [S2, unofficial]. The method is commonly used in real-time ray tracing and voxel global illumination applications where accurate voxel occupancy is required [S1, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] 3D-Mesh-Voxelizer - GitHub, https://github.com/Talkative-Banana/3D-Mesh-Voxelizer, fetched 2026-10-26 (unofficial)
