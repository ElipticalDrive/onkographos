# Inside-Outside Voxelization
Also called: GPU raycasting for slicing, Stencil Shadow Volume Voxelization, Stencil-based Interior Voxelize, Raycasting Voxelization with Stencil Buffer, Stencil-based voxelization

## Overview
Inside-Outside Voxelization determines whether a grid cell lies inside or outside a solid obstacle by leveraging stencil buffer operations, inspired by stencil shadow volume algorithms [S1, unofficial]. It simulates a raycasting algorithm on the GPU to avoid explicit CPU ray-triangle intersection calculations [S2, unofficial]. The method distinguishes interior cells (nonzero stencil value) from exterior cells (zero stencil value) [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangle mesh and a 3D destination texture (voxel grid) of dimensions $W \times H \times D$ [S1, unofficial].
*   **Output:** A 3D texture where each voxel contains a stencil-derived integer indicating interiority [S1, unofficial].

**Data Structures:**
*   **Stencil Buffer:** A 2D integer buffer initialized to zero, with dimensions matching the current slice ($W \times H$) [S1, unofficial].
*   **Obstacle Texture:** The destination 3D texture storing the final inside/outside flags [S1, unofficial].

**Parameters:**
*   **Near Clip Plane:** Set to the depth of the current slice being processed [S1, unofficial].
*   **Far Clip Plane:** Set to infinity [S1, unofficial].
*   **Depth Testing:** Must be turned off during the rendering passes to ensure stencil operations are not affected by depth buffering [S2, unofficial].
*   **Stencil Operations:** Increment and decrement with wrapping in both cases [S1, unofficial].

**Steps:**
1. Iterate through each slice $z$ of the 3D destination texture from $0$ to $D-1$ [S1, unofficial].
2. Initialize the stencil buffer for the current slice to zero [S1, unofficial].
3. Configure the rasterization state: set the near clip plane to the depth of slice $z$, set the far clip plane to infinity, and disable depth testing [S1, unofficial][S2, unofficial].
4. Pass 1: Render front-facing triangles. The stencil buffer increments for each front-facing fragment [S2, unofficial]. (Note: [S1, unofficial] specifies the opposite convention, decrementing for front faces and incrementing for back faces.)
5. Pass 2: Render back-facing triangles. The stencil buffer decrements for each back-facing fragment [S2, unofficial]. (Note: [S1, unofficial] specifies incrementing for back faces.) Both sources agree that the net nonzero count determines interiority [S1, unofficial][S2, unofficial].
6. Pass 3: Render the slice plane. Discard any fragments where the stencil buffer value is zero [S2, unofficial]. Fragments with a stencil value greater than zero are considered inside the model [S2, unofficial].
7. Perform a final pass to copy stencil values into the obstacle texture [S1, unofficial].

**Formula:**
Let $C$ be the counter. For a ray intersecting the model: if a front-facing triangle is encountered, $C \leftarrow C + 1$; if a back-facing triangle is encountered, $C \leftarrow C - 1$. The point is inside if $C > 0$ at the target slice depth [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inside_outside_voxelization(mesh, W, H, D):
    # obstacle_texture: 3D array of size D x H x W
    obstacle_texture = [[[0] * W for _ in range(H)] for _ in range(D)]
    
    for z in range(D):
        # stencil_buffer: 2D array of integers, initialized to zero
        stencil_buffer = [[0] * W for _ in range(H)]
        
        # Pass 1: Render front-facing triangles
        # GPU rasterizer generates fragments for each triangle at slice z
        # (Implementation detail: standard orthographic projection and rasterization)
        for triangle in mesh.front_faces:
            for fragment in triangle.rasterize_orthogonal(z):
                stencil_buffer[fragment.y][fragment.x] = (stencil_buffer[fragment.y][fragment.x] + 1) % 256
                            
        # Pass 2: Render back-facing triangles
        # GPU rasterizer generates fragments for each triangle at slice z
        for triangle in mesh.back_faces:
            for fragment in triangle.rasterize_orthogonal(z):
                stencil_buffer[fragment.y][fragment.x] = (stencil_buffer[fragment.y][fragment.x] - 1) % 256
                            
        # Pass 3: Evaluate and copy to obstacle texture
        # Discard fragments where stencil is zero; keep if > 0
        for y in range(H):
            for x in range(W):
                if stencil_buffer[y][x] > 0:
                    obstacle_texture[z][y][x] = 1
                else:
                    obstacle_texture[z][y][x] = 0
    return obstacle_texture
```

**Edge Cases and Pitfalls:**
*   **Watertight Requirement:** The method depends on having one back face for every front face, making it best suited to watertight closed meshes [S1, unofficial]. Non-watertight meshes may result in incorrect interior/exterior classification [S2, unofficial].
*   **Boundary Cells:** Cells interior but next to the boundary are not tagged by this algorithm; they are handled by the velocity voxelization algorithm [S1, unofficial].

## Subtopics

### [Outer/Inner Shell Classification](16087-outer-inner-shell-classification.md)
Outer/Inner Shell Classification is a voxelization preprocessing step that partitions polygonal geometry into boundary-aligned outer shells and internal inner shells to optimize occlusion culling and rendering. It separates polygons into six groups based on coplanarity with the voxel grid boundaries ($X=0$, $X=1000$, $Y=0$, $Y=1000$, $Z=0$, $Z=1000$) and one group for all other internal geometry. Unlike methods that project all geometry for boundary occlusion, this method restricts 2D boundary masks to only those polygons coplanar with the boundaries, preventing interior polygons from incorrectly occluding the shell.

## Operating characteristics
*   **Strengths:** The GPU implementation offloads the hard work to the GPU via the stencil buffer, executing the algorithm in parallel and avoiding explicit CPU ray-triangle intersection calculations [S2, unofficial].
*   **Limitations:** Requires watertight geometry and does not handle boundary-adjacent interior cells [S1, unofficial].
*   **When to Use:** When voxelizing solid obstacles for fluid simulation or collision detection where the mesh is guaranteed to be watertight [S1, unofficial].
*   **When Not to Use:** For non-watertight meshes or when boundary-adjacent cells need explicit tagging by this specific algorithm [S1, unofficial].

## Background
This method was introduced in the context of real-time simulation and rendering of 3D fluids, specifically for voxelizing solid obstacles [S1, unofficial]. It draws inspiration from stencil shadow volume algorithms, adapting the technique of counting front/back face intersections to determine volumetric interiority [S1, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] DLP slicer, https://www.mattkeeter.com/projects/dlp/, fetched 2026-10-29 (unofficial)
