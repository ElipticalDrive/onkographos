# Virtual Voxel

## Overview
Virtual Voxel is a rasterization-based renderer that enables real-time visualization of massive voxel scenes (up to $4^{12}$ resolution) by combining virtual texture and virtual geometry concepts [S2]. It renders voxels as points to a visibility buffer to select levels of detail based on camera position, streams appropriate data into GPU memory, and stores data linearly to allow efficient real-time modification [S1, S2]. Unlike graph-based voxel visualization methods that rely on complex tree structures for rendering, Virtual Voxel uses a two-level streaming structure and reconstructs voxels as micro-polygons (12 triangles) for rendering, similar to Nanite [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A large-scale voxel scene represented hierarchically; camera position and view matrix; user interaction inputs (mouse clicks for modification) [S2].
*   **Output:** A rendered 64-bit framebuffer containing position and albedo for opaque voxels [S2].

**Data Structures:**
1.  **STree (Streaming Tree):** A two-level structure for streaming voxel data [S2].
    *   **High-level:** A 2D uniform grid where each chunk contains a low-level sparse octree [S2].
    *   **Low-level (STree Node/Cell):** An octree node that holds $64 \times 64 \times 64$ resolution voxel data [S2]. Distinct from Sparse Voxel Octree (SVO) nodes, these cells store the actual voxel geometry [S2].
    *   **Storage:** Only existence information is recorded for each cell to allow efficient sparse storage [S2].
2.  **GPU Voxel Pool:** A linear memory pool on the GPU [S2].
    *   **Page:** When a new cell is streamed, a new page is allocated [S2].
    *   **Capacity:** Each page accommodates 16,384 ($128 \times 128$) voxels [S2].
3.  **Visibility Buffer:** A 64-bit buffer used to render voxels as points [S1, S2].
    *   **Layout:** `depth_bits << 32 | voxel_id << 12 | cell_id` [S2].
4.  **Framebuffer:** A 64-bit buffer for the final rendering result [S2].
    *   **Layout:** `depth_bits << 32 | albedo` [S2].

**Parameters:**
*   **LOD_factor:** A scalar multiplier for the cell size used in the LOD error calculation. Typical value: 8 (for the Berlin Data Set test scene) [S2].

**Algorithm Steps:**
1.  **Scene Initialization (Offline/Pre-processing):** The scene is voxelized and the STree is constructed hierarchically, similar to SVO [S2]. For each cell in the STree, record whether it exists [S2].
2.  **Streaming Phase (CPU):** Traverse the STree from the root cell to find the suitable level of detail [S2]. Calculate the LOD error using the distance-based metric: $LOD\_error = \|CellCenterPos - CamPos\| - (LOD\_factor \times CellSize)$, where $CellCenterPos$ is the center of the current cell, $CamPos$ is the camera position, $LOD\_factor$ is the scalar multiplier, and $CellSize$ is the side length of the cell [S2]. If $LOD\_error > 0$, evaluate child cells because the current cell does not meet the LOD metric [S2]. If $LOD\_error \le 0$ or the cell is a leaf node, send a cell-building request to the GPU [S2].
3.  **Cell Building (GPU):** Upon receiving a cell-building request, voxelize the cell at $64^3$ resolution using the method from Crassin and Green [2012] [S2]. Allocate a new page in the GPU Voxel Pool for this cell [S2]. Write the voxelization result into a $64^3$ size buffer [S2]. Atomically append the voxelization result to the allocated page in the voxel pool [S2].
4.  **Rendering Pass 1: Visibility Buffer (GPU):** Render voxels as points into the 64-bit Visibility Buffer [S1, S2]. Use frustum culling to cull any invisible cells before rendering [S2]. Each compute thread renders 64 voxels of a cell [S2].
5.  **Rendering Pass 2: Reconstruction and Rasterization (GPU):** Reconstruct voxels from the Visibility Buffer using a method similar to Nanite [S2]. Each compute thread reads one pixel from the Visibility Buffer [S2]. Reconstruct the voxel as a geometry cube and render it as a cube with 12 triangles [S2]. The result contains position and albedo [S2]. Write the rendering result to the 64-bit framebuffer using an `AtomicMin` operation on the depth component [S2].
6.  **Real-Time Modification (Union/Subtraction):** Retrieve the depth value from the framebuffer at the mouse click position $P$ [S2]. Determine the world position $wP$ of $P$ using the inverted camera matrix [S2]. Compute an Axis-Aligned Bounding Box (AABB) around $wP$ [S2]. Identify all intersecting STree cells for update [S2]. Execute a voxelization shader to re-voxelize the identified cells [S2]. Use a buffer containing subtraction cube positions and scales to eliminate voxels residing within subtraction cubes during voxelization [S2]. Execute a compute shader for the Union operation, taking the union cube as input [S2]. Merge the Union voxelization result with the regular voxelization result [S2]. Atomically append the combined voxelization result to the allocated voxel page [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def virtual_voxel_render(camera_pos, camera_matrix, stree_root, lod_factor, screen_width, screen_height):
    # Pass 1: Visibility Buffer
    visibility_buffer = [0] * (screen_width * screen_height)
    streamed_cells = []
    stream_cells(stree_root, camera_pos, lod_factor, streamed_cells)
    
    for cell in streamed_cells:
        if not frustum_cull(cell, camera_matrix): continue
        render_points_to_visibility_buffer(cell, visibility_buffer)

    # Pass 2: Reconstruction and Rasterization
    framebuffer = [0] * (screen_width * screen_height)
    for y in range(screen_height):
        for x in range(screen_width):
            pixel = visibility_buffer[y * screen_width + x]
            if pixel == 0: continue
            # Layout: depth_bits << 32 | voxel_id << 12 | cell_id
            voxel_id = (pixel >> 12) & 0xFFF
            cell_id = pixel >> 24
            voxel_geometry = reconstruct_voxel(voxel_id, cell_id)
            render_voxel_as_cube(voxel_geometry, framebuffer, x, y)
    return framebuffer

def stream_cells(stree_node, camera_pos, lod_factor, result_list):
    cell_center = stree_node.center
    cell_size = stree_node.size
    distance = math.sqrt(sum((a - b)**2 for a, b in zip(cell_center, camera_pos)))
    lod_error = distance - (lod_factor * cell_size)
    if lod_error > 0:
        for child in stree_node.children:
            stream_cells(child, camera_pos, lod_factor, result_list)
    else:
        send_cell_building_request(stree_node)
        result_list.append(stree_node)

def send_cell_building_request(stree_node):
    # Voxelize at 64^3 resolution using Crassin and Green [2012] method
    voxel_data = voxelize_cell(stree_node, resolution=64)
    page = allocate_page_in_voxel_pool()
    temp_buffer = write_to_buffer(voxel_data)
    atomic_append_to_page(page, temp_buffer)

def modify_scene(framebuffer, camera_matrix, mouse_click_pos, subtraction_cubes, union_cubes, screen_width):
    # Retrieve depth from framebuffer at mouse position
    depth = framebuffer[mouse_click_pos.y * screen_width + mouse_click_pos.x] & 0xFFFFFFFF
    # Determine world position using inverted camera matrix
    wP = invert(camera_matrix) * project(mouse_click_pos, depth)
    # Compute AABB and find intersecting cells
    aabb = compute_aabb(wP)
    intersecting_cells = find_intersecting_cells(stree_root, aabb)
    for cell in intersecting_cells:
        voxel_data = voxelize_cell(cell)
        # Eliminate voxels residing within subtraction cubes
        voxel_data = apply_subtraction(voxel_data, subtraction_cubes)
        # Merge with union cube voxelization result
        voxel_data = apply_union(voxel_data, union_cubes)
        page = get_page_for_cell(cell)
        atomic_append_to_page(page, voxel_data)

def reconstruct_voxel(voxel_id, cell_id):
    voxel_pos = get_voxel_position(voxel_id, cell_id)
    voxel_size = get_voxel_size(voxel_id, cell_id)
    return generate_cube_triangles(voxel_pos, voxel_size)

def render_voxel_as_cube(triangles, framebuffer, screen_x, screen_y):
    for triangle in triangles:
        rasterize_triangle(triangle, framebuffer, screen_x, screen_y, atomic_min_depth=True)

# Standard helper definitions
def frustum_cull(cell, cam_mat): return True # Standard view frustum test [G]
def render_points_to_visibility_buffer(cell, buf): pass # Standard point rasterization [G]
def voxelize_cell(node, res): return [] # Standard voxelization algorithm [G]
def allocate_page_in_voxel_pool(): return {} # Standard GPU memory allocation [G]
def write_to_buffer(data): return [] # Standard buffer write [G]
def atomic_append_to_page(page, data): pass # Standard atomic memory operation [G]
def invert(mat): return mat # Standard matrix inversion [G]
def project(pos, depth): return pos # Standard projection [G]
def compute_aabb(point): return {} # Standard AABB construction [G]
def find_intersecting_cells(root, aabb): return [] # Standard tree traversal [G]
def get_voxel_position(vid, cid): return [0,0,0] # Standard lookup [G]
def get_voxel_size(vid, cid): return 1.0 # Standard lookup [G]
def generate_cube_triangles(pos, size): return [] # Standard geometry generation [G]
def rasterize_triangle(tri, fb, sx, sy, atomic_min): pass # Standard rasterization [G]
def apply_subtraction(data, cubes): return data # Standard boolean operation [G]
def apply_union(data, cubes): return data # Standard boolean operation [G]
def get_page_for_cell(cell): return {} # Standard lookup [G]
```

**Edge Cases and Pitfalls:**
*   **Performance Loss:** Direct linear storage of voxel data results in high storage costs. When the camera approaches a voxel, the number of triangles on a single voxel can far exceed the pixel size, causing significant performance loss in soft rasterization [S1].
*   **Transparency:** Transparent rendering is unachievable because the `AtomicMin` operation (used for depth/visibility) cannot blend color values [S2].

## Operating characteristics
*   **Time Complexity:** The streaming phase involves traversing the STree, which is logarithmic with respect to the number of cells. The rendering phase involves rasterizing 12 triangles per visible voxel, which is constant per voxel but scales with the number of visible voxels. The modification phase involves re-voxelizing affected cells, which is linear with respect to the number of voxels in the affected cells [S2].
*   **Memory Complexity:** The GPU Voxel Pool stores voxel data linearly. Each page accommodates 16,384 voxels. The STree stores only existence information, which is sparse [S2].
*   **Measured Performance:** Average frame time of 6.0459 ms at 4K resolution on a Windows 10 desktop with AMD Threadripper 2950X and RTX4090, measured during a camera fly-through of a 16x16 chunk test scene ($4^{12}$ resolution) [S2].
*   **Strengths:** Real-time rendering of large-scale voxel scenes; efficient real-time modification (Union/Subtraction); linear storage allows for straightforward editing; high performance on modern GPUs [S2].
*   **Limitations:** High storage costs due to linear storage; performance loss when camera is close to voxels; no support for transparent rendering [S1, S2].
*   **When to use:** When real-time modification of large-scale voxel scenes is required, and transparency is not needed [S2].
*   **When not to use:** When transparent rendering is required, or when storage efficiency is critical and the scene is static [S2].

## Background
Virtual Voxel was introduced by Jinyuan Yang and Abraham G. Campbell in 2022 [S2]. The method builds on the concepts of Virtual Texture [Obert et al. 2012] and Nanite [Karis et al. 2021], adapting them for voxel rendering [S2]. It addresses the limitations of previous graph-based voxel visualization methods by providing a linear storage model that supports efficient real-time editing [S2]. The method was evaluated on the Berlin Data Set, demonstrating its feasibility for large-scale scene visualization [S2].

## Sources
[S1] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
[S2] VirtualVoxel: Real-Time Large Scale Scene Visualization and Modification, https://doi.org/10.1145/3588028.3603664, fetched 2026-10-30
