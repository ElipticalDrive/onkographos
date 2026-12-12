# Brick Map

Also called: Sparse Voxel Octree alternative, Two-level sparse voxel grid

## Overview
A Brick Map is a two-level sparse spatial data structure for ray tracing that combines a low-resolution full voxel grid with high-resolution sparse 'bricks' to store triangle indices, avoiding the traversal complexity of BVHs and SVOs while skipping free space [S1, unofficial]. It is designed specifically for real-time ray tracing of secondary rays (reflections/refractions) starting from surfaces, supporting dynamic content and allowing ray bouncing with controlled execution time [S1, unofficial]. Unlike SVOs which require stack-based or recursive traversal, the Brick Map allows hard-coded, branch-free traversal by always reading the low-resolution cell at every step to determine if a high-resolution brick is present [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured buffer of scene triangles (captured from skins, deformers, instancing, or generated geometry like marching cubes) [S1, unofficial].
*   **Output:** A low-resolution volume texture (the grid) and a structured buffer (the bricks) containing triangle linked lists [S1, unofficial].

**Data Structures:**
1.  **Low-Resolution Grid:** A volume texture where each cell contains a `uint` index [S1, unofficial].
    *   Value `0`: The cell is empty.
    *   Value `>0`: The index points to a brick in the structured buffer [S1, unofficial].
2.  **Brick Buffer:** A structured buffer (or volume texture) containing `uint` values [S1, unofficial].
    *   Each brick covers a fixed region of high-resolution space (e.g., $8 \times 8 \times 8$ cells) [S1, unofficial].
    *   The buffer is split into bricks, each containing `uint` values that point to triangle linked lists for the cells within that brick [S1, unofficial].
3.  **Triangle Storage:** Linked lists of triangle indices stored per cell within the bricks [S1, unofficial].

**Parameters:**
*   **Low-resolution grid size:** Typically $64 \times 64 \times 64$ cells [S1, unofficial].
*   **Brick dimensions:** Typically $8 \times 8 \times 8$ cells per brick [S1, unofficial].
*   **Effective resolution:** Low-res size multiplied by brick size (e.g., $64 \times 4 = 256$, resulting in $256 \times 256 \times 256$ effective resolution) [S1, unofficial].
*   **Brick buffer allocation:** Preallocated based on expected fill rate, typically 10-20% of the low-res grid cells [S1, unofficial].
*   **Coordinate space:** Can be generated in camera space, world space, or a moving grid [S1, unofficial].

**Build Steps:**
1.  **Geometry Capture:** Run a first pass to capture all scene triangles into a single structured buffer [S1, unofficial]. This handles skins, deformers, instancing, and generated geometry [S1, unofficial].
2.  **Mark Low-Res Grid:** Render the geometry to the low-resolution voxel grid to mark which cells are filled [S1, unofficial]. This is typically done using a geometry shader and pixel shader combination [S1, unofficial].
3.  **Allocate Bricks:** Post-process the low-res grid to allocate bricks for filled cells and store brick indices in the volume texture [S1, unofficial]. The brick buffer is preallocated based on the expected fill rate (e.g., 10-20%) [S1, unofficial].
4.  **Fill High-Res Grid:** Render the geometry as if rendering to a high-resolution grid (low-res size $\times$ brick size) [S1, unofficial].
    *   For each cell, read the low-res grid to find the brick [S1, unofficial].
    *   Locate the position in the brick [S1, unofficial].
    *   Atomically append the triangle index to the cell's linked list [S1, unofficial].
    *   *Optimization:* To reduce atomic contention, the author eventually used 2 passes over the geometry instead of 1, though 1 pass is possible [S1, unofficial].

**Ray Traversal Steps:**
1.  **Step Low-Res:** Step along the low-resolution voxel grid using DDA [S1, unofficial].
2.  **Check Empty:** If the current low-res cell is empty, continue stepping [S1, unofficial]. If filled, read the brick index [S1, unofficial].
3.  **Step High-Res:** Look up the brick data and step along the high-resolution brick cells [S1, unofficial].
    *   *Crucial Detail:* Always read the low-res cell at every iteration to determine if a brick is present [S1, unofficial]. This allows the traversal to remain hard-coded without branching into different code blocks for tree nodes [S1, unofficial].
4.  **Intersect:** When a brick cell contains triangles, trace against the linked list of triangles in that cell [S1, unofficial].
5.  **Ray Bending:** To bounce a ray, change the ray direction and DDA coefficients, then continue stepping through the same two-level structure [S1, unofficial]. The shader execution loop can be limited by the number of cells marched rather than the number of bounces to prevent infinite loops from quick local bounces [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data Structures
# low_res_grid: VolumeTexture<uint> of size (L, L, L)
# brick_buffer: StructuredBuffer<uint> containing linked lists
# brick_indices: Array mapping low_res_grid index to brick_buffer offset
# triangle_lists: StructuredBuffer<uint> storing triangle indices

# Build Phase
def build_brick_map(triangles, low_res_size=64, brick_size=8):
    # Step 1: Capture triangles into a structured buffer
    captured_triangles = capture_geometry(triangles)
    
    # Step 2: Mark low-res grid
    # Render triangles to low_res_grid using GS/PS to mark filled cells
    mark_low_res_grid(captured_triangles, low_res_grid, low_res_size)
    
    # Step 3: Allocate bricks
    # Post-process low_res_grid to count filled cells and allocate brick buffer
    filled_cells = count_filled_cells(low_res_grid)
    brick_buffer = allocate_bricks(filled_cells)
    
    # Step 4: Fill high-res grid
    # Render triangles to high-res grid (L * brick_size)
    # For each hit, read low_res_grid to find brick, then atomically append to linked list
    fill_high_res_grid(captured_triangles, low_res_grid, brick_buffer, low_res_size, brick_size)

# Traversal Phase
def trace_ray(ray, low_res_grid, brick_buffer, low_res_size, brick_size):
    # Initialize DDA for low-res grid
    step_x, step_y, step_z = compute_dda_step(ray, low_res_size)
    t_max_x, t_max_y, t_max_z = compute_dda_max(ray, low_res_size)
    x, y, z = compute_dda_start(ray, low_res_size)
    
    max_cells_marched = 100 # Limit to prevent infinite loops
    
    for _ in range(max_cells_marched):
        # Read low-res cell
        brick_index = low_res_grid[x, y, z]
        
        if brick_index != 0:
            # Brick is present, switch to high-res stepping
            # Calculate high-res coordinates
            hx = x * brick_size + ray.origin.x
            hy = y * brick_size + ray.origin.y
            hz = z * brick_size + ray.origin.z
            
            # Step within the brick
            # Note: In practice, one might re-initialize DDA for the brick or adjust steps
            # The key is to always check the low-res grid at every iteration to see if we leave the brick
            # or if the brick structure changes (though static bricks don't change mid-trace)
            
            # Simplified high-res stepping logic:
            # Assume we are now stepping through the brick's local coordinates
            # But we must check the low-res grid at every step to ensure we are still in the same brick
            # or if we need to switch to a new brick.
            
            # Actually, the source says: "always read the low level cell at every iteration"
            # This implies the DDA might be running on the low-res grid, and when inside a brick,
            # we just step through the brick's cells.
            
            # Let's assume we step through the brick's cells directly
            # But we need to know the brick's bounds.
            # The source says: "step along the high-resolution brick cells"
            
            # Implementation detail:
            # We can compute the high-res DDA step based on the brick size
            h_step_x = step_x / brick_size
            h_step_y = step_y / brick_size
            h_step_z = step_z / brick_size
            
            h_t_max_x = t_max_x / brick_size
            h_t_max_y = t_max_y / brick_size
            h_t_max_z = t_max_z / brick_size
            
            hx, hy, hz = 0, 0, 0 # Local brick coordinates
            
            for _ in range(brick_size * 3): # Max steps in a brick
                # Check if we are still in the same brick by reading low-res grid
                # If the low-res grid changes, we break and continue low-res stepping
                if low_res_grid[x, y, z] != brick_index:
                    break
                
                # Intersect triangles in current high-res cell
                tri_list = get_triangle_list(brick_buffer, brick_index, hx, hy, hz)
                hit = intersect_triangles(ray, tri_list)
                if hit:
                    return hit
                
                # Step in high-res
                hx += h_step_x
                hy += h_step_y
                hz += h_step_z
                
                # Update low-res coordinates if we crossed a brick boundary
                if hx >= brick_size:
                    hx -= brick_size
                    x += 1
                if hy >= brick_size:
                    hy -= brick_size
                    y += 1
                if hz >= brick_size:
                    hz -= brick_size
                    z += 1
        
        # Continue low-res stepping
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                x += step_x
                t_max_x += step_x
            else:
                z += step_z
                t_max_z += step_z
        else:
            if t_max_y < t_max_z:
                y += step_y
                t_max_y += step_y
            else:
                z += step_z
                t_max_z += step_z
                
    return None

# Helper functions (pseudo)
def mark_low_res_grid(triangles, grid, size):
    # Render triangles to a 2D render target sized to the grid's width/height
    # Flatten triangle in X, Y and send to pixel shader
    # Provide Z depth of the area crossed by the triangle
    # In PS, loop over Z depth to mark grid cells
    pass

def fill_high_res_grid(triangles, low_res_grid, brick_buffer, low_res_size, brick_size):
    # Render triangles to high-res grid
    # For each hit, read low_res_grid to find brick
    # Find location in brick
    # Atomically append triangle index to linked list
    pass

def get_triangle_list(brick_buffer, brick_index, hx, hy, hz):
    # Calculate offset in brick_buffer based on brick_index and local coordinates
    # Return linked list of triangle indices
    pass
```

**Edge Cases and Pitfalls:**
*   **Small/Perpendicular Triangles:** Triangles that are too small (far away in perspective) or perpendicular to the XY plane may not cover any pixels, causing them to be skipped by the fragment shader [S1, unofficial]. Fix: Expand triangles in the geometry shader and perform a distance-from-triangle test in the pixel shader [S1, unofficial].
*   **Memory Limit:** High-resolution grids consume significant VRAM. Running out of VRAM can occur if managing different allocation sizes dynamically [S1, unofficial].
*   **Concurrency:** Updating triangle linked lists during brick map generation requires atomic operations to handle contention [S1, unofficial]. List head contention is a problem if writing to the same cell from multiple threads, particularly inside one wavefront if using mutexes [S1, unofficial].
*   **GPU Debugging:** GPU code is opaque; standard tools like PIX are used sparingly. Debugging relies on GPU time stamp queries, 'printf' via RWStructuredBuffers copied to staging buffers, and iterative shader reloading [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Build time is typically 2-10 ms per frame for scenes in '5 Faces', depending on triangle count and contention [S1, unofficial]. Geometry capture time is typically 0.3 ms per frame [S1, unofficial].
*   **Memory Complexity:** Memory-efficient compared to regular voxel grids for high resolutions, but still consumes significant VRAM for the high-resolution grid [S1, unofficial].
*   **Strengths:**
    *   Simple and fast to build [S1, unofficial].
    *   Much more memory-efficient than a regular voxel grid for high resolution grids [S1, unofficial].
    *   Skips (some) free space [S1, unofficial].
    *   Efficient, simple shader with no complex tree traversal necessary, and relatively little divergence [S1, unofficial].
    *   You can find the exact leaf cell any point in space is in in 2 steps – useful for secondary rays [S1, unofficial].
    *   It’s quite possible to mix dynamic and static content – prebake some of the brick map, update or append dynamic parts [S1, unofficial].
    *   You can generate the brick map in camera space, world space, a moving grid – doesn’t really matter [S1, unofficial].
    *   You can easily bend or bounce the ray in flight just like you could with a regular voxel grid. Very important for multi-bounce reflections and refractions [S1, unofficial].
    *   No groupshared memory requirement and low register usage, so lots of wavefronts can be in flight [S1, unofficial].
*   **Limitations:**
    *   Hard limited on scene complexity. If there are too many triangles, the grid will have too many triangles per cell [S1, unofficial].
    *   Not expected to replace structures used in Octane or Optix, as they are tailored to specific use cases (secondary rays, dynamic, solid, low divergence) [S1, unofficial].
*   **When to use:** When you need to handle secondary rays, dynamic content, and ray bouncing with controlled execution time and low divergence [S1, unofficial].
*   **When not to use:** For primary rays or scenes with millions of triangles where BVH/SVO performance is superior [S1, unofficial].

## Background
The Brick Map was introduced by the author of the "direct to video" blog in 2013 as part of a real-time ray tracing demo called "5 Faces" [S1, unofficial]. It was designed to handle secondary rays (reflections/refractions) starting from surfaces, supporting dynamic content and allowing ray bouncing with controlled execution time [S1, unofficial]. The structure is also used by Pixar's RenderMan for Global Illumination (GI) and by Marcos Fajardo in Arnold renderer (using uniform grids as a 2-level hierarchy of ugrids) [S1, unofficial].

## Sources
[S1] real time ray tracing part 2. | direct to video, https://directtovideo.wordpress.com/2013/05/08/real-time-ray-tracing-part-2/, fetched 2026-10-24 (unofficial)
