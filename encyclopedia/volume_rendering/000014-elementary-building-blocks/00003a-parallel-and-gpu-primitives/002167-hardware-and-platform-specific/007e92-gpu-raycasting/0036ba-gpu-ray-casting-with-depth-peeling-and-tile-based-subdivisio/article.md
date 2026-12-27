# GPU Ray Casting with Depth Peeling and Tile-Based Subdivision

Also called: Bernardon et al. GPU Ray Casting, Bernardon et al, Screen Tiling for Depth Peeling, Tile-based depth peeling, Weiler et al. Depth Peeling, Weiler et al

## Overview
This method addresses the problem of rendering non-convex meshes and handling varying intersection densities in GPU-based ray casting [S2, unofficial]. It combines screen-space tiling to optimize fragment processing with a depth-peeling technique to correctly handle ray re-entry into non-convex volumes without requiring convexification or imaginary cells [S2, S3, S4, unofficial]. It sets itself apart from earlier GPU ray casters by replacing 3D texture mesh representations with more compact 2D textures and by using hardware occlusion queries for automatic termination of the peeling process [S1][S2, S3, S4, unofficial].

## How it works
The method operates on a per-tile basis, where the screen is subdivided into uniform tiles [S1][S2, S3, S4, unofficial]. For each tile, the algorithm determines which geometric primitives (e.g., spheres or mesh cells) intersect the tile's view frustum, registers them, and performs depth peeling to resolve visibility and shading [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Mesh data represented in 2D textures [S2, S3, S4, unofficial].
    *   Screen resolution and tile dimensions [S1].
    *   View parameters (camera position, projection matrix) [G].
*   **Outputs:**
    *   Rendered image with correct visibility for non-convex geometries [S2, S3, S4, unofficial].

### Data Structures
*   **Mesh Data:** Stored in 2D textures rather than 3D textures to improve compactness and efficiency [S2, S3, S4, unofficial]. The exact layout of the 2D texture (e.g., channel packing, coordinate mapping) is not specified in the sources.
*   **Tile State:** Implicitly managed by the GPU's fragment shader execution per tile.
*   **Occlusion Query Results:** Used to determine if any fragments were drawn for a specific primitive or tile [S1].

### Numbered Steps
1.  **Tile Subdivision:** Subdivide the screen into uniform tiles [S1][S2, S3, S4, unofficial].
2.  **Tile Culling/Intersection:** For each tile, calculate which geometric primitives (e.g., spheres) intersect with the tile's region [S1].
3.  **Registration:** Register the intersecting primitives to be rendered for every tile [S1].
4.  **Depth Peeling Loop:** Perform depth peeling for each tile [S1][S2, S3, S4, unofficial].
    *   In each pass, render the primitives associated with the tile [S1].
    *   Use depth peeling to capture when rays re-enter the mesh, handling non-convexities [S2, S3, S4, unofficial].
    *   Only render the face farther away from the previous intersection point [S1].
5.  **Termination:** Terminate the depth peeling process for a tile [S1]. Termination can be automatically detected using hardware occlusion queries to check if any fragments were drawn in the current pass [S1].
6.  **Fragment Shader:** For each fragment in the active region, perform an intersection test for the viewing ray and the primitive (e.g., sphere) [S1]. Discard the fragment if there is no intersection [S1].

### Formulas
*   **Intersection Test:** The fragment shader performs an intersection test between the viewing ray and the primitive (e.g., sphere) [S1]. The specific mathematical formula for the ray-sphere intersection is not provided in the sources, but it is noted that this method runs much faster than using polygons for spheres [S1].
*   **Occlusion Query:** The GPU's occlusion query functionality is used to determine which effective spheres (or primitives) were drawn [S1]. If the occlusion query returns zero visible fragments, the primitive is culled [S1].

### Parameters
*   **Tile Size:**
    *   8x8 grid for 640x480 resolution [S1].
    *   16x16 grid for 1024x768 resolution [S1].
*   **Face Rendering:** Only the front or back face of a sphere is rendered, depending on which is farther from the previous intersection point [S1].

### Edge Cases and Pitfalls
*   **Non-Convex Meshes:** The method explicitly avoids the need for convexification algorithms, which are described as hard and currently unsolved problems for unstructured meshes [S2, S3, S4, unofficial].
*   **Imaginary Cells:** Unlike some other methods, this approach does not introduce imaginary cells to fill space caused by non-convexities [S2, S3, S4, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_scene(mesh_data_2d_texture, screen_width, screen_height):
    # 1. Tile Subdivision
    if screen_width == 640 and screen_height == 480:
        tile_size = 8
    elif screen_width == 1024 and screen_height == 768:
        tile_size = 16
    else:
        tile_size = 8 # Default or not given [G]
    num_tiles_x = screen_width // tile_size
    num_tiles_y = screen_height // tile_size

    for ty in range(num_tiles_y):
        for tx in range(num_tiles_x):
            # 2. Tile Culling/Intersection: Calculate which primitives intersect the tile's view frustum [S1]
            intersecting_primitives = []
            for prim in mesh_data_2d_texture.primitives:
                # Check if primitive bounding box overlaps tile screen region [G]
                if prim.bbox.min_x <= (tx + 1) * tile_size and prim.bbox.max_x >= tx * tile_size and \
                   prim.bbox.min_y <= (ty + 1) * tile_size and prim.bbox.max_y >= ty * tile_size:
                    intersecting_primitives.append(prim)

            # 3. Registration: Register intersecting primitives for rendering [S1]

            # 4. Depth Peeling Loop
            previous_depth = float('-inf') # [G]
            while True:
                # 5. Start Occlusion Query [S1]
                query_id = begin_occlusion_query()

                # 6. Render primitives with depth peeling [S1]
                # Disable depth buffer writes, render faces farther than previous_depth
                render_primitives(intersecting_primitives, previous_depth, mesh_data_2d_texture)

                # 7. End Occlusion Query [S1]
                visible_fragments = end_occlusion_query(query_id)

                # 8. Termination check [S1]
                if visible_fragments == 0:
                    break

                # 9. Update depth state [G]
                previous_depth = read_depth_buffer_max()

def fragment_shader(ray, primitive):
    # 10. Intersection Test [S1]
    hit = intersect_ray_sphere(ray, primitive)
    if not hit:
        discard_fragment()
        return
    # 11. Shade primitive [G]
    return shade_primitive(primitive, hit)

# Helper definitions
def begin_occlusion_query(): return "query_id" # [G] GPU occlusion query start
def end_occlusion_query(qid): return 0 # [G] GPU occlusion query end, returns fragment count
def read_depth_buffer_max(): return 1.0 # [G] Read max depth from framebuffer
def intersect_ray_sphere(ray, prim): return True # [G] Standard ray-sphere intersection math
def discard_fragment(): pass # [G] Fragment shader discard instruction
def shade_primitive(prim, hit): return (0.0, 0.0, 0.0) # [G] Standard shading computation
def render_primitives(prims, prev_depth, tex): pass # [G] GPU draw call with depth test > prev_depth
```

## Subtopics

### Depth Peeling
A technique to handle non-convex geometries by rendering layers of the scene from back to front [S2, S3, S4, unofficial]. It captures ray re-entry without convexification [S2, S3, S4, unofficial].

### Tile-Based Subdivision
A method to subdivide the screen into tiles to reduce fragment processing by only computing where required [S1][S2, S3, S4, unofficial].

### 2D Texture Mesh Representation
A compact and efficient way to store mesh data on the GPU, replacing 3D textures [S2, S3, S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** The use of 2D textures for mesh data is described as more compact and efficient than 3D textures [S2, S3, S4, unofficial].
*   **Measured Performance:** The method runs much faster than using polygons for spheres [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Handles non-convex meshes without convexification or imaginary cells; reduces fragment processing via tiling; efficient memory usage with 2D textures [S2, S3, S4, unofficial].
*   **Limitations:** Specific to spheres in the detailed example (metaballs) [S1]; generalization to other primitives is not detailed [G].
*   **When to use:** When rendering non-convex meshes on the GPU and needing to handle ray re-entry correctly [S2, S3, S4, unofficial].
*   **When not:** When convexification is acceptable or when the scene is convex [G].

## Background
The method was proposed by Bernardon et al. [5] as an improved GPU-based ray caster [S2, S3, S4, unofficial]. It was developed concurrently with a similar depth-peeling approach by Weiler and colleagues [67] [S2, S3, S4, unofficial]. The work is part of the broader field of GPU-based volume rendering of unstructured grids [S2, S3, S4, unofficial].

## Sources
[S1] GPU‐based Fast Ray Casting for a Large Number of Metaballs, https://doi.org/10.1111/j.1467-8659.2008.01132.x, fetched 2026-11-01
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
