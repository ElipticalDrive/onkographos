# 3D-DDA Ray Traversal with Pre-computed Indices

Also called: 3D-DDA with Pre-computed Indices, Uniform Grid Ray Traversal

## Overview
This method implements ray tracing on a Uniform Grid using a 3D Digital Differential Analyzer (3D-DDA) to traverse cells and access pre-computed cell-primitive lists [S1, unofficial]. It separates the rendering pipeline into distinct passes for primary traversal, shadow testing, and shading to achieve performance gains over monolithic shader implementations [S1, unofficial]. Unlike hierarchical structures like kd-trees, this approach avoids per-ray traversal stacks, making it highly suitable for GPU implementation [S1, unofficial].

## How it works
The algorithm consists of three primary rendering passes, each executed by a separate fragment shader. It relies on a Uniform Grid where cell contents are accessed via pre-computed indices [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Primary ray origin and direction (for Step 1).
    *   Grid bounding box.
    *   Pre-computed buffer start indices and sizes for each cell (defining the cell-primitive lists) [S1, unofficial].
    *   Triangle data (vertices, normals, texture coordinates, materials) [S1, unofficial].
    *   Hit information buffer from previous steps (for Steps 2 and 3).
    *   Light position (for Step 2).
*   **Outputs:**
    *   Final color image (after Step 3).
    *   Intermediate Hit Information Buffer (after Step 1 and 2).

### Data Structures
**Hit Information Buffer**
An off-screen buffer storing per-texel data for each pixel.
*   `triangle_id`: Integer ID of the intersected triangle.
*   `u`, `v`: Barycentric coordinates of the intersection point.
*   `hit_distance`: Distance from the ray origin to the intersection point.
*   *Invalid Values:* If no intersection is found, invalid values are written to these fields [S1, unofficial].

### Steps

#### Step 1: Primary Ray Traversal and Intersection
1.  **Initialize Rays:** For each pixel, generate the primary ray origin and direction based on camera parameters [S1, unofficial].
2.  **Bounding Box Check:** Test if the ray intersects the Uniform Grid's bounding box.
    *   If no intersection, output invalid values to the Hit Information Buffer and terminate for this pixel.
    *   If intersection, proceed to traversal [S1, unofficial].
3.  **3D-DDA Traversal:** Use the 3D-DDA algorithm to step through the grid cells along the ray path.
    *   The traversal relies on pre-computed values per ray to determine cell transitions efficiently [S1, unofficial].
    *   For each visited cell, access the associated primitive list using the pre-computed buffer start indices and sizes [S1, unofficial].
4.  **Intersection Test:** For each primitive in the visited cells, test for intersection with the ray.
5.  **Store Hit:** Identify the nearest intersection. Store the `triangle_id`, barycentric coordinates $(u, v)$, and `hit_distance` in the Hit Information Buffer [S1, unofficial].

#### Step 2: Shadow Ray Traversal and Intersection
1.  **Read Hit Info:** Retrieve the hit information from the buffer produced in Step 1.
2.  **Compute Shadow Ray:**
    *   Origin: The primary hit position (derived from `hit_distance` and primary ray direction).
    *   Direction: Vector from the hit position to the global point light source [S1, unofficial].
3.  **Traverse:** Perform 3D-DDA traversal for the shadow ray through the Uniform Grid.
4.  **Test Occlusion:** Check for intersections with primitives. The procedure computes minimal information to determine if the point is in shadow [S1, unofficial].
5.  **Update Buffer:**
    *   If the shadow ray hits a primitive, the hit is considered shadowed.
    *   Mark the hit by setting the `triangle_id` to a negative value in the Hit Information Buffer.
    *   If no hit, the `triangle_id` remains positive (or unchanged) [S1, unofficial].

#### Step 3: Shading Computations
1.  **Read Hit Info:** Retrieve the final hit information from the buffer (post-Step 2).
2.  **Attribute Interpolation:**
    *   Use the `triangle_id` to fetch triangle data (normals, texture coordinates, materials) [S1, unofficial].
    *   Use the barycentric coordinates $(u, v)$ to interpolate per-vertex attributes (e.g., normals, texture coordinates) [S1, unofficial].
3.  **Position Evaluation:** Use the `hit_distance` to evaluate the exact hit position in world space [S1, unofficial].
4.  **Illumination:** Compute the final color using the Phong illumination model, incorporating shadow status (negative `triangle_id` implies shadow) [S1, unofficial].

#### Optional: Reflections
To support reflective materials, the algorithm can be re-used in additional rendering passes.
1.  **Ray Generation:** Instead of initializing rays from view information, Step 1 reads the primary hits from the current frame to generate reflection rays [S1, unofficial].
2.  **Re-use Pipeline:** Execute Steps 1, 2, and 3 for these reflection rays.
3.  **Blending:** Modulate the final color values with the original ones using an OpenGL blend operation [S1, unofficial].
4.  **Iteration:** This process can be repeated for multiple levels of reflections [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Step 1: Primary Ray Traversal
def step1_primary_traversal(pixel_coord, camera_ray_origin, camera_ray_direction, grid_bbox, grid_cells, cell_primitives):
    # Check intersection with grid bounding box
    if not ray_box_intersect(camera_ray_origin, camera_ray_direction, grid_bbox):
        return {
            'triangle_id': INVALID_ID,
            'u': 0.0,
            'v': 0.0,
            'hit_distance': INVALID_DIST
        }

    # Initialize 3D-DDA
    current_cell = get_cell_at_origin(camera_ray_origin, grid_cells)
    t_max_x, t_max_y, t_max_z = compute_initial_t_max(camera_ray_origin, current_cell, grid_cells)
    step_x, step_y, step_z = compute_step_direction(camera_ray_direction, grid_cells)
    t_delta_x, t_delta_y, t_delta_z = compute_t_delta(camera_ray_direction, grid_cells)

    min_hit_dist = INFINITY
    hit_info = None

    # Traverse grid cells
    while current_cell is within grid bounds:
        # Access pre-computed primitive list for current cell
        primitives = get_primitives_for_cell(current_cell, cell_primitives)

        # Test intersection with all primitives in the cell
        for prim in primitives:
            hit_dist, u, v = intersect_ray_triangle(camera_ray_origin, camera_ray_direction, prim)
            if hit_dist is not None and hit_dist < min_hit_dist:
                min_hit_dist = hit_dist
                hit_info = {
                    'triangle_id': prim.id,
                    'u': u,
                    'v': v,
                    'hit_distance': hit_dist
                }

        # Advance DDA to next cell
        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                current_cell += step_x
                t_max_x += t_delta_x
            else:
                current_cell += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                current_cell += step_y
                t_max_y += t_delta_y
            else:
                current_cell += step_z
                t_max_z += t_delta_z

    if hit_info is None:
        return {
            'triangle_id': INVALID_ID,
            'u': 0.0,
            'v': 0.0,
            'hit_distance': INVALID_DIST
        }

    return hit_info

# Step 2: Shadow Ray Traversal
def step2_shadow_traversal(hit_info, light_position, grid_bbox, grid_cells, cell_primitives):
    if hit_info['triangle_id'] == INVALID_ID:
        return hit_info

    # Compute shadow ray origin and direction
    shadow_origin = compute_hit_position(hit_info)
    shadow_direction = normalize(light_position - shadow_origin)

    # Perform traversal and intersection test
    # Optimized to return minimal info (just occlusion status)
    is_shadowed = ray_traverses_obstacle(shadow_origin, shadow_direction, grid_bbox, grid_cells, cell_primitives)

    if is_shadowed:
        hit_info['triangle_id'] = -hit_info['triangle_id'] # Mark as shadowed

    return hit_info

# Step 3: Shading
def step3_shading(hit_info, grid_cells, cell_primitives):
    if hit_info['triangle_id'] == INVALID_ID:
        return BACKGROUND_COLOR

    tri_id = abs(hit_info['triangle_id'])
    is_shadowed = hit_info['triangle_id'] < 0

    # Fetch triangle data
    triangle = get_triangle(tri_id, cell_primitives)

    # Interpolate attributes
    normal = interpolate_attribute(triangle.normals, hit_info['u'], hit_info['v'])
    tex_coord = interpolate_attribute(triangle.tex_coords, hit_info['u'], hit_info['v'])

    # Evaluate hit position
    hit_position = compute_hit_position(hit_info)

    # Compute Phong illumination
    color = compute_phong_model(hit_position, normal, tex_coord, triangle.material, light_position, is_shadowed)

    return color
```

### Parameters and Edge Cases
*   **Pre-computed Indices:** The efficiency of the method depends on the pre-computed buffer start indices and sizes for each cell. These must be correctly aligned with the cell-primitive lists [S1, unofficial].
*   **Invalid Values:** Proper handling of invalid values (no hit) is required in all steps to prevent artifacts [S1, unofficial].
*   **Shadow Marking:** The use of negative triangle IDs to indicate shadowing requires careful handling in Step 3 to retrieve the correct triangle data using the absolute value [S1, unofficial].
*   **Reflections:** Iterative reflection passes can lead to increased computational cost. The number of iterations is typically limited by performance constraints [S1, unofficial].

## Operating characteristics
*   **Performance:** Separating traversal/intersection from shading performs up to two times faster than a single monolithic fragment shader encoding all routines [S1, unofficial].
*   **Memory:** Requires no per-ray traversal stack, unlike kd-trees, reducing memory overhead per ray [S1, unofficial].
*   **Hardware:** Implemented entirely using GLSL shaders, making it favorable for GPU implementation [S1, unofficial].
*   **Limitations:** The method assumes a Uniform Grid. Non-uniform grids may require different traversal strategies or grid subdivision [S1, unofficial].

## Background
The 3D-DDA grid traversal algorithm is based on the work of Amanatides and Woo (1987) [S1, unofficial]. It was implemented as part of a GPU-accelerated ray tracing system using Uniform Grids [S1, unofficial]. The approach was verified experimentally to outperform monolithic shader implementations [S1, unofficial].

## Sources
[S1] GPU-Accelerated Uniform Grid Construction for Ray ..., https://bib-di.inf.puc-rio.br/ftp/pub/docs/techreports/09_14_ivson.pdf, fetched 2026-10-25 (unofficial)
