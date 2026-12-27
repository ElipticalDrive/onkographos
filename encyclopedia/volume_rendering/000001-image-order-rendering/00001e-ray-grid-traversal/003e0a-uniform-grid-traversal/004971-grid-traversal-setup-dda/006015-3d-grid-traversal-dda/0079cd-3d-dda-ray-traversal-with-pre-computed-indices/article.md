# 3D-DDA Ray Traversal with Pre-computed Indices

Also called: 3D-DDA with Pre-computed Indices, Uniform Grid Ray Traversal

## Overview
This method implements ray tracing on a Uniform Grid using a 3D Digital Differential Analyzer (3D-DDA) to traverse cells and access cell-primitive lists via pre-computed buffer start indices and sizes [S1, unofficial]. It separates the rendering pipeline into distinct passes for primary traversal, shadow testing, and shading to achieve performance gains over monolithic shader implementations [S1, unofficial]. Unlike hierarchical structures like kd-trees, this approach avoids per-ray traversal stacks, making it highly suitable for GPU implementation [S1, unofficial].

## How it works
The algorithm consists of three primary rendering passes, each executed by a separate fragment shader [S1, unofficial]. It relies on a Uniform Grid where cell contents are accessed via pre-computed values per ray [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Primary ray origin and direction (for Step 1) [S1, unofficial].
    *   Grid bounding box [S1, unofficial].
    *   Pre-computed values per ray for traversal [S1, unofficial].
    *   Triangle data (vertices, normals, texture coordinates, materials) [S1, unofficial].
    *   Hit information buffer from previous steps (for Steps 2 and 3) [S1, unofficial].
    *   Direction to global point light (for Step 2) [S1, unofficial].
*   **Outputs:**
    *   Final color image (after Step 3) [S1, unofficial].
    *   Intermediate Hit Information Buffer (after Steps 1 and 2) [S1, unofficial].

### Data Structures
**Hit Information Buffer**
An off-screen buffer storing per-texel data for each pixel [S1, unofficial].
*   `triangle_id`: Integer ID of the intersected triangle [S1, unofficial].
*   `u`, `v`: Barycentric coordinates of the intersection point [S1, unofficial].
*   `hit_distance`: Distance from the ray origin to the intersection point [S1, unofficial].
*   *Invalid Values:* If no intersection is found, invalid values are written to these fields [S1, unofficial].

### Steps

#### Step 1: Primary Ray Traversal and Intersection
1.  **Initialize Rays:** For each pixel, generate the primary ray origin and direction based on camera parameters [S1, unofficial].
2.  **Bounding Box Check:** Test if the ray intersects the Uniform Grid's bounding box [S1, unofficial].
    *   If no intersection, output invalid values to the Hit Information Buffer and terminate for this pixel [S1, unofficial].
    *   If intersection, proceed to traversal [S1, unofficial].
3.  **3D-DDA Traversal:** Use the 3D-DDA algorithm to step through the grid cells along the ray path [S1, unofficial].
    *   The traversal relies on pre-computed values per ray to determine cell transitions efficiently [S1, unofficial].
    *   Access the cell-primitive list using pre-computed buffer start indices and sizes for the current cell [S1, unofficial].
4.  **Intersection Test:** For each primitive in the visited cells, test for intersection with the ray [S1, unofficial].
5.  **Store Hit:** Identify the nearest intersection and store the `triangle_id`, barycentric coordinates $(u, v)$, and `hit_distance` in the Hit Information Buffer [S1, unofficial].

#### Step 2: Shadow Ray Traversal and Intersection
1.  **Read Hit Info:** Retrieve the hit information from the buffer produced in Step 1 [S1, unofficial].
2.  **Compute Shadow Ray:**
    *   Origin: The primary hit position (derived from `hit_distance` and primary ray direction) [S1, unofficial].
    *   Direction: Vector from the hit position to the global point light source [S1, unofficial].
3.  **Traverse:** Perform 3D-DDA traversal for the shadow ray through the Uniform Grid [S1, unofficial].
4.  **Test Occlusion:** Check for intersections with primitives using an optimized procedure that computes minimal information to determine if the point is in shadow [S1, unofficial].
5.  **Update Buffer:**
    *   If the shadow ray hits a primitive, the hit is considered shadowed [S1, unofficial].
    *   Mark the hit by setting the `triangle_id` to a negative value in the Hit Information Buffer [S1, unofficial].
    *   If no hit, the `triangle_id` remains positive or unchanged [S1, unofficial].

#### Step 3: Shading Computations
1.  **Read Hit Info:** Retrieve the final hit information from the buffer (post-Step 2) [S1, unofficial].
2.  **Attribute Interpolation:**
    *   Use the `triangle_id` to fetch triangle data (normals, texture coordinates, materials) [S1, unofficial].
    *   Use the barycentric coordinates $(u, v)$ to interpolate per-vertex attributes (e.g., normals, texture coordinates) [S1, unofficial].
3.  **Position Evaluation:** Use the `hit_distance` to evaluate the exact hit position in world space [S1, unofficial].
4.  **Illumination:** Compute the final color using the Phong illumination model, incorporating shadow status (negative `triangle_id` implies shadow) [S1, unofficial].

#### Optional: Reflections
To support reflective materials, the algorithm can be re-used in additional rendering passes [S1, unofficial].
1.  **Ray Generation:** Instead of initializing rays from view information, Step 1 reads the primary hits from the current frame to generate reflection rays [S1, unofficial].
2.  **Re-use Pipeline:** Execute Steps 1, 2, and 3 for these reflection rays [S1, unofficial].
3.  **Blending:** Modulate the final color values with the original ones using an OpenGL blend operation [S1, unofficial].
4.  **Iteration:** This process can be repeated for multiple levels of reflections [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def step1_primary_traversal(ray_origin, ray_direction, grid_bbox, grid_dims, cell_size, cell_primitives):
    if not _ray_box_intersect(ray_origin, ray_direction, grid_bbox):
        return {'triangle_id': -1, 'u': 0.0, 'v': 0.0, 'hit_distance': float('inf')}

    current_cell = [_get_cell_coord(ray_origin[i], cell_size) for i in range(3)]
    t_max = [0.0, 0.0, 0.0]
    step = [0, 0, 0]
    t_delta = [0.0, 0.0, 0.0]
    _init_dda(ray_origin, ray_direction, current_cell, cell_size, t_max, step, t_delta)

    min_hit_dist = float('inf')
    hit_info = None

    while _in_bounds(current_cell, grid_dims):
        primitives = cell_primitives.get(tuple(current_cell), [])
        for prim in primitives:
            hit_dist, u, v = _intersect_triangle(ray_origin, ray_direction, prim)
            if hit_dist is not None and hit_dist < min_hit_dist:
                min_hit_dist = hit_dist
                hit_info = {'triangle_id': prim.id, 'u': u, 'v': v, 'hit_distance': hit_dist}

        if t_max[0] < t_max[1]:
            if t_max[0] < t_max[2]:
                current_cell[0] += step[0]; t_max[0] += t_delta[0]
            else:
                current_cell[2] += step[2]; t_max[2] += t_delta[2]
        else:
            if t_max[1] < t_max[2]:
                current_cell[1] += step[1]; t_max[1] += t_delta[1]
            else:
                current_cell[2] += step[2]; t_max[2] += t_delta[2]

    if hit_info is None:
        return {'triangle_id': -1, 'u': 0.0, 'v': 0.0, 'hit_distance': float('inf')}
    return hit_info

def step2_shadow_traversal(hit_info, light_direction, grid_bbox, grid_dims, cell_size, cell_primitives):
    if hit_info['triangle_id'] == -1:
        return hit_info

    shadow_origin = (hit_info['ray_origin'][0] + hit_info['hit_distance'] * hit_info['ray_direction'][0],
                     hit_info['ray_origin'][1] + hit_info['hit_distance'] * hit_info['ray_direction'][1],
                     hit_info['ray_origin'][2] + hit_info['hit_distance'] * hit_info['ray_direction'][2])
    shadow_direction = _normalize(light_direction)

    is_shadowed = _ray_traverses_obstacle(shadow_origin, shadow_direction, grid_bbox, grid_dims, cell_size, cell_primitives)

    if is_shadowed:
        hit_info['triangle_id'] = -hit_info['triangle_id']

    return hit_info

def step3_shading(hit_info, cell_primitives, light_direction):
    if hit_info['triangle_id'] == -1:
        return (0.0, 0.0, 0.0)

    tri_id = abs(hit_info['triangle_id'])
    is_shadowed = hit_info['triangle_id'] < 0

    triangle = cell_primitives.get(tri_id, None)
    if triangle is None:
        return (0.0, 0.0, 0.0)

    normal = _interpolate_attribute(triangle.normals, hit_info['u'], hit_info['v'])
    tex_coord = _interpolate_attribute(triangle.tex_coords, hit_info['u'], hit_info['v'])
    hit_position = (hit_info['ray_origin'][0] + hit_info['hit_distance'] * hit_info['ray_direction'][0],
                    hit_info['ray_origin'][1] + hit_info['hit_distance'] * hit_info['ray_direction'][1],
                    hit_info['ray_origin'][2] + hit_info['hit_distance'] * hit_info['ray_direction'][2])

    # Phong illumination model [G]
    diffuse = max(0.0, _dot(normal, light_direction))
    color = (1.0, 1.0, 1.0) if not is_shadowed else (0.2, 0.2, 0.2)
    return color

def _ray_box_intersect(origin, direction, bbox):
    t_min = [(bbox.min[i] - origin[i]) / direction[i] for i in range(3)]
    t_max = [(bbox.max[i] - origin[i]) / direction[i] for i in range(3)]
    t_min = [min(t_min[i], t_max[i]) for i in range(3)]
    t_max = [max(t_min[i], t_max[i]) for i in range(3)]
    return max(t_min) <= min(t_max)

def _get_cell_coord(point, cell_size):
    return [int(point[i] / cell_size) for i in range(3)]

def _init_dda(origin, direction, cell, cell_size, t_max, step, t_delta):
    for i in range(3):
        if direction[i] == 0:
            t_delta[i] = float('inf')
            step[i] = 0
            t_max[i] = float('inf')
        else:
            t_delta[i] = cell_size / abs(direction[i])
            step[i] = 1 if direction[i] > 0 else -1
            boundary = (cell[i] + 1) * cell_size if step[i] > 0 else cell[i] * cell_size
            t_max[i] = (boundary - origin[i]) / direction[i]

def _in_bounds(cell, dims):
    return all(0 <= c < d for c, d in zip(cell, dims))

def _intersect_triangle(origin, direction, tri):
    e1 = (tri.v1[0] - tri.v0[0], tri.v1[1] - tri.v0[1], tri.v1[2] - tri.v0[2])
    e2 = (tri.v2[0] - tri.v0[0], tri.v2[1] - tri.v0[1], tri.v2[2] - tri.v0[2])
    h = (direction[1]*e2[2] - direction[2]*e2[1], direction[2]*e2[0] - direction[0]*e2[2], direction[0]*e2[1] - direction[1]*e2[0])
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if a < 0.000001: return None
    f = 1.0 / a
    s = (origin[0] - tri.v0[0], origin[1] - tri.v0[1], origin[2] - tri.v0[2])
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return None
    q = (s[0]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0])
    v = f * (direction[0]*q[0] + direction[1]*q[1] + direction[2]*q[2])
    if v < 0.0 or u + v > 1.0: return None
    t = f * (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])
    if t > 0.000001: return (t, u, v)
    return None

def _ray_traverses_obstacle(origin, direction, bbox, dims, cell_size, cell_primitives):
    if not _ray_box_intersect(origin, direction, bbox): return False
    cell = [_get_cell_coord(origin[i], cell_size) for i in range(3)]
    t_max = [0.0, 0.0, 0.0]
    step = [0, 0, 0]
    t_delta = [0.0, 0.0, 0.0]
    _init_dda(origin, direction, cell, cell_size, t_max, step, t_delta)
    while _in_bounds(cell, dims):
        primitives = cell_primitives.get(tuple(cell), [])
        for prim in primitives:
            hit_dist, _, _ = _intersect_triangle(origin, direction, prim)
            if hit_dist is not None and hit_dist > 0.000001: return True
        if t_max[0] < t_max[1]:
            if t_max[0] < t_max[2]: cell[0] += step[0]; t_max[0] += t_delta[0]
            else: cell[2] += step[2]; t_max[2] += t_delta[2]
        else:
            if t_max[1] < t_max[2]: cell[1] += step[1]; t_max[1] += t_delta[1]
            else: cell[2] += step[2]; t_max[2] += t_delta[2]
    return False

def _interpolate_attribute(attr, u, v):
    return (attr[0] * (1 - u - v), attr[1] * u, attr[2] * v)
```

### Parameters and Edge Cases
*   **Pre-computed Values:** The efficiency of the method depends on the pre-computed values per ray for traversal [S1, unofficial].
*   **Invalid Values:** Proper handling of invalid values (no hit) is required in all steps to prevent artifacts [S1, unofficial].
*   **Shadow Marking:** The use of negative triangle IDs to indicate shadowing requires careful handling in Step 3 to retrieve the correct triangle data using the absolute value [S1, unofficial].
*   **Reflections:** Iterative reflection passes can lead to increased computational cost [S1, unofficial].

## Operating characteristics
*   **Performance:** Separating traversal/intersection from shading performs up to two times faster than a single monolithic fragment shader encoding all routines [S1, unofficial].
*   **Memory:** Requires no per-ray traversal stack, unlike kd-trees, reducing memory overhead per ray [S1, unofficial].
*   **Hardware:** Implemented entirely using GLSL shaders, making it favorable for GPU implementation [S1, unofficial].
*   **Limitations:** The method assumes a Uniform Grid [S1, unofficial].

## Background
The 3D-DDA grid traversal algorithm is based on the work of Amanatides and Woo (1987) [S1, unofficial]. It was implemented as part of a GPU-accelerated ray tracing system using Uniform Grids [S1, unofficial]. The approach was verified experimentally to outperform monolithic shader implementations [S1, unofficial].

## Sources
[S1] GPU-Accelerated Uniform Grid Construction for Ray ..., https://bib-di.inf.puc-rio.br/ftp/pub/docs/techreports/09_14_ivson.pdf, fetched 2026-10-25 (unofficial)
