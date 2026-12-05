# Software Z-buffer Brick Projection

Also called: Projected z-value template, Template-based projection

## Overview
Software Z-buffer Brick Projection is a CPU-based method for determining ray-volume intersection regions in sparse voxel octrees by projecting a single representative brick per viewing direction to create a z-buffer footprint template [S1]. It solves the problem of integrating volume rendering into systems where off-screen OpenGL rendering (PBuffers) is unavailable or memory-constrained, such as high-resolution dual-display medical visualization setups [S1]. Unlike hardware-accelerated approaches, it avoids the overhead of `glReadPixels` and dedicated GPU memory buffers by exploiting the geometric regularity of octree bricks, achieving performance comparable to OpenGL implementations while remaining fully software-defined [S1].

## How it works
The method relies on the fact that all bricks at a specific octree level share the same relative geometry, allowing their projection footprint to be derived from a single template brick [S1].

**Inputs:**
- Octree structure with defined brick sizes [S1].
- Current viewing direction (camera position and orientation) [S1].
- Octree level $L$ for which the footprint is being computed [S1].

**Outputs:**
- A z-buffer template (array of z-values) representing the depth of the brick's projection for each screen pixel covered by the projection [S1].
- This template is used to determine which rays intersect the volume and where the entry points are located [S1].

**Data Structures:**
- **Z-buffer Template:** A 2D array of floating-point values, size $W \times H$ (screen resolution), where each element stores the z-component of the ray starting position (depth) where the brick surface intersects the ray [S1].
- **Brick Geometry:** Defined by its center and size; the template applies to all bricks of the same level via translation [S1].

**Steps:**
1. Project one brick per viewing direction for each octree level to generate a template of projected z-values representing the z-buffer footprint [S1].
2. Use the generated z-value template as a translation basis for all other bricks of the same octree level, as they share the same projection footprint [S1].
3. Render all possible entry bricks in front-to-back order using the projected z-value template to determine the final z-buffer footprint of the octree [S1].
4. Use the resulting z-buffer footprint to determine the rays-volume intersections, where the z-buffer directly contains the z-components of the ray starting positions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_z_buffer_template(brick_center, brick_size, view_matrix, screen_width, screen_height):
    """
    Projects a single brick per viewing direction to generate a z-buffer footprint template.
    Returns a 2D array of z-values representing the depth of the brick's projection.
    """
    z_buffer = [[float('inf')] * screen_width for _ in range(screen_height)]
    
    # [G] Generate brick vertices from center and size
    vertices = []
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            for dz in [-1, 1]:
                vertices.append((brick_center[0] + dx * brick_size[0] / 2,
                                 brick_center[1] + dy * brick_size[1] / 2,
                                 brick_center[2] + dz * brick_size[2] / 2))
    
    # [G] Project vertices to screen space using view matrix
    screen_vertices = []
    for v in vertices:
        projected = apply_view_projection(v, view_matrix)
        if projected[3] > 0:
            screen_vertices.append((projected[0] / projected[3], projected[1] / projected[3]))
    
    if not screen_vertices:
        return z_buffer

    min_x, max_x = min(v[0] for v in screen_vertices), max(v[0] for v in screen_vertices)
    min_y, max_y = min(v[1] for v in screen_vertices), max(v[1] for v in screen_vertices)

    for y in range(int(min_y), int(max_y) + 1):
        for x in range(int(min_x), int(max_x) + 1):
            if 0 <= x < screen_width and 0 <= y < screen_height:
                # [G] Compute ray for pixel and intersect with brick
                ray_origin, ray_dir = compute_ray_for_pixel(x, y, screen_width, screen_height)
                t_entry, t_exit = intersect_ray_brick(ray_origin, ray_dir, brick_center, brick_size)
                if t_entry is not None:
                    z_val = ray_origin[2] + t_entry * ray_dir[2]
                    if z_val < z_buffer[y][x]:
                        z_buffer[y][x] = z_val
    return z_buffer

def apply_view_projection(point, view_matrix):
    # [G] Standard 4x4 matrix-vector multiplication for perspective projection
    return (view_matrix[0]*point[0] + view_matrix[1]*point[1] + view_matrix[2]*point[2] + view_matrix[3],
            view_matrix[4]*point[0] + view_matrix[5]*point[1] + view_matrix[6]*point[2] + view_matrix[7],
            view_matrix[8]*point[0] + view_matrix[9]*point[1] + view_matrix[10]*point[2] + view_matrix[11],
            view_matrix[12]*point[0] + view_matrix[13]*point[1] + view_matrix[14]*point[2] + view_matrix[15])

def compute_ray_for_pixel(px, py, width, height):
    # [G] Standard ray generation from screen coordinates
    ndc_x = (2.0 * px / width) - 1.0
    ndc_y = 1.0 - (2.0 * py / height)
    return (0.0, 0.0, 0.0), (ndc_x, ndc_y, 1.0)

def intersect_ray_brick(origin, direction, center, size):
    # [G] Standard slab method for axis-aligned bounding box intersection
    tmin = (center[0] - size[0]/2 - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    tmax = (center[0] + size[0]/2 - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    if tmin > tmax: tmin, tmax = tmax, tmin
    tymin = (center[1] - size[1]/2 - origin[1]) / direction[1] if direction[1] != 0 else float('-inf')
    tymax = (center[1] + size[1]/2 - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    if tymin > tymax: tymin, tymax = tymax, tymin
    if tmin > tymax or tymin > tmax: return None, None
    if tymin > tmin: tmin = tymin
    if tymax < tmax: tmax = tymax
    tzmin = (center[2] - size[2]/2 - origin[2]) / direction[2] if direction[2] != 0 else float('-inf')
    tzmax = (center[2] + size[2]/2 - origin[2]) / direction[2] if direction[2] != 0 else float('inf')
    if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
    if tmin > tzmax or tzmin > tmax: return None, None
    if tzmin > tmin: tmin = tzmin
    return tmin, tmax
```

**Parameters:**
- **Screen Resolution:** The size of the z-buffer template [S1].
- **Octree Level:** The granularity of the bricks; the method is applied per level [S1].

**Edge Cases and Pitfalls:**
- **Memory Constraints:** On high-resolution dual-display setups, GPU memory may be fully occupied by display buffers, leaving no space for OpenGL PBuffers (which require ~8 MB for a 1024x1024 image) [S1]. This method avoids that constraint.
- **Granularity:** The method estimates intersections at the brick level; for finer detail, a cell invisibility cache is used to skip transparent cells down to 4x4x4 samples, as the octree may not go down to the cell level [S1].

## Subtopics

### [Sparse Octree Filtering with Node Map](2337-sparse-octree-filtering-with-node-map.md)
A sibling method that uses a node map for filtering, differing in its approach to managing sparse data density compared to the template-based projection of bricks.

## Operating characteristics
- **Time Complexity:** The costly projection operation is performed only once per viewing direction per octree level, making it as fast as the OpenGL implementation for the projection phase [S1]. Subsequent steps involve translating the template and updating the z-buffer, which is efficient due to the regular structure [S1].
- **Memory Complexity:** Requires $O(W \times H)$ memory for the z-buffer template, where $W$ and $H$ are screen dimensions [S1].
- **Performance:** Achieves performance comparable to hardware-accelerated OpenGL rendering because it eliminates the overhead of `glReadPixels` and off-screen buffer management [S1].
- **Strengths:** Works on any hardware without requiring specific OpenGL extensions (PBuffers); avoids GPU memory contention; efficient for large volumes where many bricks share the same projection footprint [S1].
- **Limitations:** Requires CPU computation for the initial projection; limited by the granularity of the octree (requires cell invisibility cache for fine details) [S1].
- **When to use:** Ideal for integrated visualization systems where GPU memory is constrained or unavailable for off-screen rendering, particularly in medical visualization with high-resolution displays [S1].

## Background
The method was developed as a software alternative to OpenGL-based rendering for volume raycasting of large data sets, specifically in the context of medical visualization [S1]. It addresses the limitations of PBuffers, which are not available on every graphics card and consume significant memory, conflicting with high-resolution dual-display setups [S1]. The approach builds on the idea of template-based projection, similar to work by Srinivasan et al. [S1]. It is part of a broader effort to create memory-efficient acceleration structures and techniques for CPU-based volume raycasting [S1].

## Sources
[S1] Memory efficient acceleration structures and techniques for CPU-based volume raycasting of large data, https://doi.org/10.1109/svvg.2004.8, fetched 2026-10-26
