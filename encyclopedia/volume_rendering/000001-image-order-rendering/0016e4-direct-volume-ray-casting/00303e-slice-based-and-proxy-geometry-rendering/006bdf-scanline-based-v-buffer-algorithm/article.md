# Scanline-Based V-Buffer Algorithm

Also called: Polygon-based Raycasting, Sequential Scanline V-Buffer

## Overview
The Scanline-Based V-Buffer Algorithm is a sequential volume rendering method that converts volumetric data into a set of polygons (triangles) and uses a scanline-based approach with a V-Buffer (a linked list of polygons per pixel) to determine ray intersections and perform compositing [S1, unofficial]. It differs from standard Z-Buffer techniques by maintaining a linked list of all intersecting polygons for compositing rather than discarding them via depth testing, and it avoids the intensive pixel merging and strict back/front ordering constraints of projection algorithms [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A volumetric dataset converted into a set of distinct triangles (e.g., by converting tetrahedrals or hexahedrals) [S1, unofficial]. A camera position and viewing direction [G]. A transfer function mapping scalar values to color and opacity [S1, unofficial].
*   **Output**: A 2D image where each pixel contains the composited color and accumulated opacity [S1, unofficial].

**Data Structures**
*   **Triangle List**: A collection of triangles converted from the volumetric data, where each vertex holds 3D coordinates and an associated scalar data value [S1, unofficial].
*   **V-Buffer**: For each pixel $(x, y)$, a linked list storing the intersection points of active polygons with the ray passing through that pixel, ordered front-to-back [S1, unofficial].
*   **Active Polygon List**: A structure tracking polygons that intersect the current scanline, allowing incremental updates as the scanline moves [S1, unofficial].

**Steps**
1.  **Polygon Conversion**: Convert the volumetric data set into a set of polygons (specifically triangles) by connecting data points (e.g., converting tetrahedrals or hexahedrals) [S1, unofficial]. This step is performed once and the polygonal representation is reused [S1, unofficial].
2.  **Scanline Rasterization**: Iterate through the image scanline by scanline [S1, unofficial]. For each scanline, maintain a linked list of active polygons [S1, unofficial]. Update this list incrementally as the scanline moves from one line to the next, performing insertions and deletions of polygons that enter or leave the scanline [S1, unofficial].
3.  **Intersection Calculation**: For each pixel in the current scanline, shoot a ray and determine the list of polygon intersections in front-to-back order [S1, unofficial]. The location of each intersection is determined by intersecting the ray with the planes of the active polygons [S1, unofficial].
4.  **Sampling**: For a single pixel, iterate through the sorted list of intersections [S1, unofficial]. Take samples between each pair of consecutive triangles [S1, unofficial]. The sampling point is typically the midpoint of the ray segment between two consecutive intersection points [S1, unofficial].
5.  **Interpolation**: Compute the scalar value at the sampling point by interpolating the scalar values at the end points (vertices) of the intersected triangles [S1, unofficial]. The source specifies using Inverse Distance Interpolation, though Trilinear interpolation is also mentioned as an alternative [S1, unofficial].
    *   Let the scalar values at the vertices of the relevant geometry be $v_1, v_2, \dots, v_k$ [S1, unofficial].
    *   Let the distances from the sampling point to these vertices be $d_1, d_2, \dots, d_k$ [S1, unofficial].
    *   The interpolated value $V_{sample}$ is calculated as:
        $$ V_{sample} = \frac{\sum_{i=1}^{k} \frac{v_i}{d_i}}{\sum_{i=1}^{k} \frac{1}{d_i}} $$
    *   Note: If $d_i = 0$, the vertex value is used directly or handled via a limit case [G].
6.  **Classification**: Map the interpolated scalar value $V_{sample}$ to color $\mathbf{c}$ and opacity $\alpha$ using a transfer function [S1, unofficial].
7.  **Compositing**: Composite the sampled color and opacity into the pixel color using the front-to-back volume rendering equation, as defined in the parent article [Direct volume ray casting](19-direct-volume-ray-casting.md) [S1, unofficial].

**Pitfalls and Edge Cases**
*   **Invalid Sampling Geometry**: Sampling is prohibited or invalid if two consecutive triangles in the intersection list share only an external face (6 points) or only a single point (5 points) [S1, unofficial]. Valid sampling requires the triangles to share an edge (4 points) or be internal faces [S1, unofficial]. If the number of unique vertices defining the space between two consecutive triangles is 6 (external faces) or 5 (single point shared), the sampling step must be skipped or handled specially [S1, unofficial].
*   **Ordering**: The intersection list must be strictly ordered front-to-back to ensure correct compositing [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scanline_vbuffer_render(triangles, image_width, image_height, camera, transfer_function):
    """
    Renders a volume using the Scanline-Based V-Buffer Algorithm.
    
    Args:
        triangles: List of Triangle objects. Each Triangle has vertices [v1, v2, v3].
                   Each Vertex has position (x, y, z) and scalar value 'val'.
        image_width, image_height: Dimensions of the output image.
        camera: Object with method get_ray(x, y) returning ray origin and direction.
        transfer_function: Function mapping scalar value to (color, opacity).
        
    Returns:
        image: 2D array of composited colors.
        alpha_image: 2D array of accumulated opacities.
    """
    # Initialize output buffers [G]
    image = [[0.0, 0.0, 0.0] for _ in range(image_height)]
    alpha_image = [[0.0] * image_width for _ in range(image_height)]
    
    # Pre-process triangles if necessary (e.g., ensure planar, store scalar values at vertices)
    # This step is assumed to be done once before rendering [S1, unofficial]
    for tri in triangles:
        for vertex in tri.vertices:
            assert hasattr(vertex, 'val'), "Vertices must have scalar values"

    # Iterate over scanlines [S1, unofficial]
    for y in range(image_height):
        # Update active polygon list for the current scanline incrementally [S1, unofficial]
        active_triangles = get_active_triangles_for_scanline(y, triangles)
        
        # Iterate over pixels in the scanline [S1, unofficial]
        for x in range(image_width):
            # Get ray for this pixel [G]
            ray_origin, ray_direction = camera.get_ray(x, y)
            
            # Find intersections with active triangles [S1, unofficial]
            intersections = []
            for tri in active_triangles:
                hit = intersect_ray_triangle(ray_origin, ray_direction, tri)
                if hit is not None:
                    intersections.append(hit)
            
            # Sort intersections by distance t (front-to-back) [S1, unofficial]
            intersections.sort(key=lambda item: item[2])
            
            # Initialize compositing state for this pixel [G]
            acc_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            
            # Iterate through intersections to sample between consecutive triangles [S1, unofficial]
            for i in range(len(intersections) - 1):
                p1, tri1, t1 = intersections[i]
                p2, tri2, t2 = intersections[i+1]
                
                # Check validity of sampling between these two triangles [S1, unofficial]
                if not is_valid_sampling_pair(tri1, tri2):
                    continue
                
                # Calculate sampling point (midpoint) [S1, unofficial]
                t_sample = (t1 + t2) / 2.0
                sample_point = [ray_origin[j] + ray_direction[j] * t_sample for j in range(3)]
                
                # Interpolate scalar value at sample_point [S1, unofficial]
                vertices = get_relevant_vertices(tri1, tri2)
                scalar_val = inverse_distance_interpolation(sample_point, vertices)
                
                # Map to color and opacity [S1, unofficial]
                color, opacity = transfer_function(scalar_val)
                
                # Composite [G]
                weight = (1.0 - acc_alpha) * opacity
                acc_color[0] += weight * color[0]
                acc_color[1] += weight * color[1]
                acc_color[2] += weight * color[2]
                acc_alpha += weight
                
                # Early termination if fully opaque [G]
                if acc_alpha >= 1.0:
                    break
            
            image[y][x] = acc_color
            alpha_image[y][x] = acc_alpha

    return image, alpha_image

def get_active_triangles_for_scanline(y, triangles):
    """Filters triangles that intersect the current scanline y-range [G]."""
    active = []
    for tri in triangles:
        min_y = min(v.pos[1] for v in tri.vertices)
        max_y = max(v.pos[1] for v in tri.vertices)
        if min_y <= y <= max_y:
            active.append(tri)
    return active

def intersect_ray_triangle(ray_origin, ray_direction, tri):
    """Standard ray-triangle intersection returning (point, triangle, t) or None [G]."""
    v0, v1, v2 = tri.vertices[0].pos, tri.vertices[1].pos, tri.vertices[2].pos
    e1 = [v1[i] - v0[i] for i in range(3)]
    e2 = [v2[i] - v0[i] for i in range(3)]
    h = [ray_direction[1]*e2[2] - ray_direction[2]*e2[1],
         ray_direction[2]*e2[0] - ray_direction[0]*e2[2],
         ray_direction[0]*e2[1] - ray_direction[1]*e2[0]]
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if a < 1e-9: return None
    f = 1.0 / a
    s = [ray_origin[0]-v0[0], ray_origin[1]-v0[1], ray_origin[2]-v0[2]]
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return None
    q = [s[1]*e2[2] - s[2]*e2[1], s[2]*e2[0] - s[0]*e2[2], s[0]*e2[1] - s[1]*e2[0]]
    v = f * (ray_direction[0]*q[0] + ray_direction[1]*q[1] + ray_direction[2]*q[2])
    if v < 0.0 or u + v > 1.0: return None
    t = f * (e1[0]*q[0] + e1[1]*q[1] + e1[2]*q[2])
    if t < 1e-9: return None
    point = [ray_origin[i] + ray_direction[i]*t for i in range(3)]
    return (point, tri, t)

def is_valid_sampling_pair(tri1, tri2):
    """
    Checks if two consecutive triangles allow valid sampling.
    Valid: Share an edge (4 unique vertices) or are internal.
    Invalid: Share only a point (5 unique vertices) or external face (6 unique vertices) [S1, unofficial].
    """
    unique_vertices = set()
    for v in tri1.vertices:
        unique_vertices.add(id(v))
    for v in tri2.vertices:
        unique_vertices.add(id(v))
    
    num_unique = len(unique_vertices)
    if num_unique == 6: return False
    if num_unique == 5: return False
    if num_unique == 4: return True
    return True

def get_relevant_vertices(tri1, tri2):
    """Collects unique vertices from two triangles for interpolation [G]."""
    unique = set()
    for v in tri1.vertices: unique.add(v)
    for v in tri2.vertices: unique.add(v)
    return list(unique)

def inverse_distance_interpolation(point, vertices):
    """
    Computes scalar value at 'point' using Inverse Distance Interpolation
    from the scalar values of 'vertices' [S1, unofficial].
    """
    numerator = 0.0
    denominator = 0.0
    for v in vertices:
        dist_sq = sum((point[i] - v.pos[i])**2 for i in range(3))
        dist = dist_sq ** 0.5
        if dist < 1e-9: return v.val
        inv_dist = 1.0 / dist
        numerator += v.val * inv_dist
        denominator += inv_dist
    if denominator == 0: return 0.0
    return numerator / denominator
```

## Operating characteristics
*   **Time Complexity**: The algorithm is sequential and processes pixels scanline by scanline, leveraging scanline coherence to incrementally update the active polygon list [S1, unofficial].
*   **Memory Complexity**: Requires storage for the polygonal representation of the volume and the V-Buffer linked lists [S1, unofficial]. Memory usage scales with image resolution and the number of active intersections per pixel stored in the V-Buffer [S1, unofficial].
*   **Strengths**: High image quality due to raycasting nature [S1, unofficial]. Leverages scanline coherence for efficient intersection updates [S1, unofficial]. Avoids post-processing merging required by projection methods [S1, unofficial]. Allows easy application of parallel polygon rendering techniques [S1, unofficial].
*   **Limitations**: Sequential nature limits parallelization compared to pure GPU raycasting [G]. Requires preprocessing to convert volume to polygons [S1, unofficial]. Performance degrades with high triangle counts [G]. The validity check for sampling between triangles adds complexity [S1, unofficial].
*   **When to use**: When high-quality volume rendering is needed and the data can be efficiently converted to polygons [S1, unofficial]. Useful when multiple transfer functions need to be tested on the same view, as the polygonal structure and intersections are reused [S1, unofficial].
*   **When not to use**: For very large datasets where polygon conversion is prohibitive [G]. When real-time performance is critical and parallel GPU raycasting is available [G].

## Background
The Scanline-Based V-Buffer Algorithm was proposed as a sequential volume rendering approach that combines ideas from raycasting and projection methods [S1, unofficial]. It was introduced to address difficulties in parallelizing projection algorithms and to leverage the high quality of raycasting [S1, unofficial]. The algorithm uses a V-Buffer to maintain a linked list of polygons for compositing, similar to the Z-Buffer but without depth testing discarding [S1, unofficial].

## Sources
[S1] ;Г, ,1:. 'i f ,3 Ψ |'̂*i, ̂ t ѴУ t ̂ -.̂ 'j f'\ ' ‘'̂ '· îM. Vl ■I ·' !■' Í; 1 ! é .1 li ifi; .· ̂'■ '’(■H ' ■'“' ’"ΐ ΐ'-ΐ ...., https://repository.bilkent.edu.tr/server/api/core/bitstreams/a7dc03c6-3640-4028-b1b3-d6296aa2d23c/content, fetched 2026-10-30 (unofficial)
