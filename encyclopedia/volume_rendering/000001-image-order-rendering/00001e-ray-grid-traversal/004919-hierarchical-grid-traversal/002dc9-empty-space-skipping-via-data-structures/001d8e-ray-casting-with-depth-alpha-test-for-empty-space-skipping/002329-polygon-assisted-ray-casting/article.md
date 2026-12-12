# Polygon Assisted Ray Casting

Also called: Empty Space Skipping via Volumetric Clipping, Empty space skipping via the volumetric clipping, Hybrid Space Leaping with Graphics Hardware, PARC (Polygon Assisted Ray Casting), Volumetric clipping

## Overview
Polygon Assisted Ray Casting (PARC) is an object-order empty space skipping technique that uses a polyhedral representation of volumetric data to determine ray segment start and end points via Z-buffering, thereby avoiding volumetric traversal in empty space [S1, unofficial][S2, unofficial][S3, unofficial]. Unlike its parent method, [Ray Casting with Depth/Alpha Test for Empty Space Skipping](1537-ray-casting-with-depth-alpha-test-for-empty-space-skipping.md), which relies on the volume's internal alpha/depth tests to clip rays, PARC constructs an external geometric envelope around the data [S2, unofficial]. This allows it to skip rays entirely if they miss the envelope and to define precise entry/exit bounds using standard graphics hardware depth buffers [S3, unofficial]. It differs from [Impostor Depth Optimization](4434-impostor-depth-optimization.md) by using a continuous polyhedral mesh rather than discrete proxy images, providing a tighter fit for complex non-convex shapes when multiple segments are supported [S7, unofficial].

## How it works
**Inputs:**
*   A volumetric dataset.
*   A polyhedral representation (mesh) that completely contains the volumetric data [S1, unofficial][S4, unofficial].
*   Camera parameters (viewpoint, projection matrix) [G].
*   Ray origin and direction for each pixel [G].

**Outputs:**
*   For each pixel, a set of ray segment intervals $[d_{start}, d_{end}]$ within which volumetric sampling occurs [S1, unofficial][S4, unofficial].
*   Pixels with no intersection with the polyhedral envelope are marked as empty (no sampling) [S3, unofficial].

**Data Structures:**
*   **Polyhedral Mesh:** A set of triangles defining the envelope. The mesh must be chosen crudely enough to maintain ease of intersection [S1, unofficial][S5, book].
*   **Closest-Distance Z-Buffer:** An OpenGL frame buffer storing the minimum distance from the viewpoint to the front faces of the mesh for each pixel [S1, unofficial][S4, unofficial].
*   **Farthest-Distance Z-Buffer:** An OpenGL frame buffer storing the maximum distance from the viewpoint to the back faces of the mesh for each pixel [S1, unofficial][S4, unofficial].
*   **Segment List:** For each pixel, a list of valid ray segments. In basic implementations, this is a single segment $[d_{min}, d_{max}]$ [S1, unofficial]. Advanced implementations support up to 4 segments per pixel to handle non-convex meshes [S7, unofficial].

**Steps:**

1.  **Construct Polyhedral Envelope:** Create a polygonal representation that completely encloses all important regions of the volume [S6, book]. The mesh should be convex for simple implementations, but non-convex meshes are supported if multiple segments are tracked [S7, unofficial].

2.  **Render Closest-Distance Buffer:** Project the polygons twice using conventional graphics hardware to create two Z-buffers: a closest-distance Z-buffer and a farthest-distance Z-buffer [S4, unofficial]. For the closest buffer, render the front faces of the envelope using a depth test that keeps the minimum depth value (standard `LESS` operator) [S6, book]. Use a custom shader that outputs the distance from the viewpoint to the fragment position on the mesh surface into the color buffer [S7, unofficial].

3.  **Render Farthest-Distance Buffer:** Render the back faces of the envelope using a depth test that keeps the maximum depth value (`GREATER` operator) [S6, book]. Use the same distance-output shader.

4.  **Extract Ray Segments:** For each pixel, read the values $d_{min}$ and $d_{max}$ from the Closest-Distance and Farthest-Distance buffers, respectively [S1, unofficial]. If no depth information exists for a pixel, the ray does not intersect the volume; skip intersection calculations for that ray [S3, unofficial]. If the mesh is non-convex and multiple segments are supported, the buffers may contain multiple distance pairs identifying valid ray path segments [S7, unofficial].

5.  **Volumetric Ray Casting:** For each pixel, cast a ray from the viewpoint. Traverse the ray only within the segment(s) defined by the Z-buffer values [S2, unofficial][S3, unofficial]. Sample the volume texture and apply the transfer function within these bounds [S1, unofficial][S5, book].

6.  **Refinement (Optional):** For secondary rays (shadows, reflections), create additional Z-buffer projections from each light location or direction for each object to determine occlusion [S3, unofficial]. Use uniform space subdivision and bounding boxes to optimize these secondary rays [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def polygon_assisted_ray_casting(volume, mesh, camera, width, height):
    # Step 1: Render Closest-Distance Buffer
    closest_buffer = render_mesh_distances(mesh, camera, width, height, face_type='front', depth_op='min')
    
    # Step 2: Render Farthest-Distance Buffer
    farthest_buffer = render_mesh_distances(mesh, camera, width, height, face_type='back', depth_op='max')
    
    output_image = [[None] * width for _ in range(height)]
    
    for v in range(height):
        for u in range(width):
            # Step 3: Extract segments
            d_min = closest_buffer[v][u]
            d_max = farthest_buffer[v][u]
            
            # Check intersection
            if d_min is None or d_max is None or d_min >= d_max:
                output_image[v][u] = (0.0, 0.0, 0.0, 0.0)
                continue
            
            # Get ray
            ray_origin, ray_direction = camera.get_ray(u, v)
            
            # Step 4: Volumetric Ray Casting
            t = d_min
            t_end = d_max
            step = 1.0 / max(volume.resolution) # [G] Simplified step size calculation
            samples = []
            while t < t_end:
                pos = ray_origin + ray_direction * t
                val = sample_volume(volume, pos)
                samples.append(val)
                t += step
            
            output_image[v][u] = composite(samples)
            
    return output_image

def render_mesh_distances(mesh, camera, width, height, face_type, depth_op):
    buffer = [[None] * width for _ in range(height)]
    for v in range(height):
        for u in range(width):
            ray_origin, ray_direction = camera.get_ray(u, v)
            best_dist = None
            
            for tri in mesh.triangles:
                if face_type == 'front' and not is_front_face(tri, ray_direction): continue
                if face_type == 'back' and is_front_face(tri, ray_direction): continue
                
                dist = intersect_ray_triangle(ray_origin, ray_direction, tri)
                if dist is not None:
                    if depth_op == 'min':
                        if best_dist is None or dist < best_dist: best_dist = dist
                    else:
                        if best_dist is None or dist > best_dist: best_dist = dist
            buffer[v][u] = best_dist
    return buffer

def is_front_face(tri, ray_dir):
    # [G] Standard backface culling check
    normal = cross(tri.v1 - tri.v0, tri.v2 - tri.v0)
    return dot(normal, ray_dir) > 0

def intersect_ray_triangle(origin, direction, tri):
    # Möller–Trumbore algorithm
    v0, v1, v2 = tri.v0, tri.v1, tri.v2
    e1 = v1 - v0
    e2 = v2 - v0
    h = cross(direction, e2)
    a = dot(e1, h)
    if -0.00001 <= a <= 0.00001: return None
    f = 1.0 / a
    s = origin - v0
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0: return None
    q = cross(s, e1)
    v = f * dot(direction, q)
    if v < 0.0 or u + v > 1.0: return None
    t = f * dot(e2, q)
    return t if t > 0.00001 else None

def sample_volume(volume, pos):
    # [G] Standard trilinear interpolation
    return volume[pos.x][pos.y][pos.z]

def composite(samples):
    # [G] Front-to-back alpha blending
    color = (0.0, 0.0, 0.0, 0.0)
    for s in samples:
        color = blend(color, s)
    return color

def blend(c1, c2):
    return (c1.r + c2.r * c2.a * (1 - c1.a), c1.g + c2.g * c2.a * (1 - c1.a), c1.b + c2.b * c2.a * (1 - c1.a), c1.a + c2.a * (1 - c1.a))
```

**Parameters:**
*   **Polyhedral Representation:** Must completely contain the volume. Chosen crudely enough to maintain ease of intersection [S1, unofficial][S5, book].
*   **Depth Test Operators:** `LESS` for closest distance, `GREATER` for farthest distance [S6, book].

**Edge Cases and Pitfalls:**
*   **Non-Convex Meshes:** A single segment per pixel assumes convexity. For non-convex meshes, up to 4 segments per pixel may be required to correctly identify all entry/exit points [S7, unofficial].
*   **Precision:** Z-buffer precision limits the accuracy of the entry/exit points. Floating-point buffers or high-precision depth buffers are recommended [S7, unofficial].
*   **Mesh Construction:** The mesh must be a tight fit to be effective. A loose mesh results in unnecessary sampling; a too-tight mesh may clip valid volume data if not constructed carefully [S1, unofficial][S4, unofficial].
*   **Lighting:** For shadow rays, Z-buffers must be generated from each light source's perspective, increasing preprocessing cost [S3, unofficial].

## Subtopics

### [Occlusion Frustums](18276-occlusion-frustums.md)
Occlusion Frustums is an empty space skipping optimization for volume raycasting that reduces costly volume texture fetches by generating proxy geometry based on visibility information from previous frames. Unlike Polygon Assisted Ray Casting, which requires complex, data-dependent preprocessing and simplification, this method constructs simple pyramidal frustums on-the-fly using a first-hit image, allowing instant adaptation to transfer function changes without invalidation. It differs from point-based space leaping by operating in object space, eliminating the need for reprojection during view changes.

## Operating characteristics
*   **Time Complexity:** Preprocessing (mesh construction and Z-buffer rendering) is $O(N_{poly} \cdot W \cdot H)$ where $N_{poly}$ is the number of polygons and $W \times H$ is the image resolution, assuming software rasterization, or $O(N_{poly})$ with hardware acceleration. Ray casting is $O(N_{samples})$ where $N_{samples}$ is the number of samples within the clipped segments.
*   **Memory Complexity:** Requires storage for distance buffers per pixel, supporting up to 4 segments [S7, unofficial].
*   **Measured Performance:** PARC typically reduces the computation of primary rays by a factor of four [S3, unofficial].
*   **Strengths:**
    *   Leverages existing graphics hardware for intersection testing [S1, unofficial][S5, book].
    *   Effectively skips empty space for primary rays [S3, unofficial].
    *   Supports non-convex meshes with multiple segments [S7, unofficial].
*   **Limitations:**
    *   Requires a pre-constructed polyhedral mesh, which may be difficult to generate for complex or dynamic data [S1, unofficial].
    *   Mesh invalidation may be required if the volume data or transfer function changes significantly [S7, unofficial].
    *   Secondary rays (shadows, reflections) require additional Z-buffer passes from light perspectives, increasing complexity [S3, unofficial].
*   **When to Use:** Suitable for data where a good polyhedral approximation can be constructed, and interactive performance is critical [S1, unofficial][S4, unofficial].
*   **When Not to Use:** Unsuitable for highly dynamic data where mesh construction overhead outweighs the benefits, or for data with no clear geometric envelope [S1, unofficial].

## Background
Polygon Assisted Ray Casting (PARC) was introduced by Sobierajski in 1995 as a hybrid technique using graphics hardware to skip empty regions during software ray casting [S6, book]. It is part of the VolVis volume visualization system, which provides a multi-algorithm progressive refinement approach for interactivity [S1, unofficial][S4, unofficial]. The method was designed to address the high computational cost of direct volume rendering by utilizing the fast intersection capabilities of graphics hardware [S4, unofficial]. It has been extended to accelerate shadow rays for point and directional light sources [S3, unofficial].

## Sources
[S1] Overview of Volume Rendering, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] Volumetric Ray Tracing, https://www.cs.drexel.edu/~david/Classes/Papers/p11-sobierajski.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
[S5] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S6] Chapter 7 - Advanced Computer Graphics, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S7] GENERAL IMPLEMENTATION ASPECTS OF THE GPU- ..., http://sv-journal.org/2011-1/02/, fetched 2026-10-30 (unofficial)
