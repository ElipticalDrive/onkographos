# Scanline-Based V-Buffer Algorithm

Also called: Polygon-based Raycasting, Sequential Scanline V-Buffer

## Overview
The Scanline-Based V-Buffer Algorithm is a sequential volume rendering method that converts volumetric data into a set of polygons (typically triangles) and uses a scanline-based approach with a V-Buffer (a linked list of polygons per pixel) to determine ray intersections and perform compositing [S1, unofficial]. It differs from standard Z-Buffer rendering by maintaining a linked list of all intersecting polygons for compositing rather than discarding depth-tested fragments [S1, unofficial]. It also avoids the intensive pixel merging and strict back/front ordering constraints of projection algorithms [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric dataset converted into a set of distinct triangles (e.g., by converting tetrahedrals or hexahedrals) [S1, unofficial].
*   **Output:** A 2D image where each pixel color is composited from samples taken along the ray passing through that pixel [S1, unofficial].

**Data Structures:**
*   **V-Buffer:** An array of linked lists, one for each pixel in the image [S1, unofficial]. Each node in the linked list represents an intersection of a ray with a triangle, sorted in front-to-back order [S1, unofficial].
*   **Active Polygon List:** A dynamically updated list of polygons that intersect the current scanline, used to incrementally update the V-Buffer as the scanline moves [S1, unofficial].

**Steps:**
1.  **Polygon Conversion:** Convert the volumetric data set into a set of triangles by connecting data points such that any three points define a planar triangle [S1, unofficial]. This step is performed once and the polygonal representation is reused for all views [S1, unofficial].
2.  **Scanline Rasterization:** Process the image scanline by scanline [S1, unofficial]. For each scanline, maintain a linked list of active polygons that intersect the current scanline [S1, unofficial]. Update this list incrementally as the scanline moves to the next row, adding new polygons and removing those that no longer intersect [S1, unofficial].
3.  **Intersection Determination:** For each pixel in the current scanline, determine the list of triangle intersections along the ray passing through that pixel [S1, unofficial]. The intersections are determined in front-to-back order [S1, unofficial].
4.  **V-Buffer Update:** For each pixel, maintain a linked list of these sorted intersections [S1, unofficial]. As the scanline moves, update the V-Buffer incrementally by inserting new intersections and removing outdated ones based on the active polygon list [S1, unofficial].
5.  **Sampling:** For a single pixel, iterate through the sorted list of intersections [S1, unofficial]. Take samples at the midpoint between the two consecutive intersection points along the ray [S1, unofficial].
6.  **Interpolation:** Compute the scalar value at the sampling point by interpolating the scalar values at the vertices of the intersected triangles [S1, unofficial]. The source specifies using Inverse Distance Interpolation, though Trilinear interpolation is also mentioned as an alternative [S1, unofficial].
7.  **Classification:** Map the interpolated scalar value to color and opacity using a transfer function [S1, unofficial].
8.  **Compositing:** Composite the sampled color and opacity into the pixel color using front-to-back alpha blending [S1, unofficial].

**Formulas:**
*   **Sampling Point:** The sampling point $P_{sample}$ is the midpoint between two consecutive intersection points $P_{entry}$ and $P_{exit}$ along the ray:
    $$ P_{sample} = \frac{P_{entry} + P_{exit}}{2} $$
    [S1, unofficial]
*   **Inverse Distance Interpolation:** The scalar value $V_{sample}$ at $P_{sample}$ is interpolated from the vertex values $V_i$ of the intersected triangles [S1, unofficial]. If $d_i$ is the distance from $P_{sample}$ to vertex $i$:
    $$ V_{sample} = \frac{\sum V_i / d_i}{\sum 1 / d_i} $$
    [S1, unofficial]

**Parameters:**
*   **Interpolation Method:** Inverse Distance Interpolation is specified; Trilinear is noted as an alternative [S1, unofficial].
*   **Transfer Function:** Arbitrary mapping function from scalar value to color and opacity [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Invalid Sampling:** If two consecutive triangles in the intersection list share only an external face (6 points) or only a single point (5 points), sampling is prohibited or invalid [S1, unofficial]. Valid sampling requires the triangles to share an edge (4 points) or be internal faces [S1, unofficial].
*   **Ordering:** Intersections must be determined in front-to-back order for correct compositing [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scanline_vbuffer_render(triangles, vertex_values, image_width, image_height, transfer_function):
    # V-Buffer: array of lists for each pixel
    v_buffer = [[] for _ in range(image_width * image_height)]
    image = [[0.0, 0.0, 0.0] for _ in range(image_height)]
    
    # Active polygons for current scanline [G]
    # Standard incremental update: add triangles entering y, remove those leaving y.
    active_tris = [t for t in triangles if t.bbox_min.y <= 0 <= t.bbox_max.y]
    
    for y in range(image_height):
        # Incremental update of active_tris [G]
        if y > 0:
            active_tris = [t for t in triangles if t.bbox_min.y <= y <= t.bbox_max.y]
        
        for x in range(image_width):
            # Ray setup [G]
            ray_o = [float(x), float(y), 0.0]
            ray_d = [0.0, 0.0, 1.0]
            
            intersections = []
            for tri in active_tris:
                t = ray_triangle_intersect(ray_o, ray_d, tri)
                if t is not None and t > 0:
                    intersections.append((t, tri))
            
            intersections.sort(key=lambda item: item[0])
            v_buffer[y * image_width + x] = intersections
            
            # Compositing
            pixel_color = [0.0, 0.0, 0.0]
            acc_alpha = 0.0
            
            for i in range(len(intersections) - 1):
                t1, tri1 = intersections[i]
                t2, tri2 = intersections[i+1]
                
                p_entry = [ray_o[j] + ray_d[j] * t1 for j in range(3)]
                p_exit = [ray_o[j] + ray_d[j] * t2 for j in range(3)]
                p_sample = [(p_entry[j] + p_exit[j]) * 0.5 for j in range(3)]
                
                if not is_valid_sampling(tri1, tri2):
                    continue
                
                scalar = inverse_distance_interpolate(p_sample, tri1, tri2, vertex_values)
                color, opacity = transfer_function(scalar)
                
                alpha = opacity * (1.0 - acc_alpha)
                pixel_color = [pixel_color[j] + color[j] * alpha for j in range(3)]
                acc_alpha += alpha
            
            image[y][x] = pixel_color

def ray_triangle_intersect(o, d, tri):
    v0, v1, v2 = tri.vertices
    e1 = [v1[j] - v0[j] for j in range(3)]
    e2 = [v2[j] - v0[j] for j in range(3)]
    h = [d[1]*e2[2] - d[2]*e2[1], d[2]*e2[0] - d[0]*e2[2], d[0]*e2[1] - d[1]*e2[0]]
    a = e1[0]*h[0] + e1[1]*h[1] + e1[2]*h[2]
    if -1e-6 < a < 1e-6: return None
    f = 1.0 / a
    s = [o[j] - v0[j] for j in range(3)]
    u = f * (s[0]*h[0] + s[1]*h[1] + s[2]*h[2])
    if u < 0.0 or u > 1.0: return None
    q = [s[1]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0]]
    v = f * (d[0]*q[0] + d[1]*q[1] + d[2]*q[2])
    if v < 0.0 or u + v > 1.0: return None
    t = f * (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])
    return t if t > 1e-6 else None

def inverse_distance_interpolate(p, tri1, tri2, values):
    verts = tri1.vertices + tri2.vertices
    vals = [values[v] for v in verts]
    num = 0.0
    den = 0.0
    for v, val in zip(verts, vals):
        dist = ((p[0]-v[0])**2 + (p[1]-v[1])**2 + (p[2]-v[2])**2)**0.5
        if dist > 1e-6:
            num += val / dist
            den += 1.0 / dist
    return num / den if den > 0 else 0.0

def is_valid_sampling(tri1, tri2):
    v1 = set(tri1.vertices)
    v2 = set(tri2.vertices)
    shared = len(v1 & v2)
    return shared == 2
```

## Operating characteristics
*   **Time Complexity:** The algorithm is sequential and processes pixels scanline by scanline [S1, unofficial]. The complexity depends on the number of triangles and the number of intersections per pixel [S1, unofficial]. Incremental updates to the active polygon list and V-Buffer provide coherence advantages [S1, unofficial].
*   **Memory Complexity:** Requires storage for the V-Buffer (linked lists per pixel) and the active polygon list [S1, unofficial]. The incremental update saves storage space compared to storing all intersections for all pixels simultaneously [S1, unofficial].
*   **Strengths:** High image quality similar to raycasting [S1, unofficial]. Avoids intensive pixel merging of projection algorithms [S1, unofficial]. Leverages scanline coherence for efficiency [S1, unofficial]. Allows easy application of parallel polygon rendering techniques [S1, unofficial].
*   **Limitations:** Requires repetitive rendering for different viewing parameters as the polygonal representation is fixed [S1, unofficial]. Requires careful handling of invalid sampling cases (external faces, single point sharing) [S1, unofficial].
*   **When to use:** When high quality is needed and the volume can be pre-converted to triangles [S1, unofficial]. When parallelization of polygon rendering is desired [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
The Scanline-Based V-Buffer Algorithm was proposed as a sequential volume rendering approach that combines ideas from raycasting and projection methods [S1, unofficial]. The origin and specific publication venue are not given in the sources [G]. The algorithm aims to address the parallelization difficulties of projection algorithms while maintaining the high quality of raycasting [S1, unofficial]. It leverages the coherence of scanline rendering to efficiently manage polygon intersections and compositing [S1, unofficial].

## Sources
[S1] ;Г, ,1:. 'i f ,3 Ψ |'̂*i, ̂ t ѴУ t ̂ -.̂ 'j f'\ ' ‘'̂ '· îM. Vl ■I ·' !■' Í; 1 ! é .1 li ifi; .· ̂'■ '’(■H ' ■'“' ’"ΐ ΐ'-ΐ ...., https://repository.bilkent.edu.tr/server/api/core/bitstreams/a7dc03c6-3640-4028-b1b3-d6296aa2d23c/content, fetched 2026-10-30 (unofficial)
