# Proxy Geometry and Slicing


## Overview
Proxy Geometry and Slicing is a direct volume rendering technique that generates proxy geometry by intersecting view-aligned slices with the volume bounding box to create polygons for each slice intersection [S1, unofficial]. It solves the problem of efficiently rendering volumetric data on standard graphics hardware by decomposing the 3D volume into a set of 2D planar slices treated as geometric primitives [G]. It sets itself apart from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md) by rendering the entire volume interior rather than just isosurfaces, and from [Two-Pass Volume Rendering with Shadows](6520-two-pass-volume-rendering-with-shadows.md) by not requiring separate shadow computation passes [G]. Trade-offs include the potential for gaps between slices if discretization is coarse, and the computational cost of generating and sorting geometry every frame [S2, S4, unofficial].

## How it works
The method relies on the decomposition of the 3D volume into a set of 2D planar slices [G]. These slices are treated as geometric primitives (typically triangles or quads) that are rasterized by the GPU [G]. The core mechanism involves:

1.  **Slice Generation**: The volume is intersected by a series of parallel planes. The intersection of these planes with the volume bounding box defines the polygonal shape of each slice [G].
2.  **Texture Mapping**: Each slice vertex is assigned 3D texture coordinates that map to the volumetric data [G]. The volume data is stored as a 3D texture on the GPU [S2, unofficial].
3.  **Rasterization and Shading**: The polygons are rasterized. In the fragment shader, the 3D texture is sampled at the interpolated texture coordinates to retrieve the scalar value [G].
4.  **Classification and Blending**: The scalar value is mapped to color and opacity via a transfer function. The fragments are composited using alpha blending (typically `GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA`) [G].
5.  **Sorting**: The slices must be rendered in the correct depth order relative to the camera (back-to-front for standard alpha blending) to ensure correct compositing [G].

### Inputs and Outputs
*   **Inputs**:
    *   Volumetric data $V$ stored as a 3D texture on the GPU [S2, unofficial][S3].
    *   Volume bounding box defined by minimum corner $B_{min} = (x_{min}, y_{min}, z_{min})$ and maximum corner $B_{max} = (x_{max}, y_{max}, z_{max})$ [S1, unofficial].
    *   Camera position $C$ and view direction $D$ [S1, unofficial].
    *   Slice spacing parameter $d_{slice}$ (distance between adjacent planes) [S1, unofficial].
    *   Maximum number of slices $N_{max}$ [S1, unofficial].
*   **Outputs**:
    *   A 2D image frame buffer containing the composited volume rendering [S2, unofficial][S3][S4, unofficial].

### Data Structures
*   **Geometry Array**: An array of $N_{max}$ geometry objects [S1, unofficial].
    *   Each geometry has a position attribute of size $7 \times 3$ floats (supporting up to 7 vertices per slice polygon) [S1, unofficial].
    *   Each geometry has an index array of size $18$ integers (supporting up to 6 triangles for fan triangulation) [S1, unofficial].
    *   Each geometry has a draw range initialized to `start=0, count=0` [S1, unofficial].
*   **Bounding Box Corners**: An array of 8 vertices representing the 8 corners of the volume bounding box [S1, unofficial].
*   **Bounding Box Edges**: An array of 12 line segments, where each line connects two corners of the bounding box [S1, unofficial].
*   **Intersection Vertices**: A dynamic list of 3D points representing the intersection of the current slice plane with the bounding box edges [S1, unofficial].

### Parameters
*   $N_{max}$: Maximum number of slices supported. Typical value: Not given in the sources. [S1, unofficial]
*   $d_{slice}$: Distance between consecutive slice planes. Typical value: Not given in the sources. [S1, unofficial]
*   Transfer Function: Maps scalar values to color $(R, G, B)$ and opacity $\alpha$. Typical values: User-defined. [S3]

### Numbered Steps

1.  **Initialization**:
    *   Create an array `geometries` of size $N_{max}$ [S1, unofficial].
    *   For each index $i$ from $0$ to $N_{max}-1$:
        *   Initialize the position attribute with $7 \times 3$ zeros [S1, unofficial].
        *   Initialize the index attribute with $18$ zeros [S1, unofficial].
        *   Set draw range to `start=0, count=0` [S1, unofficial].
    *   Define the volume bounding box corners $C_0 \dots C_7$ based on $B_{min}$ and $B_{max}$ [S1, unofficial].
    *   Define the 12 edges $E_0 \dots E_{11}$ connecting the corners [S1, unofficial].

2.  **Slice Plane Generation (Per Frame)**:
    *   Define the view direction vector $D$ from the camera position [S1, unofficial].
    *   Define the first slice plane $P_0$ with normal $D$ and a constant $k_0$ such that it intersects the volume [S1, unofficial].
    *   Initialize `sliceIndex` = $0$ [S1, unofficial].
    *   Initialize `intersectionVertices` as an empty list [S1, unofficial].

3.  **Intersection Calculation**:
    *   While `sliceIndex` < $N_{max}$ and (`intersectionVertices` is not empty or `sliceIndex` == $0$):
        *   Clear `intersectionVertices` [S1, unofficial].
        *   For each edge $E_j$ in $E_0 \dots E_{11}$:
            *   Calculate the intersection point $I$ between plane $P_{sliceIndex}$ and line segment $E_j$ [S1, unofficial].
            *   If $I$ is defined (i.e., the plane intersects the edge segment):
                *   Add $I$ to `intersectionVertices` [S1, unofficial].
        *   If `intersectionVertices` is not empty:
            *   Proceed to Step 4.
            *   Else:
                *   Increment `sliceIndex` by 1 [S1, unofficial].
                *   Decrement the plane constant $k$ by $d_{slice}$ to move the plane along the view direction [S1, unofficial].
                *   Continue loop.

4.  **Polygon Construction**:
    *   If `intersectionVertices` is not empty:
        *   Calculate the centroid $Centroid$ of `intersectionVertices`:
            $$ Centroid = \frac{1}{|V|} \sum_{v \in V} v $$
            where $V$ is `intersectionVertices` and $|V|$ is the number of vertices [S1, unofficial].
        *   For each vertex $v$ in `intersectionVertices`:
            *   Calculate the angle $\theta_v$ relative to the centroid in the plane's local coordinate system:
                $$ \theta_v = \operatorname{atan2}(v_y - Centroid_y, v_x - Centroid_x) $$
                [S1, unofficial]
        *   Sort `intersectionVertices` by $\theta_v$ in ascending order [S1, unofficial].
        *   Append $Centroid$ to the end of the sorted `intersectionVertices` list [S1, unofficial].
        *   Update the position attribute of `geometries[sliceIndex]` with the sorted vertices [S1, unofficial].
        *   Build the index array for fan triangulation:
            *   For $k$ from $0$ to $|V|-2$:
                *   Add indices $(0, k+1, k+2)$ to the index array [S1, unofficial].
                *   (Note: Vertex 0 is the centroid, vertices 1..N are the sorted boundary points) [S1, unofficial].
        *   Set the draw range of `geometries[sliceIndex]` to `start=0, count=number_of_triangles` [S1, unofficial].
        *   Mark position and index attributes for update [S1, unofficial].
        *   Compute the bounding sphere for the geometry [S1, unofficial].
        *   Increment `sliceIndex` by 1 [S1, unofficial].
        *   Decrement the plane constant $k$ by $d_{slice}$ [S1, unofficial].

5.  **Rendering**:
    *   Sort `geometries[0 \dots sliceIndex-1]` back-to-front relative to the camera [G].
    *   For each geometry in sorted order:
        *   Rasterize the geometry [G].
        *   In the fragment shader, sample the 3D texture $V$ at the interpolated 3D texture coordinates [G].
        *   Apply the transfer function to get color $C$ and opacity $\alpha$ [G].
        *   Composite the fragment into the frame buffer using alpha blending [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_proxy_geometry(max_slices):
    geometries = []
    for _ in range(max_slices):
        geo = {
            'position': [0.0] * 21,
            'index': [0] * 18,
            'draw_range': {'start': 0, 'count': 0},
            'needs_update': False
        }
        geometries.append(geo)
    return geometries

def compute_corners(box_min, box_max):
    return [
        vec3(box_min.x, box_min.y, box_min.z), vec3(box_max.x, box_min.y, box_min.z),
        vec3(box_min.x, box_max.y, box_min.z), vec3(box_max.x, box_max.y, box_min.z),
        vec3(box_min.x, box_min.y, box_max.z), vec3(box_max.x, box_min.y, box_max.z),
        vec3(box_min.x, box_max.y, box_max.z), vec3(box_max.x, box_max.y, box_max.z)
    ]

def compute_edges(corners):
    edges = []
    pairs = [(0,1), (2,3), (4,5), (6,7), (0,2), (1,3), (4,6), (5,7), (0,4), (1,5), (2,6), (3,7)]
    for i, j in pairs:
        edges.append({'start': corners[i], 'end': corners[j]})
    return edges

def intersect_plane_line(plane_normal, plane_constant, line_start, line_end):
    dir_vec = sub(line_end, line_start)
    denom = dot(plane_normal, dir_vec)
    if abs(denom) < 1e-6:
        return None
    t = (plane_constant - dot(plane_normal, line_start)) / denom
    if 0.0 <= t <= 1.0:
        return add(line_start, scale(dir_vec, t))
    return None

def sort_polygon_edges(vertices):
    n = len(vertices)
    centroid = vec3(0.0, 0.0, 0.0)
    for v in vertices:
        centroid = add(centroid, v)
    centroid = scale(centroid, 1.0 / n)
    
    angles = []
    for v in vertices:
        angle = atan2(v.y - centroid.y, v.x - centroid.x)
        angles.append((angle, v))
    angles.sort(key=lambda x: x[0])
    
    sorted_verts = [v for _, v in angles]
    sorted_verts.append(centroid)
    return sorted_verts

def compute_bounding_sphere(geo):
    pos = geo['position']
    min_v = vec3(pos[0], pos[1], pos[2])
    max_v = vec3(pos[0], pos[1], pos[2])
    for i in range(1, 7):
        min_v = vec3(min(min_v.x, pos[i*3]), min(min_v.y, pos[i*3+1]), min(min_v.z, pos[i*3+2]))
        max_v = vec3(max(max_v.x, pos[i*3]), max(max_v.y, pos[i*3+1]), max(max_v.z, pos[i*3+2]))
    center = scale(add(min_v, max_v), 0.5)
    radius = length(sub(max_v, center))
    geo['bounding_sphere'] = {'center': center, 'radius': radius}

def update_proxy_geometries(geometries, corners, edges, camera_dir, plane_constant, slice_distance, max_slices):
    slice_index = 0
    intersection_vertices = []
    
    while (len(intersection_vertices) > 0 or slice_index == 0) and slice_index < max_slices:
        intersection_vertices = []
        
        for edge in edges:
            pt = intersect_plane_line(camera_dir, plane_constant, edge['start'], edge['end'])
            if pt is not None:
                intersection_vertices.append(pt)
                
        if len(intersection_vertices) > 0:
            sorted_verts = sort_polygon_edges(intersection_vertices)
            
            geo = geometries[slice_index]
            for i, v in enumerate(sorted_verts):
                geo['position'][i*3] = v.x
                geo['position'][i*3+1] = v.y
                geo['position'][i*3+2] = v.z
                
            idx = 0
            for i in range(1, len(sorted_verts) - 1):
                geo['index'][idx] = 0
                geo['index'][idx+1] = i
                geo['index'][idx+2] = i + 1
                idx += 3
                
            num_triangles = len(sorted_verts) - 2
            geo['draw_range']['start'] = 0
            geo['draw_range']['count'] = num_triangles
            geo['needs_update'] = True
            
            compute_bounding_sphere(geo)
            
            slice_index += 1
            plane_constant -= slice_distance
        else:
            plane_constant -= slice_distance
            slice_index += 1
            
    return slice_index, plane_constant
```

### Edge Cases and Pitfalls
*   **Degenerate Intersection**: If `plane.intersectLine` returns `undefined` (no intersection or parallel), the intersection is skipped [S1, unofficial].
*   **Index Bounds**: Geometries are pre-allocated with fixed size (7 vertices, 18 indices). If the intersection polygon has more than 7 vertices, the algorithm will fail or produce incorrect results. The sources state that `intersectionVertices.length` must not exceed 7 [S1, unofficial].
*   **Gaps Between Slices**: If the slice distance $d_{slice}$ is too large, gaps between slices may appear, forcing the user to guess about flow field conditions or volume structure in those gaps [S2, unofficial].
*   **Sorting Order**: Slices must be sorted back-to-front relative to the camera for correct alpha blending. Incorrect sorting leads to visual artifacts [G].

## Subtopics

### [Texture-Based Volume Rendering](4707-texture-based-volume-rendering.md)
Texture-Based Volume Rendering (TBVR) is a hardware-accelerated image-order technique that approximates ray casting by storing volumetric data in 3D texture memory and rasterizing proxy geometry (parallel planes) to sample the volume. It sets itself apart from [View-Aligned Slicing](6530-view-aligned-slicing.md) by using fixed-axis or view-aligned planes mapped to textures rather than shear-warp factorization, and from [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by relying on standard GPU texture units and alpha blending rather than specialized texture arrays or sparse voxel octrees. It prioritizes GPU efficiency via hardware-accelerated texturing and blending, yielding interactive rates at the cost of minor approximations from slice discretization.

### [View-Aligned Slicing](6530-view-aligned-slicing.md)
View-aligned slicing is a direct volume rendering technique that decomposes a 3D volume into a series of 2D proxy geometry primitives (typically quads or triangles) aligned with the view direction. It solves the problem of efficient GPU-based volume rendering by avoiding per-ray intersection calculations, instead relying on fixed texture coordinates assigned to slice vertices to sample a 3D texture. It is distinguished from its siblings [Texture-Based Volume Rendering](4707-texture-based-volume-rendering.md) and [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by its explicit generation of view-aligned geometry per frame, which ensures consistent sampling distances relative to the camera, unlike object-aligned methods that suffer from inconsistent sampling and stack swapping.

### [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md)
Interactive Volumetric Textures is a method for the real-time rendering of complex, repetitive 3D details (such as landscapes, fur, or organic tissues) by adapting volumetric texture concepts to standard Z-buffer graphics hardware. It represents a volumetric motif as a superposition of pre-calculated, textured slices (polygons) that are repeated over a base surface using 2D texture coordinates. Unlike full volume ray casting, it processes a small amount of volumetric data per texel, allowing interactive frame rates by leveraging hardware transparency and Z-buffering for occlusion, while pre-calculating lighting to avoid dynamic updates.

### Multi-Slice Raster Rendering
A raster display technique that generates several 2D slices of 3D data and combines them to produce a 3D image [S2, unofficial]. It sets itself apart by explicitly acknowledging the limitation of gaps between slices, which forces the user to guess about flow field conditions in those gaps [S2, unofficial]. It is chosen when computational resources are limited and interactive feedback is prioritized over visual completeness [S2, unofficial].

### Polygonization-based Volume Rendering
A volume rendering technique using the Volumizer library to polygonize volume data and render it in layers from back to front [S3]. It sets itself apart by using trilinear interpolation to polygonize the volume data and applying a predefined blend function (alpha blending or MIP) to combine layers [S3]. It is chosen for real-time imaging applications where contrast agent visualization (using MIP) or translucency (using alpha blending) is required [S3].

### Image-Based Meshing for Volumes
A technique that generates proxy geometry from volume silhouettes to approximate the data's outer structure, serving as a bounding envelope for ray casting to bypass full volume traversal in empty spaces [S4, unofficial]. It sets itself apart by extracting contour polygons or meshes aligned with opacity transitions in rendered views to create low-complexity surfaces [S4, unofficial]. It is chosen for large and dynamic volumes to trade initial precomputation time for real-time rendering speeds, though accuracy depends on silhouette fidelity [S4, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot E)$ per frame, where $N$ is the number of slices and $E$ is the number of edges (typically 12) [S1, unofficial]. Sorting takes $O(N \log N)$ [G].
*   **Memory Complexity**: $O(N_{max} \cdot V_{poly})$, where $V_{poly}$ is the maximum number of vertices per polygon (7) [S1, unofficial].
*   **Measured Performance**: Not given in the sources. [S1, S2, unofficial][S3][S4, unofficial]
*   **Scaling**: Performance scales linearly with the number of slices. Increasing $N_{max}$ increases memory usage and sorting time [S1, unofficial].
*   **Strengths**: Hardware-accelerated rasterization, simple implementation, interactive frame rates for moderate volumes [S1, unofficial].
*   **Limitations**: Gaps between slices if discretization is coarse, potential for visual artifacts if sorting is incorrect, fixed geometry size limits polygon complexity [S1, S2, unofficial].
*   **When to use**: Real-time visualization of moderate-sized volumes where hardware acceleration is available [S1, unofficial].
*   **When not to use**: High-accuracy scientific visualization requiring continuous volume representation, or very large volumes where memory constraints prevent pre-allocation of geometry [S2, S4, unofficial].

## Background
The technique originated from the need to visualize 3D data on raster display systems [S2, unofficial]. Smith, Sperry, and Everton extended 2D slice visualization by generating several 2D slices and combining them to produce a 3D image [S2, unofficial]. The method was further developed with the advent of hardware-accelerated graphics, allowing for the rasterization of proxy geometry [S1, unofficial]. It is widely used in medical imaging for real-time visualization of CT and MRI data [S4, unofficial].

## Sources
[S1] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S3] Real-Time Volume Rendered MRI for Interventional Guidance, https://pmc.ncbi.nlm.nih.gov/articles/PMC2570028/, fetched 2026-10-27
[S4] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
