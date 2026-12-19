# Proxy Geometry and Slicing


## Overview
Proxy Geometry and Slicing is a technique to generate proxy geometry for volume rendering by intersecting view-aligned slices with the volume bounding box, creating polygons for each slice intersection [S1, unofficial]. It solves the problem of efficient GPU-based volume rendering by avoiding per-ray intersection calculations, instead relying on fixed texture coordinates assigned to slice vertices to sample a 3D texture [S1, unofficial][S3]. It sets itself apart from [Surface Rendering Pipeline](2614-surface-rendering-pipeline.md) by rendering translucent layers rather than opaque surfaces, and from [Slicing Plane Volume Rendering](18772-slicing-plane-volume-rendering.md) by explicitly constructing and sorting proxy geometry per frame to ensure correct depth ordering for alpha blending [S1, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D volumetric data (stored as a 3D texture on the GPU), camera view direction, volume bounding box, slice spacing, and transfer function parameters [S1, unofficial][S3][S4, unofficial].
*   **Outputs:** A 2D image composited from the alpha-blended proxy slices [S1, unofficial][S3].

**Data Structures:**
*   **Bounding Box:** Defined by minimum and maximum coordinates $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ [S1, unofficial]. The 8 corners are stored in an array `corners[8]` [S1, unofficial].
*   **Edges:** 12 line segments connecting the corners, stored as `edges[12]` using `Line3` objects (start and end points) [S1, unofficial].
*   **Proxy Geometries:** An array of `MAX_SLICES_COUNT` geometry objects. Each geometry is pre-allocated with a `position` attribute of 21 floats (7 vertices $\times$ 3 coordinates) and an `index` array of 18 integers (6 triangles $\times$ 3 indices) [S1, unofficial].
*   **Intersection Vertices:** A temporary list of points where the slice plane intersects the bounding box edges [S1, unofficial].

**Parameters:**
*   `MAX_SLICES_COUNT`: Maximum number of slices supported, used to pre-allocate the geometries array [S1, unofficial].
*   `sliceDistance`: The distance between consecutive slice planes [S1, unofficial].
*   `window`: A constant defining the initial plane offset from the camera [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    *   Create the `geometries` array with `MAX_SLICES_COUNT` elements [S1, unofficial].
    *   For each geometry, initialize the `position` attribute with 21 zeros and the `index` array with 18 zeros. Set `drawRange.start = 0` and `drawRange.count = 0` [S1, unofficial].
    *   Define the volume bounding box and compute its 8 corners, storing them in `corners` [S1, unofficial].
    *   Define the 12 edges connecting these corners, storing them in `edges` [S1, unofficial].

2.  **Slice Generation Loop (per frame):**
    *   Initialize `sliceIndex = 0` [S1, unofficial].
    *   Define a plane $P$ with normal vector equal to the camera view direction and constant $c = \text{window}$ [S1, unofficial].
    *   While `sliceIndex < MAX_SLICES_COUNT`:
        *   Decrement the plane constant: $c \leftarrow c - \text{sliceDistance}$ [S1, unofficial].
        *   Clear the `intersectionVertices` list [S1, unofficial].
        *   For each edge $E_i$ in `edges`:
            *   Compute the intersection of plane $P$ and line segment $E_i$.
            *   If an intersection point $V$ exists, add $V$ to `intersectionVertices` [S1, unofficial].
            *   *Pitfall:* If `intersectLine` returns undefined (no intersection), skip the edge [S1, unofficial].
        *   If `intersectionVertices` is not empty:
            *   Sort the vertices to form a convex polygon (see `sortPolygonEdges` below) [S1, unofficial].
            *   Update the geometry's `position` attribute with the sorted vertices [S1, unofficial].
            *   Build the `index` array for fan triangulation from the sorted vertices [S1, unofficial].
            *   Set `drawRange.count` to the number of triangles generated (typically $N-2$ for $N$ vertices) [S1, unofficial].
            *   Mark attributes for update and compute the bounding sphere for the geometry [S1, unofficial].
            *   Increment `sliceIndex` [S1, unofficial].

3.  **Polygon Sorting (`sortPolygonEdges`):**
    *   Calculate the centroid $C$ of `intersectionVertices`:
        $$ C = \frac{1}{N} \sum_{i=0}^{N-1} V_i $$
        where $N$ is the number of vertices [S1, unofficial].
    *   For each vertex $V_i = (x_i, y_i, z_i)$, calculate the angle $\theta_i$ in the plane of the slice relative to the centroid:
        $$ \theta_i = \operatorname{atan2}(y_i - C_y, x_i - C_x) $$
        *Note:* This assumes the slice plane is aligned such that $x$ and $y$ are local coordinates on the plane. In a general view-aligned case, the projection onto the plane's basis vectors is required [G].
    *   Sort `intersectionVertices` by $\theta_i$ in ascending order [S1, unofficial].
    *   Append the centroid $C$ to the end of the sorted array to facilitate fan triangulation [S1, unofficial].

4.  **Rendering:**
    *   Sort the generated proxy geometries back-to-front relative to the camera [G].
    *   Rasterize each geometry.
    *   In the fragment shader, sample the 3D texture at the interpolated 3D texture coordinates to retrieve the scalar value [G].
    *   Apply the transfer function to map the scalar value to color and opacity [G].
    *   Composite using alpha blending: $C_{out} = C_{src} \alpha_{src} + C_{dst} (1 - \alpha_{src})$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class ProxyGeometryRenderer:
    def __init__(self, max_slices_count, slice_distance, window):
        self.max_slices_count = max_slices_count
        self.slice_distance = slice_distance
        self.window = window
        self.geometries = []
        self.corners = []
        self.edges = []
        
        # Initialize geometries
        for _ in range(max_slices_count):
            # 7 vertices * 3 coords, 6 triangles * 3 indices
            pos = [0.0] * 21
            idx = [0] * 18
            draw_range = {'start': 0, 'count': 0}
            self.geometries.append({'pos': pos, 'idx': idx, 'draw_range': draw_range})

    def set_bounding_box(self, box_min, box_max):
        # 8 corners
        self.corners = [
            [box_min[0], box_min[1], box_min[2]],
            [box_max[0], box_min[1], box_min[2]],
            [box_min[0], box_max[1], box_min[2]],
            [box_max[0], box_max[1], box_min[2]],
            [box_min[0], box_min[1], box_max[2]],
            [box_max[0], box_min[1], box_max[2]],
            [box_min[0], box_max[1], box_max[2]],
            [box_max[0], box_max[1], box_max[2]]
        ]
        # 12 edges (indices into corners)
        edge_indices = [
            (0,1), (1,3), (3,2), (2,0), # Bottom
            (4,5), (5,7), (7,6), (6,4), # Top
            (0,4), (1,5), (3,7), (2,6)  # Verticals
        ]
        self.edges = []
        for i, j in edge_indices:
            self.edges.append({'start': self.corners[i], 'end': self.corners[j]})

    def update_proxy_geometries(self, camera_view_dir):
        current_constant = self.window
        slice_index = 0
        
        while slice_index < self.max_slices_count:
            current_constant -= self.slice_distance
            
            intersection_vertices = []
            
            for edge in self.edges:
                N = camera_view_dir
                start = edge['start']
                end = edge['end']
                
                denom = dot(N, subtract(end, start))
                if abs(denom) < 1e-9:
                    continue # Parallel or no intersection
                
                t = (current_constant - dot(N, start)) / denom
                
                if 0.0 <= t <= 1.0:
                    point = add(start, multiply_scalar(subtract(end, start), t))
                    intersection_vertices.append(point)
            
            if len(intersection_vertices) > 0:
                sorted_vertices = sort_polygon_edges(intersection_vertices)
                
                geo = self.geometries[slice_index]
                pos = geo['pos']
                idx = geo['idx']
                
                # Copy vertices to position array
                for i, v in enumerate(sorted_vertices):
                    pos[i*3] = v[0]
                    pos[i*3+1] = v[1]
                    pos[i*3+2] = v[2]
                
                # Build fan triangulation indices
                # Vertices 0..N-1 are on the hull, N is centroid
                # Triangles: (0, 1, N), (1, 2, N), ..., (N-2, N-1, N)
                num_verts = len(sorted_vertices)
                tri_count = num_verts - 2
                for i in range(tri_count):
                    idx[3*i] = i
                    idx[3*i+1] = i + 1
                    idx[3*i+2] = num_verts - 1 # Centroid is last
                
                geo['draw_range']['count'] = tri_count
                geo['draw_range']['start'] = 0
                
                # Mark for update
                # compute_bounding_sphere(geo) # [G]
                
                slice_index += 1

def sort_polygon_edges(vertices):
    n = len(vertices)
    centroid = [0.0, 0.0, 0.0]
    for v in vertices:
        centroid[0] += v[0]
        centroid[1] += v[1]
        centroid[2] += v[2]
    centroid[0] /= n
    centroid[1] /= n
    centroid[2] /= n
    
    # Calculate angles
    # Note: This assumes a 2D projection. In 3D view-aligned slicing,
    # we need to project vertices onto the plane's basis vectors.
    # For simplicity, using atan2 on x,y relative to centroid as per source [S1, unofficial]
    # This is a simplification [G].
    angles = []
    for i, v in enumerate(vertices):
        angle = atan2(v[1] - centroid[1], v[0] - centroid[0])
        angles.append((angle, i))
    
    angles.sort(key=lambda x: x[0])
    
    sorted_indices = [idx for _, idx in angles]
    sorted_vertices = [vertices[idx] for idx in sorted_indices]
    
    # Append centroid
    sorted_vertices.append(centroid)
    
    return sorted_vertices

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def subtract(v1, v2):
    return [v1[0]-v2[0], v1[1]-v2[1], v1[2]-v2[2]]

def add(v1, v2):
    return [v1[0]+v2[0], v1[1]+v2[1], v1[2]+v2[2]]

def multiply_scalar(v, s):
    return [v[0]*s, v[1]*s, v[2]*s]
```

## Subtopics

### [Texture-Based Volume Rendering](4707-texture-based-volume-rendering.md)
Texture-Based Volume Rendering (TBVR) is a hardware-accelerated image-order technique that approximates ray casting by storing volumetric data in 3D texture memory and rasterizing proxy geometry (parallel planes) to sample the volume. It sets itself apart from [View-Aligned Slicing](6530-view-aligned-slicing.md) by using fixed-axis or view-aligned planes mapped to textures rather than shear-warp factorization, and from [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by relying on standard GPU texture units and alpha blending rather than specialized texture arrays or sparse voxel octrees. It prioritizes GPU efficiency via hardware-accelerated texturing and blending, yielding interactive rates at the cost of minor approximations from slice discretization.

### [View-Aligned Slicing](6530-view-aligned-slicing.md)
View-aligned slicing is a direct volume rendering technique that decomposes a 3D volume into a series of 2D proxy geometry primitives (typically quads or triangles) aligned with the view direction. It solves the problem of efficient GPU-based volume rendering by avoiding per-ray intersection calculations, instead relying on fixed texture coordinates assigned to slice vertices to sample a 3D texture. It is distinguished from its siblings [Texture-Based Volume Rendering](4707-texture-based-volume-rendering.md) and [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md) by its explicit generation of view-aligned geometry per frame, which ensures consistent sampling distances relative to the camera, unlike object-aligned methods that suffer from inconsistent sampling and stack swapping.

### [Interactive Volumetric Textures](24264-interactive-volumetric-textures.md)
Interactive Volumetric Textures is a method for the real-time rendering of complex, repetitive 3D details (such as landscapes, fur, or organic tissues) by adapting volumetric texture concepts to standard Z-buffer graphics hardware. It represents a volumetric motif as a superposition of pre-calculated, textured slices (polygons) that are repeated over a base surface using 2D texture coordinates. Unlike full volume ray casting, it processes a small amount of volumetric data per texel, allowing interactive frame rates by leveraging hardware transparency and Z-buffering for occlusion, while pre-calculating lighting to avoid dynamic updates.

### Multi-Slice Raster Rendering
Multi-Slice Raster Rendering is a raster display technique that generates several 2D slices of 3D data and combines them to produce a 3D image [S2, unofficial]. It is an early variant of proxy geometry slicing. A key pitfall is that it leaves gaps between the slices, forcing the user to guess about flow field conditions in those gaps [S2, unofficial].

### Polygonization-based Volume Rendering
Polygonization-based Volume Rendering uses libraries like Volumizer to polygonize volume data and render it in layers from back to front [S3]. It stores volume data in a 3D texture map and loads subregions corresponding to newly acquired slices [S3]. It polygonizes the volume data using trilinear interpolation and applies a predefined blend function (alpha blending or MIP) to combine layers [S3]. Alpha blending weights each new layer by scalar alpha and the existing buffer by $1-\alpha$, imparting translucency. MIP selects the maximum of the new layer and display buffer contents regardless of alpha, used for contrast agent visualization [S3].

### Image-Based Meshing for Volumes
Image-Based Meshing for Volumes generates proxy geometry from volume silhouettes to approximate the data's outer structure, serving as a bounding envelope for ray casting to bypass full volume traversal in empty spaces [S4, unofficial]. It extracts contour polygons or meshes aligned with opacity transitions in rendered views and creates low-complexity surfaces that define ray entry and exit points [S4, unofficial]. A pitfall is that accuracy depends on silhouette fidelity and may introduce minor boundary errors in highly opaque scenes [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(S \cdot E)$ per frame, where $S$ is the number of slices and $E$ is the number of edges (constant 12 for a box) [S1, unofficial]. Sorting vertices is $O(V \log V)$ where $V$ is the number of intersection points (typically $\le 7$) [S1, unofficial].
*   **Memory Complexity:** $O(MAX\_SLICES\_COUNT \cdot V)$ for pre-allocated geometry buffers [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Simple to implement, leverages standard GPU rasterization pipeline, efficient for static volumes [S1, S4, unofficial].
*   **Limitations:** Gaps between slices can cause artifacts if slice spacing is too large [S2, unofficial]. Accuracy depends on silhouette fidelity for image-based meshing variants [S4, unofficial]. Degenerate intersections (parallel planes) must be handled [S1, unofficial].
*   **When to use:** Real-time visualization of moderate-sized volumes where interactive frame rates are required [S4, unofficial].
*   **When not to use:** High-accuracy scientific visualization requiring continuous sampling, or highly dynamic volumes where pre-computation is too costly [S4, unofficial].

## Background
Proxy Geometry and Slicing originated in the early days of volume visualization as a way to leverage 2D raster hardware for 3D data [S2, unofficial]. Early implementations used multi-slice raster rendering, which combined 2D slices to form a 3D image [S2, unofficial]. The technique evolved to use view-aligned slicing and texture-based rendering to improve efficiency and accuracy [S1, unofficial]. It is widely used in medical imaging for real-time visualization of CT and MRI data [S4, unofficial].

## Sources
[S1] Pointifix/Vis2_Schott2010, https://github.com/Pointifix/Vis2_Schott2010, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S3] Real-Time Volume Rendered MRI for Interventional Guidance, https://pmc.ncbi.nlm.nih.gov/articles/PMC2570028/, fetched 2026-10-27
[S4] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
