# Balanced Cell Projection


## Overview
Balanced Cell Projection is a volume rendering method that optimizes the View Independent Cell Projection (VICP) algorithm by shifting ray-face intersection calculations from the GPU vertex processor to the CPU [S1]. It solves the problem of excessive data transfer between CPU and GPU by pre-computing intersection distances and scalar values on the CPU, passing only minimal results to the GPU for rasterization and fragment processing [S1]. Unlike standard VICP, which relies on vertex shader interpolation of intersection data, Balanced Cell Projection minimizes the payload sent to the GPU, leveraging the CPU's ability to perform bulk geometric calculations without the per-vertex overhead of shader execution [S1].

## How it works
Balanced Cell Projection builds on [Cell projection](26-cell-projection.md) [S1]. It retains the core VICP mechanism of determining ray-cell intersections by rasterizing front faces and computing back-face intersections, but changes where the intersection math occurs [S1].

**Inputs and Outputs:**
*   **Input:** Volume data defined on tetrahedral cells; viewing ray direction; camera parameters.
*   **Output:** Composited color and opacity for each pixel.

**Data Structures:**
*   **CPU State:** For each tetrahedron face, store the plane equation coefficients $(A, B, C, D)$ and the scalar gradient $\nabla s = (\frac{\partial s}{\partial x}, \frac{\partial s}{\partial y}, \frac{\partial s}{\partial z})$ [S1].
*   **GPU Payload:** For each vertex of the tetrahedron, store two floating-point values: the scalar value $s$ at the ray-face intersection and the distance $d$ from the vertex to that intersection along the viewing ray [S1].

**Algorithm Steps:**

1.  **Identify Front and Back Faces:** Determine which faces of the tetrahedron are front-facing relative to the camera. Rasterize these front faces to determine the screen-space coverage and the viewing ray intersections with these faces [S1].
2.  **CPU Ray-Face Intersection:** For each vertex of the tetrahedron, calculate the intersection of the viewing ray with the single face that does *not* contain that vertex [S1].
    *   A vertex is shared by three of the four faces of the tetrahedron [S1].
    *   The intersection with the faces sharing the vertex is trivial (the vertex itself) and is skipped [S1].
    *   For the face opposite the vertex, compute the intersection of the viewing ray with the face plane [S1].
    *   The plane equation is $Ax + By + Cz + D = 0$ [G]. The viewing ray is $P(t) = V + t \cdot R$, where $V$ is the vertex position and $R$ is the ray direction [G].
    *   Solve for $t$:
        $$ t = -\frac{A V_x + B V_y + C V_z + D}{A R_x + B R_y + C R_z} $$
    *   If $t > 0$, the intersection is valid [G]. Calculate the scalar value $s$ at the intersection point using the scalar gradient $\nabla s$ and the distance $t$ [S1].
3.  **Prepare GPU Payload:** For each vertex, store the computed scalar $s$ and distance $t$ (distance-to-vertex along viewing ray) into the GPU payload [S1]. This payload consists of only two floating-point values per vertex, significantly less than the full plane equation and gradient data [S1].
4.  **GPU Rasterization and Fragment Processing:**
    *   Pass the tetrahedron vertices with the pre-computed scalar and distance values to the GPU [S1].
    *   Rasterize the front faces. The GPU interpolates the scalar and distance values across the fragments [S1].
    *   For each fragment, determine the back-face intersection [S1]. This is done by intersecting the viewing ray (originating at the camera) with the plane of each face that is *not* the front face [S1].
    *   Select the rear face as the intersection that is nearest and behind the front face [S1].
    *   Compute the segment length $l = t_{back} - t_{front}$, where $t_{front}$ is the distance from the camera to the front face plane [G]. (Average differential opacity computation is not given in the sources.)
5.  **Compositing:** Composite the fragment in back-to-front order using the exponential opacity model $\alpha = 1 - \exp(-\tau_{avg} l)$ [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def balanced_cell_projection(tetrahedron, camera_origin, camera_direction, faces):
    # Step 1: Identify front faces
    front_faces = []
    for f in faces:
        v0, v1, v2 = tetrahedron[f[0]], tetrahedron[f[1]], tetrahedron[f[2]]
        normal = cross(v1.pos - v0.pos, v2.pos - v0.pos)
        if dot(normal, camera_direction) > 0:
            front_faces.append(f)
            
    # Step 2: CPU Ray-Face Intersection
    vertex_data = []
    for i, vertex in enumerate(tetrahedron):
        scalar_val = 0.0
        dist_val = 0.0
        
        # Find the face opposite to this vertex
        opposite_face = None
        for f in faces:
            if i not in f:
                opposite_face = f
                break
        
        if opposite_face:
            plane = compute_plane(opposite_face, tetrahedron)
            # Ray starts at vertex, direction is camera_direction
            t = intersect_ray_plane(vertex.pos, camera_direction, plane)
            
            if t > 0:
                # Gradient computation method not specified in sources [G]
                gradient = compute_gradient(opposite_face, tetrahedron)
                intersection_pt = vertex.pos + t * camera_direction
                scalar_val = vertex.scalar + dot(gradient, intersection_pt - vertex.pos)
                dist_val = t
        
        vertex_data.append((scalar_val, dist_val))
    
    # Step 3: GPU Payload (2 floats per vertex)
    gpu_payload = vertex_data
    
    # Step 4: GPU Rasterization & Fragment Processing
    fragments = []
    for face in front_faces:
        # Simulate rasterization: interpolate vertex data across the face
        s0, d0 = gpu_payload[face[0]]
        s1, d1 = gpu_payload[face[1]]
        s2, d2 = gpu_payload[face[2]]
        # Barycentric interpolation for a sample point (simplified)
        frag_scalar = (s0 + s1 + s2) / 3.0
        
        # Compute distance from camera to front face plane
        front_plane = compute_plane(face, tetrahedron)
        front_t = intersect_ray_plane(camera_origin, camera_direction, front_plane)
        
        # Determine back-face intersection per fragment
        min_back_t = float('inf')
        for f in faces:
            if f not in front_faces:
                plane = compute_plane(f, tetrahedron)
                t = intersect_ray_plane(camera_origin, camera_direction, plane)
                if t > 0 and t < min_back_t:
                    min_back_t = t
        
        if min_back_t != float('inf') and min_back_t > front_t:
            seg_len = min_back_t - front_t
            # Opacity computation details not given in sources [G]
            alpha = 1.0 - math.exp(-frag_scalar * seg_len)
            fragments.append({'scalar': frag_scalar, 'dist': front_t, 'alpha': alpha})
            
    # Step 5: Composite
    return composite_back_to_front(fragments)

def compute_plane(face_indices, vertices):
    v0, v1, v2 = vertices[face_indices[0]], vertices[face_indices[1]], vertices[face_indices[2]]
    n = cross(v1.pos - v0.pos, v2.pos - v0.pos)
    return (n.x, n.y, n.z, -dot(n, v0.pos))

def intersect_ray_plane(ray_origin, ray_direction, plane):
    A, B, C, D = plane
    denom = A * ray_direction.x + B * ray_direction.y + C * ray_direction.z
    if abs(denom) < 1e-6: return float('inf')
    return -(A * ray_origin.x + B * ray_origin.y + C * ray_origin.z + D) / denom

def compute_gradient(face_indices, vertices):
    # Exact gradient computation method not specified in sources [G]
    v0, v1, v2, v3 = vertices
    ds = [v.scalar for v in vertices]
    return ((ds[1]-ds[0])/(v1.pos.x-v0.pos.x+1e-6), (ds[2]-ds[0])/(v2.pos.y-v0.pos.y+1e-6), 0.0)

def composite_back_to_front(fragments):
    # Standard front-to-back compositing (rendering order is back-to-front)
    return fragments[-1] if fragments else None

def cross(a, b):
    return (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)

def dot(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z
```

**Parameters:**
*   **Plane Equation Coefficients:** $(A, B, C, D)$ [S1].
*   **Scalar Gradient:** $(\frac{\partial s}{\partial x}, \frac{\partial s}{\partial y}, \frac{\partial s}{\partial z})$ [S1].
*   **GPU Payload Size:** 2 floating-point values per vertex (scalar and distance) [S1].

**Edge Cases and Pitfalls:**
*   **Trivial Intersections:** At each vertex, the ray-face intersection with the face containing the vertex is trivial (the vertex itself) and should be skipped to avoid unnecessary computation and data transfer [S1].
*   **Precision:** The method relies on accurate plane equations and gradient calculations on the CPU. Precision errors in these calculations can affect the accuracy of the scalar interpolation and distance computation [S1].
*   **Degenerate Cells:** If a tetrahedron is degenerate (e.g., zero volume), the plane equation may be undefined or the intersection calculation may fail. Standard cell projection techniques for handling degenerate cells should be applied [G].

## Subtopics

### Template-Based Cell Projection
A rendering optimization using precalculated templates to determine all pixels covered by a cell's projection, allowing fast identification of affected pixels and pre-calculated ray entry/exit coordinates [S2, unofficial]. It calculates a fast parallel projection to determine the position of a cell's projection in the image, then pre-calculates entry and exit coordinates of the ray for each pixel in the template, storing interpolation weights $(u, v, w \in [0, 1])$ for trilinear interpolation of the entry and exit points [S2, unofficial]. A pitfall is sub-pixel offsets: cells with different positions have different sub-pixel offsets, resulting in different shapes of pixel-sets affected, thus requiring different templates for different cell positions [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The CPU performs ray-face intersections for all vertices of all cells. This is $O(N_v)$ where $N_v$ is the number of vertices [G]. The GPU performs rasterization and fragment processing, which is $O(N_p)$ where $N_p$ is the number of pixels covered by the cells [G].
*   **Memory Complexity:** The CPU stores plane equations and gradients for all faces. The GPU payload is minimal (2 floats per vertex) [S1]. This reduces memory bandwidth usage compared to VICP [S1].
*   **Measured Performance:** The method reduces data transfer between CPU and GPU, which was a major bottleneck in VICP [S1]. Performance gains depend on the ratio of CPU computation time to data transfer time [S1].
*   **Strengths:** Minimizes data transfer; leverages CPU for bulk geometric calculations; maintains high accuracy [S1].
*   **Limitations:** Requires CPU computation for each frame; may not be suitable for highly dynamic scenes where CPU becomes the bottleneck [S1].
*   **When to Use:** When data transfer bandwidth is a limiting factor and the CPU has sufficient computational power [S1].
*   **When Not to Use:** When the scene changes rapidly and CPU computation time exceeds the benefits of reduced data transfer [S1].

## Background
Balanced Cell Projection was introduced by Kenneth Moreland in "A Fast High Accuracy Volume Renderer for Unstructured Grids" (2004) [S1]. It builds on the View Independent Cell Projection (VICP) algorithm by Weiler, Kraus, and Ertl (2002) [S1]. The motivation was to address the data transfer bottleneck in VICP, where the vertex processor was used to compute ray-face intersections, requiring significant data to be passed to the GPU [S1]. By moving these calculations to the CPU, Moreland reduced the payload to the GPU, balancing the workload between CPU and GPU [S1].

## Sources
[S1] A Fast High Accuracy Volume Renderer for Unstructured ..., https://www.kennethmoreland.com/partial-pre-integration/volvis04.pdf, fetched 2026-10-28
[S2] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
