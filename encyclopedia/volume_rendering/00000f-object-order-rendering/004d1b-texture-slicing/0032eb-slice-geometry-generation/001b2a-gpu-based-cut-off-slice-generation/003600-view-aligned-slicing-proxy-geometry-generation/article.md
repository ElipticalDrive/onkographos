# View-Aligned Slicing (Proxy Geometry Generation)

Also called: Texture-Based Slicing, View-Aligned Volume Slicing

## Overview
View-aligned slicing is a volume rendering technique that approximates a 3D volume by intersecting its bounding box with a series of parallel planes aligned with the view direction, generating a convex polygon mesh for each slice [S1][S2, S3, S4, S5, S6, unofficial]. It solves the problem of efficient real-time rendering of translucent volumes by converting 3D texture lookups into 2D rasterization operations on triangle fans, minimizing the number of intersecting planes to maximize rendering speed while avoiding discrete gaps between slices [S1][S6, unofficial]. Unlike its sibling [Incremental Intersection and Texture Coordinates](997-incremental-intersection-and-texture-coordinates.md) which computes intersections incrementally, or [MTCut Algorithm](11789-mtcut-algorithm.md) which handles complex topology, view-aligned slicing relies on fixed geometric primitives (triangle fans) and back-to-front compositing [S1][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume texture (or sub-volume), a camera position, a camera target (or view direction), and a bounding box (typically a unit cube or hexahedron) representing the volume domain [S2, S4, S5, S6, unofficial].
*   **Output:** A sequence of triangle meshes (fan triangulated polygons) with 3D texture coordinates, rendered back-to-front to produce the final image [S1][S2, S3, S4, S5, S6, unofficial].

**Data Structures:**
*   `cube_vertices[8]`: Array of 8 `vec3` representing the bounding box vertices. In standard implementations, these are often unit cube vertices, potentially rotated (e.g., 45 degrees around X-axis) [S5, unofficial].
*   `lambda[12]`, `lambda_inc[12]`: Arrays of 12 `float` values. `lambda` stores the intersection parameter for each of the 12 cube edges for the current slice; `lambda_inc` stores the increment of this parameter per slice step [S5, unofficial].
*   `intersection[6]`: Temporary array of up to 6 `vec3` storing the intersection points of the current slice plane with the bounding box edges before fan assembly [S5, unofficial].
*   `stMatrixBuffer`: Constant buffer containing World, View, and Projection matrices (`matMV = _w * _v`, `mProj`) updated per frame [S3, unofficial].

**Parameters:**
*   `SLICE_NUM` or `numberOfSlice`: Integer, typically 10 to 64 [S2, S5, unofficial].
*   `planeInc`: Distance between consecutive slice planes. Calculated as `planeOffset / numSlices` or derived from view depth [S4, S5, unofficial].
*   `EPSILON`: Small float constant added/subtracted to min/max distances to ensure full coverage and prevent missed intersections [S5, unofficial].
*   `density`: Controls the number of sub-volumes (knots) if the volume is decomposed [S1][S6, unofficial].

**Algorithm Steps:**

1.  **View Direction and Bounds Calculation:**
    *   Compute the view direction vector $\vec{v}_{dir}$ from the model-view matrix indices 2, 6, 10: $\vec{v}_{dir} = \text{normalize}(-\text{mvMatrix}[2], -\text{mvMatrix}[6], -\text{mvMatrix}[10])$ [S2, S4, S5, unofficial]. Note: Some implementations assume the camera direction vector is already normalized or rely on its magnitude for subsequent calculations [S3, unofficial].
    *   Transform the 8 bounding box vertices into view space [S3, unofficial].
    *   Compute the dot product of the view direction with all 8 vertices to find the minimum ($min\_z$) and maximum ($max\_z$) distances along the view axis [S5, unofficial].
    *   Expand bounds: $min\_z \leftarrow min\_z - \epsilon$, $max\_z \leftarrow max\_z + \epsilon$ [S5, unofficial].

2.  **Slice Plane Generation:**
    *   Determine the number of slices $N$. One method calculates $N = \text{round}(planeOffset / planeInc) \times 2$ [S4, unofficial]. Another uses a fixed `SLICE_NUM` (e.g., 64) [S2, unofficial] or `numberOfSlice` (default 10) [S5, unofficial].
    *   Calculate slice spacing: $\Delta z = (max\_z - min\_z) / N$ [S5, unofficial].
    *   Find the starting plane offset. Project the closest vertex onto the viewing direction to determine the initial distance from the camera/target [S4, unofficial].

3.  **Intersection Computation (Per Slice):**
    *   For each slice $i$ from $0$ to $N-1$ (or $N-1$ down to $0$ for back-to-front rendering):
        *   Define the slice plane normal $\vec{n} = \vec{v}_{dir}$ and offset $D_i$. The plane equation is $A x + B y + C z + D = 0$, where $(A,B,C)$ is the view direction and $D = -(\vec{n} \cdot \vec{v}_{closest})$ for a vertex $\vec{v}_{closest}$ on the plane [S2, S4, unofficial].
        *   For each of the 12 cube edges $e$ (defined by start $\vec{S}_e$ and direction $\vec{D}_e$):
            *   Compute denominator: $denom = \vec{D}_e \cdot \vec{n}$ [S5, unofficial].
            *   Check for parallel edges: If $1.0 + denom \neq 1.0$ (avoiding division by zero for parallel edges), compute:
                $$ \lambda[e] = \frac{plane\_dist - \vec{S}_e \cdot \vec{n}}{denom} $$
                $$ \lambda\_inc[e] = \frac{\Delta z}{denom} $$
            *   Otherwise, set $\lambda[e] = -1.0$ and $\lambda\_inc[e] = 0.0$ [S5, unofficial].
        *   Compute intersection points for the current slice:
            *   $dL[e] = \lambda[e] + i \cdot \lambda\_inc[e]$ [S5, unofficial].
            *   If $0.0 \le dL[e] < 1.0$, the intersection point is $\vec{P}_e = \vec{S}_e + dL[e] \cdot \vec{D}_e$ [S5, unofficial].
            *   Collect all valid $\vec{P}_e$ into the `intersection` array (max 6 points) [S5, unofficial].

4.  **Polygon Assembly and Triangulation:**
    *   If the number of intersection points is $\le 2$, skip the slice (co-planar or no intersection) [S4, unofficial].
    *   Sort the intersection points to ensure a convex polygon order. Methods include sorting by Z-coordinate in view space [S3, unofficial] or using a pseudo-angle sort relative to the polygon center [S2, S6, unofficial].
    *   Triangulate the convex polygon using a fan from the first vertex (index 0). The index array for $V$ vertices is fixed:
        *   $V=3$: $(0, 2, 1)$
        *   $V=4$: $(0, 2, 1), (0, 3, 2)$
        *   $V=5$: $(0, 2, 1), (0, 3, 2), (0, 4, 3)$
        *   $V=6$: $(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4)$ [S4, S5, unofficial].
    *   Map 3D texture coordinates to each vertex. Normalize vertex positions from $[-1, 1]$ to $[0, 1]$ (i.e., $t = (p + 1.0) / 2.0$) [S2, unofficial]. For specific parametric spaces (e.g., fire volume), use $x_t = x / \sqrt{x^2 + z^2}$ and $y_t = y_1$ [S6, unofficial].

5.  **Rendering:**
    *   Render the triangle fan using the current view and projection matrices [S3, unofficial].
    *   In the pixel shader, sample the 3D texture using the interpolated texture coordinates [S1][S3, S6, unofficial].
    *   Composite fragments using blending. For translucent/emissive volumes (like fire), use additive blending or depth queuing with the "over" operator [S1][S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def view_aligned_slice_render(volume_texture, camera_pos, camera_target, bbox_vertices, num_slices):
    """
    Renders a volume using view-aligned slicing.
    bbox_vertices: list of 8 vec3, unit cube vertices.
    """
    # 1. View Direction
    view_dir = normalize(camera_pos - camera_target)
    
    # 2. Bounds
    dots = [dot(v, view_dir) for v in bbox_vertices]
    min_z = min(dots) - EPSILON
    max_z = max(dots) + EPSILON
    
    # 3. Slice Parameters
    slice_spacing = (max_z - min_z) / num_slices
    
    # 4. Precompute Edge Data
    edges = compute_cube_edges(bbox_vertices)
    
    # Precompute lambda and lambda_inc for each edge
    lambda_vals = []
    lambda_incs = []
    for edge in edges:
        denom = dot(edge.dir, view_dir)
        if abs(denom) > 1e-6:
            lambda_incs.append(slice_spacing / denom)
            lambda_vals.append((min_z - dot(edge.start, view_dir)) / denom)
        else:
            lambda_incs.append(0.0)
            lambda_vals.append(-1.0)

    # 5. Render Slices Back-to-Front
    for i in range(num_slices - 1, -1, -1):
        intersections = []
        
        for e_idx, edge in enumerate(edges):
            dL = lambda_vals[e_idx] + i * lambda_incs[e_idx]
            if 0.0 <= dL < 1.0:
                pt = edge.start + dL * edge.dir
                intersections.append(pt)
        
        if len(intersections) < 3:
            continue
            
        # 6. Sort Intersections (Pseudo-angle sort relative to centroid)
        centroid = sum(intersections) / len(intersections)
        intersections.sort(key=lambda p: atan2(dot(cross(view_dir, p - centroid), view_dir), dot(p - centroid, cross(view_dir, p - centroid))))
        
        # 7. Triangulate (Fan from index 0)
        indices = []
        for k in range(1, len(intersections) - 1):
            indices.append((0, k + 1, k))
            
        # 8. Create Geometry and Render
        verts_with_tex = []
        for pt in intersections:
            tex = (pt + 1.0) / 2.0
            verts_with_tex.append((pt, tex))
            
        # Simulate GPU rasterization by returning the final vertex/index buffers
        return {"vertices": verts_with_tex, "indices": indices, "texture": volume_texture, "blending": "additive"}

def compute_cube_edges(vertices):
    """Returns 12 edges as (start, direction) tuples for a standard unit cube vertex order."""
    edges = []
    # Bottom face (0,1,3,2)
    edges.append((vertices[0], vertices[1] - vertices[0]))
    edges.append((vertices[1], vertices[3] - vertices[1]))
    edges.append((vertices[3], vertices[2] - vertices[3]))
    edges.append((vertices[2], vertices[0] - vertices[2]))
    # Top face (4,5,7,6)
    edges.append((vertices[4], vertices[5] - vertices[4]))
    edges.append((vertices[5], vertices[7] - vertices[5]))
    edges.append((vertices[7], vertices[6] - vertices[7]))
    edges.append((vertices[6], vertices[4] - vertices[6]))
    # Vertical edges
    edges.append((vertices[0], vertices[4] - vertices[0]))
    edges.append((vertices[1], vertices[5] - vertices[1]))
    edges.append((vertices[2], vertices[6] - vertices[2]))
    edges.append((vertices[3], vertices[7] - vertices[3]))
    return edges
```

## Subtopics

### [Volume Domain Transformation for Rectangular Slicing](11012-volume-domain-transformation-for-rectangular-slicing.md)
A preprocessing technique that transforms an original Axis-Aligned Bounding Box (AABB) volume domain $V$ into a transformed domain $V'$ to ensure all cutting sections are rectangles. It solves the problem of complex polygon clipping and N-gon generation inherent in slicing arbitrary AABBs with parallel planes, thereby simplifying Layered Triangle Area Light (LTC)-based integration. Unlike standard view-aligned slicing which may produce irregular polygons, this method guarantees rectangular cross-sections, avoiding the computational overhead of vertex sorting and multiple clipping branches.

## Operating characteristics
*   **Performance:** Maximizes rendering speed by minimizing the number of planes intersecting the volume and leveraging fixed-function rasterization of triangle fans [S1][S6, unofficial].
*   **Strengths:** Simple implementation, hardware-friendly (triangle fans), efficient for convex volumes [S1][S6, unofficial].
*   **Limitations:** Produces discrete gaps between slices if $N$ is too low; requires back-to-front sorting for correct translucency; assumes convex bounding boxes; texture coordinate mapping can be complex for non-cubic domains [S2, S6, unofficial].
*   **When to use:** Real-time rendering of translucent volumes (e.g., fire, smoke) where performance is critical and the volume is roughly convex [S1][S6, unofficial].

## Background
View-aligned slicing was introduced as a method for real-time volumetric rendering of fire and other translucent phenomena [S1][S6, unofficial]. It was notably used in production systems for games, such as in the *Pseudorandom Noise for Real-Time Volumetric Rendering of Fire in a Production System* paper [S1][S6, unofficial]. The technique leverages the fact that view-aligned planes minimize the number of intersections with the volume's bounding box, allowing for efficient triangle fan generation and hardware-accelerated rasterization [S1][S6, unofficial]. It is often implemented in conjunction with B-spline or de Boor interpolation to decompose complex volumes into sub-volumes (hexahedrons) [S1][S6, unofficial].

## Sources
[S1] Pseudorandom Noise for Real-Time Volumetric Rendering of Fire in a Production System, https://doi.org/10.2312/vg/vg-pbg08/129-136, fetched 2026-10-26
[S2] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S3] TanveerAsif/VisualizationEngine-DirectX11, https://github.com/TanveerAsif/VisualizationEngine-DirectX11, fetched 2026-10-26 (unofficial)
[S4] DoctorTone/MedicalViz, https://github.com/DoctorTone/MedicalViz, fetched 2026-10-27 (unofficial)
[S5] Conradyen/Slice-Base-Volume-Rendering, https://github.com/Conradyen/Slice-Base-Volume-Rendering, fetched 2026-10-27 (unofficial)
[S6] PDF Real-Time Volumetric Rendering of Fire in a Production System ..., https://clas.iusb.edu/math-compsci/_prior-thesis/YVanzine_thesis.pdf, fetched 2026-10-27 (unofficial)
