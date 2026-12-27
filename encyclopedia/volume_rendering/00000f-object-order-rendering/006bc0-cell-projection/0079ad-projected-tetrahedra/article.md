# Projected Tetrahedra

Also called: Shirley-Tuchman, Shirley and Tuchman

## Overview
Projected Tetrahedra (PT) is an object-order (cell-by-cell) volume rendering technique that approximates a volumetric scalar field by decomposing the domain into tetrahedral cells, projecting them onto the 2D image plane, and compositing the resulting triangles using standard polygonal graphics hardware [S1, unofficial][S3, unofficial][S6, unofficial]. It solves the problem of rendering unstructured grids (such as finite element meshes) with high geometric fidelity, avoiding the stair-stepping artifacts of voxel-based methods and the computational cost of ray casting [S2][S3, unofficial]. Unlike [Tetrahedral Volume Rendering](820-tetrahedral-volume-rendering.md), which often uses two-pass GPU pipelines or differentiable rasterization, PT explicitly generates triangles for hardware rasterization, leveraging the traditional 3D polygon-rendering pipeline for scan conversion and compositing [S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric scalar field defined on an unstructured grid (tetrahedral mesh). If the input contains non-tetrahedral cells (e.g., hexahedra), they are decomposed into tetrahedra [S9][S17, unofficial].
*   **Output:** A 2D color and opacity image.

**Data Structures:**
*   **Tetrahedron:** Defined by 4 vertices $V_0, V_1, V_2, V_3$, each with 3D coordinates $(x,y,z)$ and a scalar value $s$.
*   **Plane Equations:** For each face of the tetrahedron, a plane equation $Ax + By + Cz + D = 0$ is computed to determine face visibility [S7, unofficial][S29, unofficial].
*   **Projection Class:** An integer (1–4) determining the decomposition topology of the projected tetrahedron [S6, unofficial][S22, unofficial].

**Numbered Steps:**

1.  **Preprocessing (View-Dependent):**
    *   Calculate plane equations for all tetrahedron faces based on the current viewpoint [S7, unofficial].
    *   Compute the gradient $\bar{g}$ of the scalar field within each tetrahedron, required for exit scalar calculation [S25].

2.  **Visibility Sorting:**
    *   Sort all tetrahedra in back-to-front order relative to the eyepoint [S1, unofficial][S7, unofficial]. This is typically done using centroid depth or tangential distances to circumscribing spheres [S7, unofficial][S20].

3.  **Projection and Classification (Per Tetrahedron):**
    *   Project the 4 vertices of the tetrahedron into screen space [S3, unofficial].
    *   Classify the tetrahedron based on the visibility of its faces relative to the viewpoint [S29, unofficial]. For each face, compute the dot product of the view vector with the face normal (or test the centroid against the plane equation) [S22, unofficial][S29, unofficial].
    *   Determine the **Projection Class**:
        *   **Class 1:** All 4 faces visible (+ + + +) [S22, unofficial].
        *   **Class 2:** 3 faces visible, 1 hidden (+ + + -) [S22, unofficial].
        *   **Class 3:** 2 faces visible, 2 hidden [S22, unofficial].
        *   **Class 4:** 1 face visible, 3 hidden [S22, unofficial].
    *   Identify the **"Thick Vertex"**: The point on the ray segment traversing the maximum distance through the tetrahedron [S15]. For Class 2, this is the intersection of the front and back edges; for other classes, it is one of the projected vertices [S15].

4.  **Attribute Computation (Ray Integration):**
    *   **Thin Vertices:** Vertices where the ray segment length is zero have zero opacity [S5, unofficial]. Their scalar values are interpolated linearly from the tetrahedron vertices [S6, unofficial].
    *   **Thick Vertex:** Requires ray integration to determine the scalar values at the entry ($s_f$) and exit ($s_b$) points of the ray passing through the thick vertex [S15].
        *   Compute the ray entry point $\bar{v}$ and direction $\bar{d}$ [S25].
        *   Compute the thickness $l$ (ray length inside the tetrahedron) by finding the minimum positive ray parameter $t_i$ among intersections with the relevant faces [S25].
        *   Compute the exit scalar $s_b$ using the linear gradient approximation:
            $$ s_b = s_f + (\bar{g} \cdot \bar{d})l $$
            where $s_f$ is the scalar at the entry point, $\bar{g}$ is the gradient, and $\bar{d}$ is the normalized viewing ray direction [S25].
        *   Compute the average extinction coefficient $\tau_{avg}$ from a transfer function lookup using $s_f$ and $s_b$ [S15].
        *   Compute the integrated opacity $\alpha$ for the thick vertex:
            $$ \alpha = 1 - \exp(-\tau_{avg} l) $$
            [S5, unofficial][S15].
        *   Compute the color $C$ at the thick vertex using the transfer function [S15].

5.  **Scan-Conversion:**
    *   Decompose the projected tetrahedron into 1–4 triangles based on the classification [S6, unofficial].
    *   Assign the computed color and opacity to the triangle vertices [S6, unofficial]. Thin vertices typically have $\alpha=0$ or interpolated $\alpha$, while the thick vertex carries the integrated $\alpha$ and $C$ [S3, unofficial].
    *   Rasterize the triangles using hardware acceleration (Gouraud shading) [S3, unofficial].

6.  **Compositing:**
    *   Accumulate the fragments in back-to-front order using the Porter-Duff over operator:
        $$ C_{out} = C_{in} + C_{cell} \cdot \alpha_{cell} \cdot (1 - \alpha_{in}) $$
        $$ \alpha_{out} = \alpha_{in} + \alpha_{cell} \cdot (1 - \alpha_{in}) $$
        [S13, book][S18, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_projected_tetrahedra(tetrahedra, camera, transfer_function):
    # Step 1: Preprocessing
    for tet in tetrahedra:
        tet.compute_plane_equations(camera.view_direction)
        tet.compute_gradient()

    # Step 2: Visibility Sorting
    sorted_tets = sorted(tetrahedra, key=lambda t: t.centroid_depth(camera), reverse=True)

    # Step 3-6: Per Tetrahedron Processing
    for tet in sorted_tets:
        screen_verts = [camera.project(v) for v in tet.vertices]
        class_id = classify_tetrahedron(tet, camera)
        thick_vertex_idx, triangles = decompose_projection(screen_verts, class_id, tet)
        
        # Ray integration for thick vertex
        ray_origin = camera.position
        ray_direction = normalize(screen_verts[thick_vertex_idx] - ray_origin)
        
        # Find entry and exit parameters by intersecting with faces [S25]
        t_min = float('inf')
        t_max = -float('inf')
        for face in tet.faces:
            denom = dot(ray_direction, face.normal)
            if abs(denom) > 1e-6:
                t = dot(face.normal, ray_origin - face.point) / denom
                if t > 0:
                    t_min = min(t_min, t)
                    t_max = max(t_max, t)
        thickness = t_max - t_min
        
        # Interpolate scalar at entry point
        s_f = barycentric_interpolate(tet, ray_origin + t_min * ray_direction)
        # Compute exit scalar using gradient [S25]
        s_b = s_f + dot(tet.gradient, ray_direction) * thickness
        tau_avg = transfer_function.average_opacity(s_f, s_b)
        alpha_thick = 1.0 - exp(-tau_avg * thickness)
        color_thick = transfer_function.color(s_f, s_b)
        
        for tri in triangles:
            for i, vert_idx in enumerate(tri):
                if vert_idx == thick_vertex_idx:
                    tri.vertices[i].color = color_thick
                    tri.vertices[i].opacity = alpha_thick
                else:
                    # Thin vertices have zero opacity [S5, unofficial]
                    tri.vertices[i].color = barycentric_interpolate_color(tet, screen_verts[vert_idx])
                    tri.vertices[i].opacity = 0.0
        rasterize_and_composite(triangles)

def classify_tetrahedron(tet, camera):
    # Test plane equations to determine class (1,2,3,4) [S7, unofficial]
    visible_faces = [dot(face.normal, camera.view_vector) > 0 for face in tet.faces]
    count = sum(visible_faces)
    return 1 if count == 4 else (2 if count == 3 else (3 if count == 2 else 4))

def decompose_projection(screen_verts, class_id, tet):
    # Decompose projected outline into 1-4 triangles based on class [S6, unofficial]
    # Sources do not specify the exact geometric decomposition algorithm; it depends on the projection class and viewpoint.
    pass 

def barycentric_interpolate(tet, point):
    # Standard barycentric interpolation of scalar values at point within tet [G]
    weights = compute_barycentric_weights(tet.vertices, point)
    return sum(w * v.scalar for w, v in zip(weights, tet.vertices))

def barycentric_interpolate_color(tet, screen_vert):
    # Standard color interpolation based on scalar at screen_vert [G]
    s = barycentric_interpolate(tet, screen_vert)
    return transfer_function.color(s, s)

def rasterize_and_composite(triangles):
    # Hardware rasterization and back-to-front compositing [S13, book]
    pass

def compute_barycentric_weights(vertices, point):
    # Standard barycentric coordinate calculation [G]
    v0, v1, v2, v3 = vertices
    # Simplified for 3D tetrahedron using volume ratios
    vol_tet = abs(dot(v1-v0, cross(v2-v0, v3-v0))) / 6.0
    w0 = abs(dot(v1-point, cross(v2-point, v3-point))) / (6.0 * vol_tet)
    w1 = abs(dot(v0-point, cross(v2-point, v3-point))) / (6.0 * vol_tet)
    w2 = abs(dot(v0-point, cross(v1-point, v3-point))) / (6.0 * vol_tet)
    w3 = abs(dot(v0-point, cross(v1-point, v2-point))) / (6.0 * vol_tet)
    return [w0, w1, w2, w3]
```

## Subtopics

### [Tetrahedral Volume Rendering](820-tetrahedral-volume-rendering.md)
Tetrahedral Volume Rendering (Tetrahedral VR) is a cell-projection technique that renders unstructured tetrahedral meshes by projecting individual tetrahedra onto the screen and compositing them in depth order. It solves the problem of visualizing complex, non-convex, or disconnected unstructured data (such as finite element meshes) with high geometric fidelity, avoiding the stair-stepping artifacts of voxel-based methods. Unlike [Projected Tetrahedra](877-projected-tetrahedra.md), which generates triangles for hardware rasterization, this method typically follows a two-pass GPU pipeline or a differentiable rasterization approach. The core logic involves projecting tetrahedra, determining their screen-space geometry, computing ray intersections, and accumulating color/opacity.

### [Cell Projection of Tetrahedral Meshes (Data Transfer Optimization)](1499-cell-projection-of-tetrahedral-meshes-data-transfer-optimiza.md)
This method addresses the data transfer bottleneck between the CPU and the graphics board in unstructured volume visualization by employing a view-independent description of the mesh. It builds a fixed set of data in a preprocessing step that is reused every frame, allowing for caching and pre-compilation of transfer data. Unlike its sibling [Projected Tetrahedra](877-projected-tetrahedra.md), which produces a continuous stream of triangles that cannot be combined to blocks without significant overhead, this approach pre-defines the geometry to optimize bandwidth usage through OpenGL mechanisms.

### [Alternating Tetrahedral Decomposition](3183-alternating-tetrahedral-decomposition.md)
Alternating Tetrahedral Decomposition partitions a structured cubic grid into tetrahedral volumes for volume rendering. It solves the topological discontinuity problem inherent in decomposing hexahedral cells by alternating between two complementary decomposition schemes across the grid. Unlike single-pattern decompositions, this approach ensures that adjacent cells share faces consistently, preventing T-junctions and rendering artifacts. It serves as the foundational seeding strategy for projected tetrahedra techniques on structured grids.

### [Point-based Projected Tetrahedra](5527-point-based-projected-tetrahedra.md)
Point-based Projected Tetrahedra (PBVR) is a technique for rendering unstructured tetrahedral meshes by approximating each tetrahedron with a single point primitive, using affine transformations to reshape the point footprint and hardware shaders for compositing. It solves the problem of interactively visualizing large, unstructured datasets by eliminating connectivity processing and convolution operations required by traditional splatting or direct face rendering. Unlike its sibling [Projected Tetrahedra](877-projected-tetrahedra.md), which generates and sorts triangles, PBVR generates no additional geometry, representing each tetrahedron as a single rasterized square carrying a single scalar value. This decouples footprint generation and reshaping from the compositing stage, allowing for efficient level-of-detail strategies and robust handling of malformed tetrahedra.

### [Hardware-Assisted Projection](5625-hardware-assisted-projection.md)
Hardware-Assisted Projection is a family of volume rendering techniques that project 3D unstructured grid cells into 2D screen space and use graphics hardware rasterization to compute optical properties per pixel. It addresses the visibility ordering and rendering bottleneck of irregular meshes by leveraging the graphics pipeline for scan conversion and compositing [G]. See [Hardware-Assisted Polyhedron Projection](1453-hardware-assisted-polyhedron-projection.md) for arbitrary convex polyhedra, [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) for tetrahedra, [GPU-based Projected Tetrahedra](7484-gpu-based-projected-tetrahedra.md) for GPU-offloaded classification, [Absorption-Only Radiography via Unsorted Hexahedron Projection](10255-absorption-only-radiography-via-unsorted-hexahedron-projecti.md) for unsorted hexahedra, and [Pre-integrated Volume Rendering for Tetrahedra](16501-pre-integrated-volume-rendering-for-tetrahedra.md) for pre-integrated transfer functions [G].

### [Sorting-free Projected Tetrahedra](7393-sorting-free-projected-tetrahedra.md)
Sorting-free Projected Tetrahedra (SPT) is a volume rendering technique for irregular tetrahedral datasets that approximates back-to-front accumulation using stochastic color composition, thereby eliminating the need for explicit visibility sorting. Unlike its parent [Projected Tetrahedra](877-projected-tetrahedra.md), which requires sorting tetrahedra before rendering, SPT controls particle rendering via opacity as a probability in the rasterization process, avoiding the sorting artifacts inherent in k-buffer methods like [Hardware-Assisted Projection](5625-hardware-assisted-projection.md) (HAVS).

### [Texture-Encoded Isosurfacing](7682-texture-encoded-isosurfacing.md)
Texture-Encoded Isosurfacing is a GPU-accelerated technique for extracting isosurfaces from scalar data defined on tetrahedral meshes. It builds on [Projected Tetrahedra](877-projected-tetrahedra.md) by utilizing the decomposition step to create smaller tetrahedra rather than triangles, allowing the intersection computation to proceed using 2D texturing hardware. Unlike [Projected Tetrahedra](877-projected-tetrahedra.md), which renders triangles that require sorting and depth testing, this method leverages the coincidence of projected front and back faces to compute intersections via texture sampling. It differs from [Flat-Shaded Isosurfaces via 2D Texture Mapping](24203-flat-shaded-isosurfaces-via-2d-texture-mapping.md) by rendering fewer faces per tetrahedron through decomposition into smaller tetrahedra, whereas the sibling method renders a single triangle per projected tetrahedron.

### Screen Space Area Calculation
Calculates the projected area of a tetrahedron in normalized screen space to determine refinement criteria or culling [S32, unofficial]. Project tetrahedron vertices $T, L, R, B$ to screen space [S32, unofficial]. Calculate area sum using cross products: `area ← |(L−T)×(R−T)|+|(R−T)×(B−T)|+|(B−T)×(L−T)|+|(L−B)×(R−B)|` [S32, unofficial]. Return `area / 4` [S32, unofficial]. Pitfall: Triangles cover the total area twice in projection, and cross products yield wedge areas (twice triangle area), necessitating division by 4 [S32, unofficial].

### Hybrid Screen-Space Projection Ray Casting
A method for irregular grids that projects volumetric primitives (tetrahedra) onto screen space to determine visibility order, then casts rays through the resulting 2D triangle list to fetch scalar values [S1, unofficial]. Decompose each volumetric primitive into faces [S1, unofficial]. Project all triangles onto the screen to determine visibility order [S1, unofficial]. Cast a ray through the projected triangles to generate a depth-sorted list [S1, unofficial]. Fetch traversed tetrahedra by stepping through the depth-sorted triangle list [S1, unofficial]. Volume rendering is performed by linearly interpolating between adjacent faces, assuming linear opacity and intensity contribution for each tetrahedron [S1, unofficial]. Pitfall: The list of triangles per pixel must be updated whenever the viewpoint changes, requiring a sorting step [S1, unofficial]. Rendering time: 11 seconds for $256^2$ viewport, up to 100 seconds for $1024^2$ viewport on SGI Power Challenge [S1, unofficial]. Sorting step time: ~2 seconds per viewpoint change [S1, unofficial].

### CellFast
A software algorithm for interactive unstructured volume rendering that moves computations for order-independent transparency and volume scan conversion from CPU to graphics hardware, eliminating the need for a software sorting pass [S30, unofficial]. Steps: I. Preprocess dataset. II. Visibility sort cells (back-to-front). III. Test plane equations to determine class (1,2,3,4) [S7, unofficial]. IV. Project and split cell unique front/back faces [S7, unofficial]. V. Compute color and opacity for thick vertex [S7, unofficial]. VI. (Hardware) Scanconvert new triangles [S30, unofficial]. Pitfall: In the original CellFast implementation on OpenGL accelerated desktops, Steps II-V (visibility sorting, plane equation testing, projection/splitting, and color/opacity computation) saturate the host CPU, leaving graphics hardware running below capacity [S30, unofficial]. Average of 3.4 triangles are written per tetrahedron during the splitting process [S30, unofficial].

### Min-Volume Ellipsoid Approximation
A technique to approximate a tetrahedron's projection by finding the enclosing ellipsoid with the smallest volume, used to simplify constrained minimization over integrals with no closed form [S33]. Note that the unit sphere is the min-volume ellipsoid for the unit tetrahedron $\hat{\sigma}$ [S33]. Apply the transformation $T$ associated with the specific tetrahedron to the unit sphere [S33]. The resulting shape is the min-volume ellipsoid for the represented tetrahedron [S33]. Transfer the transform $T$, the point position in $\mathbb{R}^3$, and its associated scalar value to the GPU [S33]. Use a simple raycaster to determine the projection of the ellipsoid [S33]. Transform rays using $T$ (since reference space is isomorphic to worldspace via $T$) to cull fragments on the GPU based on simple ray-sphere intersection [S33]. Volume scaling factor = $\det(T)$, where $T$ is the transformation matrix mapping the unit tetrahedron to the target tetrahedron [S33]. Since $\det(T)$ is constant for all shapes, $T$ preserves extrema [S33]. Pitfall: Sub-pixel tetrahedra: When tetrahedra approach sub-pixel accuracy, reshaping points is unnecessary as unshaped points (squares) represent them just as well, providing speedups [S33].

### Projected Tetrahedra with MPVONC
The most popular technique for rendering unstructured tetrahedral meshes, combining Projected Tetrahedra with the MPVO with Non-Convexities sorting algorithm [S19, unofficial]. Pitfall: MPVONC sorting is not exact, leading to visual artifacts, but is fast and 'accurate enough' for most applications [S19, unofficial]. PT has accuracy and implementation issues leading to incorrect images [S19, unofficial]. Most existing codes do not generate strictly correct images and are often limited to parallel projections due to implementation limitations [S19, unofficial].

### Tetrahedron to Prismoid Decomposition
Decomposes a general tetrahedron into prismoids (triangular prisms) to enable screen-space barycentric interpolation of inverse depth ($1/z$) for volume rendering [S34, unofficial]. Determine the screen-space projection of the tetrahedron vertices [S34, unofficial]. If the projection forms a single triangle (Case 1), decompose into three prismoids [S34, unofficial]. If the projection forms a quad (Case 2), decompose into four prismoids [S34, unofficial]. For Case 1 (triangle projection): Identify silhouette vertices $p_{0:2}$ and the internal vertex $p_3$ [S34, unofficial]. Compute screen-space positions: $p_{0:3} = \frac{t_{a:d} \times xy}{t_{a:d} \times w}$, where $a,b,c,d$ are tetrahedron vertex indices ordered clockwise for $p_{0:2}$ [S34, unofficial]. For Case 1, set depths for silhouette vertices $p_{0:2}$ as equal for front and back faces: $z_{min0:2} = z_{max0:2} = \frac{t_{a:c} \times z}{t_{a:c} \times w}$ [S34, unofficial]. For Case 1, compute depth $z_0$ for $p_3$ (which is the projection of tetrahedron vertex $t_d$): $z_0 = \frac{t_d \times z}{t_d \times w}$ [S34, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Time complexity is linear in the number of tetrahedra; it does not depend on the number of isosurfaces nor on the employed transfer functions [S21, unofficial].
*   Memory usage is approximately 16 bytes per element of tetrahedral and vertex textures, and approx. 20 bytes per tetrahedron (assuming 4 tets per vertex) [S16].

**Measured Performance:**
*   On a Dell 530 with Pentium 4 CPU 2GHz and nVidia GeForce4, the method achieves interactive rates [S21, unofficial].
*   On SGI Power Challenge, rendering time was 11 seconds for a $256^2$ viewport and up to 100 seconds for a $1024^2$ viewport [S1, unofficial].
*   Sorting step time is ~2 seconds per viewpoint change, considered negligible for resolutions $> 512^2$ [S1, unofficial].

**Scaling:**
*   The method scales well with hardware acceleration for scan conversion and compositing [S7, unofficial].
*   However, visibility sorting and projection decomposition (Steps II-V in CellFast) can saturate the host CPU, leaving graphics hardware underutilized in software implementations [S30, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Efficient use of graphics hardware for scan conversion; handles unstructured grids without resampling; avoids voxel artifacts [S2][S7, unofficial].
*   **Limitations:** Requires visibility sorting, which can be expensive; accuracy issues with MPVO sorting; implementation complexity for arbitrary transfer functions without pre-integration [S19, unofficial][S30, unofficial].
*   **When to use:** Interactive visualization of unstructured tetrahedral meshes where geometric fidelity is important [S2][S7, unofficial].
*   **When not to use:** When exact visibility ordering is strictly required without approximation artifacts, or when the dataset is extremely large and CPU-based visibility sorting becomes a performance bottleneck [S19, unofficial][S30, unofficial].

## Background
Projected Tetrahedra was proposed by Shirley and Tuchman in 1990 [S1, unofficial][S3, unofficial]. It was one of the first algorithms for projecting cells of unstructured grids, leveraging the traditional 3D polygon-rendering pipeline [S1, unofficial][S2]. The method has been widely adopted and implemented in visualization toolkits such as VTK (`vtkProjectedTetrahedraMapper`) and OpenGL Volumizer [S10][S11]. It is often combined with MPVO (Most Perpendicular View Order) sorting for visibility ordering [S18, unofficial][S19, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] A Hardware-Assisted Visibility-Ordering Algorithm With Applications To Volume Rendering, https://doi.org/10.2312/vissym/vissym01/235-242, fetched 2026-10-24
[S3] Unstructured Volume Rendering Unstructured Volume Rendering. Grid Types. Structured Grids:. uniform. regular. rectilinear. curvilinear. Unstructured Grids:. regular. irregular. hybrid. curv, https://www.slideserve.com/tmauriello/unstructured-volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S4] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
[S5] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S6] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S7] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S8] PDF Projected Tetrahedra Revisited: A Barycentric Formulation Applied to ..., https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27
[S9] DAV Center: Projected Tetrahedra, https://daac.hpc.mil/gettingStarted/Projected_Tetrahedra.html, fetched 2026-10-27
[S10] VTK: vtkProjectedTetrahedraMapper Class Reference, http://www.vtk.org/doc/nightly/html/classvtkProjectedTetrahedraMapper.html, fetched 2026-10-27
[S11] Chapter 7. Irregular Grids: The Projected Tetrahedra Render ..., https://techpubs.jurassic.nl/library/manuals/4000/007-4389-010/sgi_html/ch07.html, fetched 2026-10-27
[S12] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S13] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S14] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S15] PDF Volume and Isosurface Rendering with GPU-Accelerated Cell Projection*, https://graphics.tudelft.nl/~marroquim/publications/pdfs/marroquim-CGF2008.pdf, fetched 2026-10-27
[S16] PDF GPU-Based Cell Projection for Interactive Volume Rendering, https://graphics.tudelft.nl/~marroquim/publications/pdfs/marroquim-sibgrapi2006.pdf, fetched 2026-10-27
[S17] Volume and Isosurface Rendering with GPU‐Accelerated Cell Projection, https://www.researchgate.net/publication/227523087_Volume_and_Isosurface_Rendering_with_GPU-Accelerated_Cell_Projection, fetched 2026-10-27 (unofficial)
[S18] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S19] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S20] PDF Parallel Unstructured Volume Rendering in ParaView, https://www.kennethmoreland.com/documents/ParallelVolRen.pdf, fetched 2026-10-27
[S21] (PDF) Tetrahedral projection using vertex shaders - ResearchGate, https://www.researchgate.net/publication/221247894_Tetrahedral_projection_using_vertex_shaders, fetched 2026-10-28 (unofficial)
[S22] Projected Tetrahedra - DocsLib, https://docslib.org/doc/12619673/projected-tetrahedra, fetched 2026-10-27 (unofficial)
[S23] Tetrahedral Projection using Vertex Shaders, https://www.kennethmoreland.com/gator/volvis2002.pdf, fetched 2026-10-28
[S24] Cell projection of meshes with non-planar faces, https://digital.library.unt.edu/ark:/67531/metadc1408947/?q=projected tetrahedra, fetched 2026-10-28 (book)
[S25] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S26] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S27] (PDF) Image-space visibility ordering for cell projection volume ..., https://www.researchgate.net/publication/8193687_Image-space_visibility_ordering_for_cell_projection_volume_rendering_of_unstructured_data, fetched 2026-10-29 (unofficial)
[S28] PDF Hardware-Assisted Visibility Sorting for Unstructured Volume Rendering, https://www.sci.utah.edu/~stevec/papers/havs.pdf, fetched 2026-10-29
[S29] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S30] (PDF) An Architecture For Interactive Tetrahedral Volume ..., https://www.researchgate.net/publication/221257851_An_Architecture_For_Interactive_Tetrahedral_Volume_Rendering, fetched 2026-11-01 (unofficial)
[S31] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S32] Direct volume rendering of tree-based tetrahedral adaptive mesh refinement data, https://repository.bilkent.edu.tr/items/fcbc592a-2646-49af-8b84-67308b6fd3e9, fetched 2026-10-27 (unofficial)
[S33] PDF Hardware-Assisted Point-Based Volume Rendering of Tetrahedral Meshes, https://www.sci.utah.edu/~eranders/papers/pbvr.pdf, fetched 2026-10-28
[S34] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
