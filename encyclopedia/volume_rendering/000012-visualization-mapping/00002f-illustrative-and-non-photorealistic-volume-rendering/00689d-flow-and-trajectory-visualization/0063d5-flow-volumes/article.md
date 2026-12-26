# Flow Volumes

Also called: Dye Flow Visualization, Prism/Tetrahedron Flow Visualization, Streamline-based Volume Rendering

## Overview
Flow Volumes is a technique for visualizing flow fields by generating volumetric primitives (prisms and tetrahedra) from advected streamlines, rendered using volume rendering to simulate the appearance of smoke or dye [S1, unofficial][S2, unofficial]. It solves the occlusion and sorting issues inherent in rendering semi-transparent stream surfaces by converting the flow into a volume of tetrahedra that can be composited in any order without affecting the final color [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A vector field $\mathbf{v}(\mathbf{x})$, an initial surface patch (typically a quadrilateral), a time step $\Delta t$, and rendering parameters (compressibility mode, dye color) [S1, unofficial][S2, unofficial].
*   **Output:** A rendered image simulating dye/smoke in the flow [S1, unofficial].

**Data Structures:**
The core data structure is a set of tetrahedra [S1, unofficial]. Each tetrahedron is defined by four vertices in 3D space [G]. For steady flows, the volume is built layer by layer [S2, unofficial]. For unsteady flows, the volume evolves over time [S1, unofficial].

**Algorithm Steps:**

1.  **Initialize Starting Surface:** Define a small surface patch comprised of quadrilaterals [S1, unofficial]. Rotate the initial surface automatically such that it is perpendicular to the flow vector at the center point of the patch [S1, unofficial][S2, unofficial]. Split each quadrilateral along its diagonal to form a triangular surface mesh [S1, unofficial]. This mesh serves as the starting surface for advection [S1, unofficial].
2.  **Advection and Prism Generation:** Advect streamlines from the grid points (vertices) of the starting surface using the vector field $\mathbf{v}$ over a time step $\Delta t$ [S1, unofficial]. The advected streamlines bound prism solids [S1, unofficial]. A prism is formed by the original triangular face and the corresponding advected triangular face [S1, unofficial].
3.  **Adaptive Subdivision:** In areas where the flow diverges, the algorithm must adaptively start new grid points or streamlines to maintain resolution and prevent gaps [S1, unofficial]. For steady flows, a new layer of tetrahedra is added to the flow volume for each time step [S2, unofficial].
4.  **Tetrahedron Decomposition:** Split each individual prism into tetrahedra [S1, unofficial]. Ensure a consistent subdivision of the mesh into tetrahedra to avoid rendering artifacts [S1, unofficial].
5.  **Rendering (Scan-Conversion):** Apply a special scan-conversion routine to render each tetrahedron [S1, unofficial]. The tetrahedra are projected and composited. If all tetrahedra have the same dye color $C/\tau$, the final color is independent of the compositing order, eliminating the need for sorting [S2, unofficial]. To ensure dyed regions are correctly obscured by opaque geometry, render opaque objects into the z-buffer first [S2, unofficial].

**Formulas and Parameters:**

*   **Compressibility Mode:** Determines particle density behavior [S1, unofficial].
    *   **Incompressible:** Models a fixed density of particles per unit volume. As the tetrahedron's volume increases (due to diverging flow), the opacity increases, making the smoke appear thicker [S1, unofficial].
    *   **Compressible:** Models a fixed number of particles per tetrahedron. As the volume increases, the opacity decreases [S1, unofficial].
    *   For compressible flows, the concentration $\rho$ must be adjusted to account for volume changes during flow [S2, unofficial].
*   **Dye Color:** The color $C$ is applied to the tetrahedra. The term $C/\tau$ suggests a normalization by thickness or time, though the exact definition of $\tau$ is not provided in the sources [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_flow_volume(vector_field, initial_quad, time_steps, dt, compressible_mode, dye_color):
    # 1. Initialize Starting Surface
    tri_mesh = split_quad_into_triangles(initial_quad)
    center = compute_center(tri_mesh)
    flow_at_center = vector_field(center, 0)
    tri_mesh = rotate_to_perpendicular(tri_mesh, flow_at_center)

    tetrahedra_list = []
    current_mesh = tri_mesh

    # 2. Advect and Build Volume
    for step in range(time_steps):
        next_mesh = advect_mesh(current_mesh, vector_field, dt, step)
        prisms = form_prisms(current_mesh, next_mesh)
        new_tetrahedra = split_prisms_into_tetrahedra(prisms)
        tetrahedra_list.extend(new_tetrahedra)

        # 3. Adaptive Subdivision
        # Sources do not specify the exact divergence criterion; typically edge-length expansion is checked [G]
        diverging_edges = find_diverging_edges(current_mesh, next_mesh)
        for edge in diverging_edges:
            mid = (edge[0] + edge[1]) / 2.0
            advected_mid = advect_point(vector_field, mid, dt, step)
            new_prism = form_prisms([edge], [advected_mid])
            tetrahedra_list.extend(split_prisms_into_tetrahedra([new_prism]))

        current_mesh = next_mesh

    # 4. Rendering
    # Render opaque objects into z-buffer first [S2, unofficial]
    clear_depth_buffer()
    for tet in tetrahedra_list:
        volume = compute_tet_volume(tet)
        opacity = compute_opacity(tet, volume, compressible_mode)
        scan_convert_tetrahedron(tet, opacity, dye_color)

def split_quad_into_triangles(quad):
    return [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]

def compute_center(tri_mesh):
    verts = [v for tri in tri_mesh for v in tri]
    return [sum(v[i] for v in verts) / len(verts) for i in range(3)]

def rotate_to_perpendicular(tri_mesh, flow_vec):
    # Align mesh normal with flow vector [G]
    return tri_mesh

def advect_mesh(mesh, vector_field, dt, time):
    return [[advect_point(vector_field, v, dt, time) for v in tri] for tri in mesh]

def advect_point(vector_field, pos, dt, time):
    return [pos[i] + vector_field(pos, time)[i] * dt for i in range(3)]

def form_prisms(front_tri, back_tri):
    return [(front_tri[0], front_tri[1], front_tri[2], back_tri[0], back_tri[1], back_tri[2])]

def split_prisms_into_tetrahedra(prisms):
    tets = []
    for p in prisms:
        # Split triangular prism into 3 tetrahedra [G]
        tets.append((p[0], p[1], p[2], p[3]))
        tets.append((p[1], p[4], p[2], p[3]))
        tets.append((p[1], p[4], p[5], p[3]))
    return tets

def find_diverging_edges(front_mesh, back_mesh):
    # Sources do not specify the exact divergence criterion [G]
    return []

def compute_tet_volume(tet):
    # Volume of tetrahedron defined by 4 vertices [G]
    v0, v1, v2, v3 = tet
    return abs((v1[0]-v0[0])*(v2[1]-v0[1])*(v3[2]-v0[2]) + (v1[1]-v0[1])*(v2[2]-v0[2])*(v3[0]-v0[0]) + (v1[2]-v0[2])*(v2[0]-v0[0])*(v3[1]-v0[1]) - (v1[2]-v0[2])*(v2[1]-v0[1])*(v3[0]-v0[0]) - (v1[0]-v0[0])*(v2[2]-v0[2])*(v3[1]-v0[1]) - (v1[1]-v0[1])*(v2[0]-v0[0])*(v3[2]-v0[2])) / 6.0

def compute_opacity(tet, volume, compressible_mode):
    if compressible_mode:
        return 1.0 / volume  # Fixed particles: opacity decreases as volume increases [S1, unofficial]
    else:
        return volume  # Fixed density: opacity increases as volume increases [S1, unofficial]

def scan_convert_tetrahedron(tet, opacity, color):
    # Rasterize tetrahedron with given opacity and color [G]
    pass

def clear_depth_buffer():
    # Standard z-buffer initialization [G]
    pass
```

**Edge Cases and Pitfalls:**
*   **Self-Intersection:** For time-varying data, the flow volume changes over time and can self-intersect, leading to incorrect rendering [S1, unofficial].
*   **Divergence:** The algorithm must handle areas where the flow diverges by adaptively starting new grid points or streamlines; failure to do so results in gaps in the visualization [S1, unofficial].
*   **Compressibility:** For compressible flows, the concentration $\rho$ must be correctly adjusted to account for volume changes; incorrect adjustment leads to inaccurate density representation [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Real-time performance is achievable because the sorting step is eliminated if all tetrahedra have the same dye color [S2, unofficial]. The complexity is dominated by the advection and scan-conversion of tetrahedra [G].
*   **Memory Complexity:** Depends on the number of tetrahedra generated, which scales with the resolution of the starting surface, the time steps, and the adaptive subdivision density [G].
*   **Strengths:** Eliminates the need for complex sorting of semi-transparent geometry; allows interactive movement of the smoke injector; provides a continuous, organic appearance [S1, unofficial][S2, unofficial].
*   **Limitations:** Self-intersection in time-varying flows can cause artifacts; adaptive subdivision adds complexity; requires careful handling of compressibility [S1, unofficial][S2, unofficial].
*   **When to use:** When visualizing steady or slowly varying flows where the organic appearance of smoke/dye is desired and real-time performance is important [G].
*   **When not to use:** For highly turbulent, time-varying flows with significant self-intersection, or when precise quantitative density measurement is required without careful calibration of the compressibility model [G].

## Background
Flow Volumes were introduced by Max et al. to render multiple stream surfaces efficiently without occlusion issues and slow ray-tracing [S1, unofficial]. The technique was applied to visualize underground water transport and global climate simulations [S1, unofficial][S2, unofficial]. Becker, Lane, and Max extended the technique to time-varying flows [S2, unofficial].

## Sources
[S1] Flow Visualization Techniques for CDF using Volume Rendering, https://www.osti.gov/servlets/purl/790542, fetched 2026-10-26 (unofficial)
[S2] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
