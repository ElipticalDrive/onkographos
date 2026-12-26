# Velocity Voxelization
## Overview
Velocity Voxelization computes the instantaneous velocity of an obstacle at each grid cell containing part of the obstacle's boundary, enabling the simulation of fluid interacting with moving objects [S1, unofficial]. It differs from standard inside-outside voxelization by explicitly encoding the interpolated velocity vector at triangle-slice intersections into a 3D texture, rather than just marking occupancy [S1, unofficial]. This method is best suited for watertight closed meshes to ensure consistent front/back face processing [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A watertight 3D mesh, vertex positions from the previous frame ($\mathbf{p}^{n-1}$) and current frame ($\mathbf{p}^n$), and a 3D grid texture representing the simulation domain [S1, unofficial].
- Output: A 3D texture where boundary cells contain the interpolated velocity vector $\mathbf{v}$ of the obstacle at that location [S1, unofficial].

**Data Structures:**
- Vertex Buffer: Stores pairs of positions $(\mathbf{p}_i^{n-1}, \mathbf{p}_i^n)$ for each vertex $i$ [S1, unofficial].
- 3D Texture: A volumetric grid representing the simulation domain [S1, unofficial].

**Parameters:**
- $\Delta t$: Time step between frames $n-1$ and $n$ [S1, unofficial].
- $w$: Offset distance for the quad thickness, equal to the diagonal length of one texel in a slice of the 3D texture [S1, unofficial].

**Steps:**
1. **Compute Per-Vertex Velocity:** For each vertex $i$, calculate the instantaneous velocity $\mathbf{v}_i$ using the forward difference approximation in a vertex shader:
   $$ \mathbf{v}_i = \frac{\mathbf{p}_i^n - \mathbf{p}_i^{n-1}}{\Delta t} $$
   [S1, unofficial]
2. **Iterate Grid Slices:** Render the mesh once for each slice of the 3D grid to determine the intersection of each triangle with the current slice plane [S1, unofficial].
3. **Triangle-Slice Intersection:** For each triangle, intersect each of its three edges with the slice plane [S1, unofficial]. If exactly two edge-slice intersections are found, the intersection is a segment [S1, unofficial]. If the intersection is a triangle, point, or empty, no velocity data is written for this triangle in this slice [S1, unofficial].
4. **Interpolate Edge Velocities:** For the two intersection points defining the segment, interpolate the velocity from the triangle's vertices along the respective edges [S1, unofficial].
5. **Generate Quad Vertices:** Create a "thickened" quad to cover the grid cells intersected by the segment [S1, unofficial]. The quad consists of four vertices: two correspond to the segment endpoints with their interpolated velocities, and the other two are offset from the endpoints by distance $w$ in the direction of the projection of the triangle's normal onto the slice plane [S1, unofficial].
6. **Render Quad:** Output the quad as a two-triangle strip (since geometry shaders cannot output quads directly) using additive blending into the 3D texture [S1, unofficial]. The rasterization interpolates the velocity values across the covered grid cells [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_vertex_velocity(p_prev, p_curr, dt):
    return (p_curr - p_prev) / dt

def lerp(a, b, t):
    return [a[i] + t * (b[i] - a[i]) for i in range(3)]

def normalize(v):
    l = (sum(x*x for x in v))**0.5
    if l < 1e-6: return [0.0, 0.0, 0.0]
    return [x / l for x in v]

def project_onto_slice(normal, slice_normal):
    # Projection of normal onto slice plane: n - (n·s)s
    # Assumes slice_normal is a unit vector [G]
    dot_ns = sum(n * s for n, s in zip(normal, slice_normal))
    return [normal[i] - dot_ns * slice_normal[i] for i in range(3)]

def process_slice(triangles, slice_z, w, slice_normal):
    quad_vertices = []
    for tri in triangles:
        v0, v1, v2 = tri
        edges = [(v0, v1), (v1, v2), (v2, v0)]
        intersections = []
        for start_v, end_v in edges:
            p_start, p_end = start_v.pos, end_v.pos
            denom = p_end[2] - p_start[2]
            if abs(denom) > 1e-6:
                t = (slice_z - p_start[2]) / denom
                if 0.0 <= t <= 1.0:
                    p_intersect = lerp(p_start, p_end, t)
                    v_intersect = lerp(start_v.vel, end_v.vel, t)
                    intersections.append((p_intersect, v_intersect))
        if len(intersections) == 2:
            p_a, v_a = intersections[0]
            p_b, v_b = intersections[1]
            proj_normal = project_onto_slice(tri.normal, slice_normal)
            d = normalize(proj_normal)
            p_a_off = [p_a[i] + w * d[i] for i in range(3)]
            p_b_off = [p_b[i] + w * d[i] for i in range(3)]
            # Two-triangle strip: A, B, A_off, B_off
            quad_vertices.extend([
                (p_a, v_a), (p_b, v_b), (p_a_off, v_a), (p_b_off, v_b)
            ])
    return quad_vertices
```
[G] The pseudocode assumes the slice plane is aligned with the Z-axis for simplicity. The source mentions additive blending as an alternative to stencil buffers [S1, unofficial].

## Subtopics

### [Geometry Shader for Velocity Voxelization](3083-geometry-shader-for-velocity-voxelization.md)
This method computes the obstacle velocity at each grid cell containing part of the obstacle's boundary by projecting 3D triangle intersections onto 2D slice planes. It differs from standard voxelization by outputting a 1-voxel wide quadrilateral for each intersecting triangle edge, explicitly encoding the interpolated velocity vector at the intersection point. This allows the subsequent rasterization or accumulation step to directly populate velocity fields without post-processing interpolation.

### Velocity Field Controller
This variant prevents fluid from flowing through moving or floating objects by adjusting the pressure of boundary cells and marking object cells as Obstacle [S2, unofficial]. It takes a list of areas and specified velocities, then sets those areas to the prescribed velocity [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Requires watertight meshes for consistent results [S1, unofficial].
- **When to use:** Best suited for watertight closed meshes [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Originating from the GPU Gems 3 chapter on Real-Time Simulation and Rendering of 3D Fluids, this method was developed to handle dynamic obstacles in fluid simulations [S1, unofficial]. It builds on the inside-outside voxelization technique but extends it to capture kinematic data [S1, unofficial].

## Sources
[S1] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
