# GPU-based Ray Traversal on Tetrahedral Meshes

Also called: GPU-based Ray Tracing on Tetrahedral Meshes, Ray tracing through tetrahedral grid, Ray Casting in Tetrahedral Meshes

## Overview
A multi-pass hardware-based algorithm for volume rendering on unstructured tetrahedral meshes that traverses rays front-to-back, stopping at intersected cell faces to compute color and opacity for segments, and accumulating the volume integral entirely on graphics hardware to remove memory bottlenecks [S1, unofficial]. It differs from CPU-based traversal by storing mesh and traversal data in GPU textures, enabling concurrent processing for all pixels [S3, unofficial]. Unlike [Pixel Ray Image (PRI)](2467-pixel-ray-image-pri.md), which may use different accumulation strategies, this method strictly relies on iterative render passes to step through the tetrahedral connectivity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Unstructured tetrahedral mesh (vertices, normals, scalars, neighbor indices) [S1, unofficial]. View parameters including camera position and direction [S6, unofficial]. Viewport size [S1, unofficial].
*   **Output:** Final color buffer (RGBA) representing the volume rendering.

**Data Structures:**
1.  **Mesh Data:** Stored in four 3D floating-point textures (32-bit precision) [S1, unofficial].
    *   Texture 1: Vertex positions.
    *   Texture 2: Normals.
    *   Texture 3: Scalar values (density).
    *   Texture 4: Neighbor indices. Indices are encoded in two components (e.g., RGB or RGBA, using only two channels) [S1, unofficial].
2.  **Traversal Data:** Stored in floating-point 2D textures with dimensions equal to the viewport size [S1, unofficial]. These textures act as ping-pong buffers between passes [S1, unofficial]. Fields include:
    *   Current cell index.
    *   Intersection point (3D coordinates).
    *   Raster position (2D screen coordinates) [S1, unofficial].
    *   Texture coordinates (u, v, t, r, g, b, a, j, g) [S1, unofficial].
    *   Accumulated color and transmittance.

**Algorithm Steps:**
The algorithm consists of an initialization pass followed by iterative traversal passes [S1, unofficial].

1.  **Initialization (1 Pass):**
    *   Determine the first hit of the ray with the mesh boundary [S1, unofficial].
    *   Compute the entry point $p_0$ and the ray direction [S1, unofficial].
    *   Store the current cell, intersection point, accumulated color, raster position, and texture coordinates in the traversal data textures [S1, unofficial].

2.  **Traversal Loop (n Passes):**
    For each pass, execute the following for every active pixel (ray):
    *   **Check Termination:** If the current cell index is -1, the ray has exited the mesh [S1, unofficial].
    *   **Compute Exit Point:** Determine the exit point $p_1$ of the current tetrahedron along the ray [S2, book].
    *   **Determine Scalar Value:** Sample the scalar value (density $\sigma$) at the exit point or within the current cell segment [S1, unofficial].
    *   **Compute Ray Integral:** Calculate the contribution of the segment from the entry point to the exit point [S1, unofficial]. The contribution $E_i$ of the $i$-th segment bounded by distances $s_i$ and $s_{i+1}$ (length $\Delta s_i$) with constant optical properties $c_i$ (color/emission) and $\tau_i$ (extinction coefficient) is given by [S2, book]:
        $$ E_i = \int_{s_i}^{s_{i+1}} \tau_i c_i \exp\left(-\int_0^s \tau(u) du\right) ds $$
        Simplifying for constant $\tau_i$ and $c_i$ within the segment:
        $$ E_i = c_i (1 - e^{-\tau_i \Delta s_i}) \exp\left(-\int_0^{s_i} \tau(u) du\right) $$
        Where the term $\exp\left(-\int_0^{s_i} \tau(u) du\right)$ is the accumulated transmittance from previous segments [S2, book].
    *   **Blend to Color Buffer:** Update the accumulated color and opacity using the computed segment contribution [S1, unofficial].
    *   **Proceed to Adjacent Cell:** Use the neighbor pointer associated with the exit face to find the next tetrahedron [S2, book].

**Termination and Optimization:**
*   **Early Z-Test:** Exploit the `GL_LESS` depth test to discard finished rays [S1, unofficial].
*   Write `znear` if the current cell equals -1 [S1, unofficial].
*   Z-updates occur only after even traversal passes [S1, unofficial].
*   **Final Result:** The final result is always stored in texture set 0 [S1, unofficial].
*   Color is copied in the traversal pass if the current cell is -1 [S1, unofficial].
*   DirectX 9 occlusion queries can be used to determine if further passes are necessary [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_pass(viewport_width, viewport_height, mesh_textures):
    for y in range(viewport_height):
        for x in range(viewport_width):
            # Standard ray setup from camera to pixel
            ray_origin = compute_ray_origin(x, y)
            ray_direction = compute_ray_direction(x, y)
            # Intersect ray with mesh boundary to find first hit
            hit = intersect_ray_mesh(ray_origin, ray_direction, mesh_textures)
            if hit is not None:
                current_cell = hit.cell_index
                entry_point = hit.point
                accumulated_color = [0.0, 0.0, 0.0, 0.0]
                transmittance = 1.0
            else:
                current_cell = -1
                entry_point = [0.0, 0.0, 0.0]
                accumulated_color = [0.0, 0.0, 0.0, 0.0]
                transmittance = 1.0
            # Write to ping-pong 2D traversal textures
            write_traversal_data(x, y, current_cell, entry_point, accumulated_color, transmittance)

def traversal_pass(viewport_width, viewport_height, mesh_textures, pass_count):
    for y in range(viewport_height):
        for x in range(viewport_width):
            current_cell, entry_point, accumulated_color, transmittance = read_traversal_data(x, y)
            ray_direction = get_ray_direction(x, y) # Standard per-pixel direction

            if current_cell == -1:
                # Ray finished, copy to final buffer
                write_final_buffer(x, y, accumulated_color)
                continue

            # Get tetrahedron vertices and neighbor indices from 3D textures
            tet_verts = fetch_tet_vertices(current_cell, mesh_textures)
            neighbors = fetch_neighbor_indices(current_cell, mesh_textures)

            # Compute exit point by intersecting ray with tet faces
            exit_point, exit_face_idx = intersect_ray_tet(entry_point, ray_direction, tet_verts)

            segment_length = length(exit_point - entry_point)

            # Sample scalar (density/extinction) at exit point or within cell
            extinction = sample_scalar(exit_point, mesh_textures)

            # Compute segment contribution using volume rendering integral
            # E_i = c_i * (1 - exp(-extinction * segment_length)) * transmittance
            # Assuming constant color c_i per cell or derived from scalar
            color_contribution = compute_cell_color(extinction) * (1.0 - exp(-extinction * segment_length)) * transmittance

            new_color = [accumulated_color[i] + color_contribution[i] for i in range(3)]
            new_transmittance = transmittance * exp(-extinction * segment_length)

            next_cell = neighbors[exit_face_idx]

            write_traversal_data(x, y, next_cell, exit_point, new_color, new_transmittance)

            if next_cell == -1:
                # Termination optimization: write znear to discard finished rays
                # Z-updates only occur after even traversal passes
                if pass_count % 2 == 0:
                    write_depth(x, y, znear)
```

**Parameters:**
*   **Precision:** 32-bit floating point for all textures [S1, unofficial].
*   **Convexification:** Requires the mesh to be convexified. Exterior cells are marked as imaginary (-1 or similar) to be ignored [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-Convex Meshes:** The algorithm strictly handles only convex meshes [S3, unofficial].
*   **Local Intersections:** Local intersection (or self-intersection) occurs when a tetrahedron is flipped and cuts into another tetrahedron's volume [S6, unofficial]. This is a bottleneck in ray tracing where the algorithm jumps from one cell to another without looking at other cells [S6, unofficial].
*   **Dynamic Meshes:** The method requires a precomputed lookup table for blending (step 3 in some variants) which assumes a static mesh [S6, unofficial].

## Subtopics

### Local Intersection Handling in Ray Traversal
Local intersection (or self-intersection) occurs when a tetrahedron is flipped and cuts into another tetrahedron's volume [S6, unofficial]. This is a bottleneck in ray tracing where the algorithm jumps from one cell to another without looking at other cells [S6, unofficial]. Because the algorithm is not aware of local intersections and does not analyze the neighborhood, the intersecting tetrahedron fails to contribute to the viewing ray, resulting in an invalid pixel color due to an incomplete list of fragments [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of pixels in the viewport (for traversal data) and the size of the mesh (for 3D textures) [S1, unofficial].
*   **Performance:** GPU performance outpaces CPU, leading to good scaling as GPUs get faster [S3, unofficial]. The method removes the memory bottleneck by keeping all computations on the GPU [S1, unofficial].
*   **Strengths:** Parallel implementation is straightforward; no random access memory writes required; fast ray traversal; concurrent mesh traversal for all pixels [S1, unofficial].
*   **Limitations:** Strictly handles only convex meshes; cannot handle re-entry of rays; suffers from completeness issues with deforming meshes (smoke); requires precomputed lookup tables for static meshes [S3, unofficial][S6, unofficial].
*   **When to Use:** Not given in the sources [S1, unofficial].
*   **When Not to Use:** Dynamic meshes (smoke), non-convex meshes, or scenes requiring accurate handling of local/global self-intersections [S6, unofficial].

## Background
The method was proposed by Manfred Weiler et al. [S1, unofficial][S3, unofficial]. It is based on the work of Garrity [S2, book], who showed how to trace a ray through a tetrahedral grid by determining the exit face and following neighbor pointers. Weiler et al. implemented this on a GPU, storing mesh and traversal data in textures to enable hardware-based rendering [S3, unofficial]. The technique uses a convexification approach proposed by Williams [S3, unofficial]. It is implemented on a GPU by Weiler et al. [S2, book].

## Sources
[S1] Hardware-Based Volume Ray Casting, https://doi.org/10.2312/egt.20031107, fetched 2026-10-26 (unofficial)
[S2] Local and Global Illumination in the Volume Rendering Integral, https://avishek.net/assets/papers/nerfs/local-and-global-illumination-rendering-integral.pdf, fetched 2026-10-27 (book)
[S3] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S4] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S5] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S6] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
