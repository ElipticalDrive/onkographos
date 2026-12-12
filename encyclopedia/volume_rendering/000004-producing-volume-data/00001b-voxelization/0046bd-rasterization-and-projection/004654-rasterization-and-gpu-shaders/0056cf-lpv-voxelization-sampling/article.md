# LPV Voxelization Sampling

Also called: Area Light Voxelization for LPV, Area Lights Voxelization for Light Propagation Volumes, LPV Area Light Voxelization, VPL Voxelization

## Overview
LPV Voxelization Sampling is a method to improve the simulation of direct illumination from area light sources within the Light Propagation Volumes (LPV) technique by voxelizing the area light source mesh geometry into a voxel volume of the same resolution as the LPV grid [S1, S2, unofficial]. It differs from dense sampling approaches by generating a single Virtual Point Light (VPL) per intersected LPV cell, ensuring optimal sample distribution without under-sampling (dimly lit scenes) or over-sampling (unnecessary performance cost) [S1, S2, unofficial]. It builds on [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md) by utilizing the GPU rasterizer to map triangle intersections to grid cells [S1, S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Area light source mesh (list of triangles) [S1, S2, unofficial].
*   LPV grid parameters: resolution $(N, N, N)$, bounding box, and orientation of the 6 faces [G].
*   Triangle properties: position, normal, and optionally per-vertex emission directions (for non-homogeneous lights) [S1, S2, unofficial].
*   LPV data structure: 3D array of Spherical Harmonic (SH) coefficients (4 coefficients per color channel, 3 channels) and a VPL counter per cell [S1, S2, unofficial].

**Outputs:**
*   Updated LPV grid: SH coefficients weighted by the number of VPLs in each cell [S1, S2, unofficial].
*   (Implicit) A set of VPLs injected into the LPV for the propagation stage [S1, S2, unofficial].

### Data Structures
*   **LPV Grid:** A 3D array of size $N \times N \times N$ [S1, S2, unofficial]. Each cell stores:
    *   `sh_coeffs[3][4]`: Spherical Harmonic coefficients for R, G, B channels. 2-band SH is used, resulting in 4 coefficients per channel [S1, S2, unofficial].
    *   `vpl_count`: Integer counter for the number of VPLs injected into the cell [S1, S2, unofficial].
*   **VPL:** Defined by:
    *   `position`: Center of the intersecting LPV cell [S1, S2, unofficial].
    *   `direction`: Normalized direction of radiance emission [S1, S2, unofficial].
    *   `flux`: Radiant flux of the triangle (or intersection area) [S1, S2, unofficial].

### Algorithm Steps

1.  **Face Selection:** For each triangle, determine which of the 6 LPV faces yields the largest projected surface area. Project the triangle vertices onto the plane of this chosen face [S1, unofficial].
2.  **Rasterization Setup:** Render the area light source mesh in a viewport with resolution equal to the LPV face resolution ($N \times N$) [S1, S2, unofficial].
3.  **Geometry Shader Processing:**
    *   Project the triangle vertices onto the selected LPV face plane [S1, S2, unofficial].
    *   Expand the triangle outwards using the method by Hasselgren et al. (2005) to ensure fragments are generated for cells whose centers are partially intersected by the triangle but lie outside the original triangle boundary [S1, S2, unofficial].
4.  **Fragment Shader Processing (Per Fragment):**
    *   For each fragment, obtain the normalized clipspace coordinates $(x, y, z)$ and map them to LPV cell indices $(A_x, A_y, A_z)$ [S1, S2, unofficial].
    *   **Z-Axis Intersection Check:** The rasterizer may not produce fragments for all cells intersected along the Z-axis (depth) [S1, S2, unofficial]. Check only 3 specific cells along the Z-axis for intersection with the *initial* (non-expanded) triangle: $(A_x, A_y, A_z-1)$, $(A_x, A_y, A_z)$, and $(A_x, A_y, A_z+1)$, where $(A_x, A_y)$ are the face coordinates and $A_z$ is the depth coordinate [S1, S2, unofficial].
    *   Use the test proposed by Akenine-Möller (2001) to verify if the triangle intersects these Z-axis cells [S1, S2, unofficial].
    *   If the cell is not in the pre-computed initial intersections, skip injection to prevent incorrect radiance from the expanded triangle covering outside areas [S1, S2, unofficial].
5.  **VPL Generation and Injection:**
    *   For each intersected LPV cell, create a VPL with:
        *   Position: Center of the LPV cell [S1, S2, unofficial].
        *   Direction: Normalized emission direction of the triangle (or interpolated from vertices for non-homogeneous lights) [S1, S2, unofficial].
        *   Flux: Radiant flux of the triangle [S1, S2, unofficial].
    *   Compute the clamped cosine lobe coefficients $D_i$ in terms of zonal spherical harmonics along the negative Z-axis, rotated to the emission direction [S1, S2, unofficial].
    *   Use atomic operations to update the LPV cell's SH coefficients and VPL counter to handle parallel fragment shader execution [S1, S2, unofficial].
    *   Accumulate unweighted SH coefficients: $D_{accum} += D_i \cdot C_i$, where $D_i$ are the coefficients of the clamped cosine lobe for the $i$-th VPL, and $C_i$ is the intensity of the color channel for the $i$-th VPL [S1, S2, unofficial].
    *   Increment the VPL counter for the cell [S1, S2, unofficial].
6.  **Post-Processing (Compute Shader):**
    *   After all fragments are processed, iterate through the LPV grid [S1, S2, unofficial].
    *   Weight the SH coefficients by the inverse of the VPL count for each cell to normalize the accumulated radiance: $D_0 = \frac{1}{N} \sum_{i=0}^{N} D_i \cdot C_i$, where $N$ is the number of VPLs in the cell [S1, S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lpv_voxelization_sampling(triangles, lpv_resolution, lpv_grid):
    # Pre-compute initial intersections for all triangles to guard against expanded triangle overlap
    initial_intersections = {}
    for tri_idx, tri in enumerate(triangles):
        best_face = get_best_projection_face(tri)
        projected_tri = project_to_plane(tri, best_face)
        bbox = get_bounding_box(projected_tri)
        candidates = []
        for x in range(bbox.min_x, bbox.max_x + 1):
            for y in range(bbox.min_y, bbox.max_y + 1):
                for z_offset in [-1, 0, 1]:
                    cell_pos = get_cell_position(x, y, z_offset, best_face)
                    if is_triangle_intersecting_box(tri, cell_pos.min, cell_pos.max):
                        candidates.append((x, y, z_offset, best_face))
        initial_intersections[tri_idx] = candidates

    # Simulate GPU rasterization pass on expanded triangles
    expanded_triangles = expand_triangles(triangles)
    for frag in rasterize(expanded_triangles, lpv_resolution):
        ax, ay, az = get_cell_indices(frag)
        best_face = frag.face
        tri_idx = frag.triangle_id
        
        # Guard: only inject if cell was in initial intersections
        if (ax, ay, az, best_face) not in initial_intersections[tri_idx]:
            continue
            
        tri = triangles[tri_idx]
        emission_dir = get_emission_direction(tri, frag.barycentric_coords)
        vpl_flux = get_triangle_flux(tri)
        
        # Compute SH coefficients for this VPL (clamped cosine lobe)
        d_i = compute_cosine_lobe_coeffs(emission_dir, vpl_flux)
        
        cell = lpv_grid[ax][ay][az]
        
        # Atomic update: accumulate unweighted SH coefficients
        for c in range(3):
            for k in range(4):
                cell.sh_coeffs[c][k] += d_i[c][k]
                
        # Atomic increment VPL counter
        cell.vpl_count += 1

    # Post-processing: weight coefficients in compute shader
    for ax in range(lpv_resolution):
        for ay in range(lpv_resolution):
            for az in range(lpv_resolution):
                cell = lpv_grid[ax][ay][az]
                if cell.vpl_count > 0:
                    inv_n = 1.0 / cell.vpl_count
                    for c in range(3):
                        for k in range(4):
                            cell.sh_coeffs[c][k] *= inv_n
```

### Parameters
*   **LPV Resolution:** Must match the resolution of the 3D grid used in the LPV technique. Tested at $32^3$ and $64^3$ [S1, S2, unofficial].
*   **Spherical Harmonics Band:** 2-band spherical harmonics are used, resulting in 4 coefficients per color channel (R, G, B) [S1, S2, unofficial].
*   **Color Channels:** 3 color channels (R, G, B) are computed, each with 4 SH coefficients [S1, S2, unofficial].

### Edge Cases and Pitfalls
*   **Under-sampling:** If the sample set does not cover every LPV cell intersecting the area light source surface, the scene appears dimly lit because necessary radiance is not introduced into all cells [S1, S2, unofficial].
*   **Rasterizer Fragment Generation:** The GPU rasterizer does not generate fragments whose centers are outside the rasterized triangle, even if the triangle partially intersects them. This prevents VPL generation for partially intersected cells [S1, S2, unofficial].
*   **Expanded Triangle Overlap:** The expanded triangle used to cover partially intersected fragments may also cover centers of fragments completely outside the triangle. This requires pre-computation of intersections with the initial triangle to prevent incorrect radiance injection [S1, S2, unofficial].
*   **Homogeneity Assumption:** The method assumes homogeneous information (radiant flux and emission direction) on the surface of all triangles. When surface information is inhomogeneous, minor visual errors occur, though results remain close to optimal dense sampling with large sample counts [S1, S2, unofficial].
*   **Direct Specular Quality:** Direct specular illumination quality is lower than diffuse due to low LPV resolution and the use of 2-band spherical harmonics, which are chosen for performance reasons [S1, S2, unofficial].

## Subtopics

### [Radiance Distribution Approximation for Non-Homogeneous Lights](15820-radiance-distribution-approximation-for-non-homogeneous-ligh.md)
This method approximates the radiance distribution on mesh triangles where emission direction varies across the surface, using clamped cosine lobes distributed over an Axis-Aligned Bounding Box (AABB) of the intersection area projection. It differs from spherical harmonic approaches by using a discrete set of cosine lobes, which is sufficient for the 2-band spherical harmonics used in LPV systems.

### [Textured Area Lights Sampling](15821-textured-area-lights-sampling.md)
Textured Area Lights Sampling is a method to store and sample radiant flux information on area light surfaces using texture mapping and mipmapping to approximate the entire radiant flux of an intersection area. It builds on [LPV Voxelization Sampling](15815-lpv-voxelization-sampling.md) by voxelizing light triangles into the LPV grid and creating Virtual Point Lights at intersection areas to simulate direct illumination. It sets itself apart from [Radiance Distribution Approximation for Non-Homogeneous Lights](15820-radiance-distribution-approximation-for-non-homogeneous-ligh.md) and [AABB-based Emission Direction Sampling](20669-aabb-based-emission-direction-sampling.md) by using a pre-computed radiant flux map sampled via mipmaps to approximate the flux of the projected area.

### [AABB-based Emission Direction Sampling](20669-aabb-based-emission-direction-sampling.md)
AABB-based Emission Direction Sampling approximates the radiance distribution of a triangle mesh when emission directions vary across its surface, using per-vertex emission directions and interpolation within an Axis-Aligned Bounding Box (AABB) of the projected intersection area. It sets itself apart from sibling methods by avoiding complex spherical harmonic fitting for non-homogeneous lights or texture-based flux maps, instead distributing a set of clamped cosine lobes between interpolated corner directions of the projected AABB.

## Operating characteristics

### Time and Memory Complexity
*   **Time Complexity:** Linear with respect to the number of triangles and the number of intersected LPV cells. The dominant cost is the atomic operations during injection, which increase with sample collisions per cell [S1, S2, unofficial].
*   **Memory Complexity:** Proportional to the LPV grid size ($N^3$) for storing SH coefficients and VPL counters [S1, S2, unofficial].

### Measured Performance
*   **Hardware:** Nvidia GTX 1660 GPU [S2, unofficial].
*   **Resolution:** Tested at $32^3$ and $64^3$ [S1, S2, unofficial].
*   **Scene:** Stanford Lucy (33,446 triangles) and Sphere (720 triangles) [S1, S2, unofficial].
*   **Results:**
    *   For Stanford Lucy at $32^3$ LPV resolution: Dense sampling (100 samples/triangle) takes 9.850 ms, while LPV Voxelization Sampling takes 0.307 ms (30.4 times faster) [S1, S2, unofficial].
    *   For Sphere at $32^3$ LPV resolution: Dense sampling (100 samples/triangle) takes 0.235 ms, while LPV Voxelization Sampling takes 0.031 ms (7.6 times faster) [S1, S2, unofficial].
    *   Higher LPV resolution ($64^3$) yields better performance than $32^3$ because atomic operations are less frequent due to reduced sample collisions per cell [S1, S2, unofficial].
    *   Dense sampling (1 sample/triangle) is faster (0.132 ms for Lucy) but produces visually inferior results (dimly lit scenes) [S1, S2, unofficial].

### Strengths and Limitations
*   **Strengths:** Provides optimal sample distribution, avoiding under-sampling and over-sampling. Significantly faster than dense sampling for high triangle counts. Simple implementation using standard GPU rasterization [S1, S2, unofficial].
*   **Limitations:** Assumes homogeneous radiance on triangles, leading to minor visual errors for inhomogeneous lights. Direct specular quality is limited by 2-band SH and low LPV resolution [S1, S2, unofficial].

### When to Use
*   Use when simulating direct illumination from area light sources in LPV systems where performance is critical and triangle radiance is relatively homogeneous [S1, S2, unofficial].
*   Avoid when high-fidelity specular reflections are required or when light sources have complex, non-homogeneous emission patterns that cannot be approximated by a single VPL per cell [S1, S2, unofficial].

## Background
LPV Voxelization Sampling was presented as an improvement to the Light Propagation Volumes (LPV) technique for simulating area light source direct illumination. It was published in GRAPP 2022 by Lambru, Moldoveanu, Morar, and Asavei [S1, S2, unofficial]. The method addresses the lack of a specific sampling strategy in previous LPV adaptations, which often relied on dense, unanalyzed sampling of Virtual Point Lights (VPLs) [S1, S2, unofficial]. It builds on voxelization techniques proposed by Schwarz and Seidel (2010) and triangle expansion methods by Hasselgren et al. (2005) [S1, S2, unofficial].

## Sources
[S1] https://www.scitepress.org/publishedPapers/2022/108416/pdf/index.html, fetched 2026-10-29 (unofficial)
[S2] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2022/108416/, fetched 2026-10-29 (unofficial)
