# GVDB Raycasting with Binary Search Surface Tracing

Also called: GVDB Shading and Screen-Space Flow/Depth, SDF Raycast with Binary Search Refinement, custom_iso_kernel shading, flow computation, raySurfaceTrilinearBrickCustom

## Overview
A GPU raycasting method that traces rays through a GVDB sparse voxel dataset to find the first surface intersection using a Signed Distance Field (SDF) [S1, S2, unofficial]. It employs a coarse grid-based search followed by a binary search for precision [S1, unofficial]. Unlike [Volumetric Isosurface Rendering with Intersection Refinement](958-volumetric-isosurface-rendering-with-intersection-refinement.md) which may use fixed steps without SDF guidance, this method leverages the SDF channel for robust boundary detection and normal computation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$ (normalized), GVDB sparse voxel volume, isosurface threshold $\tau$ (SCN_THRESH), step size $h$ (SCN_PSTEP), binary search iterations $N_{bin}$ (binarySearchSteps), specular exponent $\alpha$ (specularExponent), viewport bounds.
*   **Output:** Hit point $\mathbf{p}_{hit}$, surface normal $\mathbf{n}$, color $\mathbf{c}$, screen-space flow, depth, ambient occlusion (AO).

**Data Structures:**
*   **VoxelData:** Contains the SDF channel. Access via `data.get_voxel(pos, VoxelBuffer::CHANNEL_SDF, defval)` where `defval.f = constants::SDF_FAR_OUTSIDE` [S1, unofficial].
*   **Leaf Node:** Contains atlas offset and bounds. World position $\mathbf{p}_{world}$ is converted to index coordinates $p$ using:
    $$ p = \frac{\mathbf{p}_{world} - \mathbf{v}_{min}}{v_{del}[0]} $$
    where $\mathbf{v}_{min}$ is node minimum bounds and $v_{del}[0]$ is voxel size [S2, unofficial].

**Steps:**

1.  **Initialization:** Initialize per-pixel ray origin $\mathbf{r}_{pos}$ and direction $\mathbf{r}_{dir}$ from view matrices [S2, unofficial]. Check if pixel is within viewport [minX, minY, maxX, maxY] [S2, unofficial].

2.  **Coarse Marching:** Call `raySurfaceTrilinearBrickCustom`.
    *   Get leaf node and atlas offset [S2, unofficial].
    *   Convert world position to index coordinates [S2, unofficial].
    *   Step ray with fixed step size $h$ (SCN_PSTEP), checking texture value `tex3D` against threshold $\tau$ (SCN_THRESH) [S2, unofficial].
    *   Handle bounds: Loop condition checks $p.x/y/z \ge 0$ and $< gvdb->res[0]$. If `getNodeAtPoint` returns `nullptr`, yield 0 [S2, unofficial].
    *   **Offset Correction:** To account for interpolation effects where voxels influence a region centered on their lower corner extending up to 0.5 units, offset the ray or search by $(0.5, 0.5, 0.5)$ [S1, unofficial]. This prevents missing voxels where matter shows up at the lower corner [S1, unofficial].
    *   Upon threshold hit (value $\ge \tau$), record `hit_distance_prev` and `hit_distance` [S1, unofficial].

3.  **Binary Search Refinement:** If $N_{bin} > 0$, refine the distance using `approximate_distance_to_isosurface_binary_search` [S1, unofficial].
    *   Define interval $[t_{lower}, t_{upper}]$ using `hit_distance_prev` and `hit_distance` from coarse phase [S1, unofficial].
    *   **Boundary Adjustment:**
        *   If SDF at start point $\mathbf{pos}_0$ is negative (below surface), step back 0.5 units up to 4 times until SDF is positive [S1, unofficial].
        *   If SDF at end point $\mathbf{pos}_1$ (at distance $d_1$) is positive (above surface), step forward 0.5 units up to 4 times until SDF is negative [S1, unofficial].
    *   **Loop:** Execute binary search for $N_{bin}$ iterations [S1, S2, unofficial].
        *   Calculate midpoint distance $d_m = 0.5 \cdot (d_0 + d_1)$ [S1, unofficial].
        *   Evaluate SDF at $\mathbf{pos}_0 + \mathbf{d} \cdot d_m$ [S1, unofficial].
        *   Update $d_0/\text{sdf}_0$ or $d_1/\text{sdf}_1$ based on sign change relative to $\text{sdf}_0$ [S1, unofficial].
        *   Pseudocode implementation:
            ```python
            t_lower = t_current - SCN_PSTEP
            t_upper = t_current
            for i in range(binarySearchSteps):
                t_middle = 0.5 * (t_lower + t_upper)
                p = p_start + t_middle * dir
                # tex3D accesses the SDF channel
                if tex3D(gvdb_vol_in[chan], p.x + o.x, p.y + o.y, p.z + o.z) >= SCN_THRESH:
                    t_upper = t_middle
                else:
                    t_lower = t_middle
            p_hit = p_start + t_lower * dir
            ```
            [S2, unofficial]
    *   **Final Selection:** Select the final distance as the one ($d_0$ or $d_1$) with the smaller absolute SDF value [S1, unofficial].

4.  **Normal Computation:** If `normal_enabled` is true, compute the normal by interpolating the raw SDF gradient at $\mathbf{p}_{hit}$ using `get_interpolated_raw_sdf_gradient` and normalizing it [S1, unofficial].

5.  **Shading:**
    *   Start with `ambientColor` [S2, unofficial].
    *   **Diffuse:** Add `diffuseColor * abs(dot(norm, lightDir))` [S2, unofficial].
    *   **Specular:** Compute reflection vector $\mathbf{R} = \text{normalize}(\text{reflect3}(\text{lightDir}, \text{norm}))$ [S2, unofficial].
        $$ \text{specular} = c_{spec} \cdot \frac{\alpha + 2}{6.82} \cdot \max(0, \mathbf{R} \cdot \mathbf{E})^\alpha $$
        where $c_{spec}$ is specular color, $\alpha$ is specularExponent, $\mathbf{E}$ is eye direction [S2, unofficial].
        Pseudocode:
        ```python
        R = normalize(reflect3(lightDir, norm))
        color += specularColor * ((specularExponent + 2) / (2 * 3.41)) * pow(max(0.0f, dot(R, eyedir)), specularExponent)
        ```
        [S2, unofficial]

6.  **Screen-Space Flow:** Compute flow by projecting hit point to current and next view matrices, dividing by $w$, subtracting screen coordinates, and scaling by 0.5 [S2, unofficial].
    $$ \text{flow} = 0.5 \cdot (\text{screenCurrent} - \text{screenNext}) $$
    where screenCurrent and screenNext are normalized screen-space coordinates [S2, unofficial].

7.  **Depth and AO:** Compute depth from `screenCurrent.z` [S2, unofficial]. Compute ambient occlusion via `computeAmbientOcclusion` [S2, unofficial].

8.  **Output:** Write results (hit point, normal, color, flow, depth, AO) to output buffer [S2, unofficial].

**Parameters:**
*   `binary_search_iterations` ($N_{bin}$): Typical value > 0 for precision, 0 for speed [S1, unofficial]. Typical value 10 [S2, unofficial].
*   `SCN_PSTEP`: Fixed step size for ray marching [S2, unofficial].
*   `SCN_THRESH`: Isosurface threshold value [S2, unofficial].
*   `specularExponent` ($\alpha$): Shininess exponent [S2, unofficial].
*   `normal_enabled`: Boolean flag [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Voxel Offset:** Voxels polygonized using marching cubes influence a region centered on their lower corner, extending up to 0.5 units. A ray might miss a voxel if not offset [S1, unofficial].
*   **Bounds:** Ray marching may exceed volume bounds or hit invalid nodes. Handled by loop condition checking $p.x/y/z \ge 0$ and $< gvdb->res[0]$, and `getNodeAtPoint` returning `nullptr` which yields 0 [S2, unofficial].
*   **SDF Sign:** Binary search boundaries must be adjusted if initial SDF signs are incorrect (negative start or positive end) by stepping 0.5 units up to 4 times [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear in the number of coarse steps plus logarithmic in precision for binary search ($O(N_{coarse} + N_{bin})$) [S1, S2, unofficial].
*   **Memory Complexity:** Depends on GVDB sparse voxel structure [S2, unofficial].
*   **Strengths:** Robust surface detection using SDF; handles sparse vox efficiently; provides screen-space flow for temporal effects [S2, unofficial].
*   **Limitations:** Requires SDF channel; coarse step size must be small enough to not skip thin features; binary search adds overhead [S1, S2, unofficial].
*   **When to use:** When high-precision surface intersection is needed in sparse voxel volumes, especially for shading and flow computation [S2, unofficial].
*   **When not to use:** When SDF is not available or performance is critical and precision can be sacrificed [S1, unofficial].

## Background
Originating from the GVDB (GPU Voxel Database) ecosystem, this method is implemented in the Godot Voxel plugin [S1, unofficial]. It is also referenced in research on adaptive sampling and reconstruction for volume visualization [S2, unofficial]. The method combines sparse voxel traversal with SDF-based refinement to achieve accurate isosurface rendering on the GPU [S1, S2, unofficial].

## Sources
[S1] Zylann/godot_voxel, https://github.com/Zylann/godot_voxel, fetched 2026-10-26 (unofficial)
[S2] Learning adaptive sampling and reconstruction for Volume Visualization, https://github.com/shamanDevel/AdaptiveSampling, fetched 2026-10-27 (unofficial)
