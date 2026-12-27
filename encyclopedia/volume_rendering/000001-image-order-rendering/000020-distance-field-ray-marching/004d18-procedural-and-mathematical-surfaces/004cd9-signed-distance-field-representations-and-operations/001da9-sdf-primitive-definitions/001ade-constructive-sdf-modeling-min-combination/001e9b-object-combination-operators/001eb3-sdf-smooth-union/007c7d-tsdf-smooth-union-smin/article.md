# TSDF Smooth-Union (smin)

Also called: Method B, Smooth-Union (Smooth-Min), Smooth-Union (smin) for TSDF Volume Composition, smin bench, smooth-min, メタボール

## Overview
A method to blend two Truncated Signed Distance Field (TSDF) volumes representing different time instants into a single connected mesh by computing a polynomial smooth minimum (`smin`) of their distance values, creating an organic "neck" or bridge between the surfaces [S1, unofficial][S2, unofficial][S3]. Unlike standard union operators that create sharp creases at intersections, or single-buffer retention methods that may exhibit discontinuities, this approach maintains two separate SDF buffers and composes them via a smooth-min function controlled by a parameter $k$ [S1, unofficial][S3]. It is specifically designed for interpolating between two fixed frames where the objects are overlapping or nearly touching; it degrades visually if the objects are far apart, as the bridge bulges outward around the entire perimeter [S1, unofficial][S3].

## How it works
**Inputs:**
*   Two TSDF volumes (Instant A and Instant B) representing different time instances [S3].
*   Two corresponding color buffers for each volume [S2, unofficial].
*   Fusion parameter $k$ (neck thickness) [S3].
*   Truncation limit $\tau$ (Tau) [S3].

**Outputs:**
*   A single composed TSDF volume [S1, unofficial].
*   A single composed color volume [S1, unofficial].
*   A mesh extracted via Marching Cubes from the composed TSDF [S3].

**Data Structures:**
The implementation uses four scratch buffers and one output buffer, sized to the total voxel count $N = \text{Dim}.x \times \text{Dim}.y \times \text{Dim}.z$ [S2, unofficial]:
1.  `_suVoxA`: `ComputeBuffer` of size $N$, element type `float2` (2 floats, 8 bytes). Layout: `x` = signed distance in meters, `y` = weight [S2, unofficial][S3].
2.  `_suColA`: `ComputeBuffer` of size $N$, element type `float4` (4 floats, 16 bytes). Layout: RGBA color [S2, unofficial].
3.  `_suVoxB`: `ComputeBuffer` of size $N$, element type `float2` (2 floats, 8 bytes). Layout: `x` = signed distance in meters, `y` = weight [S2, unofficial][S3].
4.  `_suColB`: `ComputeBuffer` of size $N$, element type `float4` (4 floats, 16 bytes). Layout: RGBA color [S2, unofficial].
5.  Output Buffer: Same layout as `_suVoxA`/`_suColA` for the final composed SDF and color [S1, unofficial].

**Parameters:**
*   $k$: Fusion distance parameter, representing the thickness of the neck/bridge. Typical range: 0.001 to 0.3 meters [S2, unofficial]. It defines the influence range ($|a-b| < k$) and the maximum bulge amount ($k/4$) [S3].
*   $\tau$ (Tau): The truncation limit for the SDF [S3].
*   Constraint: $k < 4 \cdot \tau$ to prevent ghost meshes in free space [S3].

**Algorithm Steps:**
1.  **Integration:** Integrate the first time instant into a temporary write buffer using the standard TSDF integrator. Set the integrator color override to `instant1Color` [S2, unofficial].
2.  **Snapshot A:** Copy the integrated first instant from the write buffer into `_suVoxA` and `_suColA` [S2, unofficial].
3.  **Integration:** Clear the write buffer. Integrate the second time instant into the write buffer. Set the integrator color override to `instant2Color` [S2, unofficial].
4.  **Snapshot B:** Copy the integrated second instant from the write buffer into `_suVoxB` and `_suColB` [S2, unofficial].
5.  **Composition (Compute Shader):** Dispatch a compute kernel to process each voxel linearly [S2, unofficial]. For each voxel index `lin`:
    *   Read $a = \text{_suVoxA}[lin].x$ and $b = \text{_suVoxB}[lin].x$ [S3].
    *   **Guard:** If only one side (A or B) has observed the voxel (e.g., weight is zero or distance is unobserved), skip `smin` and pass the value through unchanged to avoid deforming static areas [S3].
    *   **Guard:** If both sides are in free space ($\min(a, b) \ge \tau$), skip `smin` to prevent ghost meshes [S3].
    *   Compute blend weight $h$:
        $$h = \text{clamp}\left(0.5 + 0.5 \cdot \frac{b - a}{k}, 0.0, 1.0\right)$$
        $h \to 1$ favors A, $h \to 0$ favors B, $h \approx 0.5$ is the seam [S3].
    *   Compute blended distance $s$:
        $$s = \text{lerp}(b, a, h) - k \cdot h \cdot (1.0 - h)$$
        The term $-k \cdot h \cdot (1.0 - h)$ creates a parabolic dip of maximum depth $k/4$ at the seam [S3].
    *   Compute blended color $C_{out}$:
        $$C_{out} = \text{lerp}(C_A, C_B, h)$$
        where $C_A$ and $C_B$ are the colors from `_suColA[lin]` and `_suColB[lin]` [S1, unofficial][S3].
    *   Write $s$ and $C_{out}$ to the output buffer [S1, unofficial].
6.  **Extraction:** Pass the output buffer to Marching Cubes to extract the mesh where $s \le 0$ [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compose_smooth_union(su_vox_a, su_col_a, su_vox_b, su_col_b, k, tau, total_voxels):
    out_vox = [None] * total_voxels
    out_col = [None] * total_voxels
    for lin in range(total_voxels):
        a = su_vox_a[lin][0]
        b = su_vox_b[lin][0]
        w_a = su_vox_a[lin][1]
        w_b = su_vox_b[lin][1]
        c_a = su_col_a[lin]
        c_b = su_col_b[lin]

        # Guard: skip smin if only one side observed
        if w_a == 0.0 or w_b == 0.0:
            if w_a != 0.0:
                out_vox[lin] = (a, w_a)
                out_col[lin] = c_a
            elif w_b != 0.0:
                out_vox[lin] = (b, w_b)
                out_col[lin] = c_b
            else:
                out_vox[lin] = (tau, 0.0)
                out_col[lin] = (0.0, 0.0, 0.0, 0.0)
            continue

        # Guard: free-space guard to prevent ghost meshes
        if a >= tau and b >= tau:
            out_vox[lin] = (min(a, b), 0.0)
            out_col[lin] = lerp_color(c_a, c_b, 0.5)
            continue

        # Compute blend weight h
        h = 0.5 + 0.5 * (b - a) / k
        if h < 0.0: h = 0.0
        if h > 1.0: h = 1.0

        # Compute blended distance s
        s = lerp(b, a, h) - k * h * (1.0 - h)

        # Compute blended color
        c_out = lerp_color(c_a, c_b, h)

        out_vox[lin] = (s, 1.0)
        out_col[lin] = c_out
    return out_vox, out_col

def lerp(b, a, h):
    return b + h * (a - b)

def lerp_color(c1, c2, h):
    return tuple(c1[i] + h * (c2[i] - c1[i]) for i in range(4))
```

## Subtopics

### [Two-volume smooth-union TSDF mesh composition](25439-two-volume-smooth-union-tsdf-mesh-composition.md)
A mesh generation technique that holds two fixed Truncated Signed Distance Function (TSDF) volumes separately, composes them using a polynomial smooth-min (smin) operation before running Marching Cubes, and blends colors in the composed region. It is chosen when organic interpolation between two specific frames is required and the objects are close enough for the smin bridge to be visually clean.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for integration and composition, where $N$ is the number of voxels. The composition step is a single pass compute shader kernel [S2, unofficial].
*   **Memory Complexity:** $O(N)$. Requires storage for two separate SDF volumes and two color volumes in addition to the output buffer, effectively doubling or quadrupling the VRAM usage compared to a single-volume approach [S1, unofficial][S2, unofficial].
*   **Performance:** The method is efficient for fixed-frame benches. Live tuning of $k$ is possible without re-integration if the cache is valid [S2, unofficial].
*   **Strengths:** Creates a continuous, organic neck ("metaball" effect) between two surfaces, avoiding the sharp creases of standard union or the discontinuities of single-buffer retention [S1, unofficial][S3]. Color blending is natural at the seam [S1, unofficial].
*   **Limitations:**
    *   **Distance Sensitivity:** Only visually clean when objects are overlapping or nearly touching. If objects are far apart, the bridge bulges outward around the entire perimeter, creating an unnatural shape [S1, unofficial][S3].
    *   **Ghost Meshes:** If $k \ge 4 \cdot \tau$, the dip term can push free-space voxels below zero, creating spurious geometry. Requires clamping $k < 4 \cdot \tau$ and free-space guards [S3].
    *   **Scalability:** Less general than single-buffer methods for more than two instants, requiring a chain of smin operations [S1, unofficial].
    *   **Cache Invalidation:** If the volume's bounding box, voxel size, or dimensions change, the cached SDFs become invalid and must be recomputed [S2, unofficial].
    *   **Realtime Conflict:** Must skip recomposition if the recorder is actively playing to avoid overwriting realtime results [S2, unofficial].

## Background
The method originates from the `FloatingVectorsICC` project by hiroyuki, specifically implemented in issue #27 and commit 3157da9 [S1, unofficial][S2, unofficial]. It is based on Inigo Quilez's polynomial smooth-min function [S3]. It is used in the TSDFDebugSession for mesh interpolation between two fixed instants, specifically in the 'smoothUnion' mode [S1, unofficial].

## Sources
[S1] メッシュ補完B: なめらか融合（smooth-union / メタボール）, https://github.com/hiroyuki/FloatingVectorsICC/issues/27, fetched 2026-11-03 (unofficial)
[S2] TSDF: smooth-union (smin) bench for two instants (issue #27 ), https://github.com/hiroyuki/FloatingVectorsICC/commit/3157da931968043a7f52eaec00fd8d6d8f9fba3d, fetched 2026-11-04 (unofficial)
[S3] docs: add TSDF smin (smooth-union) explainer for #27 fixed-frame bench, https://github.com/hiroyuki/FloatingVectorsICC/commit/38bb623f42b190f7de353a4c5d703c0472414521, fetched 2026-11-04
