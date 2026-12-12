# Preprocessed Marching Cubes

Also called: Marching Cubes, Marching Cubes with preprocessing, meshify, niimath meshify

## Overview
Preprocessed Marching Cubes extracts a triangle mesh from a 3D scalar volume by applying optional preprocessing steps—such as Gaussian smoothing, connected-component filtering, and boundary darkening—to the input data before running the standard Marching Cubes algorithm [S2, unofficial]. It solves the problem of noisy, fragmented, or boundary-missing surfaces in volumetric data by isolating the largest object, filling internal voids, and ensuring surface voxels are not lost at the crop edges [S2, unofficial]. It differs from standard Marching Cubes by adding a deterministic preprocessing pipeline that modifies the scalar field to improve topological correctness and mesh quality, and from [Unbounded TSDF Mesh Extraction](6832-unbounded-tsdf-mesh-extraction.md) by keeping the coordinate transformation and TSDF fusion separate from the meshing step [S2, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 3D scalar volume `img` of dimensions $N_X \times N_Y \times N_Z$, stored as a 1D array of floats indexed by $v_x = x + y N_X + z N_X N_Y$ [S2, unofficial]. An isolevel threshold `isolevel`. Boolean flags: `preSmooth`, `onlyLargest`, `fillBubbles` [S2, unofficial].
*   **Outputs:** A list of vertices `pts` (array of `vec3s`), a list of triangles `tris` (array of vertex indices), and counts `npt`, `ntri` [S2, unofficial].

**Data Structures**
*   `vec3s`: A struct containing three `float` fields: `x`, `y`, `z` (12 bytes total) [S2, unofficial].
*   `mask`: A 1D boolean array of size $N_X N_Y N_Z$, used for connected component labeling [S2, unofficial].

**Parameters**
*   `preSmooth`: Boolean. If true, applies Gaussian blur. Default: `false` [S2, unofficial].
*   `onlyLargest`: Boolean. If true, retains only the largest connected component of voxels above the isolevel [S2, unofficial].
*   `fillBubbles`: Boolean. If true, fills internal voids within the largest component [S2, unofficial].
*   `isolevel`: Scalar threshold. If out of range, clamped to $0.5 \times (mn + mx)$ [S2, unofficial].
*   `edgeMax`: Intensity cap for boundary voxels, calculated as $0.75 \times (mn + isolevel)$ [S2, unofficial].

**Algorithm Steps**

1.  **Pre-smoothing:** If `preSmooth` is true, apply a Gaussian blur to `img` using `quick_smooth(img, NX, NY, NZ)` [S2, unofficial].
2.  **Intensity Range Calculation:** Compute minimum `mn` and maximum `mx` of `img` [S2, unofficial]. Initialize `mn = img[0]`, `mx = img[0]`. Iterate all $n_{vox} = N_X N_Y N_Z$ voxels:
    $$ mn = \min(mn, img[i]) $$
    $$ mx = \max(mx, img[i]) $$
    If $mn == mx$, return `EXIT_FAILURE` [S2, unofficial].
3.  **Isolevel Clamping:** If `isolevel` $\le mn$ or `isolevel` $> mx$, set `isolevel` $= 0.5 \times (mn + mx)$ and print a warning [S2, unofficial].
4.  **Connected Component Filtering (Optional):** If `onlyLargest` or `fillBubbles` is true:
    a. Allocate `mask` of size $n_{vox}$, initialized to 0 [S2, unofficial].
    b. Set `mask[i] = 1` where `img[i] >= isolevel`, else 0 [S2, unofficial].
    c. Call `bwlabel(mask, 18, dim, onlyLargest, fillBubbles)` to label connected components using 18-connectivity [S2, unofficial].
    d. If `fillBubbles` is true, for all $i$ where `mask[i] != 0`, set `img[i] = \max(img[i], isolevel)` [S2, unofficial].
    e. If `onlyLargest` is true, dilate `mask` by 1 voxel in all directions [S2, unofficial]. Then, for all $i$ where `mask[i] == 0`, set `img[i] = mn` [S2, unofficial].
    f. Free `mask` [S2, unofficial].
5.  **Boundary Darkening:** Compute `edgeMax` $= 0.75 \times (mn + isolevel)$ [S2, unofficial]. Initialize bounding box limits `lo[3] = {NX, NY, NZ}` and `hi[3] = {0, 0, 0}` [S2, unofficial]. Iterate $z \in [0, N_Z-1]$, $y \in [0, N_Y-1]$, $x \in [0, N_X-1]$:
    a. Let $v_x = x + y N_X + z N_X N_Y$.
    b. If `img[v_x] >= isolevel`:
        $$ lo[0] = \min(x, lo[0]) $$
        $$ lo[1] = \min(y, lo[1]) $$
        $$ lo[2] = \min(z, lo[2]) $$
        $$ hi[0] = \max(x, hi[0]) $$
        $$ hi[1] = \max(y, hi[1]) $$
        $$ hi[2] = \max(z, hi[2]) $$
    c. If $x=0$ or $y=0$ or $z=0$ or $x=N_X-1$ or $y=N_Y-1$ or $z=N_Z-1$, set `img[v_x] = \min(edgeMax, img[v_x])` [S2, unofficial].
6.  **Bounding Box Expansion:** Expand the bounding box by 1 voxel to ensure boundary voxels are processed:
    $$ lo[i] = \max(lo[i] - 1, 0) $$
    $$ hi[i] = \min(hi[i] + 2, dim[i]) $$
    for $i \in \{0, 1, 2\}$ [S2, unofficial].
7.  **Marching Cubes Extraction:** Run the standard Marching Cubes algorithm on the cropped volume defined by `lo` and `hi`:
    `marchingCubes(img, dim, lo, hi, originalMC, isolevel, &pts, &tris, &npt, &ntri)` [S2, unofficial].
    Return `EXIT_FAILURE` on error [S2, unofficial].
8.  **Vertex Unification:** Reduce duplicate vertices:
    `npt = unify_vertices(&pts, tris, npt, ntri, verbose)` [S2, unofficial].
9.  **Degenerate Triangle Removal:** Remove triangles with zero area or repeated vertices:
    `ntri = remove_degenerate_triangles(pts, &tris, ntri, verbose)` [S2, unofficial].
10. **Output Assignment:** Set `*t = tris`, `*p = pts`, `*nt = ntri`, `*np = npt` [S2, unofficial]. Return `EXIT_SUCCESS` [S2, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocessed_marching_cubes(img, NX, NY, NZ, isolevel, preSmooth=False, onlyLargest=False, fillBubbles=False):
    # Step 1: Pre-smoothing
    if preSmooth:
        img = quick_smooth(img, NX, NY, NZ) # Gaussian blur [S2, unofficial]

    # Step 2: Intensity Range
    mn, mx = img[0], img[0]
    for v in img:
        mn = min(mn, v)
        mx = max(mx, v)
    if mn == mx:
        return None # EXIT_FAILURE [S2, unofficial]

    # Step 3: Isolevel Clamping
    if isolevel <= mn or isolevel > mx:
        isolevel = 0.5 * (mn + mx)
        print("Warning: Isolevel clamped to average intensity")

    # Step 4: Connected Component Filtering
    if onlyLargest or fillBubbles:
        mask = [0] * (NX * NY * NZ)
        for i, v in enumerate(img):
            mask[i] = 1 if v >= isolevel else 0
        
        labels = bwlabel_18(mask, NX, NY, NZ)
        
        if fillBubbles:
            for i, l in enumerate(labels):
                if l != 0:
                    img[i] = max(img[i], isolevel)
        
        if onlyLargest:
            dilated = [0] * (NX * NY * NZ)
            for z in range(NZ):
                for y in range(NY):
                    for x in range(NX):
                        if mask[x + y * NX + z * NX * NY]:
                            for dz in (-1, 0, 1):
                                for dy in (-1, 0, 1):
                                    for dx in (-1, 0, 1):
                                        nx, ny, nz = x + dx, y + dy, z + dz
                                        if 0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ:
                                            dilated[nx + ny * NX + nz * NX * NY] = 1
            for i in range(NX * NY * NZ):
                if dilated[i] == 0:
                    img[i] = mn

    # Step 5: Boundary Darkening and Bounding Box
    edgeMax = 0.75 * (mn + isolevel)
    lo, hi = [NX, NY, NZ], [0, 0, 0]
    
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                vx = x + y * NX + z * NX * NY
                if img[vx] >= isolevel:
                    lo[0] = min(x, lo[0]); lo[1] = min(y, lo[1]); lo[2] = min(z, lo[2])
                    hi[0] = max(x, hi[0]); hi[1] = max(y, hi[1]); hi[2] = max(z, hi[2])
                if x == 0 or y == 0 or z == 0 or x == NX - 1 or y == NY - 1 or z == NZ - 1:
                    img[vx] = min(edgeMax, img[vx])

    # Step 6: Expand Bounding Box
    for i in range(3):
        lo[i] = max(lo[i] - 1, 0)
        hi[i] = min(hi[i] + 2, [NX, NY, NZ][i])

    # Step 7: Marching Cubes Extraction
    # The sources do not give the Marching Cubes implementation; it delegates to the standard algorithm [Parent article].
    pts, tris, npt, ntri = marching_cubes(img, (NX, NY, NZ), lo, hi, isolevel)
    if pts is None:
        return None # EXIT_FAILURE

    # Step 8: Vertex Unification
    pts, tris, npt, ntri = unify_vertices(pts, tris, npt, ntri)

    # Step 9: Remove Degenerate Triangles
    pts, tris, ntri = remove_degenerate(pts, tris, ntri)

    # Step 10: Output Assignment
    return pts, tris, npt, ntri # EXIT_SUCCESS

def quick_smooth(img, NX, NY, NZ):
    # Standard 3D Gaussian blur [G]
    # Applies a separable 3x3x3 Gaussian kernel
    kernel = [1, 2, 1]
    smoothed = [0.0] * len(img)
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                idx = x + y * NX + z * NX * NY
                val = 0.0
                for dz in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ:
                                nidx = nx + ny * NX + nz * NX * NY
                                val += img[nidx] * kernel[dx+1] * kernel[dy+1] * kernel[dz+1]
                smoothed[idx] = val / 64.0
    return smoothed

def bwlabel_18(mask, NX, NY, NZ):
    labels = [0] * (NX * NY * NZ)
    label_id = 0
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                idx = x + y * NX + z * NX * NY
                if mask[idx] == 1 and labels[idx] == 0:
                    label_id += 1
                    queue = [(x, y, z)]
                    labels[idx] = label_id
                    while queue:
                        cx, cy, cz = queue.pop(0)
                        for dz in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                for dx in (-1, 0, 1):
                                    if dz == 0 and dy == 0 and dx == 0: continue
                                    nx, ny, nz = cx + dx, cy + dy, cz + dz
                                    if 0 <= nx < NX and 0 <= ny < NY and 0 <= nz < NZ:
                                        nidx = nx + ny * NX + nz * NX * NY
                                        if mask[nidx] == 1 and labels[nidx] == 0:
                                            labels[nidx] = label_id
                                            queue.append((nx, ny, nz))
    return labels

def unify_vertices(pts, tris, npt, ntri):
    # Hash-based deduplication [G]
    unique_pts = []
    pt_map = {}
    new_tris = []
    for i in range(ntri):
        new_face = []
        for j in range(3):
            v_idx = tris[i][j]
            if v_idx not in pt_map:
                pt_map[v_idx] = len(unique_pts)
                unique_pts.append(pts[v_idx])
            new_face.append(pt_map[v_idx])
        new_tris.append(new_face)
    return unique_pts, new_tris, len(unique_pts), len(new_tris)

def remove_degenerate(pts, tris, ntri):
    # Remove triangles with zero area [G]
    valid_tris = []
    for tri in tris:
        p0, p1, p2 = pts[tri[0]], pts[tri[1]], pts[tri[2]]
        v1 = (p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
        v2 = (p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
        cross = (v1[1]*v2[2]-v1[2]*v2[1], v1[2]*v2[0]-v1[0]*v2[2], v1[0]*v2[1]-v1[1]*v2[0])
        if cross[0]**2 + cross[1]**2 + cross[2]**2 > 1e-9:
            valid_tris.append(tri)
    return pts, valid_tris, len(valid_tris)

def marching_cubes(img, dim, lo, hi, isolevel):
    # The sources do not give the Marching Cubes implementation; it delegates to the standard algorithm [Parent article].
    return None
```

## Subtopics

### [Unbounded TSDF Mesh Extraction](6832-unbounded-tsdf-mesh-extraction.md)
Extracts a mesh from unbounded 3D Gaussians by contracting space into a bounded domain and fusing TSDFs. It differs from Preprocessed Marching Cubes by integrating the coordinate contraction directly into the TSDF fusion step, whereas Preprocessed Marching Cubes assumes a bounded scalar volume input.

### [Connected Component Filtering](10789-connected-component-filtering.md)
Removes small, isolated geometric artifacts ("dust") from a mesh by retaining only the largest connected components. It is a post-processing step that can be used in conjunction with Preprocessed Marching Cubes, but operates on the resulting mesh graph rather than the input volume.

### [Marching Cubes with Histogram Pyramids](12322-marching-cubes-with-histogram-pyramids.md)
Uses histogram pyramids to reduce redundant voxels before meshing. It differs from Preprocessed Marching Cubes by focusing on computational efficiency and surface smoothness via data reduction, rather than topological correction via connected component analysis.

## Operating characteristics
*   **Time Complexity:** Dominated by the connected component labeling (`bwlabel`) and the Marching Cubes extraction. `bwlabel` is $O(N_X N_Y N_Z)$ with 18-connectivity. Marching Cubes is linear in the number of voxels within the bounding box [S2, unofficial].
*   **Memory Complexity:** $O(N_X N_Y N_Z)$ for the input volume and the temporary mask array [S2, unofficial].
*   **Strengths:** Improves topological correctness by isolating the largest object and filling internal bubbles. Prevents boundary artifacts by darkening edge voxels [S2, unofficial].
*   **Limitations:** The preprocessing steps (smoothing, filtering) may alter the exact geometry of the input volume. The bounding box expansion ensures boundary voxels are processed but increases the volume size for Marching Cubes [S2, unofficial].
*   **When to Use:** When the input volume contains noise, small artifacts, or disconnected components that should be ignored, or when boundary voxels are critical for surface continuity [S2, unofficial].
*   **When Not to Use:** When preserving the exact scalar values and topology of the input volume is required, or when computational resources are extremely limited and preprocessing overhead is prohibitive [S2, unofficial].

## Background
Preprocessed Marching Cubes is a practical implementation variant of the classic Marching Cubes algorithm [Lorensen and Cline 1987], designed to handle real-world volumetric data issues such as noise and fragmentation [S2, unofficial]. The specific preprocessing pipeline described here, including boundary darkening and connected component filtering, is documented in unofficial sources related to the `niimath` tool and `TRTUZ8` [S2, unofficial]. It builds on the foundational work of [Marching Cubes](23845-marching-cubes.md) by adding deterministic preprocessing steps to improve mesh quality [S2, unofficial].

## Sources
[S1] ACORN: Adaptive Coordinate Networks for Neural Scene Representation, https://doi.org/10.48550/arxiv.2105.02788, fetched 2026-10-26
[S2] TRTUZ8/TRTUZ8.github.io, https://github.com/TRTUZ8/TRTUZ8.github.io, fetched 2026-10-28 (unofficial)
