# Preprocessed Marching Cubes

Also called: Marching Cubes with preprocessing, meshify, niimath meshify

## Overview
Preprocessed Marching Cubes extracts a triangle mesh from a 3D scalar volume by applying optional preprocessing steps—such as Gaussian smoothing, connected-component filtering, and boundary darkening—to the input data before running the standard Marching Cubes algorithm [S2, unofficial]. It solves the problem of noisy, fragmented, or boundary-missing surfaces in volumetric data by isolating the largest object, filling internal voids, and ensuring edge voxels are included in the extraction [S2, unofficial]. It differs from standard Marching Cubes by adding these preparatory data-cleaning stages, and from [Unbounded TSDF Mesh Extraction](6832-unbounded-tsdf-mesh-extraction.md) by keeping the domain contraction logic separate from the meshing step [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D scalar volume `img` of dimensions $N_X \times N_Y \times N_Z$, an isolevel threshold, and boolean flags `preSmooth`, `onlyLargest`, and `fillBubbles` [S2, unofficial].
- Output: A triangle mesh defined by a list of vertices `pts` and indices `tris`, along with counts `npt` and `ntri` [S2, unofficial].

**Data Structures:**
- `img`: Array of scalar values (floats) indexed by voxel coordinate $v_x = x + N_X(y + N_Z z)$ [S2, unofficial].
- `mask`: Boolean array of size $N_X N_Y N_Z$ used for connected component labeling [S2, unofficial].
- `lo`, `hi`: 3-element integer arrays defining the bounding box of the region of interest [S2, unofficial].
- `vec3s`: Struct `{ float x, y, z; }` representing a vertex position (12 bytes) [S2, unofficial].
- `mz3hdr`: Struct `{ uint16_t SIGNATURE, ATTR; uint32_t NFACE, NVERT, NSKIP; }` for file output (14 bytes), where `SIGNATURE = 0x5A4D` and `ATTR = 3` [S2, unofficial].

**Steps:**

1. **Pre-smoothing:** If `preSmooth` is true, apply a Gaussian blur to `img` using `quick_smooth(img, NX, NY, NZ)` [S2, unofficial].

2. **Intensity Range Calculation:**
   - Initialize `mn = img[0]`, `mx = img[0]` [S2, unofficial].
   - Iterate over all $n_{vox} = N_X N_Y N_Z$ voxels:
     - `mn = fminf(mn, img[i])`
     - `mx = fmaxf(mx, img[i])` [S2, unofficial].
   - If `mn == mx`, return `EXIT_FAILURE` (constant image intensity causes failure) [S2, unofficial].

3. **Isolevel Validation:**
   - If `isolevel <= mn` or `isolevel > mx`, clamp `isolevel` to $0.5 \times (mn + mx)$ and print a warning [S2, unofficial].

4. **Connected Component Filtering (Optional):**
   - If `onlyLargest` or `fillBubbles` is true:
     - Allocate `mask[nvox]` and zero it [S2, unofficial].
     - Set `mask[i] = 1` where `img[i] >= isolevel`, else `0` [S2, unofficial].
     - Call `bwlabel(mask, 18, dim, onlyLargest, fillBubbles)` to label connected components using 18-connectivity [S2, unofficial].
     - If `fillBubbles`: For all $i$ where `mask[i] != 0`, set `img[i] = fmax(img[i], isolevel)` to fill internal voids [S2, unofficial].
     - If `onlyLargest`:
       - Dilate `mask` by 1 voxel in all directions (to preserve subvoxel edge preservation lost during cropping) [S2, unofficial].
       - For all $i$ where `mask[i] == 0`, set `img[i] = mn` to remove smaller components [S2, unofficial].
     - Free `mask` [S2, unofficial].

5. **Bounding Box and Edge Darkening:**
   - Compute `edgeMax = 0.75 * (mn + isolevel)` [S2, unofficial].
   - Initialize `lo[3] = {NX, NY, NZ}`, `hi[3] = {0, 0, 0}` [S2, unofficial].
   - Iterate $z \in [0, N_Z-1]$, $y \in [0, N_Y-1]$, $x \in [0, N_X-1]$:
     - Let $v_x = x + N_X(y + N_Z z)$ [S2, unofficial].
     - If `img[v_x] >= isolevel`:
       - `lo[0] = MIN(x, lo[0])`, `lo[1] = MIN(y, lo[1])`, `lo[2] = MIN(z, lo[2])`
       - `hi[0] = MAX(x, hi[0])`, `hi[1] = MAX(y, hi[1])`, `hi[2] = MAX(z, hi[2])` [S2, unofficial].
     - If $x=0$ or $y=0$ or $z=0$ or $x=N_X-1$ or $y=N_Y-1$ or $z=N_Z-1$ (boundary voxel):
       - `img[v_x] = fminf(edgeMax, img[v_x])` to prevent boundary voxels from being missed [S2, unofficial].
     - Increment $v_x$ [S2, unofficial].

6. **Crop Expansion:**
   - Expand the bounding box by 1 voxel:
     - For $i \in \{0, 1, 2\}$:
       - `lo[i] = MAX(lo[i] - 1, 0)`
       - `hi[i] = MIN(hi[i] + 2, dim[i])` [S2, unofficial].

7. **Marching Cubes Extraction:**
   - Run `marchingCubes(img, dim, lo, hi, originalMC, isolevel, &pts, &tris, &npt, &ntri)` on the cropped volume [S2, unofficial].
   - Return `EXIT_FAILURE` on error [S2, unofficial].

8. **Post-processing:**
   - `npt = unify_vertices(&pts, tris, npt, ntri, verbose)` [S2, unofficial].
   - `ntri = remove_degenerate_triangles(pts, &tris, ntri, verbose)` [S2, unofficial].

9. **Output Assignment:**
   - Set `*t = tris`, `*p = pts`, `*nt = ntri`, `*np = npt` [S2, unofficial].
   - Return `EXIT_SUCCESS` [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocessed_marching_cubes(img, NX, NY, NZ, isolevel, preSmooth, onlyLargest, fillBubbles):
    # Step 1: Pre-smoothing
    if preSmooth:
        img = quick_smooth(img, NX, NY, NZ)

    # Step 2: Intensity Range
    mn = img[0]
    mx = img[0]
    for i in range(NX * NY * NZ):
        mn = min(mn, img[i])
        mx = max(mx, img[i])
    
    if mn == mx:
        return EXIT_FAILURE

    # Step 3: Isolevel Validation
    if isolevel <= mn or isolevel > mx:
        isolevel = 0.5 * (mn + mx)
        print("Warning: Isolevel clamped")

    # Step 4: Connected Component Filtering
    if onlyLargest or fillBubbles:
        mask = [0] * (NX * NY * NZ)
        for i in range(NX * NY * NZ):
            if img[i] >= isolevel:
                mask[i] = 1
        
        # bwlabel implementation details are external, assuming it modifies mask and returns labels
        # 18-connectivity is used
        labels = bwlabel(mask, 18, (NX, NY, NZ), onlyLargest, fillBubbles)
        
        if fillBubbles:
            for i in range(NX * NY * NZ):
                if labels[i] != 0:
                    img[i] = max(img[i], isolevel)
        
        if onlyLargest:
            # Dilate mask by 1 voxel
            dilated_mask = dilate(mask, (NX, NY, NZ), 1)
            for i in range(NX * NY * NZ):
                if dilated_mask[i] == 0:
                    img[i] = mn
        # Free mask if necessary

    # Step 5: Bounding Box and Edge Darkening
    edgeMax = 0.75 * (mn + isolevel)
    lo = [NX, NY, NZ]
    hi = [0, 0, 0]
    
    for z in range(NZ):
        for y in range(NY):
            for x in range(NX):
                vx = x + NX * (y + NZ * z)
                if img[vx] >= isolevel:
                    lo[0] = min(x, lo[0])
                    lo[1] = min(y, lo[1])
                    lo[2] = min(z, lo[2])
                    hi[0] = max(x, hi[0])
                    hi[1] = max(y, hi[1])
                    hi[2] = max(z, hi[2])
                
                if x == 0 or y == 0 or z == 0 or x == NX - 1 or y == NY - 1 or z == NZ - 1:
                    img[vx] = min(edgeMax, img[vx])

    # Step 6: Crop Expansion
    lo[0] = max(lo[0] - 1, 0)
    lo[1] = max(lo[1] - 1, 0)
    lo[2] = max(lo[2] - 1, 0)
    hi[0] = min(hi[0] + 2, NX)
    hi[1] = min(hi[1] + 2, NY)
    hi[2] = min(hi[2] + 2, NZ)

    # Step 7: Marching Cubes Extraction
    pts, tris, npt, ntri = marchingCubes(img, (NX, NY, NZ), lo, hi, originalMC, isolevel)
    if error_occurred:
        return EXIT_FAILURE

    # Step 8: Post-processing
    npt = unify_vertices(pts, tris, npt, ntri)
    ntri = remove_degenerate_triangles(pts, tris, ntri)

    # Step 9: Output
    return tris, pts, ntri, npt, EXIT_SUCCESS
```

**Parameters:**
- `preSmooth`: Boolean flag to apply Gaussian blur. Typical: `false` [S2, unofficial].
- `onlyLargest`: Boolean flag to extract only the largest connected component. Typical: `false` [S2, unofficial].
- `fillBubbles`: Boolean flag to fill internal voids within the largest component. Typical: `false` [S2, unofficial].
- `isolevel`: Scalar threshold. Default: $0.5 \times (mn + mx)$ if out of range [S2, unofficial].
- `edgeMax`: Intensity cap for boundary voxels, calculated as $0.75 \times (mn + isolevel)$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- Constant image intensity (`mn == mx`) causes Marching Cubes to fail; handled by returning `EXIT_FAILURE` [S2, unofficial].
- Out-of-range isolevel causes incorrect surface extraction; handled by clamping to $0.5 \times (mn + mx)$ [S2, unofficial].
- Boundary voxels may be missed by Marching Cubes if not darkened; handled by setting boundary voxels to `fminf(edgeMax, img[vx])` [S2, unofficial].
- Subvoxel edge preservation is lost when cropping; handled by dilating the mask by one voxel before extracting the largest component [S2, unofficial].

## Subtopics

### [Unbounded TSDF Mesh Extraction](6832-unbounded-tsdf-mesh-extraction.md)
Extracts a mesh from unbounded 3D Gaussians by contracting space into a bounded domain and fusing TSDFs. Choose this when dealing with unbounded scenes represented by Gaussians; it integrates contraction into the fusion step, unlike Preprocessed Marching Cubes which separates preprocessing.

### [Connected Component Filtering](10789-connected-component-filtering.md)
Removes small, isolated geometric artifacts ("dust") by retaining only the largest connected components of faces or vertices. Choose this as a post-processing step for meshes with discretization noise; it operates on graph connectivity rather than volumetric preprocessing.

### [Marching Cubes with Histogram Pyramids](12322-marching-cubes-with-histogram-pyramids.md)
Uses histogram pyramids to reduce redundant voxels before meshing. Choose this to reduce computational load and surface roughness in high-density meshes; it pre-filters the voxel grid rather than cleaning components or boundaries.

## Operating characteristics
- **Time Complexity:** Dominated by the connected component labeling (`bwlabel`) and the Marching Cubes extraction on the cropped volume. The preprocessing steps (smoothing, range calculation, boundary darkening) are linear in the number of voxels $O(N_X N_Y N_Z)$ [S2, unofficial].
- **Memory Complexity:** Requires storage for the input volume, a mask array of size $N_X N_Y N_Z$ (if filtering is enabled), and the output mesh [S2, unofficial].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Performance scales with the volume resolution and the size of the cropped bounding box. Cropping significantly reduces the number of voxels processed by Marching Cubes [S2, unofficial].
- **Strengths:** Isolates the largest object, fills internal bubbles, and ensures boundary voxels are included, leading to cleaner meshes [S2, unofficial].
- **Limitations:** Adds preprocessing overhead; cropping may lose context if the bounding box is too tight (mitigated by expansion) [S2, unofficial].
- **When to use:** When the input volume contains noise, multiple disconnected components, or boundary artifacts that prevent accurate surface extraction [S2, unofficial].
- **When not to use:** When the entire volume is relevant and no filtering is desired, or when real-time performance is critical and preprocessing overhead is unacceptable [S2, unofficial].

## Background
Preprocessed Marching Cubes is an implementation variant of the standard Marching Cubes algorithm [Lorensen and Cline 1987], specifically designed for use in tools like `niimath` (part of the TRTUZ8 project) to handle real-world volumetric data that may be noisy or fragmented [S2, unofficial]. It builds on [Marching Cubes](23845-marching-cubes.md) by adding robustness features for data cleaning [S2, unofficial].

## Sources
[S1] ACORN: Adaptive Coordinate Networks for Neural Scene Representation, https://doi.org/10.48550/arxiv.2105.02788, fetched 2026-10-26
[S2] TRTUZ8/TRTUZ8.github.io, https://github.com/TRTUZ8/TRTUZ8.github.io, fetched 2026-10-28 (unofficial)
