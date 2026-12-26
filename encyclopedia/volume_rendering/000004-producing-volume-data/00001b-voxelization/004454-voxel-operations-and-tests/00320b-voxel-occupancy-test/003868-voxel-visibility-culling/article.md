# Voxel Visibility Culling

Also called: Clipped Voxel Rejection, Concealed voxel culling, Ignoring Clipped Voxels, Inside/Outside Clipping, Structure Visibility, Visibility Metric

## Overview
Voxel Visibility Culling identifies and excludes voxels from the rendering pipeline because they are topologically concealed by neighbors or fall outside a defined viewing volume or threshold [S4, unofficial][S6, unofficial]. It solves the performance bottleneck of processing large volumes where a significant portion of the data does not contribute to the final image, thereby reducing the computational load during projection and compositing [S8, unofficial]. It can also compute a structure visibility metric to guarantee that a sufficient percentage of an atomic structure's voxels are revealed [S1].

## How it works
**Inputs:**
1. A 3D voxel grid $V$ of dimensions $D_x \times D_y \times D_z$, where each voxel $v$ contains a scalar value (e.g., density, isovalue) and optionally gradient magnitude $g_v$ [S1][S6, unofficial].
2. A visibility criterion based on topological concealment, geometric clipping/thresholding, or metric-based gradient modulation [S1][S4, unofficial].
3. Viewing parameters such as viewing direction clusters or cutting plane coordinates [S6, unofficial][S8, unofficial].

**Outputs:**
1. A boolean visibility mask for the voxel grid or a structure visibility metric $V(s)$ for structural assessment [S1][S4, unofficial].

**Data Structures:**
*   **Voxel Grid:** A contiguous or sparse array storing voxel scalar values and optional gradient magnitudes [S1].
*   **Visibility State:** A 3D boolean array or inclusion list tracking which voxels pass the culling criteria [S4, unofficial].

**Steps:**
1. Traverse the voxel grid to identify voxels concealed by neighbors or outside the viewing volume [S4, unofficial].
2. Apply geometric clipping: test voxel coordinates against a cutting plane (discard voxels in front) or isovalue thresholds (discard if isovalue $< 0.0$ or $> 0.0$) [S2, unofficial][S6, unofficial].
3. Apply metric-based visibility: calculate a voxel-level threshold $T_v = t_{vv} \cdot G(g_v)$, where $t_{vv}$ is a user-specified base threshold and $G(g_v)$ modulates it by gradient magnitude [S1]. Mark voxels visible if their computed metric exceeds $T_v$ [S1].
4. Calculate structure visibility $V(s) = \frac{N_{vv}(s)}{N_{tv}(s)}$ for atomic structures $s$, where $N_{vv}(s)$ is the number of visible voxels and $N_{tv}(s)$ is the total number of voxels [S1]. If $V(s) \ge t_{sv}$, the structure meets the visibility guarantee [S1].
5. Filter rendering: skip compositing or drawing any voxel $v$ marked invisible [S4, unofficial].

**Formulas:**
*   Voxel-level threshold: $T_v = t_{vv} \cdot G(g_v)$, where $t_{vv}$ is the base threshold and $G(g_v)$ is the gradient modulation function [S1].
*   Structure visibility: $V(s) = \frac{N_{vv}(s)}{N_{tv}(s)}$, measuring the percentage of visible voxels in structure $s$ [S1].

**Parameters:**
*   $t_{vv}$: User-specified voxel-level visibility threshold base value [S1].
*   $t_{sv}$: Structure visibility guarantee threshold [S1].
*   Cutting Plane: Defines the Z-boundary for visibility; voxels in front are culled [S6, unofficial].
*   User-selected threshold: Minimum grey value required for a voxel to participate in rendering [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **Interpolation Artifacts:** Using zero-value voxels for interpolation near a clipped surface results in incorrect materials being shown [S3, unofficial]. This occurs because samples are interpolated from neighboring voxels before classification [S3, unofficial]. The solution is to classify (assign RGBA values) before interpolating and clipping, though this is less common than interpolating then classifying [S3, unofficial].
*   **Perspective Projections:** Gauss map-based visibility methods are ideally suited for orthographic projections but require additional searching under perspective projections [S7].
*   **Preprocessing Time:** Complex conditions (e.g., maximum intensity projection) may take several minutes of preprocessing, whereas simple conditions (e.g., surface identification) take less than a second [S8, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_visibility_culling(voxel_grid, dimensions, mode='topological', 
                           cutting_plane_z=None, threshold_base=0.5, 
                           gradient_mod=None):
    Dx, Dy, Dz = dimensions
    # Initialize visibility state: all voxels assumed visible unless proven otherwise [G]
    visible = [[[True for _ in range(Dz)] for _ in range(Dy)] for _ in range(Dx)]
    
    if mode == 'clipping':
        for x in range(Dx):
            for y in range(Dy):
                for z in range(Dz):
                    val = voxel_grid[x][y][z]
                    # Test Z-value against cutting plane: discard voxels in front [S6, unofficial]
                    if cutting_plane_z is not None and z < cutting_plane_z:
                        visible[x][y][z] = False
                    # Test grey value against threshold: discard voxels below threshold [S6, unofficial]
                    elif val < threshold_base:
                        visible[x][y][z] = False
    elif mode == 'topological':
        for x in range(Dx):
            for y in range(Dy):
                for z in range(Dz):
                    # Check if voxel is concealed by neighbors on all six faces [S4, unofficial]
                    if voxel_grid[x][y][z] > 0:
                        neighbors = []
                        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                            nx, ny, nz = x+dx, y+dy, z+dz
                            if 0 <= nx < Dx and 0 <= ny < Dy and 0 <= nz < Dz:
                                neighbors.append(voxel_grid[nx][ny][nz])
                            else:
                                neighbors.append(0) # Boundary counts as empty
                        if all(n > 0 for n in neighbors):
                            visible[x][y][z] = False
    elif mode == 'metric':
        for x in range(Dx):
            for y in range(Dy):
                for z in range(Dz):
                    val = voxel_grid[x][y][z]
                    if val > 0: # Occupied
                        # Compute gradient magnitude g_v using central differences [G]
                        gx = (voxel_grid[min(x+1, Dx-1)][y][z] - voxel_grid[max(x-1, 0)][y][z]) / 2.0
                        gy = (voxel_grid[x][min(y+1, Dy-1)][z] - voxel_grid[x][max(y-1, 0)][z]) / 2.0
                        gz = (voxel_grid[x][y][min(z+1, Dz-1)] - voxel_grid[x][y][max(z-1, 0)]) / 2.0
                        g_v = (gx**2 + gy**2 + gz**2)**0.5
                        G_gv = gradient_mod(g_v) if gradient_mod else 1.0
                        threshold = threshold_base * G_gv
                        # Mark visible if metric exceeds threshold [S1]
                        if val < threshold:
                            visible[x][y][z] = False
                            
    return visible
```

## Subtopics

### [Interior Voxel Culling](8737-interior-voxel-culling.md)
Interior Voxel Culling removes voxels completely surrounded by other occupied voxels on all six faces to reduce instance count and draw calls without visual impact. It differs from view-dependent methods by relying solely on topological connectivity to the grid boundary, ignoring camera projection and ray casting entirely [G].

### [Near Plane Visibility Culling](10816-near-plane-visibility-culling.md)
Near Plane Visibility Culling determines if voxels are too close to the camera for visibility, returning a boolean mask to exclude them from rendering. It sets apart from siblings by explicitly handling the near-plane clipping threshold to prevent artifacts from voxels intersecting the camera frustum's near plane, whereas [Visible Bounds Calculation](12016-visible-bounds-calculation.md) focuses on spatial extent and [Obstacle-Flag](14294-obstacle-flag.md) handles occlusion.

### [Visible Bounds Calculation](12016-visible-bounds-calculation.md)
Visible Bounds Calculation determines the physical-space bounding box of voxels with composited opacity above a threshold, framing the camera on visible content rather than the full volume extent. It differs from sibling methods by using a downsampled, peak-based Gaussian approximation of opacity to achieve significant performance gains while maintaining sufficient accuracy for camera framing.

### [Obstacle-Flag](14294-obstacle-flag.md)
The Obstacle-Flag method is a dynamic job-scheduling mechanism used in distributed volume rendering to determine when a sub-volume is combinable (ready to be rendered and merged into the final image). It solves the inefficiency of sequential job-scheduling, where agents remain idle waiting for rigid, pre-computed visibility orders, by tracking real-time obscuration relationships between neighboring sub-volumes. Unlike static visibility culling, it updates its state as rendering progresses, allowing agents to immediately pick up the next available sub-volume as soon as its obscuring neighbors are completed.

### [Frustum Visibility Culling](18580-frustum-visibility-culling.md)
Frustum Visibility Culling determines which 3D Gaussian centers lie within the camera's view frustum and project onto the image plane, returning a boolean tensor indicating visibility. It serves as a GPU-accelerated pre-filter for rasterization, discarding Gaussians that cannot contribute to the final image. Unlike [Voxel Visibility Culling](8235-voxel-visibility-culling.md) which operates on voxel occupancy, this method operates directly on continuous Gaussian centers.

### [Voxel Visibility Propagation](19420-voxel-visibility-propagation.md)
Voxel Visibility Propagation determines voxel occlusion in hierarchical voxel structures by propagating visibility states from coarser cascades into finer ones. It solves the problem of efficiently culling invisible voxels in multi-cascade pipelines [G]. Unlike sibling methods that use local depth or frustum tests, this approach relies on cascade hierarchy to inherit occlusion flags [G]. It produces per-voxel visibility flags rather than bounding volumes [G].

### Cylindrical Volume Masking
Cylindrical Volume Masking filters voxels to only those within the physical cylindrical display area, discarding corner voxels that would not be visible on a spinning drum [S5, unofficial]. It normalizes coordinates using $x = (x \times 2) - (D_x - 1)$ and $y = (y \times 2) - (D_y - 1)$, computes the squared distance $x^2 + y^2$, and compares it against the squared radius $((D_x + D_y) / 2)^2$, returning true if the distance is within the radius [S5, unofficial].

### Voxel Projection Clipping & Thresholding
Voxel Projection Clipping & Thresholding filters voxels during projection rendering using a cutting plane and a grey value threshold to discard irrelevant data before compositing [S6, unofficial]. It tests the voxel's Z-value against a cutting plane (discarding voxels in front) and the voxel's grey value against a user-selected threshold (discarding voxels below the threshold) [S6, unofficial].

### Gauss Map Visibility
Gauss Map Visibility places a sphere around the object and computes regions from which a silhouette is visible, storing them in a hierarchy (e.g., octree) to reduce visibility testing to a logarithmic search [S7]. It is ideally suited for orthographic projections but requires additional searching under perspective projections [S7].

### Preprocessing-based Voxel Classification
Preprocessing-based Voxel Classification classifies voxels into relevant and irrelevant sets based on opacity transfer functions, compositing methods, and viewing direction clusters to reduce data processed during projection [S8, unofficial]. For iso-surface rendering, it identifies voxels close to the iso-value transition as relevant, while voxels with lower values (transparent) or higher values inside the surface (occluded) are discarded [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** Topological traversal requires a single pass over the grid to mark concealed voxels [S4, unofficial]. Gauss map visibility achieves logarithmic performance in the number of edges $O(\log E)$ [S7]. Preprocessing classification ranges from less than a second for simple conditions to several minutes for complex conditions like maximum intensity projection [S8, unofficial].
*   **Memory Complexity:** Requires additional storage for a visibility state array of size $O(N)$ [S4, unofficial]. Gauss maps require storage for the hierarchical structure on the sphere [S7].
*   **Performance:** Significantly reduces rendering time by skipping hidden voxels [S4, unofficial]. In medical imaging, it reduces the dataset size processed during projection [S8, unofficial].
*   **Strengths:** Can guarantee structure visibility metrics by modulating thresholds with gradient magnitude [S1].
*   **Limitations:** Interpolation artifacts can occur near clipped boundaries if classification is not performed before interpolation [S3, unofficial].

## Background
The concept of culling hidden voxels has been discussed in the context of voxel engines and volume rendering to improve performance [S4, unofficial]. Specific metric-based approaches for visibility-aware direct volume rendering were proposed to ensure structural visibility by modulating thresholds with gradient magnitude [S1]. Clipping techniques for volume rendering, such as emissive clip planes, have been studied to handle illumination artifacts near cut surfaces [S3, unofficial]. Gauss maps may be extended to provide visibility tests for faces and silhouettes by placing a sphere around the object, mapping it to a bounding cube, and subdividing surfaces using bin methods such as octrees [S7]. Preprocessing-based classification was explored to reduce the data volume processed during projection [S8, unofficial].

## Sources
[S1] Visibility-Aware Direct Volume Rendering, https://doi.org/10.1007/s11390-011-9428-3, fetched 2026-10-26
[S2] vinceniko/Isosurface, https://github.com/vinceniko/Isosurface, fetched 2026-10-27 (unofficial)
[S3] PDF Emissive Clip Planes for Volume Rendering - Supplement., http://www.hardenbergh.org/jch/volumes/emsuppl.pdf, fetched 2026-10-29 (unofficial)
[S4] Voxel engine to draw cubes, https://codereview.stackexchange.com/questions/184258, fetched 2026-10-30 (unofficial)
[S5] Multivox: Volumetric Display, https://github.com/AncientJames/multivox, fetched 2026-10-26 (unofficial)
[S6] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
[S7] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
[S8] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
