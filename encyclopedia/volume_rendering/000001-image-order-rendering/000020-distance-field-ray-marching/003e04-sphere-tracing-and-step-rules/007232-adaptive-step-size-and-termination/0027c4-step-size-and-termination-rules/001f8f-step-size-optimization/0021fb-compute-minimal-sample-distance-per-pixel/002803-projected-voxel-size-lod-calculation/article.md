# Projected Voxel Size / LOD Calculation

Also called: ComputeVoxelSize, getVoxelInfo

## Overview
Projected Voxel Size / LOD Calculation computes the apparent 2D position and size of a 3D voxel relative to the camera to drive Level-of-Detail (LOD) decisions and adaptive step size adaptation in volume rendering [S1, S2, unofficial]. It differs from its parent, [Compute Minimal Sample Distance Per Pixel](2684-compute-minimal-sample-distance-per-pixel.md), by operating on individual voxel primitives rather than global cell axes [S1, S2, unofficial]. It differs from its sibling, [L1 Voxel Thickness Slice Stepping](17718-l1-voxel-thickness-slice-stepping.md), by returning explicit 2D bounding boxes and normalized size metrics instead of slice-based thickness [S1, S2, unofficial].

## How it works
The method determines the projected 2D position and size data for a single voxel, returning a scalar metric for LOD decisions and a structured object containing geometric bounds [S1, S2, unofficial].

**Inputs and Outputs:**
*   **Input:** `posOrVoxel`: A 3D coordinate array `[x, y, z]` or a voxel object reference [S1, unofficial].
*   **Output:** A dictionary containing voxel metadata and projected 2D bounds [S1, unofficial].

**Data Structures:**
The return object contains the following fields [S1, unofficial]:
*   `voxel`: The raw voxel object or `null` [S1, unofficial].
*   `center3D`: A 3D vector `[x+0.5, y+0.5, z+0.5]` in voxel space [S1, unofficial].
*   `center2D`: A 2D vector `{ x, y }` representing the projected centroid in pixel space [S1, unofficial].
*   `bounds2D`: A 2D rectangle `{ x, y, w, h }` representing the pixel bounding box of visible faces [S1, unofficial].
*   `normalizedCenter2D`: A 2D vector `{ x, y }` representing the center as a 0–1 fraction of scene bounds [S1, unofficial].
*   `normalizedSize2D`: A 2D vector `{ w, h }` representing the size as a 0–1 fraction of scene bounds [S1, unofficial].

**Steps:**
1.  **Compute Corner Vectors:** Calculate the vectors from the camera position to the lower-left (`camToLL`) and upper-right (`camToUR`) corners of the voxel's half-size box [S2, unofficial].
2.  **Calculate Projected Size Metric:** Normalize the corner vectors to $\mathbf{u}_{LL}$ and $\mathbf{u}_{UR}$, then compute the projected size metric $S$ [S2, unofficial]:
    $$ S = 1 - \mathbf{u}_{LL} \cdot \mathbf{u}_{UR} $$
    where $\mathbf{u}_{LL}$ and $\mathbf{u}_{UR}$ are the normalized vectors from the camera to the voxel corners [S2, unofficial].
3.  **Compute 2D Projections:** Project the voxel's 3D geometry onto the 2D viewport to determine `center2D`, `bounds2D`, `normalizedCenter2D`, and `normalizedSize2D` [S1, unofficial].
4.  **Return Result:** Return the object containing `voxel`, `center3D`, `center2D`, `bounds2D`, `normalizedCenter2D`, and `normalizedSize2D` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(v1, v2):
    return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0.0:
        return [0.0, 0.0, 0.0]
    return [v[0] / mag, v[1] / mag, v[2] / mag]

def transform_point(point, matrix):
    x, y, z = point
    w = matrix[3][0] * x + matrix[3][1] * y + matrix[3][2] * z + matrix[3][3]
    if w == 0.0:
        w = 1e-6
    return [
        (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3]) / w,
        (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3]) / w,
        (matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3]) / w
    ]

def project_to_screen(point, camera, projection_matrix):
    clip = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        clip[i] = (projection_matrix[i][0] * point[0] + projection_matrix[i][1] * point[1] +
                   projection_matrix[i][2] * point[2] + projection_matrix[i][3])
    if clip[3] == 0.0:
        clip[3] = 1e-6
    ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    return {
        'x': (ndc[0] + 1.0) * 0.5 * camera.viewport_width,
        'y': (ndc[1] + 1.0) * 0.5 * camera.viewport_height
    }

def get_scene_bounds():
    return {'width': 1920, 'height': 1080}

def compute_projected_voxel_size(pos_or_voxel, camera, projection_matrix):
    if isinstance(pos_or_voxel, dict):
        voxel = pos_or_voxel
        center3D = [pos_or_voxel['x'] + 0.5, pos_or_voxel['y'] + 0.5, pos_or_voxel['z'] + 0.5]
        transform = voxel.get('transform', [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        world_center = transform_point(center3D, transform)
        center2D = project_to_screen(world_center, camera, projection_matrix)
        cam_to_ll = [world_center[0] - 0.5, world_center[1] - 0.5, world_center[2] - 0.5]
        cam_to_ur = [world_center[0] + 0.5, world_center[1] + 0.5, world_center[2] + 0.5]
        u_ll = normalize(cam_to_ll)
        u_ur = normalize(cam_to_ur)
        metric_S = 1.0 - dot(u_ll, u_ur)
        # Face projection and culling logic not detailed in sources [S1, unofficial]
        bounds2D = {'x': center2D['x'] - 10.0, 'y': center2D['y'] - 10.0, 'w': 20.0, 'h': 20.0}
        scene_bounds = get_scene_bounds()
        normalized_center2D = {'x': center2D['x'] / scene_bounds['width'], 'y': center2D['y'] / scene_bounds['height']}
        normalized_size2D = {'w': bounds2D['w'] / scene_bounds['width'], 'h': bounds2D['h'] / scene_bounds['height']}
        return {'voxel': voxel, 'center3D': center3D, 'center2D': center2D, 'bounds2D': bounds2D, 'normalizedCenter2D': normalized_center2D, 'normalizedSize2D': normalized_size2D}
    else:
        center3D = [pos_or_voxel[0] + 0.5, pos_or_voxel[1] + 0.5, pos_or_voxel[2] + 0.5]
        world_center = transform_point(center3D, [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
        center2D = project_to_screen(world_center, camera, projection_matrix)
        cam_to_ll = [world_center[0] - 0.5, world_center[1] - 0.5, world_center[2] - 0.5]
        cam_to_ur = [world_center[0] + 0.5, world_center[1] + 0.5, world_center[2] + 0.5]
        u_ll = normalize(cam_to_ll)
        u_ur = normalize(cam_to_ur)
        metric_S = 1.0 - dot(u_ll, u_ur)
        bounds2D = {'x': center2D['x'] - 10.0, 'y': center2D['y'] - 10.0, 'w': 20.0, 'h': 20.0}
        scene_bounds = get_scene_bounds()
        normalized_center2D = {'x': center2D['x'] / scene_bounds['width'], 'y': center2D['y'] / scene_bounds['height']}
        normalized_size2D = {'w': bounds2D['w'] / scene_bounds['width'], 'h': bounds2D['h'] / scene_bounds['height']}
        return {'voxel': None, 'center3D': center3D, 'center2D': center2D, 'bounds2D': bounds2D, 'normalizedCenter2D': normalized_center2D, 'normalizedSize2D': normalized_size2D}
```

**Parameters:**
*   `posOrVoxel`: `[x, y, z]` coordinate array or voxel object reference [S1, unofficial].
*   All 2D values are in the same coordinate space as `getFaces()` and `getBounds()` — before any SVG viewBox offset or padding [S1, unofficial].

**Edge Cases and Pitfalls:**
*   `bounds2D` is `null` when the voxel exists but all its faces are culled (e.g., fully surrounded) [S1, unofficial].
*   The metric $S$ returns 0 when the camera is at the voxel center (dot product = 1) and increases as the viewing angle widens [S2, unofficial].
*   The metric lacks explicit clamping or fallback for degenerate near-plane cases shown in commented code [S2, unofficial].

## Subtopics

### [MIP Scale Computation](7029-mip-scale-computation.md)
Computes a per-Gaussian scale factor based on the Euclidean distance from the camera center and the camera's focal length, primarily used for anti-aliasing or level-of-detail adjustments in Gaussian splatting. It differs from standard projected voxel size calculations by operating on parametric Gaussian primitives rather than volumetric voxels.

### Depth-Dependent Spatial Resolution (Voxel Sizing)
Determines the minimum reproducible voxel size in a light field display based on distance from the screen and beam angular divergence, dictating volume sampling rates [S3]. It calculates $s(z)$ for each depth $z$ in the volume to determine appropriate sampling step sizes for ray-casting to match the display's physical resolution limits [S3]. The formula is $s(z) = s_0 + 2|z| \tan(\Phi/2)$, where $s(z)$ is the minimum voxel size at distance $z$ from screen, $s_0$ is the pixel size on the screen surface, and $\Phi$ is the finite angular size of light beams leaving the screen [S3].

### Max Sample Rate Calculation
Calculates the maximum sampling rate across all cameras for each voxel, based on voxel length and sample interval derived from depth [S4, unofficial]. It initializes a `max_samp_rate` tensor, calculates z-distance from voxel centers to camera position along the lookat vector, identifies visible voxels where `n_duplicates > 0` and `zdist > near_plane`, calculates sample interval as `zdist * cam.pix_size`, and updates `max_samp_rate` with the maximum of current value and new sample rate [S4, unofficial]. The parameter `near_plane` has a default value of 0.02, used to filter voxels too close to the camera [S4, unofficial].

### Geometric Error Scaling
Calculates the sampling divisor for a specific depth in a tile hierarchy based on the maximum depth and sampling rate per level, and derives the root geometric error from a specified minimum geometric error at the max depth [S5, unofficial]. It calculates `stepsFromFinest`, `rootDivisor`, `d`, and `finestScale` [S5, unofficial]. The formulas are: `samplingDivisor = (1.0 / samplingRatePerLevel) ^ stepsFromFinest`, `geometricErrorScale = d / rootDivisor`, and `rootGeometricError = minGeometricError / finestScale` [S5, unofficial]. A pitfall is that if `finestScale` is not finite or <= 0.0, a `ConversionError` is thrown with message 'Invalid geometric error scale at maxDepth=${maxDepth}.' [S5, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
Not given in the sources.

**Scaling:**
Not given in the sources.

**Strengths and Limitations:**
The metric $S$ provides a simple scalar for LOD decisions based on viewing angle [S2, unofficial]. However, it lacks explicit clamping or fallback for degenerate near-plane cases [S2, unofficial]. The 2D bounds calculation is dependent on the specific coordinate space of `getFaces()` and `getBounds()` [S1, unofficial].

**When to Use:**
Use when LOD decisions or adaptive step size adaptation are required based on the projected size of individual voxels [S1, S2, unofficial].

**When Not to Use:**
Not specified.

## Background
The concept of computing projected voxel size for LOD and step size adaptation is described in [S1, S2, unofficial]. The depth-dependent spatial resolution for light field displays is described in [S3]. The max sample rate calculation is described in [S4, unofficial]. The geometric error scaling is described in [S5, unofficial].

## Sources
[S1] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)
[S2] apecoraro/VoxVizThesis, https://github.com/apecoraro/VoxVizThesis, fetched 2026-10-27 (unofficial)
[S3] GPU Accelerated Direct Volume Rendering on an Interactive Light Field Display, https://doi.org/10.1111/j.1467-8659.2008.01120.x, fetched 2026-10-29
[S4] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S5] lzy-0618/3DGS-PLY-3DTiles-Converter, https://github.com/lzy-0618/3DGS-PLY-3DTiles-Converter, fetched 2026-10-27 (unofficial)
