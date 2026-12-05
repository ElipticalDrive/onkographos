# Gaussian Preprocessing

Also called: Voxelized Gaussian Rasterization Preprocessing, computeCov3D2, forward preprocessing, preprocessCUDA

## Overview
Gaussian Preprocessing is a CUDA kernel that preprocesses 3D Gaussian parameters into voxel-space coordinates, conic matrices, and bounding radii for efficient tile-based rasterization [S1, unofficial]. It transforms world-space attributes into voxel-space data structures required by the splatting pass, differing from sibling methods like [Conical Frustum to Gaussian](12183-conical-frustum-to-gaussian.md) by operating directly on voxel-space transformations and conic matrix inversion rather than frustum approximation [S1, unofficial].

## How it works
**Inputs and Outputs:**
Inputs: `means3D` (`float*`, 3D means), `scales` (`glm::vec3*`, scales), `rotations` (`glm::vec4*`, quaternions), `opacities` (`float*`, opacity), `cov3D_precomp` (`float*`, precomputed covariances) [S1, unofficial].
Outputs: `means3D_norm` (`float3*`, normalized means), `depths` (`float*`, z-depth), `cov3Ds` (`float*`, covariances), `conic_opacity` (`float*`, 7 floats per Gaussian: inverse conic matrix + opacity), `tiles_touched` (`uint32*`, tiles touched) [S1, unofficial].

**Data Structures:**
- `means3D`: `float*`, size $P \times 3$ [S1, unofficial].
- `scales`: `glm::vec3*`, size $P \times 3$ [S1, unofficial].
- `rotations`: `glm::vec4*`, size $P \times 4$ [S1, unofficial].
- `opacities`: `float*`, size $P$ [S1, unofficial].
- `cov3D_precomp`: `float*`, precomputed covariances (optional) [S1, unofficial].
- `means3D_norm`: `float3*`, size $P \times 3$ [S1, unofficial].
- `depths`: `float*`, size $P$ [S1, unofficial].
- `cov3Ds`: `float*`, size $P \times 6$ (upper triangle of 3D covariance) [S1, unofficial].
- `conic_opacity`: `float*`, size $P \times 7$ [S2, unofficial].
- `tiles_touched`: `uint32*`, size equal to number of tiles [S1, unofficial].

**Parameters:**
- $P$: Number of Gaussians [S1, unofficial].
- `BLOCK3D_SIZE`: 256 (threads per block) [S1, unofficial].
- `nVoxel_x/y/z`: Voxel grid dimensions [S2, unofficial].
- `sVoxel_x/y/z`: Voxel sizes [S2, unofficial].
- `center_x/y/z`: Center offset [S2, unofficial].
- `radii_x/y/z`: Bounding box radii [S1, unofficial].
- `scale_modifier`: Scaling multiplier applied before covariance construction [S2, unofficial].

**Steps:**
1. Launch kernel with one thread per Gaussian using grid dimension $\lceil P / 256 \rceil$ and block size 256 [S1, unofficial].
2. Each thread $i$ processes the $i$-th Gaussian:
   a. Initialize `radii[i] = 0` and `tiles_touched[i] = 0` [S2, unofficial].
   b. Compute voxel dimensions: $dVoxel_x = sVoxel_x / nVoxel_x$, $dVoxel_y = sVoxel_y / nVoxel_y$, $dVoxel_z = sVoxel_z / nVoxel_z$ [S2, unofficial].
   c. If `cov3D_precomp` is null, compute 3D covariance using `computeCov3D2(scales[i], scale_modifier, rotations[i], cov3Ds + i * 6)`; otherwise, set `cov3D = cov3D_precomp + i * 6` [S2, unofficial].
   d. Construct voxel-space covariance `cov` by transforming world-space covariance $Vrk$ (from `cov3D[0..5]`) with voxel scaling matrix $M = \text{diag}(1/dVoxel_x, 1/dVoxel_y, 1/dVoxel_z)$: $cov = M^T Vrk^T M$ [S2, unofficial].
   e. Extract `cov` elements into `hata, hatb, hatc, hatd, hate, hatf` [S2, unofficial].
   f. Compute determinant $det = hata \cdot hatd \cdot hatf + 2 \cdot hatb \cdot hatc \cdot hate - hata \cdot hate^2 - hatf \cdot hatb^2 - hatd \cdot hatc^2$ [S2, unofficial].
   g. If $det = 0.0$, skip Gaussian [S2, unofficial].
   h. Compute inverse conic matrix upper triangle using cofactors and $det_{inv} = 1/det$: $inv\_a = (hatd \cdot hatf - hate^2) det_{inv}$, $inv\_b = (hatc \cdot hate - hatb \cdot hatf) det_{inv}$, $inv\_c = (hatb \cdot hate - hatc \cdot hatd) det_{inv}$, $inv\_d = (hata \cdot hatf - hatc^2) det_{inv}$, $inv\_e = (hatb \cdot hatc - hata \cdot hate) det_{inv}$, $inv\_f = (hata \cdot hatd - hatb^2) det_{inv}$ [S2, unofficial].
   i. Compute max scale in voxel units: $max\_scale = \max(\max(scale.x/dVoxel_x, scale.y/dVoxel_y), scale.z/dVoxel_z)$ [S2, unofficial].
   j. Compute radius $my\_radius = \lceil 3.0 \cdot max\_scale \rceil$ [S2, unofficial].
   k. Transform mean to voxel space: $point\_vol.x = (p_{orig}.x - center_x + sVoxel_x/2) / dVoxel_x$ (similarly for y, z) [S2, unofficial].
   l. Call `getCube(point_vol, my_radius, cube_min, cube_max, grid)` to determine bounding voxel cube [S2, unofficial].
   m. If $(cube\_max.x - cube\_min.x) \times (cube\_max.y - cube\_min.y) \times (cube\_max.z - cube\_min.z) = 0$, skip [S2, unofficial].
   n. Store normalized mean in `means3D_norm[i]`, depth $z$ in `depths[i]`, and pack `[inv_a, inv_b, inv_c, inv_d, inv_e, inv_f, opacities[i]]` into `conic_opacity[i * 7 : (i + 1) * 7]` [S2, unofficial].
   o. Mark tiles touched by the bounding box in `tiles_touched` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_gaussian(i, means3D, scales, rotations, opacities, cov3D_precomp,
                        nVoxel, sVoxel, center, tiles_touched, radii, num_tiles, scale_modifier):
    # 1. Initialize
    radii[i] = 0
    tiles_touched[i] = 0

    # 2. Voxel dimensions
    dVoxel_x = sVoxel[0] / nVoxel[0]
    dVoxel_y = sVoxel[1] / nVoxel[1]
    dVoxel_z = sVoxel[2] / nVoxel[2]

    # 3. Get 3D covariance
    if cov3D_precomp is not None:
        cov3D = cov3D_precomp[i * 6 : (i + 1) * 6]
    else:
        cov3D = computeCov3D2(scales[i], scale_modifier, rotations[i])

    # 4. Voxel-space covariance transform
    Vrk = [[cov3D[0], cov3D[1], cov3D[2]],
           [cov3D[1], cov3D[3], cov3D[4]],
           [cov3D[2], cov3D[4], cov3D[5]]]
    M = [[1.0/dVoxel_x, 0, 0], [0, 1.0/dVoxel_y, 0], [0, 0, 1.0/dVoxel_z]]
    cov = mat_mul(mat_transpose(M), mat_mul(mat_transpose(Vrk), M))
    hata, hatb, hatc = cov[0][0], cov[0][1], cov[0][2]
    hatd, hate = cov[1][1], cov[1][2]
    hatf = cov[2][2]

    # 5. Determinant
    det = hata*hatd*hatf + 2*hatb*hatc*hate - hata*hate*hate - hatf*hatb*hatb - hatd*hatc*hatc
    if det == 0.0:
        return

    det_inv = 1.0 / det
    inv_a = (hatd*hatf - hate*hate) * det_inv
    inv_b = (hatc*hate - hatb*hatf) * det_inv
    inv_c = (hatb*hate - hatc*hatd) * det_inv
    inv_d = (hata*hatf - hatc*hatc) * det_inv
    inv_e = (hatb*hatc - hata*hate) * det_inv
    inv_f = (hata*hatd - hatb*hatb) * det_inv

    # 6. Radius
    max_scale = max(scales[i][0]/dVoxel_x, scales[i][1]/dVoxel_y, scales[i][2]/dVoxel_z)
    my_radius = math.ceil(3.0 * max_scale)

    # 7. Mean transform
    p_orig = means3D[i]
    point_vol_x = (p_orig[0] - center[0] + sVoxel[0]/2.0) / dVoxel_x
    point_vol_y = (p_orig[1] - center[1] + sVoxel[1]/2.0) / dVoxel_y
    point_vol_z = (p_orig[2] - center[2] + sVoxel[2]/2.0) / dVoxel_z

    # 8. Bounding voxel cube & tile marking
    cube_min_x = int(math.floor(point_vol_x - my_radius))
    cube_max_x = int(math.ceil(point_vol_x + my_radius))
    cube_min_y = int(math.floor(point_vol_y - my_radius))
    cube_max_y = int(math.ceil(point_vol_y + my_radius))
    cube_min_z = int(math.floor(point_vol_z - my_radius))
    cube_max_z = int(math.ceil(point_vol_z + my_radius))

    if (cube_max_x - cube_min_x) * (cube_max_y - cube_min_y) * (cube_max_z - cube_min_z) == 0:
        return

    # Clamp to grid bounds
    cube_min_x = max(0, min(cube_min_x, nVoxel[0] - 1))
    cube_max_x = max(0, min(cube_max_x, nVoxel[0] - 1))
    cube_min_y = max(0, min(cube_min_y, nVoxel[1] - 1))
    cube_max_y = max(0, min(cube_max_y, nVoxel[1] - 1))
    cube_min_z = max(0, min(cube_min_z, nVoxel[2] - 1))
    cube_max_z = max(0, min(cube_max_z, nVoxel[2] - 1))

    # Mark tiles
    for z in range(cube_min_z, cube_max_z + 1):
        for y in range(cube_min_y, cube_max_y + 1):
            for x in range(cube_min_x, cube_max_x + 1):
                tile_idx = (z * nVoxel[1] + y) * nVoxel[0] + x
                if 0 <= tile_idx < num_tiles:
                    tiles_touched[tile_idx] = 1

    # 9. Store outputs
    means3D_norm[i] = (point_vol_x, point_vol_y, point_vol_z)
    depths[i] = point_vol_z
    conic_opacity[i * 7 : (i + 1) * 7] = [inv_a, inv_b, inv_c, inv_d, inv_e, inv_f, opacities[i]]

def computeCov3D2(scale, scale_modifier, rotation):
    # Note: Source uses raw quaternion without normalization [S2, unofficial]
    S = [[scale_modifier * scale[0], 0, 0],
         [0, scale_modifier * scale[1], 0],
         [0, 0, scale_modifier * scale[2]]]
    r, x, y, z = rotation
    R = [[1 - 2*(y*y + z*z), 2*(x*y - r*z), 2*(x*z + r*y)],
         [2*(x*y + r*z), 1 - 2*(x*x + z*z), 2*(y*z - r*x)],
         [2*(x*z - r*y), 2*(y*z + r*x), 1 - 2*(x*x + y*y)]]
    M = mat_mul(S, R)
    Sigma = mat_mul(mat_transpose(M), M)
    return [Sigma[0][0], Sigma[0][1], Sigma[0][2], Sigma[1][1], Sigma[1][2], Sigma[2][2]]

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def mat_transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]
```

**Edge Cases and Pitfalls:**
- Determinant zero: If $det = 0.0$, the covariance is singular and the Gaussian is skipped [S2, unofficial].
- Out of bounds: If `point_vol` lies outside the voxel grid bounds $[0, nVoxel_x) \times [0, nVoxel_y) \times [0, nVoxel_z)$, the Gaussian is skipped [S2, unofficial].
- Precision: Floating-point inversion instability near zero determinant is handled by the early return check [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(P)$, where $P$ is the number of Gaussians, as each Gaussian is processed by a single thread [S1, unofficial].
- **Memory Complexity:** $O(P)$ for the output arrays; `tiles_touched` scales with the number of tiles [S1, unofficial].
- **Performance:** Highly parallel on GPUs due to the one-thread-per-Gaussian model; scales linearly with $P$ [S1, unofficial].
- **Strengths:** Efficient voxel-space transformation, conic matrix computation, and tile culling [S1, unofficial].
- **Limitations:** Requires precomputed covariances or quaternion-to-matrix conversion; sensitive to degenerate covariances [S2, unofficial].

## Background
Gaussian Preprocessing is part of the Gaussian Splatting pipeline, specifically designed for efficient rasterization of 3D Gaussians in voxel space [S1, unofficial]. It leverages CUDA kernels to transform world-space Gaussian parameters into voxel-space coordinates, conic matrices, and bounding radii for tile-based splatting [S1, unofficial].

## Sources
[S1] Ruyi-Zha/r2_gaussian, https://github.com/Ruyi-Zha/r2_gaussian, fetched 2026-10-26 (unofficial)
[S2] yuyouxixi/x2-gaussian, https://github.com/yuyouxixi/x2-gaussian, fetched 2026-10-26 (unofficial)
