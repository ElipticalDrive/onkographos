# Geometry Preprocessing

Also called: 3D to 2D Projection and Conic Computation, Gaussian Preprocessing Kernel, computeCov3D2, forward preprocessing, preprocessCUDA

## Overview
Geometry Preprocessing is a CUDA kernel that projects 3D Gaussians into screen space, computes their 2D covariance (conic) matrices, and determines their bounding boxes for rasterization [S1, S2, unofficial]. It prepares per-Gaussian data structures required by the subsequent rasterizer, handling frustum culling, coordinate transformation, and opacity/color computation [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
The kernel processes $P$ 3D Gaussians.
*   **Inputs:**
    *   `means3D`: Array of $P$ `float3` (world space positions) [S1, unofficial].
    *   `scales`: Array of $P$ `glm::vec3` (or `float3`) scales [S1, unofficial].
    *   `rotations`: Array of $P$ `glm::vec4` (quaternions) [S1, unofficial].
    *   `opacities`: Array of $P$ `float` (scalar opacity) [S1, unofficial].
    *   `shs`: Array of spherical harmonic coefficients (optional) [S2, unofficial].
    *   `cov3D_precomp`: Array of precomputed 3D covariances (optional, 6 floats per Gaussian) [S1, unofficial].
    *   `colors_precomp`: Array of precomputed colors (optional) [S2, unofficial].
    *   `viewmatrix`: $4 \times 4$ view matrix [S1, unofficial].
    *   `projmatrix`: $4 \times 4$ projection matrix [S1, unofficial].
    *   `cam_pos`: Camera position `glm::vec3` [S1, unofficial].
    *   `focal_x`, `focal_y`: Focal lengths [S1, unofficial].
    *   `tan_fovx`, `tan_fovy`: Tangent of horizontal/vertical field of view [S1, unofficial].
    *   `scale_modifier`: Scalar multiplier for scales [S1, unofficial].
    *   `clamped`: Boolean array indicating if scale was clamped [S1, unofficial].
    *   `prefiltered`: Boolean flag for prefiltering [S1, unofficial].
*   **Outputs:**
    *   `radii`: Array of $P$ `int` (bounding radius in pixels) [S1, unofficial].
    *   `means2D`: Array of $P$ `float2` (projected 2D centers) [S1, unofficial].
    *   `depths`: Array of $P$ `float` (z-depth in view space) [S1, unofficial].
    *   `conic_opacity`: Array of $P$ `float4` (conic matrix components $x, y, z$ and opacity $w$) [S1, unofficial].
    *   `rgb`: Array of $P$ `float3` (RGB colors) [S2, unofficial].
    *   `tiles_touched`: Array of $P$ `uint32_t` (tile occupancy bitmask) [S1, unofficial].

**Data Structures:**
The 2D covariance matrix is stored as a `float3` where `x = Σ_xx`, `y = Σ_xy`, `z = Σ_yy` [S1, unofficial]. The conic matrix $C = \Sigma^{-1}$ is stored in `conic_opacity` as a `float4` where $x = C_{xx}$, $y = -C_{xy}$, $z = C_{yy}$, and $w = \text{opacity}$ [S1, unofficial].

**Steps:**
1.  **Initialization:** Each thread computes its global index $idx$. If $idx \ge P$, return. Initialize `radii[idx] = 0` and `tiles_touched[idx] = 0` [S1, unofficial].
2.  **Frustum Culling:** Check if the Gaussian center is within the view frustum using `in_frustum`. If outside, return immediately [S2, unofficial].
3.  **Projection:** Transform the 3D mean $\mathbf{p}_{orig}$ to homogeneous clip space using the projection matrix. Compute screen-space coordinates: $p_w = 1.0 / (p_{hom}.w + \epsilon)$, $\mathbf{p}_{proj} = [p_{hom}.x \cdot p_w, p_{hom}.y \cdot p_w, p_{hom}.z \cdot p_w]$ where $\epsilon = 10^{-7}$ [S1, unofficial].
4.  **3D Covariance Computation:** If `cov3D_precomp` is not null, load the 6-element covariance vector for index $idx$. Otherwise, compute the 3D covariance $\Sigma_{3D}$ from `scales`, `scale_modifier`, and `rotations` using `computeCov3D` [S1, unofficial].
5.  **2D Covariance Projection:** Compute the screen-space covariance $\Sigma_{2D}$ using `computeCov2D`. This function takes the original 3D position, focal lengths, FOV tangents, $\Sigma_{3D}$, and the view matrix [S1, unofficial].
6.  **Conic Matrix Calculation:**
    *   Calculate determinant: $\det = \Sigma_{2D}.x \cdot \Sigma_{2D}.z - (\Sigma_{2D}.y)^2$ [S1, unofficial].
    *   If $\det == 0$, return (degenerate case) [S1, unofficial].
    *   Compute inverse determinant: $\det_{inv} = 1.0 / \det$ [S1, unofficial].
    *   Compute conic components: $C_{xx} = \Sigma_{2D}.z \cdot \det_{inv}$, $C_{xy} = -\Sigma_{2D}.y \cdot \det_{inv}$, $C_{yy} = \Sigma_{2D}.x \cdot \det_{inv}$ [S1, unofficial].
    *   Store in `conic_opacity[idx]` as $\{C_{xx}, C_{xy}, C_{yy}, \text{opacity}\}$ [S1, unofficial].
7.  **Bounding Box and Rasterization Prep:**
    *   Compute transformation matrix $T$ (if not precomputed) using `compute_transmat` [S2, unofficial].
    *   **Dual Visible Check:** If `DUAL_VISIABLE` is defined, compute the cosine of the angle between the view direction and the Gaussian normal. If $\cos == 0$, return. Otherwise, flip the normal if $\cos < 0$ [S2, unofficial].
    *   **Cutoff Calculation:** Determine cutoff $c$:
        *   If `TIGHTBBOX` is defined: $c = \sqrt{\max(9 + 2 \ln(\text{opacity}), 10^{-6})}$ [S2, unofficial].
        *   Else: $c = 3.0$ [S2, unofficial].
    *   Compute Axis-Aligned Bounding Box (AABB) center and extent using `compute_aabb(T, c, \mathbf{p}_{proj}, \text{extent})`. If it fails, return [S2, unofficial].
    *   Calculate tile rectangle (`rect_min`, `rect_max`) using `getRect`. If area is 0, return [S2, unofficial].
    *   Compute radius: $r = \lceil \max(\max(h_x, h_y), c \times \text{FilterSize}) \rceil$, where $h_x, h_y$ are half-extents [S2, unofficial].
8.  **Color Computation:**
    *   If `colors_precomp` is null, compute color from SH coefficients using `computeColorFromSH` with the Gaussian mean, camera position, and SH data. Store in `rgb` buffer [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Geometry Preprocessing Kernel
# Assumes cooperative group threading model where get_thread_rank() returns the global thread index.

def preprocess_kernel(P, means3D, scales, rotations, opacities, shs, cov3D_precomp, colors_precomp,
                      viewmatrix, projmatrix, cam_pos, focal_x, focal_y, tan_fovx, tan_fovy,
                      scale_modifier, clamped, prefiltered, radii, means2D, depths, cov3Ds, rgb, conic_opacity, tiles_touched):
    
    idx = get_thread_rank()
    if idx >= P:
        return

    # 1. Initialize outputs
    radii[idx] = 0
    tiles_touched[idx] = 0

    # 2. Frustum Culling
    p_view = [0.0, 0.0, 0.0]
    if not in_frustum(idx, means3D, viewmatrix, projmatrix, prefiltered, p_view):
        return

    # 3. Project Mean
    p_orig = means3D[idx]
    p_hom = transform_point_4x4(p_orig, projmatrix)
    p_w = 1.0 / (p_hom[3] + 1e-7)
    p_proj = [p_hom[0] * p_w, p_hom[1] * p_w, p_hom[2] * p_w]
    
    means2D[idx] = [p_proj[0], p_proj[1]]
    depths[idx] = p_proj[2]

    # 4. Compute 3D Covariance
    if cov3D_precomp is not None:
        cov3D = cov3D_precomp[idx*6 : idx*6+6]
    else:
        cov3D = compute_cov3d(scales[idx], scale_modifier, rotations[idx])
        cov3Ds[idx*6 : idx*6+6] = cov3D

    # 5. Compute 2D Covariance
    cov2D = compute_cov2d(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix)

    # 6. Compute Conic Matrix
    det = cov2D[0] * cov2D[2] - cov2D[1]**2
    if det == 0.0:
        return
    
    det_inv = 1.0 / det
    conic = [cov2D[2] * det_inv, -cov2D[1] * det_inv, cov2D[0] * det_inv]
    
    # Store conic and opacity
    conic_opacity[idx] = [conic[0], conic[1], conic[2], opacities[idx]]

    # 7. Bounding Box and Tile Calculation
    # Compute transformation matrix T if not precomputed
    if transMats_precomp is not None:
        T = transMats_precomp[idx]
    else:
        T = compute_transmat(means3D[idx], scales[idx], rotations[idx], viewmatrix, projmatrix)

    # Dual visible check (optional)
    if DUAL_VISIABLE:
        normal = compute_normal(rotations[idx])
        view_dir = normalize(cam_pos - means3D[idx])
        cos = dot(view_dir, normal)
        if cos == 0.0:
            return
        if cos < 0.0:
            normal = [-n for n in normal]

    # Cutoff calculation
    if TIGHTBBOX:
        c = sqrt(max(9.0 + 2.0 * log(opacities[idx]), 1e-6))
    else:
        c = 3.0

    # Compute AABB
    point_image = p_proj
    extent = [0.0, 0.0]
    if not compute_aabb(T, c, point_image, extent):
        return

    # Calculate tile rectangle
    rect_min, rect_max = get_rect(point_image, extent)
    if (rect_max[0] - rect_min[0]) * (rect_max[1] - rect_min[1]) == 0:
        return

    # Compute radius
    radius = ceil(max(max(extent[0], extent[1]), c * FilterSize))
    radii[idx] = int(radius)

    # 8. Color Computation
    if colors_precomp is None:
        rgb[idx] = compute_color_from_sh(idx, shs, cam_pos, means3D, clamped)
    else:
        rgb[idx] = colors_precomp[idx]

    # Mark tiles as touched
    for y in range(rect_min[1], rect_max[1] + 1):
        for x in range(rect_min[0], rect_max[0] + 1):
            tile_id = get_tile_id(x, y)
            tiles_touched[idx] |= (1 << tile_id)

def in_frustum(idx, means3D, viewmatrix, projmatrix, prefiltered, p_view):
    # Not given in the sources.
    return True

def transform_point_4x4(p, mat):
    # Standard 4x4 matrix-vector multiplication
    return [mat[0]*p[0] + mat[4]*p[1] + mat[8]*p[2] + mat[12],
            mat[1]*p[0] + mat[5]*p[1] + mat[9]*p[2] + mat[13],
            mat[2]*p[0] + mat[6]*p[1] + mat[10]*p[2] + mat[14],
            mat[3]*p[0] + mat[7]*p[1] + mat[11]*p[2] + mat[15]]

def compute_cov3d(scale, scale_modifier, rotation):
    # Not given in the sources.
    return [0.0]*6

def compute_cov2d(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, cov3D, viewmatrix):
    # Not given in the sources.
    return [0.0, 0.0, 0.0]

def compute_transmat(mean, scale, rotation, viewmatrix, projmatrix):
    # Not given in the sources.
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

def compute_aabb(T, cutoff, point_image, extent):
    # Not given in the sources.
    extent[0] = cutoff
    extent[1] = cutoff
    return True

def get_rect(point_image, extent):
    # Not given in the sources.
    return [int(point_image[0] - extent[0]), int(point_image[1] - extent[1])], \
           [int(point_image[0] + extent[0]), int(point_image[1] + extent[1])]

def compute_normal(rotation):
    # Not given in the sources.
    return [0.0, 0.0, 1.0]

def normalize(v):
    # Standard vector normalization
    mag = sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    return [v[0]/mag, v[1]/mag, v[2]/mag]

def dot(v1, v2):
    # Standard dot product
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def compute_color_from_sh(idx, shs, cam_pos, means3D, clamped):
    # Not given in the sources.
    return [0.0, 0.0, 0.0]

def get_tile_id(x, y):
    # Not given in the sources.
    return 0

def get_thread_rank():
    # Standard cooperative group thread index retrieval
    return 0
```

**Parameters:**
*   `P`: Number of 3D Gaussians [S1, unofficial].
*   `D`: Dimension of SH coefficients (typically 1 or 3) [S1, unofficial].
*   `M`: Degree of SH (typically unused in snippet) [S1, unofficial].
*   `scale_modifier`: Scalar multiplier for scales [S1, unofficial].
*   `FilterSize`: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Covariance:** If the determinant of the 2D covariance is zero, the Gaussian is skipped [S1, unofficial].
*   **Behind Camera:** Frustum culling handles Gaussians behind the camera or outside the view volume [S1, S2, unofficial].
*   **Back-Facing:** If `DUAL_VISIABLE` is enabled, Gaussians with $\cos == 0$ are skipped, and those with $\cos < 0$ have their normals flipped rather than culled [S2, unofficial].
*   **Precision:** A small epsilon ($10^{-7}$) is added to the homogeneous w-component to avoid division by zero [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(P)$, where $P$ is the number of Gaussians, as each Gaussian is processed by a single thread [S1, unofficial].
*   **Memory Complexity:** $O(P)$ for storing output buffers (`radii`, `means2D`, `conic_opacity`, etc.) [S1, unofficial].
*   **Performance:** Not given in the sources.
*   **Strengths:** Handles all necessary preprocessing steps in a single pass, including culling and color computation. Efficiently uses GPU parallelism.
*   **Limitations:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Geometry Preprocessing is a core component of the 3D Gaussian Splatting rendering pipeline [S1, S2, unofficial]. The method was developed to enable efficient rasterization of millions of Gaussians by precomputing screen-space properties [S1, unofficial].

## Sources
[S1] speedy-splat-rasterizer, https://github.com/j-alex-hanson/speedy-splat-rasterizer, fetched 2026-11-06 (unofficial)
[S2] diff-surfel-rasterization_study, https://github.com/Zhaoyibinn/diff-surfel-rasterization_study, fetched 2026-11-08 (unofficial)
