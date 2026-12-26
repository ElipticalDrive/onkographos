# Shear-Image Order Ray Casting

Also called: Shear*-image* order, Shear-image method, Shear-image ray casting, VolumePro 1000 Shear-Image Order Implementation

## Overview
Shear-Image Order Ray Casting is a direct volume rendering method that achieves image quality equivalent to full image-order (ray-per-pixel) ray casting while retaining the memory access coherence and computational efficiency of shear-warp methods [S1]. It solves the problem of post-warp distortion and polygon embedding difficulties inherent in shear-warp by casting rays directly through image plane pixel centers and sampling at intersections with sheared slices, eliminating the intermediate image and final warp step [S1]. Unlike full image-order methods, it preserves spatial coherence by organizing samples in slices parallel to the volume data, reducing interpolation costs to four multiplications per sample compared to seven for full image-order [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data, viewing transformation matrices (Model $M$, View $V$, Projection $P$, Viewport $VP$), Correction transformation $C$ (for anisotropy/shear), sample spacing, and depth of the near plane $\text{depth}0$ [S1].
*   **Output:** Final image color and accumulated opacity for each pixel.

**Data Structures:**
*   **Volume Data:** Stored as miniblocks of $2 \times 2 \times 2$ voxel values to maximize memory bandwidth [S1].
*   **Slice Buffer ($B_{zs}$):** A 2D buffer holding z-interpolated sample values and gradients for a single slice in permuted voxel space, passed from `voxelStepper` to `sampleStepper` [S1].
*   **Coordinate Systems:**
    *   **Permuted Voxel Space ($x_v, y_v, z_v$):** Axes rearranged so $z_v$ is most nearly parallel to rays [S1].
    *   **Sample Space ($x_s, y_s, z_s$):** Aligned with image plane pixels ($x_s = x_i, y_s = y_i$) [S1].
    *   **Image Space ($x_i, y_i, D$):** Standard screen coordinates with depth $D$ [S1].

**Transformation Factorization:**
The method explicitly decomposes the 3D viewing transformation into a transformation from voxel coordinates to an intermediate coordinate system called sample space, and a transformation to adjust depth values [S1]. The relationship is defined by:
$$ VP \times P \times V \times M \times C \times (PM)^T = DW \times R $$
Let $M_p = VP \times P \times V \times M \times C \times (PM)^T$. $M_p$ maps permuted voxel space to image space:
$$ M_p = \begin{bmatrix} dx_i x_v & dx_i y_v & dx_i z_v & X^0_{i,v} \\ dy_i x_v & dy_i y_v & dy_i z_v & Y^0_{i,v} \\ dDx_v & dDy_v & dDz_v & D^0_{i,v} \\ 0 & 0 & 0 & 1 \end{bmatrix} $$
The Depth transformation $DW$ leaves $x_s, y_s$ unchanged:
$$ DW = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ dDx_s & dDy_s & dDz_s & \text{depth}0 \\ 0 & 0 & 0 & 1 \end{bmatrix} $$
The Resampling transformation $R$ maps permuted voxel space to sample space:
$$ R = \begin{bmatrix} dx_s x_v & dx_s y_v & dx_s z_v & X^0_{s,v} \\ dy_s x_v & dy_s y_v & dy_s z_v & Y^0_{s,v} \\ 0 & 0 & dz_s z_v & Z^0_{s,v} \\ 0 & 0 & 0 & 1 \end{bmatrix} $$
Unknowns in $DW$ and $R$ are solved as follows [S1]:
$$ \begin{bmatrix} dDx_s \\ dDy_s \end{bmatrix} = \begin{bmatrix} dx_s x_v & dy_s x_v \\ dx_s y_v & dy_s y_v \end{bmatrix}^{-1} \begin{bmatrix} dDx_v \\ dDy_v \end{bmatrix} $$
$$ dz_s z_v = \frac{dDz_v - (dDx_s \cdot dx_s z_v) - (dDy_s \cdot dy_s z_v)}{dDz_s} $$
$$ Z^0_{s,v} = \frac{Z^0_{i,v} - (dDx_s \cdot X^0_{s,v}) - (dDy_s \cdot Y^0_{s,v}) - \text{depth}0}{dDz_s} $$
The stepping increments for the algorithm are the entries of $R^{-1}$:
$$ R^{-1} = \begin{bmatrix} dx_v x_s & dx_v y_s & dx_v z_s & \text{origin} X_v \\ dy_v x_s & dy_v y_s & dy_v z_s & \text{origin} Y_v \\ 0 & 0 & dz_v z_s & \text{origin} Z_v \\ 0 & 0 & 0 & 1 \end{bmatrix} $$

**Algorithm Steps:**
The algorithm operates using two co-routines: `voxelStepper` and `sampleStepper` [S1].
1.  **Permutation:** Rearrange volume axes so $z_v$ is parallel to rays to avoid singularities [S1].
2.  **Gradient Estimation:** Estimate gradients at voxel points using central difference or convolution [S1].
3.  **Voxel Stepping (`voxelStepper`):**
    *   Pre-load cache with $k$ voxel slices ahead of the current position [S1].
    *   Iterate through permuted voxel space in slice-major order ($z_v$) [S1].
    *   For each slice, perform z-interpolation of voxel values and gradients to create $B_{zs}$ [S1].
    *   Send $B_{zs}$ to `sampleStepper` [S1].
4.  **Sample Stepping (`sampleStepper`):**
    *   Iterate through sample space in order: $z_s$ (slowest), $y_s$, $x_s$ (fastest) [S1].
    *   For each sample point $(x_s, y_s, z_s)$, calculate depth $D(x_s, y_s, z_s) = dDx_s \cdot x_s + dDy_s \cdot y_s + dDz_s \cdot z_s + \text{depth}0$ [S1].
    *   Performs visibility tests on the sample point [S1].
    *   Derive sample value and gradient from $B_{zs}$ using 2D interpolation (bi-linear in $x_v, y_v$) of the z-interpolated data [S1].
    *   Apply illumination using a reflectance map implementation of Phong lighting (emissive, diffuse, specular) and gradient magnitude modulation [S1].
    *   Composite the sample into the pixel buffer using front-to-back compositing [S1].
    *   **Early Ray Termination (ERT):** If all rays in a group reach an opacity threshold, stop processing that group and notify `voxelStepper` to skip remaining voxels [S1].
5.  **Polygon Embedding (Optional):**
    *   Polygons are rendered in the graphics environment using the same Model, View, Projection, and Viewport transformations, and depth and color buffers are captured [S1].
    *   **Pass 1:** Rays are initialized to the foreground color and cast through the volume starting at the foreground and ending at the captured depth buffer [S1].
    *   **Blend:** The previously captured color buffer is blended behind the image plane resulting from the first pass [S1].
    *   **Pass 2:** Rays are initialized with the result of the blend operation, then cast starting at the depth buffer and terminating at the background [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shear_image_order_ray_cast(volume, last_slice, last_row, last_column,
                               origin_xv, origin_yv, origin_zv,
                               dxv_xs, dyv_xs, dxv_ys, dyv_ys, dxv_zs, dyv_zs, dzv_zs,
                               dDx_s, dDy_s, dDz_s, depth0,
                               k, min_xv, max_xv, min_yv, max_yv,
                               opacity_threshold):
    # Initialize image buffers
    img_color = [[(0.0, 0.0, 0.0) for _ in range(last_column)] for _ in range(last_row)]
    img_alpha = [[0.0 for _ in range(last_column)] for _ in range(last_row)]
    depth_buf = [[float('inf') for _ in range(last_column)] for _ in range(last_row)]

    # voxelStepper: cache and z-interpolation
    cache = []
    for i in range(2 * k):
        z_idx = origin_zv - k + i
        slice_data = read_slice(volume, z_idx)
        slice_data['grad'] = central_difference(slice_data['values'])
        cache.append(slice_data)
    zv = origin_zv

    for zs in range(last_slice):
        target_z = zv + k
        if target_z < len(volume):
            new_slice = read_slice(volume, target_z)
            new_slice['grad'] = central_difference(new_slice['values'])
            cache.append(new_slice)
        if len(cache) > 2 * k:
            cache.pop(0)

        # Build z-interpolated slice buffer Bzs
        Bzs = [[None for _ in range(max_xv - min_xv)] for _ in range(max_yv - min_yv)]
        for yv in range(min_yv, max_yv):
            for xv in range(min_xv, max_xv):
                vals = [s['values'][yv][xv] for s in cache]
                grads = [s['grad'][yv][xv] for s in cache]
                Bzs[yv - min_yv][xv - min_xv] = (linear_interp_z(vals, zv), linear_interp_z(grads, zv))

        # sampleStepper: iterate sample space
        xv, yv = origin_xv, origin_yv
        for ys in range(last_row):
            xvv, yvv = xv, yv
            for xs in range(last_column):
                # Compute depth for current sample
                D = dDx_s * xs + dDy_s * ys + dDz_s * zs + depth0

                # Visibility test
                if D < depth_buf[ys][xs]:
                    # 2D interpolation in Bzs using fractional parts of xvv, yvv
                    val, grad = bilinear_interpolate_2d(Bzs, xvv, yvv, min_xv, min_yv)
                    color, alpha = classify_and_shade(val, grad)
                    composite_front_to_back(img_color, img_alpha, xs, ys, color, alpha)
                    depth_buf[ys][xs] = D

                xvv += dxv_xs
                yvv += dyv_xs

            xv += dxv_ys
            yv += dyv_ys

        zv += dzv_zs

    return img_color, img_alpha

# Helper definitions
def read_slice(volume, z):
    return {'values': volume[z], 'grad': None}

def central_difference(values):
    grad = [0.0] * len(values)
    for i in range(1, len(values) - 1):
        grad[i] = (values[i+1] - values[i-1]) / 2.0
    grad[0] = values[1] - values[0]
    grad[-1] = values[-1] - values[-2]
    return grad

def linear_interp_z(values, z):
    if len(values) < 2: return values[0]
    return lerp(values[0], values[-1], 0.5)

def lerp(a, b, t):
    return a + (b - a) * t

def classify_and_shade(val, grad):
    alpha = transfer_function(val)
    color = phong_lighting(val, grad)
    return color, alpha

def transfer_function(val):
    return min(1.0, val / 255.0)

def phong_lighting(val, grad):
    return (val / 255.0, val / 255.0, val / 255.0)

def bilinear_interpolate_2d(buf, x, y, min_x, min_y):
    ix, iy = int(x - min_x), int(y - min_y)
    fx, fy = x - min_x - ix, y - min_y - iy
    ix = max(0, min(ix, len(buf[0]) - 2))
    iy = max(0, min(iy, len(buf) - 2))
    v00 = buf[iy][ix][0]; v01 = buf[iy][ix+1][0]; v10 = buf[iy+1][ix][0]; v11 = buf[iy+1][ix+1][0]
    g00 = buf[iy][ix][1]; g01 = buf[iy][ix+1][1]; g10 = buf[iy+1][ix][1]; g11 = buf[iy+1][ix+1][1]
    val = v00*(1-fx)*(1-fy) + v01*fx*(1-fy) + v10*(1-fx)*fy + v11*fx*fy
    grad = g00*(1-fx)*(1-fy) + g01*fx*(1-fy) + g10*(1-fx)*fy + g11*fx*fy
    return val, grad

def composite_front_to_back(img_c, img_a, xs, ys, col, alp):
    a_new = alp + img_a[ys][xs] * (1 - alp)
    c_new = col * alp + img_c[ys][xs] * (1 - alp)
    img_c[ys][xs] = c_new
    img_a[ys][xs] = a_new
```

**Parameters:**
*   $k$: Number of slices buffered ahead for gradient estimation and z-interpolation [S1].
*   Sample spacing: Distance between adjacent samples on a ray. A reasonable default is approximately equal to the distance between adjacent rays [S1].
*   Interpolation cost: 4 multiplications per component per sample [S1].

**Edge Cases and Pitfalls:**
*   **Singularities:** Avoided by permuting axes so $z_v$ is parallel to rays [S1].
*   **MPR Accuracy:** Creating accurate Multi-Planar Reconstructions at arbitrary angles is difficult because sample slices are not parallel to the MPR angle; a cut plane with a falloff filter is required [S1].
*   **Alpha Correction:** Requires view-dependent alpha correction if constant sampling distance is used in permuted $z$ direction [S1].

## Operating characteristics
*   **Time Complexity:** Comparable to shear-warp, significantly faster than full image-order for large volumes due to memory coherence. Interpolation cost is 4 multiplications per sample, vs. 3 for shear-warp and 7 for full image-order [S1].
*   **Memory Complexity:** Requires storage for volume data and a small slice buffer [S1].
*   **Performance:** VolumePro 1000 ASIC processes $10^9$ samples/sec at 250 MHz [S1]. Memory bandwidth was 4.2-5.3 GB/s [S1].
*   **Strengths:** High image quality (ray-per-pixel), no post-warp distortion, efficient memory access, supports embedded polygons, true tri-linear interpolation [S1].
*   **Limitations:** Difficult to create accurate Multi-Planar Reconstructions (MPRs) at arbitrary angles, requires view-dependent alpha correction for constant sampling distance [S1].
*   **When to use:** Real-time volume rendering requiring high image quality and polygon embedding, especially on hardware optimized for shear-warp-like coherence [S1].

## Background
Shear-Image Order Ray Casting was introduced by Yin Wu, Vishal Bhatia, Hugh Lauer, Larry Seiler, and others from TeraRecon, Inc. and Mitsubishi Electric Research Laboratories [S1]. It was implemented in the VolumePro™ 1000, a single-chip real-time volume rendering engine [S1]. The method addresses limitations of shear-warp (post-warp distortion, polygon embedding issues) and full image-order (memory incoherence, high interpolation cost) [S1].

## Sources
[S1] Shear-image order ray casting volume rendering, https://doi.org/10.1145/641480.641510, fetched 2026-10-31
