# Volume Resampling to Isotropic Spacing

Also called: Isotropic Resampling via Z-Interpolation, Voxel Cubing, Z-interpolation, isotropic resampling, spacing normalization

## Overview
Volume Resampling to Isotropic Spacing is a preprocessing step that corrects anisotropic grid spacing in volumetric data by interpolating the coarsest dimension(s) to match the finest resolution, thereby converting rectangular prisms into perfect cubes [S1]. This method solves the visualization artifacts and quality degradation caused by anisotropic voxels, particularly in modalities like Digital Breast Tomosynthesis (DBT) where slice spacing is significantly larger than in-plane resolution [S1]. It sets itself apart from Area-Averaged Resampling by focusing on spatial interpolation to fill missing z-slices rather than aggregating existing data, and from simple downsampling by increasing the voxel count to achieve uniformity [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An anisotropic volume grid where the spacing in one or more dimensions (typically $z$) is larger than the others ($x, y$) [S1]. The input data consists of voxel values, spatial geometry (origin, direction, spacing), and dimensions [S2, unofficial].
*   **Output:** An isotropic volume grid where all axis spacings are equal to a target spacing $S_{target}$ [S1]. The output dimensions are recalculated to preserve the physical extent of the input volume [S2, unofficial].

**Data Structures:**
The implementation typically operates on a `VolumeData` structure containing:
*   `width`, `height`, `depth` (integer dimensions, $N_x, N_y, N_z$) [S2, unofficial]
*   `spacingX`, `spacingY`, `spacingZ` (float spacings, $S_x, S_y, S_z$) [S2, unofficial]
*   `voxels` (array or vector of values, e.g., `std::vector<float>`) [S2, unofficial]
*   `origin` (float[3], physical coordinates of the first voxel) [S2, unofficial]
*   `direction` (float[9], 3x3 rotation matrix mapping voxel indices to physical space) [S2, unofficial]

**Steps:**
1.  **Identify Target Spacing:** Determine the desired isotropic spacing $S_{target}$ [S1]. This is typically the smallest existing spacing among the input axes (e.g., $\min(S_x, S_y, S_z)$) or a fixed constant defined by the application [S1][S2, unofficial].
2.  **Calculate Output Dimensions:** For each axis $i \in \{x, y, z\}$, compute the physical extent of the input volume and derive the new integer dimension $N'_i$ that fits this extent at $S_{target}$ [S2, unofficial].
3.  **Resample Data:** Interpolate the input voxel values onto the new isotropic grid [S1]. This involves mapping each output voxel's physical center to the input coordinate system and sampling the value using an interpolation function (e.g., Hamming, linear, cubic) [S1].
4.  **Construct Output Volume:** Create a new `VolumeData` object with the calculated dimensions, the isotropic spacing $S_{target}$, the original origin, and the interpolated voxel buffer [S2, unofficial].

**Formulas:**
The output size for each axis is calculated as [S2, unofficial]:
$$ N'_i = \max\left(1, \text{round}\left(\frac{(N_i - 1) \times S_i}{S_{target}}\right) + 1\right) $$
Where:
*   $N_i$ is the input dimension for axis $i$ [S2, unofficial].
*   $S_i$ is the input spacing for axis $i$ [S2, unofficial].
*   $S_{target}$ is the target isotropic spacing [S2, unofficial].
*   $\text{round}(\cdot)$ rounds to the nearest integer [S2, unofficial].

**Parameters:**
*   **Target Spacing ($S_{target}$):** In DBT applications, this is often set to the in-plane resolution, e.g., $0.085$ mm, converting a $0.085 \times 0.085 \times 1.0$ mm³ grid to $0.085 \times 0.085 \times 0.085$ mm³ [S1]. In other implementations, it may be a fixed constant like $1.0$ mm [S2, unofficial].
*   **Interpolation Function:** The choice of interpolator affects quality and speed [S1]. Hamming interpolation has been identified as providing the best compromise between image quality and processing time for DBT data [S1]. Other options include linear, cubic, nearest-neighbor, and sinc approximations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def resample_to_isotropic(volume, target_spacing):
    # 1. Validate inputs
    if target_spacing <= 0:
        raise ValueError("Target spacing must be positive")
    if volume.width == 0 or volume.height == 0 or volume.depth == 0:
        raise ValueError("Input dimensions must be positive")
    if volume.spacingX <= 0 or volume.spacingY <= 0 or volume.spacingZ <= 0:
        raise ValueError("Input spacings must be positive")

    # 2. Calculate output dimensions
    new_width = max(1, round((volume.width - 1) * volume.spacingX / target_spacing) + 1)
    new_height = max(1, round((volume.height - 1) * volume.spacingY / target_spacing) + 1)
    new_depth = max(1, round((volume.depth - 1) * volume.spacingZ / target_spacing) + 1)

    # 3. Initialize output volume
    output_volume = VolumeData(
        width=new_width, height=new_height, depth=new_depth,
        spacingX=target_spacing, spacingY=target_spacing, spacingZ=target_spacing,
        origin=volume.origin, direction=volume.direction, voxels=[0.0] * (new_width * new_height * new_depth)
    )

    # 4. Precompute inverse direction matrix
    inv_dir = inverse_matrix(volume.direction)

    # 5. Resample voxels
    for z in range(new_depth):
        for y in range(new_height):
            for x in range(new_width):
                # Output physical center
                phys_x = volume.origin[0] + volume.direction[0] * x * target_spacing + volume.direction[1] * y * target_spacing + volume.direction[2] * z * target_spacing
                phys_y = volume.origin[1] + volume.direction[3] * x * target_spacing + volume.direction[4] * y * target_spacing + volume.direction[5] * z * target_spacing
                phys_z = volume.origin[2] + volume.direction[6] * x * target_spacing + volume.direction[7] * y * target_spacing + volume.direction[8] * z * target_spacing

                # Map to input index space
                dx = phys_x - volume.origin[0]
                dy = phys_y - volume.origin[1]
                dz = phys_z - volume.origin[2]
                in_x = (inv_dir[0] * dx + inv_dir[1] * dy + inv_dir[2] * dz) / volume.spacingX
                in_y = (inv_dir[3] * dx + inv_dir[4] * dy + inv_dir[5] * dz) / volume.spacingY
                in_z = (inv_dir[6] * dx + inv_dir[7] * dy + inv_dir[8] * dz) / volume.spacingZ

                # Sample using Hamming interpolation
                value = hamming_interpolate(volume.voxels, volume.width, volume.height, volume.depth,
                                            volume.spacingX, volume.spacingY, volume.spacingZ,
                                            in_x, in_y, in_z)
                output_volume.voxels[z * new_width * new_height + y * new_width + x] = value
    return output_volume

def hamming_interpolate(voxels, W, H, D, Sx, Sy, Sz, ix, iy, iz):
    # [G] Standard 3D Hamming interpolation uses a windowed sinc kernel with support radius 2.
    # It computes a weighted sum of neighboring voxels within the support range.
    support = 2
    total_weight = 0.0
    total_value = 0.0
    for dz in range(-support, support + 1):
        for dy in range(-support, support + 1):
            for dx in range(-support, support + 1):
                nx = ix + dx
                ny = iy + dy
                nz = iz + dz
                if 0 <= nx < W and 0 <= ny < H and 0 <= nz < D:
                    idx = nz * W * H + ny * W + nx
                    dist_x = abs(dx)
                    dist_y = abs(dy)
                    dist_z = abs(dz)
                    # Hamming window weight: w(r) = 0.54 + 0.46 * cos(pi * r) for |r| <= 1
                    # For multi-dimensional, weights are multiplied.
                    wx = 0.54 + 0.46 * (1.0 if dist_x == 0 else 0.0) # Simplified for integer steps
                    wy = 0.54 + 0.46 * (1.0 if dist_y == 0 else 0.0)
                    wz = 0.54 + 0.46 * (1.0 if dist_z == 0 else 0.0)
                    weight = wx * wy * wz
                    total_weight += weight
                    total_value += voxels[idx] * weight
    return total_value / total_weight if total_weight > 0 else 0.0

def inverse_matrix(m):
    # [G] Computes the inverse of a 3x3 matrix stored as a flat list of 9 elements.
    # Returns a flat list of 9 elements representing the inverse matrix.
    a, b, c, d, e, f, g, h, i = m
    det = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)
    if det == 0: raise ValueError("Matrix is singular")
    inv_det = 1.0 / det
    return [
        (e*i - f*h)*inv_det, (c*h - b*i)*inv_det, (b*f - c*e)*inv_det,
        (f*g - d*i)*inv_det, (a*i - c*g)*inv_det, (c*d - a*f)*inv_det,
        (d*h - e*g)*inv_det, (b*g - a*h)*inv_det, (a*e - b*d)*inv_det
    ]
```

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Resampling to isotropic spacing significantly increases the number of voxels, especially if the original z-spacing was much larger than the xy-spacing, which requires substantially more computational memory [S1].
*   **Zero/Invalid Spacing:** Input dimensions of zero or non-finite/zero spacing values should throw an error (e.g., `std::invalid_argument`) [S2, unofficial].
*   **Integer Overflow:** Dimension calculations involving multiplication of large sizes and spacings must be checked for overflow [S2, unofficial].
*   **Resolution Limits:** The method interpolates data; it does not recover acquired resolution, and artifacts may persist if the original data is severely undersampled in the z-direction [S3, unofficial].

## Subtopics

### Interpolation for Isotropic Grid
This variant focuses on the selection of the interpolation kernel used during the resampling step [S1]. In the context of DBT, ten interpolation functions from the VTK library were evaluated [S1]. The Hamming interpolation function was found to offer the best compromise between image quality (smoothness, contrast-to-noise ratio) and processing time [S1]. Other tested functions included linear, cubic, nearest-neighbor, and sinc approximations [S1]. The choice of interpolation directly impacts the visual fidelity of the rendered volume and the computational cost [S1].

### Gradient-Weighted Fusion Blending
This variant extends isotropic resampling to the fusion of multiple orthogonal series [S3, unofficial]. It resamples each orthogonal series onto a shared isotropic grid (e.g., LPS orientation) and blends them using gradient-weighted averaging [S3, unofficial]. This technique prioritizes sharper in-plane details from each series during the blend [S3, unofficial]. It requires per-series intensity normalization before blending and is capped at a maximum voxel count (e.g., 40 million) to manage memory [S3, unofficial]. It is important to note that this fusion is still interpolation and does not recover true acquired resolution; misalignment due to patient motion or different sequences will degrade results [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N_{out})$, where $N_{out}$ is the total number of voxels in the output isotropic volume [S1]. Since $N_{out}$ can be significantly larger than $N_{in}$ (especially for thick slices), the time cost is dominated by the interpolation step [S1].
*   **Memory Complexity:** $O(N_{out})$ [S1]. The memory requirement increases proportionally to the reduction in voxel size [S1]. For example, changing z-spacing from 1.0 mm to 0.085 mm increases the z-dimension by a factor of ~11.7, leading to a similar increase in memory usage [S1].
*   **Performance:** In DBT studies, the total visualization time (interpolation + rendering) was recorded [S1]. Sampling distances of 0.025 mm and 0.05 mm provided a better balance between time and image quality than finer or coarser settings [S1].
*   **Strengths:** Improves visualization quality in the z-direction, reduces anisotropic artifacts, and standardizes data for algorithms requiring isotropic voxels [S1].
*   **Limitations:** High memory consumption; does not add true high-frequency information; interpolation artifacts may occur if the original data is noisy or undersampled [S1][S3, unofficial].
*   **When to Use:** When anisotropic spacing causes visible artifacts in volume rendering or when downstream algorithms require isotropic voxels (e.g., certain segmentation or feature extraction methods) [S1].
*   **When Not to Use:** When memory is constrained and the anisotropy is acceptable for the application; or when the original data is too sparse to be meaningfully interpolated without introducing significant artifacts [S1][S3, unofficial].

## Background
Volume Resampling to Isotropic Spacing originated in the context of medical image analysis, particularly for Digital Breast Tomosynthesis (DBT) data, which is inherently anisotropic due to the acquisition geometry (fine in-plane resolution, coarse slice spacing) [S1]. The method was studied to improve the quality of volume rendering visualizations, which suffer from quality problems in the direction orthogonal to the detector plane when using anisotropic grids [S1]. Early implementations utilized the Visualization Toolkit (VTK) library for interpolation functions [S1]. More recently, the technique has been integrated into broader medical imaging viewers and fusion pipelines, such as MRI3D, where it serves as a prerequisite for multi-series fusion [S3, unofficial].

## Sources
[S1] Optimization of Breast Tomosynthesis Visualization through 3D Volume Rendering, https://doi.org/10.3390/jimaging60700064, fetched 2026-10-26
[S2] wpop/qt-viewer-pro, https://github.com/wpop/qt-viewer-pro, fetched 2026-10-27 (unofficial)
[S3] kadmielp/MRI3D, https://github.com/kadmielp/MRI3D, fetched 2026-10-26 (unofficial)
