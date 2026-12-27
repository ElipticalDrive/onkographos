# Volume Resampling

Also called: Data Representation and Processing, Data Resampling, Isotropic Volume Resampling, Volume Resampling Comparison, Volumetric Data Resampling, data resampling tool, volume resample

## Overview
Volume resampling maps volumetric data from an input grid to a target grid, typically to enforce a maximum voxel count, achieve isotropic spacing, or pad boundaries, thereby preventing downstream memory overflow and standardizing geometry for rendering [S2, unofficial][S3]. It differs from direct particle rendering by converting sparse or irregular data into a dense, uniform grid representation, which enables fast hardware-accelerated ray casting at the cost of significant preprocessing time and potential loss of high-frequency detail [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Source volumetric data defined by a grid size ($N_x, N_y, N_z$), spacing ($S_x, S_y, S_z$), origin, and direction matrix.
*   **Output:** A new volumetric dataset with target dimensions, target spacing, and preserved geometry (origin/direction) or expanded bounds [S2, unofficial][S3][S4].

**Data Structures:**
The implementation typically utilizes an intermediate image representation (e.g., ITK Image) or a 3D texture array [S2, unofficial][S4].
*   **ITK Resample Filter Configuration:**
    *   `Input`: Source image.
    *   `Transform`: Identity transform.
    *   `Interpolator`: Linear (trilinear) or higher-order [S2, unofficial][S4].
    *   `Size`: Output dimensions $(O_x, O_y, O_z)$.
    *   `OutputSpacing`: Target spacing $(T_x, T_y, T_z)$.
    *   `OutputOrigin`: Target origin.
    *   `OutputDirection`: Target direction matrix.
    *   `DefaultPixelValue`: Fill value for out-of-bounds regions (typically 0.0) [S2, unofficial].

**Steps:**
1.  **Load Source Data:** Read the input volume and extract spatial geometry (origin, direction, spacing) and voxel data [S2, unofficial].
2.  **Calculate Target Dimensions:** Compute the output size for each axis based on the physical extent of the input and the target spacing, casting results to `std::size_t` [S2, unofficial].
    $$ O_i = \left\lceil \frac{L_i}{T_i} \right\rceil $$
    Where $L_i$ is the physical length of the input along axis $i$, and $T_i$ is the target spacing along axis $i$ [S2, unofficial].
3.  **Configure Resampling Filter:**
    *   Set the input image.
    *   Set the interpolator (e.g., `LinearInterpolateImageFunction`) [S2, unofficial].
    *   Set the output spacing to the target value (e.g., $1.0$) for all axes [S2, unofficial].
    *   Set the output origin and direction to match the input or a specified reference [S2, unofficial].
    *   Set the default pixel value for padding [S2, unofficial].
4.  **Execute Resampling:** Run the filter (e.g., `UpdateLargestPossibleRegion`) to probe the input volume at the coordinates of the output grid points [S2, unofficial].
5.  **Interpolation:**
    *   **Standard:** Use trilinear interpolation to compute values from the 8 nearest neighbors [S3][S4].
    *   **SPH Specific:** For SPH phase data, use a custom interpolation involving a maximum operator, as standard linear interpolation fails to preserve phase boundaries [S1].
    *   **Quality:** If visual artifacts from trilinear interpolation are unacceptable, use piecewise cubic polynomials [S4].
6.  **Post-Processing (Optional):** Apply Gaussian smoothing, median filtering, or compute derived fields like gradient magnitude for surface normals [S5, unofficial].
7.  **Convert Output:** Transform the resulting image back into the application's volume data structure, preserving the original spatial geometry context [S2, unofficial].

**Parameters:**
*   **Target Spacing ($S$):** A single value applied to all axes, or three comma-separated values $(S_x, S_y, S_z)$ for anisotropic targets. A finer grid reduces resolution loss [S3].
*   **On Grid:** Resample to the exact grid of an existing map (specified by model number) [S3].
*   **Bounding Grid:** Boolean to control output grid bounds expansion [S3].
*   **Grid Step:** Subsampling step $(N_x, N_y, N_z)$ [S3].
*   **Grid Subregion:** Define output subregion $(i_1, j_1, k_1, i_2, j_2, k_2)$ [S3].
*   **Value Type:** Output data type [S3].
*   **Texture Format:** Power-of-two sizes are preferred for GPU performance [S4].

**Pitfalls:**
*   **Resolution Loss:** Resampling inherently causes some loss in resolution, especially when downsampling [S3].
*   **Phase Interface Reconstruction:** Discretization makes precise reconstruction of phase interfaces difficult; surface normals computed from density gradients may be inaccurate [S1].
*   **Visual Artifacts:** Trilinear interpolation can introduce "wood-like" artifacts or blurring; higher-order interpolation is required for critical quality [S4][S5, unofficial].
*   **Preprocessing Time:** The method requires evaluating data at every grid point, leading to long preprocessing times (minutes) compared to direct rendering methods [S1].

## Subtopics

### [Area-Averaged Resampling](3142-area-averaged-resampling.md)
Computes the average value of input pixels overlapping with the output pixel region, weighted by intersection area. Chosen when arbitrary scaling ratios must be handled without aliasing, serving as a foundation for multiresolution pyramids.

### [Volume Resampling to Isotropic Spacing](7482-volume-resampling-to-isotropic-spacing.md)
Corrects anisotropic grid spacing by interpolating coarsest dimensions to match the finest, converting rectangular prisms to cubes. Chosen for modalities like DBT where slice spacing differs significantly from in-plane resolution, avoiding artifacts from anisotropic voxels.

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N_{input})$ to evaluate all source points, but the resampling step itself is $O(N_{output})$ where each output voxel probes 8 neighbors. Total preprocessing time is significant (minutes for large datasets) [S1]. Rendering time is fast (ms) due to hardware acceleration [S1].
*   **Memory Complexity:** $O(N_{output})$ for the new grid. Padding or expansion increases memory usage [S4].
*   **Performance:** Rendering times range from 82 ms (Spray Nozzle) to 293 ms (Turbine) with identical render parameters, while preprocessing takes several minutes per dataset [S1]. On a 512x512x512 dataset, interactive frame rates over 20-30 fps are achievable with on-the-fly GLSL resampling [S5, unofficial].
*   **Strengths:** Enables fast, hardware-accelerated direct volume rendering; standardizes data for uniform processing; allows for on-the-fly processing via GLSL shaders [S1][S5, unofficial].
*   **Limitations:** High preprocessing latency; loss of high-frequency detail and phase interface precision; trilinear interpolation artifacts [S1][S4].
*   **When to Use:** When rendering speed is critical and preprocessing time is acceptable; when data must be converted to a uniform grid for downstream algorithms; when isotropic spacing is required for visualization [S1][S2, unofficial].
*   **When Not to Use:** When real-time preprocessing is required; when precise reconstruction of phase boundaries is critical without post-processing; when memory is severely constrained and the output grid is much larger than the input [S1][S4].

## Background
Volume resampling is implemented in various visualization toolkits and pipelines, including ITK-based medical imaging workflows [S2, unofficial], ChimeraX for structural biology [S3], and custom GLSL-based renderers for real-time visualization [S5, unofficial]. It is applied in particle-based fluid simulation rendering (SPH) to bridge the gap between discrete particle data and continuous volume rendering techniques [S1].

## Sources
[S1] Stochastic Volume Rendering of Multi‐Phase SPH Data, https://doi.org/10.1111/cgf.14121, fetched 2026-10-27
[S2] wpop/qt-viewer-pro, https://github.com/wpop/qt-viewer-pro, fetched 2026-10-27 (unofficial)
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S4] GPU Gems ch39, Volume rendering techniques, https://developer.nvidia.com/sites/all/modules/custom/gpugems/books/GPUGems/gpugems_ch39.html, fetched 2026-10-29
[S5] GENERAL IMPLEMENTATION ASPECTS OF THE GPU- ..., http://sv-journal.org/2011-1/02/, fetched 2026-10-30 (unofficial)
