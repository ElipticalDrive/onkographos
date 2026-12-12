# Size-Based Transfer Functions

Also called: Scale-Based Transfer Function, Size-adapted visualization, Size-based TF, Size-based classification, sbTF

## Overview
Size-Based Transfer Functions (SBTF) classify volumetric features based on their local spatial scale (size) rather than solely on scalar intensity or gradient magnitude [S1, S4, S5]. This method solves the problem of distinguishing structures with similar intensity values but different physical extents, such as separating thin vessels from thick bone tissue or skin from brain matter in medical imaging [S2, unofficial][S4, S5]. Unlike pyramid-based multi-scale approaches that yield discrete and dispersed scale representations, SBTF uses continuous scale-space theory to derive high-quality, continuous scale fields, allowing for intuitive classification and segmentation comparable to time-consuming segmentation methods but at interactive rates [S4, S5].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume $V$ with dimensions $D_x \times D_y \times D_z$ [S4].
*   **Output:** A scale field $S$ (3D scalar field) and optical properties $O$ (color and opacity) mapped from $S$ and $V$ [S4, S5].

**Data Structures:**
1.  **Input Volume $V$:** 3D array of scalar values [S4].
2.  **Scale Field $S$:** 3D array of the same dimensions as $V$ (or subsampled), where each voxel stores the representative local scale [S4, S5].
3.  **Transfer Function (TF):** A 2D look-up table (LUT) mapping the pair $(S, V)$ to a 4D tuple $(R, G, B, \alpha)$ [S1, S4, S5].

**Algorithm Steps:**

1.  **Compute Scale Field $S$:** The scale field is computed using continuous scale-space analysis and detection filters [S4, S5]. The core mechanism involves anisotropic diffusion to detect "blobs" or local structures [S3, unofficial][S4]. Initialize the scale field $S$ with the input volume $V$ [G]. Apply a diffusion process where the diffusion coefficient depends on the local scale [S4]. This process smooths the volume while preserving edges, effectively tagging features according to their local size [S4]. Note: The diffusion is isotropic, meaning features are tagged by their smallest local dimension (e.g., width for narrow structures) [S4][S6, unofficial]. GPU Implementation: To achieve interactive rates, this step is performed on the GPU [S1, S4]. The computation is significantly faster than CPU-based methods (two orders of magnitude) [S4].

2.  **Handle Memory Constraints (Subsampling):** For large datasets (e.g., $512^3$), a full-precision scale field may exceed GPU texture memory (e.g., 768 MB on older hardware) [S4][S6, unofficial]. If memory is insufficient, subsample the scale field by a factor (e.g., 4) [S4]. This restricts detectable sizes to the resolution of the subsampled field [S4]. Features 1–4 voxels wide are collectively detected as the smallest size [S4]. For sub-voxel size detection in large datasets, analyze sub-regions at a time so each fits in texture memory [S4].

3.  **Apply Visibility Test (Optional):** A threshold parameter $\tau$ can be applied to filter features by size or intensity along the ray [S4, S5]. $\tau = 0$: No visibility test is performed [S4][S6, unofficial]. $\tau > 0$ (e.g., 0.3): Removes small features or those with low intensity along the ray connecting the voxel to the LoG extrema [S4, S5].

4.  **Map to Optical Properties:** Define the transfer function mapping $S \times F_1 \times \dots \times F_n \mapsto O$, where $F_i$ are scalar fields (typically just $V$) and $O$ is the output optical properties [S4, S5]. Color: Mapped primarily from the scale field $S$ to distinguish features by size [S4, S5]. Opacity: Often defined as the product of the scale $S$ and the original scalar value $V$ (or a function of $V$) [S4, S5].
    $$ \alpha = S \cdot V $$
    This de-emphasizes small features (e.g., skin) and emphasizes larger ones (e.g., vessels, bone) [S4].

5.  **Rendering:** Perform volume rendering (e.g., ray casting or MIP) using the computed scale field and the defined transfer function [S4, S5]. For Maximum Intensity Projection (MIP), map opacity directly to rendered samples to obtain size-adapted MIP [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_scale_field(volume, target_shape=None):
    """
    Computes the scale field S using GPU-accelerated diffusion.
    volume: 3D list of lists of lists of floats.
    target_shape: Optional tuple (x, y, z) for subsampling.
    Returns: 3D list of lists of lists of floats representing local scale.
    """
    dx, dy, dz = len(volume), len(volume[0]), len(volume[0][0])
    if target_shape is None:
        target_shape = (dx, dy, dz)
    tx, ty, tz = target_shape

    # Subsample if necessary to fit in texture memory
    if (tx, ty, tz) != (dx, dy, dz):
        volume = resample_volume(volume, tx, ty, tz)
    
    # Initialize scale field with resampled volume
    scale_field = [[[volume[i][j][k] for k in range(tz)] for j in range(ty)] for i in range(tx)]

    # Perform isotropic diffusion for scale detection [G]
    for _ in range(10):
        new_scale = [[[0.0]*tz for _ in range(ty)] for _ in range(tx)]
        for i in range(tx):
            for j in range(ty):
                for k in range(tz):
                    neighbors = []
                    for di, dj, dk in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        ni, nj, nk = i+di, j+dj, k+dk
                        if 0 <= ni < tx and 0 <= nj < ty and 0 <= nk < tz:
                            neighbors.append(scale_field[ni][nj][nk])
                    if neighbors:
                        new_scale[i][j][k] = sum(neighbors) / len(neighbors)
        scale_field = new_scale
    return scale_field

def resample_volume(vol, tx, ty, tz):
    dx, dy, dz = len(vol), len(vol[0]), len(vol[0][0])
    new_vol = [[[0.0]*tz for _ in range(ty)] for _ in range(tx)]
    for i in range(tx):
        for j in range(ty):
            for k in range(tz):
                si, sj, sk = int(i * dx / tx), int(j * dy / ty), int(k * dz / tz)
                new_vol[i][j][k] = vol[si][sj][sk]
    return new_vol

def apply_sbtf(volume, scale_field, tau=0.0, max_scale=1.0, max_v=1.0):
    """
    Applies the Size-Based Transfer Function to generate optical properties.
    volume: 3D list of lists of lists of floats.
    scale_field: 3D list of lists of lists of floats.
    tau: Visibility threshold. 0 means no test [S4, S5].
    max_scale: Normalization constant for scale values.
    max_v: Normalization constant for volume values.
    Returns: 3D list of lists of lists of (R, G, B, Alpha) tuples.
    """
    dx, dy, dz = len(volume), len(volume[0]), len(volume[0][0])
    
    # Interpolate scale_field to match volume resolution if subsampled
    if len(scale_field) != dx or len(scale_field[0]) != dy or len(scale_field[0][0]) != dz:
        scale_field = resample_volume(scale_field, dx, dy, dz)

    output = [[[None]*dz for _ in range(dy)] for _ in range(dx)]

    for i in range(dx):
        for j in range(dy):
            for k in range(dz):
                s = scale_field[i][j][k]
                v = volume[i][j][k]

                # Visibility test [S4, S5]
                if tau > 0 and v < tau:
                    output[i][j][k] = (0.0, 0.0, 0.0, 0.0)
                    continue

                # Map Scale to Color [S4, S5]
                norm_s = s / max_scale if max_scale > 0 else 0.0
                r, g, b = norm_s, 0.0, 1.0 - norm_s

                # Map Scale and Volume to Opacity: alpha = S * V [S4, S5]
                norm_v = v / max_v if max_v > 0 else 0.0
                alpha = norm_s * norm_v

                output[i][j][k] = (r, g, b, alpha)
    return output
```

**Edge Cases and Pitfalls:**
*   **Isotropic Diffusion:** The filter tags features by the smallest size of their local structure (width, not length for narrow structures) [S4][S6, unofficial]. It does not detect holes or cracks because diffusion moves from high to low intensity [S4][S6, unofficial]. Solution: Perform figure/ground reversal to classify background as opposed to figure voxels [S4][S6, unofficial].
*   **Memory Limits:** Full-precision scale fields for large datasets ($512^3$) may not fit in GPU texture memory [S4][S6, unofficial]. Solution: Subsample the scale field or analyze sub-regions [S4].
*   **Smooth Density Variations:** Works best with figure/ground separation [S4]. Smooth density variations require thresholding to define features of interest [S4][S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Computation of the scale field is expensive [S2, unofficial]. For a $512^3$ dataset, computation time can exceed 10 seconds on a powerful GPU (e.g., Nvidia GeForce 8800 GTX) [S2, S6, unofficial]. However, GPU implementation is two orders of magnitude faster than CPU [S4][S6, unofficial]. Backprojection is considerably faster than scale-space computation [S4].
*   **Memory Complexity:** Requires 1 additional volume during rendering (the scale volume) [S1]. Memory consumption is limited by GPU texture memory; full-precision fields for large datasets may require subsampling [S4].
*   **Performance:** On an Intel Core 2 Duo 2.4 GHz with 2GB RAM and nVidia GeForce 8800 GTX, the GPU implementation approaches real-time for small datasets ($64^3$) [S4][S6, unofficial]. Real-time capability is achieved with 2 3D texture lookups per sample (data + scale) [S1].
*   **Strengths:** Intuitive classification based on size; improves occlusion handling; provides an abstraction usable as a seed for segmentation; comparable results to time-consuming segmentation methods [S4, S5].
*   **Limitations:** High computation cost for large datasets; isotropic filter limits shape discrimination (width vs. length); holes/cracks not detected without figure/ground reversal [S4][S6, unofficial].
*   **When to Use:** When features have similar scalar values but different sizes (e.g., vessels vs. bone, skin vs. brain) [S4, S5].
*   **When Not to Use:** When shape anisotropy (e.g., distinguishing length from width in narrow structures) is the primary classification goal, as the isotropic filter tags features by their smallest local dimension [S4][S6, unofficial].

## Background
Size-Based Transfer Functions were introduced by Carlos Correa and Kwan-Liu Ma in 2008 [S4, S5]. The method is based on the theory of scale-space, originally developed in computer vision for 2D image analysis [S4, S5]. It builds on previous work by Lum et al. [63] who combined linear Gaussian scale-space with image pyramids, and Correa and Ma's own prior work on continuous scale-space and anisotropic diffusion [S3, unofficial][S4]. The technique has been applied to MRI brain data, MRI knee data, angiograms, and industrial CT data [S4].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S3] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S5] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S6] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
