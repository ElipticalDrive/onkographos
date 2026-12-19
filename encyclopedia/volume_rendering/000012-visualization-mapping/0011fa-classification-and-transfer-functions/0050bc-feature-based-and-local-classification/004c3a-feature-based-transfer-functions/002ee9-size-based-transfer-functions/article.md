# Size-Based Transfer Functions

Also called: Scale-Based Transfer Function, Size-adapted visualization, Size-based TF, Size-based classification, sbTF

## Overview
Size-Based Transfer Functions (SBTF) classify volumetric features based on their local spatial extent (scale) rather than solely on scalar intensity or gradient magnitude [S1, S4]. This method solves the problem of distinguishing structures with similar intensity values but different sizes, such as separating blood vessels from bone tissue in medical imaging [S2, unofficial][S4]. Unlike pyramid-based multi-scale approaches that yield discrete and dispersed scale representations, SBTF uses continuous scale-space theory to derive high-quality, continuous scale fields, allowing for intuitive classification and segmentation comparable to time-consuming methods but at interactive rates [S4, S5].

## How it works
**Inputs:** A 3D scalar volume $V$ with dimensions $D_x \times D_y \times D_z$ [S1].
**Outputs:** A scale field $S$ (3D scalar volume) and optical properties (color $C$ and opacity $\alpha$) for each sample point [S4, S5].

**Data Structures:**
1. **Input Volume $V$:** 3D array of scalar values [S1].
2. **Scale Field $S$:** 3D array of the same dimensions as $V$, where each voxel stores the representative local scale (size) of the feature containing that voxel [S4, S5].
3. **Transfer Function Lookup:** A 2D lookup table mapping $(S, V)$ to $(C, \alpha)$ [S1, S4].

**Algorithm Steps:**

1. **Scale-Space Construction:** Compute a continuous scale-space representation of the input volume by convolving the volume with differently sized Gaussian filters or applying anisotropic diffusion at multiple scales to detect local extrema ("blobs") [S3, unofficial][S4].
2. **Scale Field Generation:** For each voxel $\mathbf{x}$, determine the scale $S(\mathbf{x})$ corresponding to the most prominent local feature size, resulting in a 3D scalar field where every voxel represents the local scale [S4, S5].
3. **Visibility Test (Optional):** Apply a visibility test to filter out small features using a threshold parameter $\tau$ [S4, S5]. If $\tau = 0$, no visibility test is performed. If $\tau > 0$ (e.g., $\tau = 0.3$), features below a certain size threshold are suppressed [S4]. Alternatively, a voxel is not visible from the Laplacian of Gaussian (LoG) extrema if at some point in the ray connecting the two positions the intensity is below a threshold [S5].
4. **Transfer Function Mapping:** Map the scale field $S$ and original scalar values $F$ to optical properties $O$ (color and opacity) [S4, S5]. The mapping is defined as $S \times F_1 \times \dots \times F_n \mapsto O$, where $F_i$ are scalar fields (typically just the original volume $F$) [S4, S5]. Color is typically mapped directly from the scale $S$ to highlight size differences [S4, S5]. Opacity is often defined as the product of the scale $S$ and the original scalar value $F$ to de-emphasize small features and emphasize larger ones [S4, S5].
5. **Rendering:** Perform volume rendering (e.g., ray casting or MIP) using the computed optical properties [S4]. SBTF can be used for size-adapted Maximum Intensity Projection (MIP) by mapping opacity directly to rendered samples [S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_scale_field(volume, sigmas):
    dx, dy, dz = len(volume), len(volume[0]), len(volume[0][0])
    scale_field = [[[0.0 for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                max_response = -float('inf')
                best_sigma = sigmas[0]
                for sigma in sigmas:
                    response = 0.0
                    count = 0
                    radius = int(sigma * 2)
                    for i in range(max(0, x - radius), min(dx, x + radius + 1)):
                        for j in range(max(0, y - radius), min(dy, y + radius + 1)):
                            for k in range(max(0, z - radius), min(dz, z + radius + 1)):
                                dist_sq = (i - x)**2 + (j - y)**2 + (k - z)**2
                                weight = math.exp(-dist_sq / (2 * sigma**2))
                                response += volume[i][j][k] * weight
                                count += 1
                    response /= count if count > 0 else 1
                    if response > max_response:
                        max_response = response
                        best_sigma = sigma
                scale_field[x][y][z] = best_sigma
    return scale_field

def apply_sbtf(volume, scale_field, tau=0.0):
    dx, dy, dz = len(volume), len(volume[0]), len(volume[0][0])
    color = [[[0.0 for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]
    opacity = [[[0.0 for _ in range(dz)] for _ in range(dy)] for _ in range(dx)]
    for x in range(dx):
        for y in range(dy):
            for z in range(dz):
                s = scale_field[x][y][z]
                f = volume[x][y][z]
                if tau > 0 and s < tau:
                    opacity[x][y][z] = 0.0
                    color[x][y][z] = (0.0, 0.0, 0.0)
                else:
                    # Map scale to color; exact function not specified in sources [G]
                    color[x][y][z] = (s, s, s)
                    # Opacity is product of size S and scalar value F [S4, S5]
                    opacity[x][y][z] = s * f
    return color, opacity

def render_volume(volume, scale_field, tau=0.0):
    color, opacity = apply_sbtf(volume, scale_field, tau)
    # Perform standard volume rendering (ray casting) using color and opacity
    # The exact rendering loop is not specified in the sources [G]
    return color, opacity
```

**Parameters:**
*   $\tau$ (Visibility Threshold): Controls the removal of small features. $\tau=0$ performs no test; $\tau=0.3$ removes small veins/features [S4][S6, unofficial].
*   Scales: The set of Gaussian diffusion/filter sizes used in the scale-space analysis [S3, unofficial][S4].

**Edge Cases and Pitfalls:**
*   **Memory Limitations:** Full-precision scale fields for large datasets (e.g., $512^3$) may exceed GPU texture memory (e.g., 768 MB on GeForce 8800 GTX) [S4][S6, unofficial].
    *   *Solution:* Subsample the scale field by a factor of 4, restricting detectable sizes to the resolution of the scale field (features 1-4 voxels wide are detected as the smallest size) [S4]. Alternatively, analyze sub-regions at a time [S4].
*   **Isotropic Diffusion:** The filter tags features by the smallest size of their local structure (width, not length for narrow structures) [S4][S6, unofficial]. It works best with figure/ground separation, and smooth density variations require thresholding [S6, unofficial].
*   **Hole/Crack Detection:** Diffusion moves from high to low intensity, so holes and cracks are not detected [S4][S6, unofficial].
    *   *Solution:* Perform figure/ground reversal to classify background as opposed to figure voxels [S4][S6, unofficial].
*   **Shape Limitation:** The method is isotropic and does not distinguish between planar, tubular, or blob-like shapes without locally adapted filters [S4][S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Computation of the scale field is expensive. For a $512^3$ dataset, computation time can exceed 10 seconds on a powerful GPU (Nvidia GeForce 8800 GTX) [S2, unofficial][S6, unofficial].
*   **Performance:** GPU implementation is two orders of magnitude faster than CPU for scale-space computation and backprojection, approaching real-time for smaller datasets ($64^3$) [S4][S6, unofficial]. Backprojection is considerably faster than scale-space computation, allowing decoupling of the stages [S4][S6, unofficial].
*   **Memory Complexity:** Requires 1 additional volume during rendering (the scale volume), which may not need to be full size if subsampled [S1, S4].
*   **Real-time Capability:** Yes, with 2 3D texture lookups per sample (data + scale) [S1].
*   **Strengths:** Intuitive classification based on size; improves occlusion handling; provides an abstraction usable as a seed for segmentation; comparable results to time-consuming segmentation methods [S4, S5].
*   **Limitations:** High computation cost for large datasets requires a compromise between interactive frame-rates and dataset size/resolution [S2, unofficial][S4]; isotropic nature limits shape discrimination; limited by GPU texture memory for full-resolution scale fields [S4][S6, unofficial].
*   **When to Use:** When features have similar scalar values but different sizes (e.g., vessels vs. bone, skin vs. brain tissue) [S2, unofficial][S4].
*   **When Not to Use:** When shape (tubular vs. planar) is the primary distinguishing feature, or when holes/cracks are the target without figure/ground reversal [S4][S6, unofficial].

## Background
Size-Based Transfer Functions were introduced by Carlos Correa and Kwan-Liu Ma in 2008 [S4, S5]. The method is based on the theory of scale-space, originally developed in computer vision for image processing [S3, unofficial][S4]. It builds on earlier work by Lum et al. who combined linear Gaussian scale-space with image pyramids, and Correa and Ma's own prior work on continuous scale-space and anisotropic diffusion [S3, unofficial][S4]. The technique was implemented on GPUs to achieve interactive rates, addressing the prohibitive cost of CPU-based scale-space analysis [S4][S6, unofficial]. It is used in medical visualization, including MRI brain data, angiograms, and CT scans [S4].

## Sources

[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S3] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
[S4] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://vis.cs.ucdavis.edu/papers/correa_ma_stf_2008.pdf, fetched 2026-10-29
[S5] PDF Size-based Transfer Functions: A New Volume Exploration Technique, http://carloscorrea.com/docs/vis08.pdf, fetched 2026-10-29
[S6] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
