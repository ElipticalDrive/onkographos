# Curvature-based Transfer Function

Also called: Curvature Based TF, Non-photorealistic Curvature TF, Shape Based TF (Curvature), cbTF

## Overview
The Curvature-based Transfer Function (cbTF) is a feature-based classification method that maps data values and local surface curvature to optical properties (color and opacity) to distinguish structural transitions, particularly in medical imaging [S1][S3, unofficial]. It sets itself apart from gradient-based methods by utilizing second-order derivative information to highlight contours, ridges, and valleys, making it especially effective for non-photorealistic rendering that emphasizes surface geometry [S1][S2, unofficial]. Unlike [Data Feature-Based Classification](5934-data-feature-based-classification.md) methods that rely primarily on intensity or first-order gradients, cbTF explicitly models the shape of isosurfaces to differentiate features of similar intensity but different curvature [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume dataset $V(\mathbf{x})$ [G].
*   **Output:** A 2D look-up table (LUT) mapping the pair $(V(\mathbf{x}), \kappa(\mathbf{x}))$ to color $\mathbf{c}$ and opacity $\alpha$, where $\kappa$ is the curvature [S1][S3, unofficial].

**Data Structures:**
*   **Transfer Function LUT:** A 2D texture or table indexed by data value (x-axis) and curvature (y-axis) [S1].

**Computation Steps:**
1.  **Smoothing (Optional but Recommended):** To combat spurious curvature variations caused by noise (common in MRI data), the input volume $V$ is smoothed using a Gaussian filter [S2, unofficial]. This step sacrifices spatial accuracy and resolution to improve stability [S2, unofficial].
2.  **Isosurface Specification:** Define a set of isosurfaces within the volume [S2, unofficial].
3.  **Curvature Calculation:** Compute the curvature $\kappa$ for each voxel [S1]. The calculation requires a neighborhood of at least 26 points (the 3×3×3 cube excluding the center) to estimate the second-order derivatives accurately [S1]. The curvature is derived from the differential invariants of the isosurfaces [S2, unofficial]. Mathematically, for a scalar field $V$, the mean curvature $\kappa$ at a point is related to the divergence of the normalized gradient [G]. A common discrete approximation involves the Hessian matrix $H$ of second derivatives:
    $$ \kappa = \frac{1}{2} \nabla \cdot \left( \frac{\nabla V}{\|\nabla V\|} \right) $$
4.  **TF Mapping:** Map the pair $(V(\mathbf{x}), \kappa(\mathbf{x}))$ to the 2D LUT [S1]. The data value $V(\mathbf{x})$ determines the primary material classification [S1]. The curvature $\kappa(\mathbf{x})$ modulates the opacity or color to highlight contours [S1]. Positive curvature (convex) and negative curvature (concave) can be mapped differently to emphasize ridges and valleys [S1][S3, unofficial]. Camera position can be incorporated to create view-dependent contouring effects [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_curvature(volume, smoothing_sigma=1.0):
    """
    Computes mean curvature values for a 3D scalar volume using a 26-point neighborhood.
    volume: 3D list of floats (Dx, Dy, Dz).
    smoothing_sigma: Standard deviation for Gaussian smoothing.
    Returns: 3D list of curvature values.
    """
    Dx, Dy, Dz = len(volume), len(volume[0]), len(volume[0][0])
    
    # Step 1: Gaussian smoothing [S2, unofficial]
    kernel_size = int(6 * smoothing_sigma) + 1
    if kernel_size % 2 == 0: kernel_size += 1
    half = kernel_size // 2
    kernel = [math.exp(-(i - half)**2 / (2 * smoothing_sigma**2)) for i in range(kernel_size)]
    kernel = [k / sum(kernel) for k in kernel]
    
    def convolve_1d(data, axis):
        result = [[[0.0]*Dz for _ in range(Dy)] for _ in range(Dx)]
        for i in range(Dx):
            for j in range(Dy):
                for k in range(Dz):
                    acc = 0.0
                    for m in range(kernel_size):
                        idx = i + (m - half) if axis == 0 else (j + (m - half) if axis == 1 else k + (m - half))
                        if 0 <= idx < (Dx if axis == 0 else (Dy if axis == 1 else Dz)):
                            if axis == 0: acc += data[idx][j][k] * kernel[m]
                            elif axis == 1: acc += data[i][idx][k] * kernel[m]
                            else: acc += data[i][j][idx] * kernel[m]
                    result[i][j][k] = acc
        return result

    smoothed = convolve_1d(volume, 0)
    smoothed = convolve_1d(smoothed, 1)
    smoothed = convolve_1d(smoothed, 2)
    
    # Step 2 & 3: Compute gradient and Hessian [G]
    def diff_1d(data, axis):
        diff = [[[0.0]*Dz for _ in range(Dy)] for _ in range(Dx)]
        for i in range(Dx):
            for j in range(Dy):
                for k in range(Dz):
                    if axis == 0:
                        if 0 < i < Dx-1: diff[i][j][k] = (data[i+1][j][k] - data[i-1][j][k]) / 2.0
                    elif axis == 1:
                        if 0 < j < Dy-1: diff[i][j][k] = (data[i][j+1][k] - data[i][j-1][k]) / 2.0
                    else:
                        if 0 < k < Dz-1: diff[i][j][k] = (data[i][j][k+1] - data[i][j][k-1]) / 2.0
        return diff

    def diff_2d(data, a, b):
        diff = [[[0.0]*Dz for _ in range(Dy)] for _ in range(Dx)]
        for i in range(Dx):
            for j in range(Dy):
                for k in range(Dz):
                    if a == 0 and b == 0:
                        if 0 < i < Dx-1: diff[i][j][k] = (data[i+1][j][k] - 2*data[i][j][k] + data[i-1][j][k])
                    elif a == 1 and b == 1:
                        if 0 < j < Dy-1: diff[i][j][k] = (data[i][j+1][k] - 2*data[i][j][k] + data[i][j-1][k])
                    elif a == 2 and b == 2:
                        if 0 < k < Dz-1: diff[i][j][k] = (data[i][j][k+1] - 2*data[i][j][k] + data[i][j][k-1])
                    elif a == 0 and b == 1:
                        if 0 < i < Dx-1 and 0 < j < Dy-1: diff[i][j][k] = (data[i+1][j+1][k] - data[i+1][j-1][k] - data[i-1][j+1][k] + data[i-1][j-1][k]) / 4.0
                    elif a == 0 and b == 2:
                        if 0 < i < Dx-1 and 0 < k < Dz-1: diff[i][j][k] = (data[i+1][j][k+1] - data[i+1][j][k-1] - data[i-1][j][k+1] + data[i-1][j][k-1]) / 4.0
                    elif a == 1 and b == 2:
                        if 0 < j < Dy-1 and 0 < k < Dz-1: diff[i][j][k] = (data[i][j+1][k+1] - data[i][j+1][k-1] - data[i][j-1][k+1] + data[i][j-1][k-1]) / 4.0
        return diff

    gx = diff_1d(smoothed, 0)
    gy = diff_1d(smoothed, 1)
    gz = diff_1d(smoothed, 2)
    hxx = diff_2d(smoothed, 0, 0)
    hyy = diff_2d(smoothed, 1, 1)
    hzz = diff_2d(smoothed, 2, 2)
    hxy = diff_2d(smoothed, 0, 1)
    hxz = diff_2d(smoothed, 0, 2)
    hyz = diff_2d(smoothed, 1, 2)
    
    # Step 4: Mean curvature of isosurface [G]
    curvature = [[[0.0]*Dz for _ in range(Dy)] for _ in range(Dx)]
    for i in range(Dx):
        for j in range(Dy):
            for k in range(Dz):
                grad_norm_sq = gx[i][j][k]**2 + gy[i][j][k]**2 + gz[i][j][k]**2
                if grad_norm_sq < 1e-6:
                    curvature[i][j][k] = 0.0
                    continue
                grad_norm = math.sqrt(grad_norm_sq)
                # Numerator for mean curvature H = 0.5 * div(n)
                num = (gy[i][j][k]**2 * hxx[i][j][k] + gx[i][j][k]**2 * hyy[i][j][k] - 2.0 * gx[i][j][k] * gy[i][j][k] * hxy[i][j][k] +
                       gx[i][j][k]**2 * hzz[i][j][k] + gz[i][j][k]**2 * hxx[i][j][k] - 2.0 * gx[i][j][k] * gz[i][j][k] * hxz[i][j][k] +
                       gy[i][j][k]**2 * hzz[i][j][k] + gz[i][j][k]**2 * hyy[i][j][k] - 2.0 * gy[i][j][k] * gz[i][j][k] * hyz[i][j][k])
                curvature[i][j][k] = num / (2.0 * grad_norm_sq * grad_norm)
                
    return curvature
```

**Parameters:**
*   **Metrics:** Data value and curvature [S1].
*   **Smoothing Sigma:** Controls the trade-off between noise reduction and resolution loss [S2, unofficial]. Not given in the sources.
*   **Isosurface Thresholds:** Specific data values defining the surfaces of interest [S2, unofficial]. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Noise Amplification:** Curvature is highly sensitive to noise [S1]. In noisy datasets (e.g., MRI), spurious surface curvature variations occur, leading to visual artifacts [S1][S2, unofficial]. Smoothing is required but degrades detail [S2, unofficial].
*   **Ambiguity:** Many different features can share the same curvature value, making it difficult to isolate a specific target feature without inadvertently highlighting others [S1].
*   **Boundary Conditions:** The 26-point neighborhood requirement implies that voxels near the volume boundary cannot be computed without padding or special handling [S1].

## Subtopics

### [Curvature](11695-curvature.md)
Curvature is a feature-based classification metric that measures how much a data surface deviates from a straight aspect by analyzing local shape contours. It is primarily used in non-photorealistic visualization to distinguish transitions in tissue or surface geometry. Unlike methods relying solely on intensity or gradient magnitude, curvature utilizes second-order derivative information to identify structural features.

## Operating characteristics
*   **Time Complexity:** Real-time capability is achievable on modern GPUs [S1]. The computation requires a minimum of 27 3D texture lookups per sample (1 for data, 26 for neighborhood curvature estimation) [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effective for non-photorealistic rendering; highlights contours, ridges, and valleys; distinguishes features with similar intensity but different shapes [S1][S3, unofficial].
*   **Limitations:** Highly sensitive to noise; difficult to target specific features due to curvature ambiguity; smoothing reduces resolution [S1][S2, unofficial].
*   **When to Use:** When the goal is to visualize surface geometry, contours, or non-photorealistic styles emphasizing bumpiness and shape [S1][S2, unofficial].
*   **When Not to Use:** In highly noisy data where smoothing destroys critical details; when precise isolation of a specific feature is required without side effects [S1].

## Background
Kindlmann et al. use curvature as a second dimension of their transfer function domain to enable non-photorealistic renderings that highlight volume contours [S3, unofficial]. The method is described in reference [16] as a means to aid classification by using the curvature of structures [S2, unofficial]. Real-time GPU implementations for iso-surfaces were later detailed in *GPU Gems 2* [PF05] and [HSS∗05] [S1]. The method is part of the broader family of feature-based classification methods [S1].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S3] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
