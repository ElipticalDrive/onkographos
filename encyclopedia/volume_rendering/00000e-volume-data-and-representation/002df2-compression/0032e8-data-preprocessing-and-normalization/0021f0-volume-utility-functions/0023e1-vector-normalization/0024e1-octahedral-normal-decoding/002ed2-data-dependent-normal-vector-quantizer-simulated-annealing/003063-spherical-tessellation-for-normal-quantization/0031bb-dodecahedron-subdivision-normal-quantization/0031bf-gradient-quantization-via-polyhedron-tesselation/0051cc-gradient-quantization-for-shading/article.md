# Gradient Quantization for Shading


## Overview
Gradient Quantization for Shading maps continuous gradient vectors to a discrete set of directions to enable shading calculations via a single table lookup, trading accuracy for performance [S1]. It solves the performance bottleneck of per-voxel lighting calculations in volume rendering by replacing them with fast index-based retrievals [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset where each voxel has an associated gradient vector $\mathbf{g} = (g_x, g_y, g_z)$ [S1].
*   **Output:** A quantized index $I$ for each voxel, representing the nearest direction in a precomputed codebook [S1].

**Data Structures:**
The sources do not specify the exact memory layout or bit-packing scheme for the codebook or the quantized index array [S1]. Not given in the sources.

**Steps:**
1.  **Gradient Reconstruction:** Compute $\mathbf{g}$ for each voxel. High-quality reconstruction methods (e.g., linear regression) are recommended over central differences to avoid staircase artifacts [S1].
2.  **Normalization:** Normalize the gradient vector to obtain the direction $\mathbf{u} = \mathbf{g} / \|\mathbf{g}\|$ [G]. If $\|\mathbf{g}\| \approx 0$, assign a default index or skip shading [G].
3.  **Quantization:** Map $\mathbf{u}$ to a discrete index $I$ using 12–16 bits per gradient vector, allowing the gradient direction to serve directly as a lookup index [S1].
4.  **Shading Lookup:** During rendering, use $I$ to retrieve precomputed shading values from a secondary table, replacing expensive lighting computations [S1].

**Formulas:**
The intensity contribution follows $I(P, V) \propto (\mathbf{n} \cdot \mathbf{l})^n$, where $\mathbf{n}$ is the quantized gradient direction, $\mathbf{l}$ is the light direction, and $n$ is the exponent controlling contour sharpness [S1].

**Parameters:**
*   **Bit Depth ($b$):** 12 to 16 bits per gradient vector; 12 bits is sufficient for scanned datasets to provide visually satisfactory results [S1].
*   **Exponent ($n$):** For 12-bit quantization, $n \approx 4$ is recommended to balance contour sharpness and artifact avoidance [S1].

**Pitfalls:**
*   **Quantization Error Amplification:** High exponents amplify quantization errors for gradients near contours, causing overly bright or dark voxel contributions [S1].
*   **Staircase Artifacts:** Low-quality gradient reconstruction introduces visible artifacts regardless of quantization precision [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def quantize_gradients(volume_gradients, codebook):
    """
    Quantizes gradient vectors to indices in a precomputed codebook.
    
    Args:
        volume_gradients: List of 3D vectors (gx, gy, gz) for each voxel.
        codebook: List of normalized 3D vectors representing quantized directions.
        
    Returns:
        indices: List of integer indices into the codebook.
    """
    indices = []
    for g in volume_gradients:
        # Normalize gradient
        norm = math.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
        if norm < 1e-9:
            indices.append(0)  # Default index for zero gradient
            continue
        
        u = (g[0] / norm, g[1] / norm, g[2] / norm)
        
        # Find best match in codebook
        best_index = 0
        best_dot = -1.0
        for i, d in enumerate(codebook):
            dot = u[0]*d[0] + u[1]*d[1] + u[2]*d[2]
            if dot > best_dot:
                best_dot = dot
                best_index = i
        indices.append(best_index)
    return indices
```
*Note: The method to generate the `codebook` is not specified in the sources.*

## Subtopics

### [MIP Voxel Skipping by Gradient Grouping](14563-mip-voxel-skipping-by-gradient-grouping.md)
Groups voxels by quantized gradient direction to skip non-contributing groups efficiently during Maximum Intensity Projection. It reorders voxel processing based on gradient quantization rather than spatial depth, making it suitable when view-dependent contour intensity terms prevent conventional empty-space skipping.

### [Dual Access Gradient Quantization](14819-dual-access-gradient-quantization.md)
Provides fast lookup for pre-computed indices and fast approximation for arbitrary vectors, reducing memory usage to 2 bytes per voxel. It is chosen when silhouette extraction and shading require minimal inner product calculations during rendering.

## Operating characteristics
*   **Time Complexity:** $O(N)$ for quantization, where $N$ is the number of voxels; the lookup during rendering is $O(1)$ per voxel [S1].
*   **Memory Complexity:** $O(N)$ for storing indices; exact byte size per voxel is not given in the sources.
*   **Performance:** Enables interactive frame rates by replacing complex lighting calculations with table lookups [S1].
*   **Strengths:** Significant speedup in shading calculations; negligible effort for computing the lookup table [S1].
*   **Limitations:** Quantization error amplification with high exponents; requires precomputation of the codebook and indices [S1].
*   **When to Use:** Large scanned datasets where interactive rendering rates are critical [S1].
*   **When Not to Use:** When high-fidelity gradient-based shading is required without artifacts, or when full gradient computation is feasible [S1].

## Background
Gradient Quantization for Shading is used in non-photorealistic volume rendering to achieve interactive frame rates for the fast visualization of object contours [S1].

## Sources
[S1] Fast Visualization of Object Contours by Non-Photorealistic Volume Rendering, https://doi.org/10.1111/1467-8659.00538, fetched 2026-11-01
