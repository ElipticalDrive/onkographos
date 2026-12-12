# Curvature-based Transfer Function

Also called: Curvature Based TF, Non-photorealistic Curvature TF, Shape Based TF (Curvature), cbTF

## Overview
The Curvature-based Transfer Function (cbTF) maps scalar data values and local surface curvature to color and opacity to highlight structural contours and geometric features in volume rendering [S1][S3, unofficial]. Unlike methods relying solely on intensity or gradient magnitude, cbTF utilizes second-order derivative information to distinguish transitions in tissue or surface geometry, making it particularly effective for non-photorealistic visualization where ridge/valley emphasis or bumpiness detection is required [S1][S3, unofficial]. It sets itself apart from siblings like [Gradient-based Transfer Function](5935-gradient-based-transfer-function.md) by incorporating shape information rather than just edge strength, allowing it to distinguish between features of different sizes that share similar gradient magnitudes [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar volume dataset $V$ and a camera position/orientation.
*   **Output:** Color and opacity values per sample, mapped to a final rendered image.

**Data Structures:**
The transfer function is implemented as a 2D look-up table (LUT) where the dimensions correspond to the data value and the curvature metric [S1].

**Algorithm Steps:**
1.  **Preprocessing (Smoothing):** To mitigate spurious curvature variations caused by noise (common in MRI data), the input volume $V$ is smoothed using a standard 3D convolution [S2, unofficial]. This step sacrifices accuracy and resolution to improve robustness [S2, unofficial].
2.  **Isosurface Specification:** A set of isosurfaces is defined within the volume by specifying threshold values [S2, unofficial].
3.  **Curvature Computation:** For each voxel, the curvature of the local isosurface is calculated using an algebraic framework of differential invariants [S2, unofficial]. This requires a neighborhood of at least 26 points (the 3×3×3 cube excluding the center voxel) to compute the necessary second-order derivatives [S1].
4.  **Transfer Function Mapping:** The data value $d$ and the computed curvature $k$ are mapped to color $C$ and opacity $\alpha$. The camera position is often incorporated to determine viewing-angle-dependent effects, such as contour highlighting [S1].
    *   Formula: $C = \text{LUT}(d, k, \text{camera\_pos})$
    *   Formula: $\alpha = \text{LUT}(d, k, \text{camera\_pos})$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_cbtf(volume, tf_lut, camera_pos):
    """
    Computes the curvature-based transfer function for a volume.
    
    Args:
        volume: 3D list/array of scalar data.
        tf_lut: 2D structure mapping (data_value, curvature) to (color, opacity).
        camera_pos: Camera position/orientation for view-dependent mapping.
        
    Returns:
        rendered_image: 3D list/array of (color, opacity) tuples.
    """
    height, width, depth = len(volume), len(volume[0]), len(volume[0][0])
    
    # [G] Smoothing step to combat spurious variations; exact kernel not given in sources.
    smoothed = apply_standard_3d_smoothing(volume)

    curvature_map = [[[0.0] * depth for _ in range(width)] for _ in range(height)]
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            for z in range(1, depth - 1):
                # Extract 26-point neighborhood (3x3x3 excluding center) [S1]
                patch = get_3x3x3_patch(smoothed, x, y, z)
                
                # Central differences for first derivatives
                dx = (patch[1][1][2] - patch[1][1][0]) / 2.0
                dy = (patch[1][2][1] - patch[1][0][1]) / 2.0
                dz = (patch[2][1][1] - patch[0][1][1]) / 2.0
                grad_mag = math.sqrt(dx*dx + dy*dy + dz*dz)
                
                if grad_mag < 1e-6:
                    curvature_map[y][x][z] = 0.0
                    continue
                    
                # Central differences for second derivatives (Hessian diagonal)
                dxx = patch[1][1][2] - 2.0 * patch[1][1][1] + patch[1][1][0]
                dyy = patch[1][2][1] - 2.0 * patch[1][1][1] + patch[1][0][1]
                dzz = patch[2][1][1] - 2.0 * patch[1][1][1] + patch[0][1][1]
                
                # [G] Mean curvature approximation for level sets: div(grad(f)/|grad(f)|)
                curvature_map[y][x][z] = (dxx + dyy + dzz) / grad_mag

    # Map data value and curvature to color and opacity [S1]
    rendered_image = []
    for y in range(height):
        row = []
        for x in range(width):
            for z in range(depth):
                d = volume[y][x][z]
                k = curvature_map[y][x][z]
                color, opacity = tf_lut.query(d, k, camera_pos)
                row.append((color, opacity))
            rendered_image.append(row)
    return rendered_image

def get_3x3x3_patch(volume, x, y, z):
    """Returns a 3x3x3 array centered at (x,y,z)."""
    return [[[volume[y-1+i][x-1+j][z-1+k] for k in range(3)] for j in range(3)] for i in range(3)]

def apply_standard_3d_smoothing(volume):
    """[G] Standard Gaussian or box convolution; exact parameters not given in sources."""
    # Implementation omitted as it is a standard image processing operation.
    return volume
```

**Parameters:**
*   **Smoothing Kernel:** Controls the trade-off between noise reduction and feature preservation [S2, unofficial]. Not given in the sources.
*   **Neighborhood Size:** Minimum 26 points (3×3×3 cube) [S1].

**Edge Cases and Pitfalls:**
*   **Noise Sensitivity:** Curvature is highly sensitive to noise, leading to spurious surface curvature variations, especially in MRI data [S2, unofficial]. Smoothing is required but degrades resolution [S2, unofficial].
*   **Ambiguity:** Many features share the same curvature value, making it difficult to emphasize a targeted feature without unintended emphasis on other features with similar geometry [S1].
*   **Complexity:** Specifying a cbTF to highlight specific bumpiness is as complex as specifying a gradient-based TF [S1].

## Subtopics

### [Curvature](11695-curvature.md)
Curvature is a feature-based classification metric that measures how much a data surface deviates from a straight aspect by analyzing local shape contours. It is primarily used in non-photorealistic visualization to distinguish transitions in tissue or surface geometry. Unlike methods relying solely on intensity or gradient magnitude, curvature utilizes second-order derivative information to identify structural features.

## Operating characteristics
*   **Time Complexity:** Real-time capability is achievable on GPU hardware [S1].
*   **Memory/Performance:** Requires a minimum of 27 3D texture lookups per sample for the real-time GPU variant (1 for data, 26 for the neighborhood to compute curvature) [S1]. This is significantly higher than 1D data-based TF (1 lookup) or gradient-based TF (7 lookups) [S1].
*   **Strengths:** Effective for non-photorealistic rendering, highlighting contours, ridges, and valleys [S1][S3, unofficial]. Can distinguish between features of different sizes that have similar gradient magnitudes [S1].
*   **Limitations:** Susceptible to noise; requires smoothing which reduces resolution [S2, unofficial]. Difficult to isolate specific features due to curvature ambiguity [S1].
*   **When to Use:** When the goal is to visualize surface geometry, contours, or non-photorealistic styles emphasizing shape [S1][S3, unofficial].
*   **When Not to Use:** When high precision in noisy data is required without smoothing artifacts, or when precise isolation of specific features is needed due to curvature ambiguity [S1][S2, unofficial].

## Background
The curvature-based transfer function was introduced by Kindlmann et al. [KWTM03] as a method to use curvature as a second dimension in the transfer function domain [S3, unofficial]. It is described in reference [16] in [S2, unofficial] and compared with other TF types in [S1]. Real-time GPU implementations were later detailed in GPU Gems 2 [PF05] and [HSS∗05] for iso-surfaces [S1].

## Sources
[S1] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S2] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S3] MULTIVARIATE TRANSFER FUNCTION DESIGN, https://www.sci.utah.edu/~lzhou/dissertation_final_zhoul.pdf, fetched 2026-10-27 (unofficial)
