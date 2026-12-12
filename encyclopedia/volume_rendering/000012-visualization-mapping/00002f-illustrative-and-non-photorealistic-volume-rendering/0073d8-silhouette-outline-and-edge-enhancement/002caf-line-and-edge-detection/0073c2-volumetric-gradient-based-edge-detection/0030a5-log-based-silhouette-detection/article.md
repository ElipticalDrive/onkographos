# LOG-based Silhouette Detection

Also called: Laplacian of Gaussian edge detection

## Overview
LOG-based Silhouette Detection is a volumetric edge detection technique used to identify silhouette voxels for rendering sketch-like curves, replacing a more exhaustive 3x3x3 subspace search to improve performance [S1]. It identifies voxels that satisfy specific gradient and orientation criteria to draw line segments, thereby highlighting surface structures such as bones or vessel boundaries [S1]. It differs from its siblings by using a precomputed Laplacian of Gaussian value combined with gradient magnitude and eye-vector alignment, rather than spatial neighborhood comparisons or contour lines [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A volumetric dataset $V$, where each voxel $i$ has a scalar value $V_i$ [S1].
*   **Output:** A set of line segments rendered through the centers of identified silhouette voxels [S1].

**Data Structures**
*   **Precomputed LOG Volume:** A 3D array of the same dimensions as $V$, storing the Laplacian of Gaussian value $\text{LOG}(V_i)$ for each voxel [S1].
*   **Gradient Volume:** A 3D array of 3D vectors storing $\nabla V_i$ for each voxel [G].

**Preprocessing**
1.  Compute the gradient $\nabla V_i$ for each voxel in the volume dataset [G].
2.  Compute the Laplacian of Gaussian $\text{LOG}(V_i)$ for each voxel [S1].

**Rendering Steps**
For each voxel $i$ during rendering:
1.  Calculate the gradient magnitude $\|\nabla V_i\|$ [S1].
2.  Calculate the dot product between the eye vector $\vec{E}$ and the gradient $\nabla V_i$ [S1].
3.  Check if the voxel satisfies all three criteria simultaneously:
    *   Criterion 1: $V_i * \text{LOG}(V_i) < T_{hLOG}$ [S1]
    *   Criterion 2: $(\vec{E} \cdot \nabla V_i) < T_{heye}$ [S1]
    *   Criterion 3: $\|\nabla V_i\| > T_{hgrad}$ [S1]
4.  If all criteria are met, draw a line segment through the center of the voxel in the direction of $\nabla V_i \times \vec{E}$ [S1].

**Formulas**
*   **Silhouette Condition 1:** $V_i * \text{LOG}(V_i) < T_{hLOG}$ [S1]
    *   $V_i$: Voxel value.
    *   $\text{LOG}(V_i)$: Precomputed Laplacian of Gaussian value.
    *   $T_{hLOG}$: User-controllable threshold for the LOG value product [S1].
*   **Silhouette Condition 2:** $(\vec{E} \cdot \nabla V_i) < T_{heye}$ [S1]
    *   $\vec{E}$: Eye (or view) vector.
    *   $\nabla V_i$: Gradient at the voxel.
    *   $T_{heye}$: User-controllable threshold for the dot product of the eye vector and gradient [S1].
*   **Silhouette Condition 3:** $\|\nabla V_i\| > T_{hgrad}$ [S1]
    *   $\|\nabla V_i\|$: Magnitude of the gradient.
    *   $T_{hgrad}$: User-controllable threshold for the gradient magnitude [S1].
*   **Line Direction:** $\vec{D} = \nabla V_i \times \vec{E}$ [S1].

**Parameters**
*   $T_{hLOG}$: Threshold for the LOG value product. Typical values are not explicitly given, but it is user-controllable [S1].
*   $T_{heye}$: Threshold for the dot product of the eye vector and gradient. User-controllable [S1].
*   $T_{hgrad}$: Threshold for the gradient magnitude. User-controllable [S1].

**Edge Cases and Pitfalls**
*   **Interior Enhancement:** The method can be adapted for interior enhancement, which may require a different search space or criteria, though the basic LOG criteria remain the core [S1].
*   **Performance:** The method is significantly faster than the exhaustive 3x3x3 subspace search because it simplifies boundary computation [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_silhouette_lines(volume, gradient_volume, log_volume, eye_vector, t_hlog, t_heye, t_hgrad):
    """
    Renders silhouette lines for voxels satisfying LOG-based criteria.
    
    Args:
        volume: 3D array of voxel values V_i
        gradient_volume: 3D array of gradient vectors grad_V_i
        log_volume: 3D array of precomputed LOG values
        eye_vector: 3D vector E
        t_hlog: Threshold for V_i * LOG(V_i)
        t_heye: Threshold for (E . grad_V_i)
        t_hgrad: Threshold for ||grad_V_i||
        
    Returns:
        List of line segments (start_point, end_point, direction)
    """
    lines = []
    dimensions = volume.shape
    
    for i in range(dimensions[0]):
        for j in range(dimensions[1]):
            for k in range(dimensions[2]):
                # Get voxel data
                v_i = volume[i, j, k]
                grad_v_i = gradient_volume[i, j, k]
                log_v_i = log_volume[i, j, k]
                
                # Criterion 1: V_i * LOG(V_i) < T_hLOG
                if not (v_i * log_v_i < t_hlog):
                    continue
                
                # Criterion 2: (E . grad_V_i) < T_heye
                dot_product = dot(eye_vector, grad_v_i)
                if not (dot_product < t_heye):
                    continue
                
                # Criterion 3: ||grad_V_i|| > T_hgrad
                grad_magnitude = magnitude(grad_v_i)
                if not (grad_magnitude > t_hgrad):
                    continue
                
                # [S1] Draw line segment through center in direction of grad_V_i x E
                direction = cross(grad_v_i, eye_vector)
                
                # [G] Standard implementation to draw a line segment through the voxel center
                center = voxel_center(i, j, k)
                line_start = center - direction
                line_end = center + direction
                
                lines.append((line_start, line_end, direction))
                
    return lines

def voxel_center(i, j, k):
    # [G] Returns the 3D coordinates of the voxel center
    return (i + 0.5, j + 0.5, k + 0.5)

def dot(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def magnitude(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def cross(v1, v2):
    return (
        v1[1]*v2[2] - v1[2]*v2[1],
        v1[2]*v2[0] - v1[0]*v2[2],
        v1[0]*v2[1] - v1[1]*v2[0]
    )
```

## Subtopics

### [Silhouette Detection via Laplacian Filter](10558-silhouette-detection-via-laplacian-filter.md)
This method detects object silhouettes in image space to prevent advection particles from flowing across geometric boundaries, which would otherwise render the surface's geometry and topology unrecognizable. It builds on [LOG-based Silhouette Detection](6322-log-based-silhouette-detection.md) by applying a discrete Laplacian filter to depth values followed by thresholding.

## Operating characteristics
*   **Time Complexity:** Preprocessing is performed once. Per-frame rendering involves simple arithmetic checks per voxel, making it significantly faster than the exhaustive 3x3x3 subspace search [S1].
*   **Memory Complexity:** Requires storage for the original volume, gradient volume, and LOG volume [G].
*   **Measured Performance:** On a dual processor Intel Xeon 2.00 GHz computer with a Geforce 3 Ti 500 display card, frame rates of 20 to 30 frames per second were achieved for reasonably-sized volume datasets [S1]. The total number of point primitives ranged from 5,000 to 2,000,000, with silhouette curves ranging from 1,000 to 300,000 [S1].
*   **Strengths:** Provides virtually identical results to the exhaustive 3x3x3 subspace search but is much faster to calculate per frame [S1]. Significantly improves image quality by highlighting structures [S1].
*   **Limitations:** Performance can be improved by further reducing cache exchange and floating point operations [S1]. Preprocessing time varies from seconds to a minute [S1].
*   **When to use:** When interactive rendering of silhouette curves is needed for illustrative volume rendering, and performance is a concern compared to exhaustive search methods [S1].
*   **When not to use:** When interior enhancement is required without modification, or when higher precision boundary detection is needed than the LOG approximation provides [S1].

## Background
*   **Origin:** The method was introduced in the paper "Non-Photorealistic Volume Rendering Using Stippling Techniques" [S1].
*   **History:** It was developed as an alternative to the exhaustive 3x3x3 subspace search to improve performance in non-photorealistic volume rendering [S1].
*   **Usage:** It is used in stipple rendering systems to highlight structures such as bones in medical volumes (e.g., foot dataset) and aneurysms [S1].

## Sources
[S1] Non-Photorealistic Volume Rendering Using Stippling Techniques, https://www.csee.umbc.edu/~rheingan/pubs/vis_stipple.pdf, fetched 2026-10-27
