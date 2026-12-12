# Space Warping (Log+Warp)
Also called: log+warp
## Overview
Space Warping (Log+Warp) is a coordinate transformation technique for neural radiance fields that combines logarithmic depth sampling with a radial distortion of the 3D space towards the view cell center [S1]. It solves the positional encoding inefficiency where high-frequency background details are dampened by the network while foreground details require high-frequency representation [S1]. It sets itself apart from standard logarithmic sampling by actively warping input coordinates, ensuring that samples from different viewpoints landing at the same 3D location are evaluated equally [S1].
## How it works
Space Warping modifies the standard logarithmic sampling pipeline by applying a warping function $W(\mathbf{p})$ to the coordinates before positional encoding [S1].

**Inputs and Outputs:**
*   Input: Logarithmic depth value $\tilde{d}_i$, camera/view cell center $\mathbf{c}$, maximum depth $d_{max}$, and a positional encoding function $\text{encode}(\cdot)$ [S1].
*   Output: Warped feature vector $\mathbf{f}$ [S1].

**Data Structures:**
*   Position $\mathbf{p}$: A 3D vector representing the location relative to the view cell center [S1].
*   Depth $\tilde{d}_i$: The logarithmic depth sample along the ray [S1].

**Steps:**
1.  **Compute Ray Position:** Determine the 3D position $\mathbf{x}(\tilde{d}_i)$ along the camera ray corresponding to the logarithmic depth $\tilde{d}_i$ [G].
2.  **Calculate Relative Position:** Compute the vector $\mathbf{p}$ from the view cell center $\mathbf{c}$ to the ray position: $\mathbf{p} = \mathbf{x}(\tilde{d}_i) - \mathbf{c}$ [S1].
3.  **Apply Warping Function:** Calculate the warping scalar $W(\mathbf{p})$ using the inverse square root of the product of the magnitude of $\mathbf{p}$ and the maximum depth $d_{max}$ [S1]:
    $$W(\mathbf{p}) = \frac{1}{\sqrt{|\mathbf{p}| \cdot d_{max}}}$$
    where $|\mathbf{p}|$ is the Euclidean norm of $\mathbf{p}$ [S1].
4.  **Scale Coordinates:** Multiply the relative position vector by the warping scalar: $\mathbf{p}_{warped} = \mathbf{p} \cdot W(\mathbf{p})$ [S1].
5.  **Encode:** Pass the warped coordinates through the positional encoding function to obtain the feature vector $\mathbf{f}$ [S1]:
    $$\mathbf{f} = \text{encode}(\mathbf{p}_{warped})$$

**Parameters:**
*   $d_{max}$: The maximum depth of the scene or view frustum. Typical values are Not given in the sources. [G]
*   $\mathbf{c}$: The camera center or view cell center [S1].

**Edge Cases and Pitfalls:**
*   **Zero Distance:** If $\mathbf{p} = \mathbf{0}$ (i.e., the ray passes through the view cell center), $|\mathbf{p}| = 0$, leading to division by zero in $W(\mathbf{p})$. A small epsilon or clamping is required in implementation [G].
*   **Precision:** The inverse square root operation may suffer from precision issues for very large or very small $|\mathbf{p}| \cdot d_{max}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def space_warp_log_plus_warp(ray_origin, ray_direction, log_depth, view_cell_center, d_max, encode_function):
    # Map logarithmic depth to linear depth [G]
    depth = math.exp(log_depth)
    # Compute 3D position on the ray
    x = ray_origin[0] + ray_direction[0] * depth
    y = ray_origin[1] + ray_direction[1] * depth
    z = ray_origin[2] + ray_direction[2] * depth

    # Relative position to view cell center
    px = x - view_cell_center[0]
    py = y - view_cell_center[1]
    pz = z - view_cell_center[2]

    # Magnitude of relative position
    magnitude_p = math.sqrt(px*px + py*py + pz*pz)

    # Guard against division by zero
    if magnitude_p < 1e-8:
        magnitude_p = 1e-8

    # Warping scalar
    warping_scalar = 1.0 / math.sqrt(magnitude_p * d_max)

    # Scaled coordinates
    warped_px = px * warping_scalar
    warped_py = py * warping_scalar
    warped_pz = pz * warping_scalar

    # Positional encoding
    return encode_function((warped_px, warped_py, warped_pz))
```
## Subtopics

### [NDC Warping](7267-ndc-warping.md)
NDC Warping is a space-warping technique for forward-facing scenes that maps an infinitely far view frustum to a bounded box by squashing the z-axis. It is specifically designed for forward-facing trajectories, whereas its parent [Space Warping (Log+Warp)](5815-space-warping-log-warp.md) handles broader radial distortion and its child [Perspective Warping](7499-perspective-warping.md) generalizes to arbitrary camera trajectories [G]. It is unsuitable for 360-degree environments.

### [Proper Space Warping](7649-proper-space-warping.md)
Proper Space Warping constructs a local 3D-to-3D mapping $F: \mathbb{R}^3 \to \mathbb{R}^3$ that approximates a "proper" warping function, where the squared Euclidean distance in warp space equals the sum of squared distances across all visible cameras. It solves the problem of aligning grid-based scene representations with multi-view geometry by ensuring that axis-aligned grids in the warp space align with camera rays.

## Operating characteristics
*   **Time Complexity:** The warping operation requires basic arithmetic per sample, which is $O(1)$ [S1]. Overall complexity is dominated by positional encoding and neural network inference [S1].
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** Improves rendering speed for compact neural radiance fields by reducing the number of samples needed to achieve sufficient foreground detail while dampening unnecessary background frequencies [S1].
*   **Strengths:** Ensures consistent sample evaluation across different viewpoints; aligns well with positional encoding requirements [S1].
*   **Limitations:** Not given in the sources. [G]
*   **When to Use:** Not given in the sources. [G]
*   **When Not to Use:** Not given in the sources. [G]
## Background
Space Warping (Log+Warp) was introduced in the DONeRF paper (2021) as a method to enable real-time rendering of compact neural radiance fields using depth oracle networks [S1]. It builds on the concept of logarithmic sampling but adds a radial distortion to improve the efficiency of positional encoding in neural networks [S1].
## Sources
[S1] DONeRF: Towards Real‐Time Rendering of Compact Neural Radiance Fields using Depth Oracle Networks, https://doi.org/10.1111/cgf.14340, fetched 2026-10-26
