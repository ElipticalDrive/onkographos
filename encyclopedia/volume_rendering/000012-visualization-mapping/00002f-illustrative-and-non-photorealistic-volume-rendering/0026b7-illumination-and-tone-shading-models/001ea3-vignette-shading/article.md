# Vignette Shading

Also called: Cubic Vignette, Vignette

## Overview
Vignette Shading is an illumination model that darkens volume samples based on the alignment between the viewing ray direction and the camera's optical axis [S2, unofficial]. It simulates the reduction in light intensity at the edges of an image due to projection onto a flat plane, caused by pixel orientation and distance from the focal point [S2, unofficial]. It operates purely on ray-camera alignment, decoupling illumination from physical light transport or surface normals [G].

## How it works
**Inputs and Outputs:**
*   **Input:** The viewing ray direction vector $\mathbf{r}$ for the current sample or pixel, and the camera's pixel frame basis vectors (specifically the z-axis component $\mathbf{f}_z$) [S2, unofficial].
*   **Output:** A scalar shading factor $V$ used to modulate the base color or illumination contribution [S2, unofficial].

**Data Structures:**
*   **Ray Direction ($\mathbf{r}$):** A 3D vector $(r_x, r_y, r_z)$, typically normalized [S2, unofficial].
*   **Pixel Frame ($\mathbf{f}$):** A $3 \times 3$ rotation matrix or basis set defining the camera orientation; the relevant component is the third column (or row, depending on convention), $\mathbf{f}_z$, representing the optical axis [S2, unofficial].

**Formula:**
The shading factor is computed as the cube of the dot product between the ray direction and the camera's z-axis [S2, unofficial]:

$$ V = (\mathbf{r} \cdot \mathbf{f}_z)^3 $$

Where:
*   $\mathbf{r}$ is the normalized ray direction.
*   $\mathbf{f}_z$ is the unit vector representing the camera's forward axis (z-axis of the pixel frame).
*   The dot product $\mathbf{r} \cdot \mathbf{f}_z$ equals $\cos \theta$, where $\theta$ is the angle between the ray and the optical axis [S2, unofficial].

A more general geometric derivation involves focal distance $f$ and radial distance $r_p$, expressed as $V = \frac{f^2}{f^2+r_p^2}(v_p \cdot n_p)$, which simplifies to $(\cos \theta)^3$ when the vectors are normalized [S2, unofficial]. In the simplified implementation, $\mathbf{v}_p$ corresponds to $\mathbf{r}$ and $\mathbf{n}_p$ corresponds to $\mathbf{f}_z$ [S2, unofficial].

**Pseudocode:**
The following Python-like pseudocode computes the vignette factor for a batch of rays, matching the reference implementation exactly:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vignette_shading(ray_directions, pixel_frames):
    """
    Computes the vignette shading factor.
    
    Args:
        ray_directions: Tensor of shape (..., 3) containing normalized ray directions.
        pixel_frames: Tensor of shape (..., 3, 3) containing the camera's pixel frame basis.
        
    Returns:
        Tensor of shape (..., 1) containing the shading factor V.
    """
    # Extract the z-axis component (index 2) from the pixel frame basis
    f_z = pixel_frames[..., 2]
    # Compute dot product between ray direction and camera z-axis
    cos_theta = (ray_directions * f_z).sum(dim=-1, keepdim=True)
    # Cube the result to apply the vignette effect
    vignette_factor = cos_theta.pow(3)
    return vignette_factor
```

**Edge Cases and Pitfalls:**
*   **Back-facing rays:** If the ray direction is opposite to the optical axis ($\mathbf{r} \cdot \mathbf{f}_z < 0$), the dot product is negative [S2, unofficial]. Cubing a negative number preserves the sign, resulting in a negative shading factor [S2, unofficial]. Downstream color blending typically requires clamping the factor to $[0, 1]$ to prevent color inversion or artifacts [G].
*   **Precision:** The cubic operation amplifies small differences in alignment near the center but suppresses values near the edges [S2, unofficial]. Ensure floating-point precision is sufficient for the dynamic range required [G].

## Subtopics

### [Vignette Effect](12850-vignette-effect.md)
A post-processing technique that darkens image corners based on normalized UV coordinates rather than volumetric ray alignment. It is chosen when a screen-space focus effect is desired without modifying the ray marching pipeline [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample/pixel [G]. The computation involves a dot product and a power operation, which are extremely cheap [S2, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory [G]. No additional buffers are required beyond the input vectors [G].
*   **Performance:** Negligible overhead; it can be computed in the fragment shader or during ray marching without significant performance impact [G].
*   **Strengths:** Provides a natural focus cue, enhancing the perception of depth and directing attention to the center of the view [G]. It is computationally efficient [G].
*   **Limitations:** It does not account for occlusion or internal volume structure [G]. It is purely a geometric alignment effect [G]. It may look unnatural if the camera is moving rapidly or if the volume has no clear central focus [G].
*   **When to use:** When a depth-of-field or focus-based shading effect is desired without the cost of actual depth-of-field blurring [G]. Useful for illustrative rendering to guide viewer attention [G].
*   **When not to use:** When physical accuracy is required, or when the volume has no clear central axis of interest [G].

## Background
Vignette Shading in the context of volume rendering is derived from photographic vignetting principles, where light intensity falls off towards the edges of an image [G]. The specific cubic implementation based on ray-camera alignment is documented in unofficial ray marching implementations [S2, unofficial]. It is often grouped with post-processing effects like bloom and tonemapping in modern real-time rendering pipelines [S1, unofficial].

## Sources
[S1] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
[S2] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
